"""Miyabi settings, scheduler and recovery checks without a PBS job or solver."""

import hashlib
import json
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hpc/miyabi"))
import bo as miyabi
import pack_bo_settings as packing
import plane_cut_bayesian_optimization_backend as backend
from plane_cut_bayesian_optimization_state import StateError, atomic_json


class MiyabiBO(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="miyabi_bo_fixture_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.job = self.root / "job"
        self.job.mkdir()
        self.settings = self.root / "experiments/Mac settings.json"
        self.settings.parent.mkdir()
        self.raw = {"original_mesh": "../mesh.msh", "campaign_template": "../demo/campaign.json",
                    "runtime_python": "../mac/bin/python", "evaluation_python": "../local/bin/python",
                    "cutter_executable": "../mesh_plane_cut", "output_root": "result",
                    "fixed_parameters": {"phi_deg": 150}, "max_attempts": 100}
        self.body = json.dumps(self.raw, indent=4).encode()
        self.settings.write_bytes(self.body)

    def test_exact_mac_bytes_and_relative_paths(self):
        with patch.object(miyabi, "REPOSITORY", self.root):
            with self.assertRaisesRegex(StateError, "SHA-256 differs"):
                miyabi._prepare_settings(self.settings, "0" * 64, {}, self.job)
            self.assertEqual(list(self.job.iterdir()), [])
            settings = miyabi._prepare_settings(self.settings, hashlib.sha256(self.body).hexdigest(),
                                                {"runtime_python": "cluster/bin/python"}, self.job)
        result = json.loads(settings.read_bytes())
        self.assertEqual(result["runtime_python"], str(self.root / "cluster/bin/python"))
        self.assertEqual(result["original_mesh"], str(self.root / "mesh.msh"))
        self.assertEqual(result["output_root"], str(self.root / "experiments/result"))
        self.assertEqual(result["fixed_parameters"], {"phi_deg": 150})
        self.assertEqual(self.settings.read_bytes(), self.body)

    def test_grid_worker_override_is_frozen_without_changing_source_bytes(self):
        overrides = {miyabi.GRID_PARALLEL_SETTING: 8}
        with self.assertRaisesRegex(StateError, "requires a local_grid settings object"):
            miyabi._prepare_settings(self.settings, hashlib.sha256(self.body).hexdigest(), overrides, self.job)
        self.assertEqual(list(self.job.iterdir()), [])

        source_grid = {"max_attempts": 36, "alpha": 0.2, "parallel_candidates": 4}
        body = json.dumps({**self.raw, "local_grid": source_grid}).encode()
        self.settings.write_bytes(body)
        source_hash = hashlib.sha256(body).hexdigest()
        settings = miyabi._prepare_settings(self.settings, source_hash, overrides, self.job)
        self.assertEqual(self.settings.read_bytes(), body)
        effective = json.loads(settings.read_bytes())
        self.assertEqual(effective["local_grid"], {**source_grid, "parallel_candidates": 8})
        receipt = json.loads((self.job / "settings_receipt.json").read_bytes())
        self.assertEqual(receipt["source_settings_sha256"], source_hash)
        self.assertEqual(receipt["effective_settings_sha256"], hashlib.sha256(settings.read_bytes()).hexdigest())
        self.assertEqual(receipt["overrides"], overrides)

    def test_pack_selected_dependencies_using_each_file_base(self):
        (self.root / "mesh.msh").touch()
        demo = self.root / "demo"
        demo.mkdir()
        atomic_json(demo / "campaign.json", {"batch_template": "batch.json"})
        atomic_json(demo / "batch.json", {})
        with patch.object(packing, "ROOT", self.root):
            entries = packing.packing_paths(self.settings)
            self.assertEqual(entries, ["./experiments/Mac settings.json", "./mesh.msh",
                                       "./demo/campaign.json", "./demo/batch.json"])
            atomic_json(demo / "campaign.json", {"batch_template": "/tmp/private.json"}, replace=True)
            with self.assertRaisesRegex(ValueError, "repository-relative batch_template"):
                packing.packing_paths(self.settings)

    def test_mh_override_checks_allocation_and_preserves_source_settings(self):
        body = json.dumps({**self.raw, "fixed_parameters": {},
                           "mh": {"max_attempts": 12, "parallel_candidates": 2}}).encode()
        self.settings.write_bytes(body)
        prepared = miyabi._prepare_settings(self.settings, hashlib.sha256(body).hexdigest(),
                                             {miyabi.MH_PARALLEL_SETTING: 4}, self.job)
        self.assertEqual(self.settings.read_bytes(), body)
        mh = json.loads(prepared.read_bytes())["mh"]
        self.assertEqual(mh, {"max_attempts": 12, "parallel_candidates": 4})
        with (patch.dict(miyabi.os.environ, {"PBS_NCPUS": "6"}, clear=True),
              patch.object(miyabi.os, "sched_getaffinity", create=True, return_value=set(range(112)))):
            with self.assertRaisesRegex(StateError, "MH needs 4 candidate workers"):
                miyabi._check_allocation({"threads": 2, "mh": mh}, 1800)

    def test_check_only_has_no_controller_or_output_root(self):
        args = SimpleNamespace(run=None, settings=self.settings, settings_sha256=hashlib.sha256(self.body).hexdigest(),
                               bo_python=None, evaluation_python=None, cutter=None, output_root=None,
                               grid_parallel_candidates=None, mh_parallel_candidates=None,
                               check_only=True, walltime_seconds=1800, stop_reserve_seconds=300)
        output = self.root / "experiments/result"
        with (patch.object(miyabi, "preview", return_value={"settings": {"output_root": str(output)}, "dependency_errors": []}),
              patch.object(miyabi, "_check_allocation") as allocation, patch.object(miyabi, "_check_shared_locking") as locking,
              patch.object(miyabi, "_check_bo_runtime") as torch, patch.object(miyabi, "_check_native") as native,
              patch.object(miyabi, "launch_run") as launch):
            self.assertEqual(miyabi.run_job(args, self.job), 0)
        for check in (allocation, locking, torch, native):
            check.assert_called_once()
        launch.assert_not_called()
        self.assertFalse(output.exists())

    def test_pbs_allocation_checks_hosts_threads_and_queue(self):
        hosts = self.root / "pbs_nodefile"
        hosts.write_text("mc001\nmc001\n")
        with (patch.dict(miyabi.os.environ, {"PBS_NODEFILE": str(hosts), "PBS_NCPUS": "4", "PBS_QUEUE": "debug-c"}, clear=True),
              patch.object(miyabi.os, "sched_getaffinity", create=True, return_value=set(range(112)))):
            miyabi._check_allocation({"threads": 4}, 1800)
            miyabi._check_allocation({"threads": 2, "batch_size": 4, "parallel_candidates": 4,
                                      "max_attempts": 2}, 1800)
            miyabi._check_allocation({"threads": 2, "batch_size": 4, "parallel_candidates": 2,
                                      "max_attempts": 12, "local_grid": {
                                          "parallel_candidates": 9, "max_attempts": 2}}, 1800)
            with self.assertRaisesRegex(StateError, "Local grid needs 3 candidate workers.*2 threads"):
                miyabi._check_allocation({"threads": 2, "batch_size": 2, "parallel_candidates": 2,
                                          "local_grid": {"parallel_candidates": 3, "max_attempts": 36}}, 1800)
            with self.assertRaisesRegex(StateError, "3 candidate workers.*2 threads"):
                miyabi._check_allocation({"threads": 2, "batch_size": 4, "parallel_candidates": 3,
                                          "max_attempts": 12}, 1800)
            with self.assertRaisesRegex(StateError, "CPU allocation"):
                miyabi._check_allocation({"threads": 5}, 1800)
            with self.assertRaisesRegex(StateError, "queue|limit"):
                miyabi._check_allocation({"threads": 1}, 1801)
            hosts.write_text("mc001\nmc002\n")
            with self.assertRaisesRegex(StateError, "one allocated"):
                miyabi._check_allocation({"threads": 1}, 1800)

    def test_deadline_relays_sigint_to_controller(self):
        process = Mock()
        process.poll.return_value = None
        process.wait.return_value = 130
        self.assertEqual(miyabi._wait_controller(process, -1, {"signal": None}), (130, True))
        process.send_signal.assert_called_once_with(signal.SIGINT)

    def test_manual_stop_file_relays_sigint_before_walltime(self):
        request = self.job / "STOP_REQUESTED"
        request.touch()
        process = Mock()
        process.poll.return_value = None
        process.wait.return_value = 130
        self.assertEqual(miyabi._wait_controller(process, time.monotonic() + 100, {"signal": None},
                                                 stop_request=request), (130, True))
        process.send_signal.assert_called_once_with(signal.SIGINT)

    def test_cross_node_reuse_requires_unchanged_stage_certificate(self):
        trial = self.root / "trial_0001"
        stage = trial / "executions/prepare_0001"
        stage.mkdir(parents=True)
        request = {"stage": "prepare", "requested_on_host": "mc001"}
        atomic_json(stage / "worker.lock", {})
        atomic_json(stage / "request.json", request)
        with patch.object(backend.socket, "gethostname", return_value="mc002"):
            with self.assertRaisesRegex(StateError, "without a quiescence certificate"):
                backend._prove_stopped(trial, stage, request)
        with patch.object(backend.socket, "gethostname", return_value="mc001"), patch.object(backend, "_process_table", return_value=[]):
            backend._prove_stopped(trial, stage, request, certify=True)
        with patch.object(backend.socket, "gethostname", return_value="mc002"), patch.object(backend, "_process_table") as probe:
            backend._prove_stopped(trial, stage, request)
            probe.assert_not_called()
            atomic_json(stage / "request.json", {**request, "change": True}, replace=True)
            with self.assertRaisesRegex(StateError, "certificate changed"):
                backend._prove_stopped(trial, stage, request)


if __name__ == "__main__":
    unittest.main()

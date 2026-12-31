"""Saved-campaign contracts exercised without a cutter or solver."""

from concurrent.futures import ThreadPoolExecutor
import copy
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Barrier, Event
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import plane_cut_bayesian_optimization_backend as backend
from plane_cut_bayesian_optimization_state import StateError, atomic_json, read_json, sha256


class CampaignCancellation(unittest.TestCase):
    def test_concurrent_trial_workers_have_separate_runtime_directories(self):
        barrier = Barrier(2, timeout=5)
        plan = {"campaign_config": {"python_executable": sys.executable}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            evaluator = backend.CampaignBackend(plan, root / "runtime", stop_event=Event())

            def complete(command, *, cwd, env, **kwargs):
                barrier.wait()
                request = Path(command[-1])
                stage = read_json(request)["stage"]
                atomic_json(cwd / "receipt.json", {"request_sha256": sha256(request), "stage": stage,
                            "status": "returned", "value": {"home": env["HOME"], "tmp": env["TMPDIR"]}})
                return Mock(returncode=0, poll=Mock(return_value=0))

            with patch.object(backend.subprocess, "Popen", side_effect=complete), ThreadPoolExecutor(2) as executor:
                futures = []
                for number in (1, 2):
                    stage = root / f"trial_{number:04d}"
                    stage.mkdir()
                    request = {"trial_number": number, "stage": "prepare"}
                    futures.append(executor.submit(evaluator._invoke, stage, request))
                results = [future.result(timeout=5) for future in futures]
            for key in ("home", "tmp"):
                self.assertNotEqual(results[0][key], results[1][key])
                self.assertTrue(all(Path(result[key]).is_dir() for result in results))

    def test_threaded_stop_reaps_the_cooperatively_stopped_worker(self):
        event = Event()
        plan = {"campaign_config": {"python_executable": sys.executable}}
        evaluator = backend.CampaignBackend(plan, Path(tempfile.gettempdir()), stop_event=event)
        program = """
import signal, sys
signal.signal(signal.SIGINT, lambda *_: sys.exit(42))
print('ready', flush=True)
while True:
    signal.pause()
"""
        with ThreadPoolExecutor(max_workers=1) as executor, subprocess.Popen(
            [sys.executable, "-B", "-c", program], stdout=subprocess.PIPE, text=True, start_new_session=True,
        ) as worker:
            try:
                self.assertEqual(worker.stdout.readline(), "ready\n")
                future = executor.submit(evaluator._wait_worker, worker)
                event.set()
                with self.assertRaises(KeyboardInterrupt):
                    future.result(timeout=5)
                self.assertEqual(worker.returncode, 42)
            finally:
                if worker.poll() is None:
                    worker.kill()

    def test_stop_prevents_creating_another_stage(self):
        event = Event()
        event.set()
        plan = {"campaign_config": {"python_executable": sys.executable}}
        with tempfile.TemporaryDirectory() as runtime:
            directory = Path(runtime).resolve()
            evaluator = backend.CampaignBackend(plan, directory, stop_event=event)
            with self.assertRaises(KeyboardInterrupt):
                evaluator._new_stage(directory, {"prepare": []}, {"stage": "prepare"})
            self.assertEqual(list(directory.iterdir()), [])


class CampaignContract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="bo_campaign_fixture_")
        self.addCleanup(temp.cleanup)
        self.trial = Path(temp.name).resolve() / "trial_0001"
        self.directory = self.trial / "executions/prepare_0001"
        self.campaign = self.directory / "campaigns/campaign_fixture"
        self.cid = "cut_" + "a" * 20
        self.candidate_dir = self.campaign / "candidates" / self.cid
        self.parts_file = self.candidate_dir / "preparation/parts_manifest.json"
        self.parts_file.parent.mkdir(parents=True)
        self.explicit = {"label": "fixture", "point": [0, 0, 0], "normal": [1, 0, 0]}
        self.candidate = {"candidate_id": self.cid, "full_hash": "a" * 64}
        self.original = {"mesh_sha256": "mock_mesh", "common_transform": {"scale": 1}}
        self.env = {"fingerprint": "mock_env", "cutter": {"sha256": "mock_cutter"}}
        self.config = {"output_root": str(self.trial), "candidate_sources": {"explicit": []}, "batch_config": {}}
        self.conditions = {"comparison_group": "mock_group", "group_signature": {"mock": True},
                           "evaluation_spec": {"seed": 17}, "target_part_count": 2}
        self.request = {"candidate": self.candidate, "explicit": self.explicit, "stage": "prepare",
                        "inspection": {"input_manifest": self.original, "environment": self.env,
                                       "resolved_campaign_config": self.config,
                                       "comparison_conditions": self.conditions}}
        self.parts = {"expected_ids": ["positive", "negative"], "coverage": {"verified": True},
                      "parts": [{"part_id": name, "precheck": {"status": "accepted"}}
                                for name in ("positive", "negative")]}
        atomic_json(self.parts_file, self.parts)
        atomic_json(self.candidate_dir / "candidate.json", self.candidate)
        self.state = {"candidate_dir": str(self.candidate_dir), "parts_manifest_path": str(self.parts_file),
                      "candidate_sha256": sha256(self.candidate_dir / "candidate.json"),
                      "parts_manifest_sha256": sha256(self.parts_file), "expected_part_ids": self.parts["expected_ids"],
                      "cut": {"status": "valid"}, "precheck": {"status": "accepted"}}
        atomic_json(self.candidate_dir / "candidate_result.json", self.state)
        config = {**self.config, "output_root": str(self.campaign.parent), "candidate_sources": {"explicit": [self.explicit]}}
        for file, value in (("campaign_config.json", config), ("environment.json", self.env),
                            ("input_manifest.json", self.original), ("candidates.json", {"candidates": [self.candidate]})):
            atomic_json(self.campaign / file, value)
        self.manifest = {"campaign_dir": str(self.campaign), "candidate_ids": [self.cid], "prepared_at": "mock_time",
                         "frozen_files": {name: sha256(self.campaign / name) for name in backend.FROZEN_FILES},
                         "candidate_states": {self.cid: self.state}}
        atomic_json(self.campaign / "campaign_manifest.json", self.manifest)

    def test_preflight_blocks_invalid_disk_coverage_and_part_count(self):
        cases = [(self.state, self.parts, 2, "accepted"), (self.state, self.parts, 3, "out_of_scope_part_count"),
                 ({**self.state, "precheck": {"status": "rejected", "reasons": [{"code": "not_disk"}]}},
                  self.parts, 2, "precheck_rejected"),
                 ({**self.state, "precheck": {"status": "rejected", "reasons": [{"code": "part_area_ratio"}]}},
                  self.parts, 2, "precheck_rejected"),
                 (self.state, {**self.parts, "parts": []}, 2, "precheck_rejected"),
                 (self.state, {**self.parts, "coverage": {"verified": False}}, 2, "precheck_rejected")]
        for state, parts, k, expected in cases:
            with self.subTest(status=expected, parts=k):
                self.assertEqual(backend._prepared_status(self.manifest, state, parts, k)[0], expected)

    def test_unreceipted_complete_campaign_can_be_recovered(self):
        self.assertEqual(backend._recover_campaign(self.trial, self.request, [(self.directory, self.request, None)]),
                         self.campaign)
        bad = copy.deepcopy(self.request)
        bad["inspection"]["environment"]["fingerprint"] = "new_env"
        with self.assertRaisesRegex(StateError, "environment changed"):
            backend._recover_campaign(self.trial, bad, [(self.directory, self.request, None)])

    def test_partial_preparation_remains_in_original_directory(self):
        manifest = self.campaign / "campaign_manifest.json"
        atomic_json(manifest, {"scheduling": "preparing"}, replace=True)
        self.assertIsNone(backend._recover_campaign(self.trial, self.request, [(self.directory, self.request, None)]))
        self.assertTrue((self.directory / "PREPARATION_INCOMPLETE.json").is_file())
        self.assertTrue(manifest.is_file())

    def test_committed_report_trusts_existing_scalar_and_preserves_provisional(self):
        report = self.trial / "comparisons/report_0001"
        report.mkdir(parents=True)
        scalar = (12.5 ** 0.5) / 10
        row = {"candidate_id": self.cid, "K": 2, "observed_eligible": True, "verified_eligible": False,
               "normalized_rms": scalar, **{key: self.conditions[key] for key in
               ("group_signature", "comparison_group", "evaluation_spec")}}
        comparison = {"campaign_dir": str(self.campaign), "report_dir": str(report), "input_manifest": self.original,
                      "evaluation_spec": self.conditions["evaluation_spec"], "candidates": [row]}
        atomic_json(report / "comparison.json", comparison)
        marker = {"comparison_sha256": sha256(report / "comparison.json"), "evaluation_spec": self.conditions["evaluation_spec"]}
        atomic_json(report / "COMMITTED", marker)
        adopted, _ = backend._comparison_row(self.trial, self.campaign, report, self.request)
        self.assertEqual(adopted["normalized_rms"], scalar)
        self.assertTrue(adopted["observed_eligible"])
        self.assertFalse(adopted["verified_eligible"])
        atomic_json(report / "comparison.json", {}, replace=True)
        with self.assertRaisesRegex(StateError, "changed"):
            backend._comparison_row(self.trial, self.campaign, report, self.request)

    def test_missing_required_part_skips_comparison_in_fail_fast_mode(self):
        evaluator = backend.CampaignBackend({"campaign_config": {"python_executable": sys.executable},
                                             "target_part_count": 2}, self.trial / "runtime")
        evaluator.inspection = self.request["inspection"]
        config = {**self.config, "batch_config": {"fail_fast": True}}
        state = {**self.state, "selected_parts": {}, "scheduling": "finished",
                 "execution": {"status": "returned"}, "failures": {"positive": {}}}
        frozen = {**self.manifest, "scheduling": "finished"}
        proposal = {"run_id": "fixture", "trial_number": 1,
                    "plane": {"explicit": self.explicit, "candidate": self.candidate}}
        with (patch.object(evaluator, "_history", return_value={"prepare": [], "design": [], "compare": []}),
              patch.object(backend, "_recover_campaign", return_value=self.campaign),
              patch.object(backend, "_campaign_state", return_value=(config, frozen, state, self.parts, [])),
              patch.object(evaluator, "_new_stage") as stage):
            result = evaluator.evaluate(self.trial, proposal)
        stage.assert_not_called()
        self.assertIsNone(result["row"])
        self.assertEqual(result["evaluation_status"], "inverse_design_failure")

    def test_detached_descendant_refuses_resume(self):
        atomic_json(self.directory / "worker.lock", {})
        atomic_json(self.directory / "request.json", self.request)
        child = [(22, 11, "S", f"mesh_plane_cut --output-dir {self.campaign}/candidates/fixture/cut")]
        with patch.object(backend, "_process_table", return_value=child):
            with self.assertRaisesRegex(StateError, "22"):
                backend._prove_stopped(self.trial, self.directory, self.request)
        with patch.object(backend, "_process_table", return_value=[]):
            backend._prove_stopped(self.trial, self.directory, self.request)
        self.assertTrue((self.directory / "FENCED.json").is_file())
        self.assertTrue((self.directory / "INTERRUPTED.json").is_file())

    def test_output_paths_never_follow_symlinks(self):
        outside = self.trial.parent / "grid"
        outside.mkdir()
        fixture = outside / "progress.json"
        atomic_json(fixture, {"unchanged": True})
        initial = sha256(fixture)
        (self.directory / "symlink").symlink_to(outside, target_is_directory=True)
        for value in (fixture, self.directory / "symlink/progress.json", "progress.json"):
            with self.subTest(path=value), self.assertRaises(StateError):
                backend._checked(self.trial, value)
        self.assertEqual(sha256(fixture), initial)


if __name__ == "__main__":
    unittest.main()

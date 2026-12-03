"""Dependency-layer and failure-isolation tests; no optimizer is executed."""
import copy
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import cut_configuration_cache as cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cut cache tests ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def mesh(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        vertices = np.array([[0., 0, 0], [2, 0, 0], [0, 2, 0]])
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        np.savez(directory / "shape.npz", vertices=vertices, faces=faces)
        (directory / "state.json").write_text('{"schema_version":1,"final":true}')
        return vertices, faces

    def commit(self, name="artifact", **metadata):
        directory = self.root / name
        self.mesh(directory)
        cache.commit_artifact(directory, layer="design_part", key="design-key",
                              paths=["shape.npz", "state.json"], metadata=metadata)
        return directory

    def test_canonical_and_array_fingerprints_include_content_dtype_and_byteorder(self):
        self.assertEqual(cache.fingerprint({"b": 1, "a": 2}), cache.fingerprint({"a": 2, "b": 1}))
        value = np.array([[1., 2.], [3., 4.]])
        self.assertEqual(cache.array_hash(value), cache.array_hash(value.copy(order="F")))
        self.assertNotEqual(cache.array_hash(value), cache.array_hash(value.astype(np.float32)))
        self.assertNotEqual(cache.array_hash(value), cache.array_hash(value.astype(">f8")))
        changed = value.copy(); changed[0, 0] += 1
        self.assertNotEqual(cache.array_hash(value), cache.array_hash(changed))
        with self.assertRaises(ValueError):
            cache.array_hash(np.array([{}], dtype=object))

    def test_strict_reports_and_invalid_fingerprints(self):
        reasons = []
        value = cache.json_safe({"x": np.array([np.nan, np.inf, 3.])}, reasons)
        self.assertEqual(value, {"x": [None, None, 3.]})
        self.assertEqual(len(reasons), 2)
        cache.atomic_write_json(self.root / "report.json", value)
        self.assertEqual(cache.read_json(self.root / "report.json"), value)
        with self.assertRaises(ValueError):
            cache.fingerprint({"invalid": float("nan")})
        (self.root / "invalid.json").write_text('{"x":NaN}')
        with self.assertRaises(ValueError):
            cache.read_json(self.root / "invalid.json")

    def test_cut_layer_dependencies_are_content_based(self):
        source = {"mesh_sha256": "bytes", "geometry_hash": "geometry"}
        candidate = {"kind": "plane", "canonical_plane": {"normal": [1, 0, 0], "offset_over_L": 0.}, "epsilon": 1e-9}
        cutter = {"sha256": "binary", "source_hashes": {"source.cc": "source"}}
        original = cache.cut_fingerprint(source, candidate, cutter)
        for obj, field, value in ((source, "mesh_sha256", "changed"), (source, "geometry_hash", "changed"),
                                  (candidate, "epsilon", 1e-8), (candidate, "canonical_plane", {"normal": [0, 1, 0]}),
                                  (cutter, "sha256", "other"), (cutter, "source_hashes", {})):
            a, b, c = copy.deepcopy((source, candidate, cutter))
            target = a if obj is source else b if obj is candidate else c
            target[field] = value
            self.assertNotEqual(original, cache.cut_fingerprint(a, b, c))
        source["original_mesh"] = "/new/location/same.msh"
        cutter["executable"] = "/new/location/cutter"
        self.assertEqual(original, cache.cut_fingerprint(source, candidate, cutter))

    def test_design_sampling_and_fabrication_changes_do_not_invalidate_geometry(self):
        config = {"parts": [{"path": "/input"}], "output_root": "/output", "_base_dir": "/base",
                  "pipeline": {"pressure": .025, "display": False, "verify_saved_state": False},
                  "evaluation": {"seed": 0, "sample_count": 20}, "fabrication": {"enabled": False}}
        transform = {"scale": 2, "translation": [0, 0, 1], "normalization_source": {"path": "/old", "sha256": "orig"}}
        provenance = {"metadata_path": "/old/cut.json", "source_face_index": [0], "local_to_global": [0, 1, 2]}
        def key(cfg=config, xf=transform, prov=provenance, env="env", candidate="candidate", part="part"):
            return cache.design_fingerprint(candidate, part, "geom", prov, xf, cfg, {"fingerprint": env})
        original = key()
        changed = copy.deepcopy(config)
        changed["evaluation"] = {"seed": 44, "sample_count": 200}
        changed["fabrication"] = {"enabled": True, "scale_factor": 7}
        changed["parts"] = [{"path": "/moved"}]; changed["output_root"] = "/elsewhere"
        changed["pipeline"]["verify_saved_state"] = True
        self.assertEqual(original, key(changed))
        changed["pipeline"]["pressure"] = .03
        self.assertNotEqual(original, key(changed))
        xf = copy.deepcopy(transform); xf["scale"] = 3
        self.assertNotEqual(original, key(xf=xf))
        self.assertNotEqual(original, key(env="changed"))
        self.assertNotEqual(original, key(candidate="other"))
        self.assertNotEqual(original, key(part="other"))
        prov = copy.deepcopy(provenance); prov["source_face_index"] = [1]
        self.assertNotEqual(original, key(prov=prov))
        prov = copy.deepcopy(provenance); prov["metadata_path"] = "/moved/cut.json"
        xf = copy.deepcopy(transform); xf["normalization_source"]["path"] = "/moved/original"
        self.assertEqual(original, key(prov=prov, xf=xf))

    def test_evaluation_changes_do_not_share_keys(self):
        spec = {"target_kind": "S_input", "surface_kind": "mid_surface", "sample_count": 20, "seed": 0}
        original = cache.evaluation_fingerprint("shape", "target", spec, "unit")
        for name, value in (("sample_count", 40), ("seed", 1), ("target_kind", "S_design"), ("surface_kind", "upper")):
            changed = dict(spec); changed[name] = value
            self.assertNotEqual(original, cache.evaluation_fingerprint("shape", "target", changed, "unit"))
        self.assertNotEqual(original, cache.evaluation_fingerprint("shape2", "target", spec, "unit"))
        self.assertNotEqual(original, cache.evaluation_fingerprint("shape", "target2", spec, "unit"))
        self.assertNotEqual(original, cache.evaluation_fingerprint("shape", "target", spec, "other-unit"))
        self.assertNotEqual(original, cache.evaluation_fingerprint("shape", "target", spec, "unit", backend="other"))

    def test_artifact_commit_is_last_immutable_and_content_verified(self):
        directory = self.commit(part_id="part")
        self.assertTrue(cache.validate_artifact(directory, layer="design_part", key="design-key")["valid"])
        with self.assertRaises(FileExistsError):
            cache.commit_artifact(directory, layer="design_part", key="design-key", paths=["shape.npz"])
        self.assertFalse(cache.validate_artifact(directory, key="wrong-key")["valid"])
        original = (directory / "shape.npz").read_bytes()
        with (directory / "shape.npz").open("ab") as stream:
            stream.write(b"corruption")
        validation = cache.validate_artifact(directory)
        self.assertFalse(validation["valid"])
        self.assertEqual((directory / "shape.npz").read_bytes(), original + b"corruption")

    def test_incomplete_or_corrupt_artifact_never_becomes_hit(self):
        directory = self.root / "incomplete"
        self.mesh(directory)
        self.assertFalse(cache.validate_artifact(directory)["valid"])
        (directory / "shape.npz").write_bytes(b"not an archive")
        with self.assertRaises((ValueError, OSError, EOFError)):
            cache.commit_artifact(directory, layer="design_part", key="x", paths=["shape.npz"])
        self.assertFalse((directory / "COMMITTED.json").exists())
        bad = self.root / "bad-geometry"; bad.mkdir()
        np.savez(bad / "shape.npz", vertices=np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0]]), faces=np.array([[0, 1, 2]]))
        with self.assertRaises(ValueError):
            cache.commit_artifact(bad, layer="design_part", key="x", paths=["shape.npz"])

    def test_explicit_index_only_and_legacy_unknown_not_strict_hits(self):
        artifact = self.commit()
        cache.register_artifact(self.root, artifact, layer="design_part", key="design-key")
        self.assertEqual(len(cache.find_artifacts([self.root], layer="design_part", key="design-key")), 1)
        self.assertEqual(cache.find_artifacts([self.root / "unrelated"], layer="design_part", key="design-key"), [])
        legacy = self.commit("legacy", legacy_unverified=True)
        cache.register_artifact(self.root, legacy, layer="design_part", key="design-key")
        self.assertEqual(len(cache.find_artifacts([self.root], layer="design_part", key="design-key")), 1)
        (artifact / "state.json").write_text('{}')
        diagnostics = []
        self.assertEqual(cache.find_artifacts([self.root], layer="design_part", key="design-key", diagnostics=diagnostics), [])
        self.assertTrue(diagnostics)

    def test_artifact_index_path_escape_and_malformed_entries_are_diagnostics(self):
        artifact = self.commit()
        with self.assertRaises(ValueError):
            cache.commit_artifact(self.root / "other", layer="x", key="x", paths=["../artifact/shape.npz"])
        cache.atomic_write_json(self.root / "artifact_index.json", {"schema_version": 1, "artifacts": [None]})
        diagnostics = []
        self.assertEqual(cache.find_artifacts([self.root], layer="x", key="x", diagnostics=diagnostics), [])
        self.assertTrue(diagnostics)

    def test_live_and_unknown_locks_not_removed_by_age(self):
        with cache.CampaignLock(self.root):
            with self.assertRaises(cache.CampaignLockError):
                with cache.CampaignLock(self.root):
                    pass
            lock = cache.read_json(self.root / "campaign.lock")
            lock["created_at"] = "1900-01-01"
            cache.atomic_write_json(self.root / "campaign.lock", lock)
            with self.assertRaises(cache.CampaignLockError):
                cache.release_stale_lock(self.root)
        self.assertFalse((self.root / "campaign.lock").exists())
        cache.atomic_write_json(self.root / "campaign.lock", {"pid": os.getpid(), "hostname": "unknown-host"})
        with self.assertRaises(cache.CampaignLockError):
            cache.release_stale_lock(self.root)

    def test_dead_owner_lock_recovered_by_liveness_not_age(self):
        process = subprocess.Popen([sys.executable, "-c", "pass"])
        process.wait()
        cache.atomic_write_json(self.root / "campaign.lock", {"schema_version": 1, "pid": process.pid,
                               "hostname": socket.gethostname(), "process_start_token": "dead"})
        with cache.CampaignLock(self.root, recover_stale=True):
            self.assertEqual(cache.read_json(self.root / "campaign.lock")["pid"], os.getpid())
        self.assertFalse((self.root / "campaign.lock").exists())

    def test_normal_signal_and_path_with_spaces(self):
        script = self.root / "script with spaces.py"
        script.write_text("import sys;print('stdout');print('stderr',file=sys.stderr)")
        result = cache.run_process([sys.executable, str(script)], log_path=self.root / "normal.log",
                                   stderr_path=self.root / "normal.stderr.log")
        self.assertEqual(result["returncode"], 0)
        self.assertEqual((self.root / "normal.log").read_text().strip(), "stdout")
        self.assertEqual((self.root / "normal.stderr.log").read_text().strip(), "stderr")
        self.assertTrue(result["cleanup"]["group_stopped"])
        code = "import os,resource,signal;resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.kill(os.getpid(),signal.SIGSEGV)"
        result = cache.run_process([sys.executable, "-c", code], log_path=self.root / "signal.log")
        self.assertEqual(result["returncode"], -signal.SIGSEGV)
        self.assertEqual(result["signal"], signal.SIGSEGV)
        self.assertEqual(result["execution"], "native_crash")
        self.assertFalse(result["timed_out"])

    def test_timeout_stops_child_and_grandchild_even_if_term_ignored(self):
        pidfile = self.root / "grandchild.pid"
        code = ("import subprocess,sys,time,pathlib;"
                "p=subprocess.Popen([sys.executable,'-c','import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)']);"
                "pathlib.Path(sys.argv[1]).write_text(str(p.pid));time.sleep(60)")
        result = cache.run_process([sys.executable, "-c", code, str(pidfile)],
                                   log_path=self.root / "timeout.log", timeout=.25)
        self.assertTrue(result["timed_out"])
        self.assertEqual(result["execution"], "timeout")
        self.assertTrue(result["cleanup"]["group_stopped"])
        child_pid = int(pidfile.read_text())
        self.assertNotIn(child_pid, cache._group_members(result["process_group"]))

    def test_keyboard_interrupt_cleans_group_then_propagates_metadata(self):
        original_wait = subprocess.Popen.wait
        seen = [False]
        def interrupt_once(process, *args, **kwargs):
            if not seen[0]:
                seen[0] = True
                raise KeyboardInterrupt()
            return original_wait(process, *args, **kwargs)
        with patch.object(subprocess.Popen, "wait", interrupt_once):
            with self.assertRaises(cache.ProcessInterrupted) as captured:
                cache.run_process([sys.executable, "-c", "import time;time.sleep(60)"], log_path=self.root / "interrupt.log")
        self.assertTrue(captured.exception.result["interrupted"])
        self.assertTrue(captured.exception.result["cleanup"]["group_stopped"])

    def test_environment_metadata_uses_selected_python_without_solver_import(self):
        root = self.root / "environment"
        (root / "python").mkdir(parents=True)
        path = root / "python/cut_configuration_example.py"; path.write_text("# first\n")
        config = {"python_executable": sys.executable, "execution": {"threads": 1}}
        before = set(sys.modules)
        first = cache.collect_environment(config, repository_root=root)
        second = cache.collect_environment(config, repository_root=root)
        self.assertEqual(first["fingerprint"], second["fingerprint"])
        self.assertEqual(first["thread_settings"]["MESHFEM_NUM_THREADS"], "1")
        self.assertEqual(first["python"]["version_info"][:2], list(sys.version_info[:2]))
        self.assertNotIn("inflation", set(sys.modules) - before)
        path.write_text("# changed source\n")
        third = cache.collect_environment(config, repository_root=root)
        self.assertNotEqual(first["fingerprint"], third["fingerprint"])


if __name__ == "__main__":
    unittest.main()

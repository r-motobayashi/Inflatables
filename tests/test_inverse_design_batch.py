"""Orchestration tests use an explicit fake pipeline; no solver success is implied."""
import copy
import json
import signal
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import inverse_design_batch as batch
from inverse_design_batch_inputs import Part


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.config = batch.default_config()
        self.config.update(output_root=self.tmp.name)
        self.config["evaluation"].update(sample_count=40, save_plot=False)

    def part(self, name, offset=0):
        vertices = np.array([[0., 0, 0], [2, 0, 0], [0, 2, 0]]) + [offset, 0, 0]
        return Part(name, vertices, np.array([[0, 1, 2]]), {}, {"valid": True})

    def fake(self, part, config, directory, stage):
        stage("fake_pipeline")
        # Mutable settings must not leak into subsequent runs or the caller.
        config["pipeline"]["pressure"] = 999
        np.savez(directory / "design_target.npz", vertices=part.vertices, faces=part.faces)
        np.savez(directory / "final_surface.npz", vertices=part.vertices, faces=part.faces)
        return {"design_target_path": str(directory / "design_target.npz"),
                "final_surface_path": str(directory / "final_surface.npz"),
                "fabrication": {"status": "disabled"}}

    def test_matching_is_independent_of_order_and_id(self):
        parts = [self.part("z", 20), self.part("a", -30)]
        summary = batch.run_batch(self.config, parts=parts, pipeline_runner=self.fake)
        self.assertEqual([r["part_id"] for r in summary["results"]], ["z", "a"])
        for r in summary["results"]:
            self.assertTrue(r["completed"])
            self.assertTrue(r["evaluation_valid"])
            self.assertLess(r["metrics"]["forward"]["rms"], 1e-12)
        self.assertEqual(self.config["pipeline"]["pressure"], 0.025)

    def test_continue_after_failure_and_preserve_output(self):
        def runner(part, config, directory, stage):
            if part.id == "bad":
                stage("deliberate_test_failure")
                raise RuntimeError("intentional test error")
            return self.fake(part, config, directory, stage)
        summary = batch.run_batch(self.config, parts=[self.part("bad"), self.part("good")], pipeline_runner=runner)
        bad, good = summary["results"]
        self.assertEqual(bad["status"], "failed")
        self.assertIn("intentional test error", bad["exception"]["traceback"])
        self.assertTrue(good["completed"])
        self.assertTrue((Path(bad["output_dir"]) / "run.log").is_file())
        self.assertNotEqual(bad["output_dir"], good["output_dir"])

    def test_invalid_evaluation_does_not_abort_later_parts(self):
        def runner(part, config, directory, stage):
            result = self.fake(part, config, directory, stage)
            if part.id == "invalid_surface":
                bad_vertices = part.vertices.copy()
                bad_vertices[0, 2] = np.nan
                np.savez(directory / "final_surface.npz", vertices=bad_vertices, faces=part.faces)
            return result
        summary = batch.run_batch(self.config, parts=[self.part("invalid_surface"), self.part("good")],
                                  pipeline_runner=runner)
        invalid, good = summary["results"]
        self.assertFalse(invalid["evaluation_valid"])
        self.assertIn("reason", invalid["metrics"])
        self.assertTrue(good["completed"])
        self.assertTrue(good["evaluation_valid"])
        self.assertEqual(summary["aggregate"]["missing_part_ids"], ["invalid_surface"])
        json.dumps(summary, allow_nan=False)

    def test_late_failure_keeps_checkpoint_geometry_and_metrics(self):
        def runner(part, config, directory, stage):
            self.fake(part, config, directory, stage)
            # A marker represents an already saved checkpoint, not a real optimizer.
            (directory / "sheet_opt.pkl.gz").write_bytes(b"test-only checkpoint marker")
            stage("late_test_failure")
            raise RuntimeError("failure after geometry checkpoint")
        result = batch.run_one_part(self.part("late"), self.config, Path(self.tmp.name) / "late",
                                    pipeline_runner=runner)
        self.assertFalse(result["completed"])
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["evaluation_valid"])
        self.assertTrue((Path(result["output_dir"]) / "metrics.json").is_file())
        self.assertEqual((Path(result["output_dir"]) / "sheet_opt.pkl.gz").read_bytes(),
                         b"test-only checkpoint marker")

    def test_design_target_area_survives_failure_before_final_surface(self):
        def runner(part, config, directory, stage):
            np.savez(directory / "design_target.npz", vertices=part.vertices * 2, faces=part.faces)
            stage("failure_before_final_surface")
            raise RuntimeError("no final geometry")
        result = batch.run_one_part(self.part("early"), self.config, Path(self.tmp.name) / "early",
                                    pipeline_runner=runner)
        self.assertFalse(result["evaluation_valid"])
        self.assertAlmostEqual(result["target_area"], 8.)
        self.assertAlmostEqual(result["input_target_area"], 2.)

    def test_no_overwrite_fresh_run_and_explicit_part_path(self):
        a = batch.run_batch(self.config, parts=[self.part("a")], pipeline_runner=self.fake)
        b = batch.run_batch(self.config, parts=[self.part("a")], pipeline_runner=self.fake)
        self.assertNotEqual(a["run_dir"], b["run_dir"])
        with self.assertRaises(FileExistsError):
            batch.run_one_part(self.part("a"), self.config, a["results"][0]["output_dir"], pipeline_runner=self.fake)

    def test_fail_fast_retains_pending_in_summary(self):
        def fail(*args):
            raise ValueError("stop")
        self.config["fail_fast"] = True
        summary = batch.run_batch(self.config, parts=[self.part("bad"), self.part("pending")], pipeline_runner=fail)
        self.assertEqual(summary["finished_part_count"], 1)
        self.assertEqual(summary["results"][1]["status"], "pending")

    def test_strict_json_and_config_paths(self):
        path = Path(self.tmp.name) / "test.json"
        batch.write_json(path, {"values": np.array([np.nan, np.inf, -np.inf, 2])})
        self.assertEqual(json.loads(path.read_text())["values"], [None, None, None, 2])
        cfg = Path(self.tmp.name) / "config.json"
        cfg.write_text(json.dumps({"parts": [{"id": "x", "path": "relative.msh"}]}))
        config = batch.load_config(cfg)
        self.assertEqual(config["parts"][0]["path"], str((Path(self.tmp.name) / "relative.msh").resolve()))
        self.assertEqual(config["output_root"], str((Path(self.tmp.name) / "batch_results").resolve()))

    def test_native_signal_is_contained_recovery_keeps_metrics_and_next_part_runs(self):
        real_launch = batch._launch_worker

        def launch(directory, config, recover=False):
            if recover:
                return real_launch(directory, config, recover=True)
            request = json.loads((directory / "worker_request.json").read_text())
            part = batch._load_worker_part(request)
            if part.id == "good":
                batch._run_one_part_in_process(part, config, directory, pipeline_runner=self.fake, prepared=True)
                return {"returncode": 0, "signal": None, "isolation": "subprocess"}
            self.fake(part, config, directory, lambda *args: None)
            batch.write_json(directory / "pipeline_result.json", {"fabrication": {"status": "not_run"}})
            state = json.loads((directory / "status.json").read_text())
            state["stage"] = "fabrication"
            batch.write_json(directory / "status.json", state)
            # Deliberately signal only an expendable child, never the test process.
            code = "import resource,os,signal;resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.kill(os.getpid(),signal.SIGSEGV)"
            process = subprocess.run([sys.executable, "-c", code], capture_output=True, check=False)
            return {"returncode": process.returncode, "signal": signal.SIGSEGV, "isolation": "subprocess"}

        with patch.object(batch, "_launch_worker", side_effect=launch):
            summary = batch.run_batch(self.config, parts=[self.part("crash"), self.part("good")])
        crash, good = summary["results"]
        self.assertEqual(crash["status"], "failed")
        self.assertEqual(crash["interrupted_stage"], "fabrication")
        self.assertEqual(crash["execution"]["returncode"], -signal.SIGSEGV)
        self.assertEqual(crash["fabrication"]["status"], "failed")
        self.assertTrue(crash["completed"])
        self.assertTrue(crash["evaluation_valid"])
        self.assertTrue(crash["evaluation_recovered_from_arrays"])
        self.assertTrue(good["completed"])
        self.assertEqual(summary["finished_part_count"], 2)

    def test_saved_geometry_recovery_is_new_output_and_preserves_original(self):
        def interrupted(part, config, directory, stage):
            self.fake(part, config, directory, stage)
            raise RuntimeError("saved before failure")
        old = batch.run_batch(self.config, parts=[self.part("saved")], pipeline_runner=interrupted)
        old_dir = Path(old["results"][0]["output_dir"])
        old_status = (old_dir / "status.json").read_bytes()
        recovered = batch.recover_saved_part(old_dir)
        new = recovered["results"][0]
        self.assertNotEqual(old["run_dir"], recovered["run_dir"])
        self.assertTrue(new["evaluation_valid"])
        self.assertEqual(new["evaluation_recovery_process"]["returncode"], 0)
        self.assertEqual((old_dir / "status.json").read_bytes(), old_status)
        self.assertEqual(new["final_surface_path"], str(Path(new["output_dir"]) / "final_surface.npz"))

    def test_worker_timeout_configuration_is_validated(self):
        for timeout in (0, -1, float("nan"), True):
            cfg = {"execution": {"part_timeout_seconds": timeout}}
            with self.assertRaises(ValueError):
                batch.resolve_config(cfg)


if __name__ == "__main__":
    unittest.main()

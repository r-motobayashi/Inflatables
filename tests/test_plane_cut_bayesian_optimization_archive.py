"""Copied BO ledgers and bundled input provenance without a real evaluation."""

from pathlib import Path
import shutil
import tempfile
import unittest

from plane_cut_bayesian_optimization import _new_ledger, run_trials
from plane_cut_bayesian_optimization_archive import bundle_original_mesh, open_archive
from plane_cut_bayesian_optimization_state import StateError, initialize_root, sha256, writer_lock
import test_plane_cut_bayesian_optimization as fixtures


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="bo-archive-test-")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.mesh = self.base / "input.msh"
        self.mesh.write_text("original mesh fixture", encoding="utf-8")
        root = initialize_root(self.base / "miyabi")
        self.run = root / ("bo_" + "f" * 32)
        self.run.mkdir()
        manifest = {"schema_version": 1, "run_id": self.run.name,
                    "settings": {"output_root": str(root), "max_attempts": 1, "min_valid_observations": None,
                                 "fixed_parameters": {"phi_deg": 90, "psi_deg": 0, "u": .5},
                                 "target_part_count": 2},
                    "inspection": {"comparison_conditions": fixtures.GROUP, "input_manifest": {
                        "original_mesh": str(self.mesh), "mesh_sha256": sha256(self.mesh)}}}
        self.manifest = manifest
        _new_ledger(self.run, manifest)

        def propose(*args, trial_number, sobol_cursor):
            return {"proposal_source": "fixed_parameters", "sobol_cursor_before": sobol_cursor,
                    "sobol_cursor_after": sobol_cursor, "plane": {
                        "candidate_id": "test-candidate", "unit": [.25, 0, .5], "raw_unit": [.25, 0, .5],
                        "geometry_status": "ready", "source_mesh": str(self.mesh)}}

        class Backend(fixtures.MockBackend):
            def evaluate(self, trial_dir, proposal):
                result = super().evaluate(trial_dir, proposal)
                return {**result, "references": {"report_dir": str(trial_dir)}}

        with writer_lock(root):
            run_trials(self.run, manifest, Backend(), propose)
        self.bundle = bundle_original_mesh(self.run)
        self.assertEqual(self.bundle, bundle_original_mesh(self.run))
        self.copy = self.base / "mac" / self.run.name
        shutil.copytree(self.run, self.copy)

    def test_relocation_uses_copied_artifacts_and_never_rewrites_commits(self):
        originals = {p: sha256(p) for p in self.copy.rglob("*") if p.is_file()}
        saved = open_archive(self.copy)
        trial = saved["trials"][0]
        self.assertEqual(saved["recorded_run_dir"], self.run)
        self.assertEqual(saved["checkpoint"]["completed"], 1)
        self.assertEqual(trial["result"]["references"]["report_dir"], str(self.copy / "attempts/trial_0001"))
        bundled = self.copy / "portable_input/original.msh"
        self.assertEqual(trial["proposal"]["plane"]["source_mesh"], str(bundled))
        self.assertEqual(saved["manifest"]["inspection"]["input_manifest"]["original_mesh"], str(bundled))
        self.assertEqual(trial["artifact_diagnostics"], [])
        self.assertEqual({p: sha256(p) for p in originals}, originals)
        self.assertFalse((self.copy.parent / ".plane_cut_bo_root.json").exists())

    def test_matches_original_mesh_and_rejects_changed_commits(self):
        bundled = self.copy / "portable_input/original.msh"
        bundled.write_text("different mesh", encoding="utf-8")
        with self.assertRaisesRegex(StateError, "mesh.*SHA-256"):
            open_archive(self.copy)
        saved = open_archive(self.copy, original_mesh=self.mesh)
        self.assertEqual(saved["manifest"]["inspection"]["input_manifest"]["original_mesh"], str(self.mesh))
        (self.copy / "attempts/trial_0001/result.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(StateError, "Result disagrees with commit"):
            open_archive(self.copy, original_mesh=self.mesh)

    def test_open_relocated_batched_checkpoint_with_pending_trials(self):
        run = self.run.with_name("bo_" + "e" * 32)
        run.mkdir()
        settings = {**self.manifest["settings"], "max_attempts": 2, "min_valid_observations": 2,
                    "fixed_parameters": {}, "batch_size": 2, "parallel_candidates": 1}
        manifest = {**self.manifest, "run_id": run.name, "settings": settings}
        _new_ledger(run, manifest)

        def choose(*args, trial_number, sobol_cursor, batch_size):
            return [{"proposal_source": "initial_sobol", "sobol_cursor_before": sobol_cursor + i,
                     "sobol_cursor_after": sobol_cursor + i + 1, "plane": {
                         "geometry_status": "ready", "candidate_id": f"test-{trial_number + i}",
                         "source_mesh": str(self.mesh), "unit": [i / 10, .5, .5]}}
                    for i in range(batch_size)]

        def pause(transition, proposal):
            if transition == "committed":
                raise KeyboardInterrupt

        with writer_lock(run.parent):
            with self.assertRaises(KeyboardInterrupt):
                run_trials(run, manifest, fixtures.MockBackend(), None, batch_proposer=choose, on_transition=pause)
            bundle_original_mesh(run)
        moved = self.base / "mac" / run.name
        shutil.copytree(run, moved)
        archived = open_archive(moved)
        self.assertEqual(archived["checkpoint"]["pending_trials"], [2])
        self.assertEqual(archived["checkpoint"]["completed"], 1)
        self.assertEqual(archived["trials"][0]["proposal"]["batch_number"], 1)
        self.assertEqual(archived["trials"][1]["proposal"]["plane"]["source_mesh"],
                         str(moved / "portable_input/original.msh"))


if __name__ == "__main__":
    unittest.main()

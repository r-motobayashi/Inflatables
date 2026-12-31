"""Small meshes and mocked inverse-design output for the recursive search."""

from copy import deepcopy
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import plane_cut_bayesian_optimization as bo
import plane_cut_bayesian_optimization_backend as native
from plane_cut_bayesian_optimization_state import atomic_json, isolated_environment, sha256
import recursive_plane_cut_optimization as recursive
from recursive_plane_cut_metrics import moments, rms
from recursive_plane_cut_single_search import RecursiveBackend, _baseline_proposal, baseline_prepared_status, plan_for_job
from recursive_plane_cut_visualization import browse, export_svg, global_figures, mh_summary, node_search, shape_figure


def fabricating_adapter(config, parts, attempt, *, varying_error=False):
    from test_cut_configuration_batch import saved_adapter
    from plane_cut_grid_search_export import REQUIRED_SVGS
    from plane_cut_bayesian_optimization_state import read_json

    saved_adapter(config, parts, attempt)
    for part, directory in zip(parts, sorted((Path(config["output_root"]) / "run_fixture").glob("part_*")), strict=True):
        if varying_error:
            # Distinct synthetic RMS values let the existing GP standardize its observations.
            import numpy as np
            vertices = part.vertices.copy()
            vertices[:, 2] += 1.0 + abs(vertices[:, 0].mean()) * .05
            np.savez(directory / "final_surface.npz", vertices=vertices, faces=part.faces)
        svg = directory / "fabrication"
        svg.mkdir()
        for name in REQUIRED_SVGS:
            (svg / name).write_text('<svg xmlns="http://www.w3.org/2000/svg" width="100mm" height="100mm"/>')
        for name in ("status.json", "pipeline_result.json"):
            path = directory / name
            result = read_json(path)
            result["fabrication"] = {"status": "completed", "settings": config["fabrication"],
                                     "files": list(REQUIRED_SVGS), "path": str(svg)}
            atomic_json(path, result, replace=True)


class MetricsTests(unittest.TestCase):
    def test_area_weighted_directional_stats(self):
        raw = {"valid": True, "target_area": 2, "source_area": 4,
               "forward": {"rms": 3.}, "reverse": {"rms": 1.}}
        a = moments(raw)
        b = [8, 1, 32, 1]
        self.assertEqual(a, [2, 4, 2, 36])
        self.assertAlmostEqual(rms([a, b], 10, expected_area=10), math.sqrt(5.4) / 10)
        self.assertIsNone(rms([a, b], 10, expected_area=12))
        self.assertIsNone(rms([[0, 4, 2, 36]], 10, expected_area=2))
        self.assertIsNone(rms([[2, 4, 2, math.nan]], 10, expected_area=2))


def mock_candidate(number, areas, value):
    side_names = ["uncut"] if len(areas) == 1 else ["positive", "negative"]
    parts = [{"part_id": side, "moments": area, "metrics": {}, "quality": {"optimization_quality": "converged"}}
             for side, area in zip(side_names, areas)]
    fixture_mesh = {"path": "/fixture.msh", "sha256": "fixture"}
    return {"number": number, "plane": {"candidate": {"plane": {"point": [0, 0, 0], "normal": [1, 0, 0]}}},
            "row": {"parts": parts, "part_references": [{"part_id": side} for side in side_names],
                    "candidate_id": str(number), "normalized_rms": value, "verified_eligible": True,
                    "fabrication_parts": [], "fabrication_reasons": [], "requested_fabrication": {}},
            "prepared": {"parts": [{"part_id": side, "side": side} for side in side_names],
                         "recursive_children": {side: {"topology": {}, "design": fixture_mesh, "reference": fixture_mesh}
                                                for side in side_names}}}


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.run = Path(work.name).resolve()
        (self.run / "original_target.msh").touch()
        self.manifest = {"config": dict(recursive.DEFAULTS),
                         "root": {"disk": False, "topology": {}, "input_manifest": {
                             "A_design": 10., "L_design": 10., "epsilon": 1e-9},
                             "comparison_conditions": {"evaluation_spec": {}}, "environment": {"fingerprint": "mock"}},
                         "single_cut": {"campaign_config": {"batch_overrides": {}, "reuse": {}}, "max_attempts": 3,
                                        "threads": 1, "initial_sobol_attempts": 2, "local_grid": {"max_attempts": 2}}}
        self.manifest["root"]["input_manifest"]["common_transform"] = dict(
            scale=1, translation=[0, 0, 0], input_unit="m", distance_unit="m")
        self.state = recursive._initial_state(self.run, self.manifest)
        self.outcomes = {}
        self.waves = []

    def _execute(self, run, manifest, state, stop, lock):
        self.waves.append(list(state["wave"]))
        # Finish in reverse order to exercise the coordinator's stable order.
        for name in reversed(state["wave"]):
            job = run / state["jobs"][name]["request"]
            atomic_json(job.parent / "session.json", {"status": "finished", "seconds": 0}, replace=True)

    def _mock_outcome(self, run, job):
        key = "baseline" if "baseline_design" in job["request"] else job["node_id"]
        return ("finished", self.outcomes[key], {"attempts": 1})

    def _run(self, **kwargs):
        with patch.object(recursive, "_read_outcome", self._mock_outcome):
            return recursive.coordinate(self.run, self.manifest, self.state, execute=self._execute, **kwargs)

    def test_disk_threshold_equality_and_baseline_failure(self):
        self.manifest["root"]["disk"] = True
        area = [10., 10., 20., 20.]
        self.manifest["config"]["rms_threshold"] = rms([area], 10, expected_area=10)
        self.outcomes["baseline"] = [mock_candidate(1, [area], self.manifest["config"]["rms_threshold"])]
        result = self._run()
        self.assertEqual(self.waves, [["baseline"]])
        self.assertEqual(result["parts"], 1)
        self.assertTrue(result["threshold_met"])
        self.assertEqual(self.state["nodes"]["r"]["status"], "threshold_met")

    def test_failed_initializations(self):
        for disk, key, reason in ((False, "r", "no_feasible_initial_cut"), (True, "baseline", "baseline_failed")):
            with self.subTest(disk=disk), tempfile.TemporaryDirectory() as directory:
                self.run = Path(directory).resolve()
                (self.run / "original_target.msh").touch()
                self.manifest["root"]["disk"] = disk
                self.state = recursive._initial_state(self.run, self.manifest)
                self.outcomes[key] = []
                self.assertEqual(self._run()["status"], reason)
                self.assertIsNone(self.state["history"][0]["before"])

    def test_stable_bfs_snapshot_and_commit_ranking_reversal(self):
        self.manifest["config"].update(max_depth=2, max_parallel_part_searches=2, rms_threshold=0)
        self.outcomes = {
            "r": [mock_candidate(1, [[5, 10, 50, 200], [5, 10, 100, 5]], 1)],
            "r.n": [mock_candidate(2, [[2, 5, .1, 20], [3, 5, .1, 20]], .8)],
            "r.p": [mock_candidate(3, [[2, .5, 1, .5], [3, .5, 1, .5]], .1),
                    mock_candidate(4, [[2, 4, 1, 4.5], [3, 4, 1, 4.5]], .2)],
        }
        result = self._run()
        self.assertEqual(self.waves, [["r"], ["r.n", "r.p"]])
        self.assertEqual(result["parts"], 4)
        self.assertEqual(self.state["nodes"]["r.p"]["adopted_trial"], 4)
        self.assertEqual(self.state["nodes"]["r.p"]["decisions"][0]["ranking"][0]["snapshot_rank"], 1)
        self.assertEqual(self.state["nodes"]["r.p"]["decisions"][0]["ranking"][0]["commit_rank"], 2)
        self.assertIsNone(self.state["history"][0]["before"])
        self.assertTrue(all(h["improvement"] > 0 for h in self.state["history"][1:]))
        self.assertEqual(recursive.node_seed(42, "r.p"), recursive.node_seed(42, "r.p"))

    def test_interruption_before_commit_resumes_frozen_wave(self):
        self.manifest["config"].update(max_depth=1)
        self.outcomes["r"] = [mock_candidate(1, [[5, 5, 0, 0], [5, 5, 0, 0]], 0.)]
        stop = Event()
        original = self._execute

        def interrupted(*args):
            original(*args)
            stop.set()

        self._execute = interrupted
        self.assertEqual(self._run(stop_event=stop)["status"], "interrupted")
        self.assertEqual(self.state["history"], [])
        request = deepcopy(self.state["jobs"]["r"])
        self._execute = original
        self.assertEqual(self._run()["parts"], 2)
        self.assertEqual(self.state["jobs"]["r"]["request"], request["request"])
        self.assertEqual(len(self.state["history"]), 1)

    def test_hard_budget_reservations(self):
        self.manifest["config"].update(max_total_candidate_attempts=8, max_total_inverse_design_launches=12,
                                       allow_partial_search_adoption=True)
        first = recursive._allocation(self.state, self.manifest, baseline=False)
        self.assertEqual(first, {"attempts": 5, "launches": 10, "truncated": False})
        self.state["wave"] = ["r"]
        self.state["jobs"]["r"] = {"reservation": first}
        self.assertEqual(recursive._allocation(self.state, self.manifest, baseline=False),
                         {"attempts": 1, "launches": 2, "truncated": True})

    def test_bo_winner_and_nonimproving_candidate(self):
        self.manifest["root"]["disk"] = True
        self.manifest["config"].update(max_depth=1, rms_threshold=0)
        self.outcomes["baseline"] = [mock_candidate(1, [[10, 10, 10, 10]], .1)]
        good = mock_candidate(1, [[5, 5, 1, 1], [5, 5, 1, 1]], .045)
        worse = mock_candidate(3, [[5, 5, 5, 5], [5, 5, 5, 5]], .1)
        self.outcomes["r"] = [worse, good]
        self.assertEqual(self._run()["parts"], 2)
        self.assertEqual(self.state["nodes"]["r"]["adopted_trial"], 1)

        state = recursive._initial_state(self.run, self.manifest)
        recursive.commit_result(state, self.manifest, "r", self.outcomes["baseline"], baseline=True)
        self.assertEqual(recursive.commit_result(state, self.manifest, "r", [worse]), "no_improving_candidate")
        self.assertEqual(state["leaves"], ["r"])

    def test_mh_reservations_and_baseline(self):
        settings = self.manifest["single_cut"]
        settings.update(local_grid=None, mh={"max_attempts": 4, "parallel_candidates": 2},
                        batch_size=2, parallel_candidates=2)
        config = self.manifest["config"]
        config.update(max_total_candidate_attempts=5, allow_partial_search_adoption=True)
        limit = recursive._allocation(self.state, self.manifest, baseline=False)
        self.assertEqual(limit["attempts"], 5)
        self.assertTrue(limit["truncated"])
        node = self.state["nodes"]["r"]
        context = self.manifest["root"]
        plan = plan_for_job(settings, node, context, limit, [], self.run, baseline=False)
        self.assertEqual(plan["mh"]["max_attempts"], 2)
        self.assertEqual(plan["batch_size"], 2)
        self.assertEqual(settings["mh"]["max_attempts"], 4)
        plan = plan_for_job(settings, node, context, {**limit, "attempts": 2}, [], self.run, baseline=False)
        self.assertIsNone(bo._refinement_stage(plan))
        plan = plan_for_job(settings, node, context, {"attempts": 1, "launches": 1}, [], self.run, baseline=True)
        self.assertIsNone(bo._refinement_stage(plan))
        self.assertEqual(plan["target_part_count"], 1)
        with patch.object(recursive, "_cpu_limit", return_value=1):
            with self.assertRaises(ValueError):
                recursive._check_resources(config, settings)


@unittest.skipUnless((ROOT / "mesh_plane_cut/build/mesh_plane_cut").is_file(), "requires the existing local cutter")
class NativeCampaignAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory(prefix="recursive_native_fixture_")
        cls.addClassCleanup(cls.work.cleanup)
        cls.root = Path(cls.work.name).resolve()
        cls.mesh = ROOT / "mesh_plane_cut/examples/square.msh"
        raw = {"target_mesh": str(cls.mesh),
               "single_cut_config": str(ROOT / "experiments/plane_cut_bayesian_optimization_settings.example.json"),
               "output_root": str(cls.root / "recursive_test_output")}
        config_path = cls.root / "settings.json"
        atomic_json(config_path, raw)
        cls.manifest = recursive.preflight(config_path)
        cls.manifest["single_cut"]["campaign_config"]["cutter"]["repair_boundary"] = False
        cls.manifest["single_cut"]["evaluation_overrides"]["sample_count"] = 16
        cls.mock_worker = cls.root / "mock_worker.py"
        cls.mock_worker.write_text(f"""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, {str(ROOT / "tests")!r})
from test_recursive_plane_cut_optimization import fabricating_adapter
from recursive_plane_cut_geometry import native_worker
from plane_cut_bayesian_optimization_state import read_json
from functools import partial
import cut_configuration_batch as batch
original = batch.run_campaign
adapter = partial(fabricating_adapter, varying_error=bool(read_json(sys.argv[1])["plan"].get("mh")))
with patch.object(batch, "run_campaign", lambda path, **kwargs: original(path, candidate_runner=adapter, **kwargs)):
    raise SystemExit(native_worker(Path(sys.argv[1])))
""")

    def _candidate(self, name, design, reference, explicit=None, plane_path=()):
        job = self.root / name
        job.mkdir()
        plan_settings = self.manifest["single_cut"]
        context = self.manifest["root"]
        mesh_record = lambda path: {"path": str(path), "sha256": sha256(path)}
        baseline = explicit is None
        node = {"design": mesh_record(design), "reference": mesh_record(reference), "plane_path": plane_path,
                "seed": 7, "moments": None}
        # For this fixture the two designs are coplanar, so exact reference area scales with the bbox fraction.
        if plane_path:
            from inverse_design_batch_inputs import read_msh22, _topology
            mesh = read_msh22(reference)
            transform = context["input_manifest"]["common_transform"]
            area = _topology(mesh.vertices * transform["scale"] + transform["translation"], mesh.faces)[0]["area"]
            node["moments"] = [area, area, 0, 0]
        rest = [[context["input_manifest"]["A_design"] - node["moments"][0]] * 2 + [0., 0.]] if plane_path else []
        plan = plan_for_job(plan_settings, node, context, {"attempts": 1, "launches": 2}, rest, job, baseline=baseline)
        search = job / ("bo_" + "c" * 32)
        search.mkdir()
        worker = RecursiveBackend(plan, job / "runtime", job, stop_event=Event())
        with patch.object(native, "SOURCE", self.mock_worker), patch.object(native, "_prepared_status", baseline_prepared_status), patch.object(
            native, "CANDIDATE_NAME", re.compile(r"(?:cut_|uncut_)[0-9a-f]+")
        ), patch.object(bo, "_run_path", return_value=search):
            try:
                inspection = worker.inspect()
            except RuntimeError as exc:
                self.fail(f"{exc}\n" + "\n".join(x.read_text() for x in job.rglob("worker.log")))
            inspection.pop("mesh")
            manifest = {"schema_version": 1, "run_id": search.name, "settings": plan, "inspection": inspection,
                        "training_policy": bo.TRAINING_POLICY}
            bo._new_ledger(search, manifest)

            def propose(*args, **kwargs):
                if baseline:
                    return _baseline_proposal(worker, *args, **kwargs)
                candidate = worker.identify(explicit)
                return {"proposal_source": "fixture", "sobol_cursor_before": 0, "sobol_cursor_after": 0,
                        "plane": {"explicit": explicit, "candidate": candidate, "candidate_id": candidate["candidate_id"],
                                  "geometry_status": "ready", "unit": [0., 0., .5]}}

            bo.run_trials(search, manifest, worker, propose)
            result = bo.browse_run(search, strict_artifacts=True)["trials"][0]["result"]
        self.assertTrue(result["observed_eligible"], result)
        self.assertTrue(result["verified_eligible"], result)
        self.assertLess(result["normalized_rms"], 1e-12)
        return result

    def test_baseline_and_svg_archive_from_portable_run(self):
        from plane_cut_bayesian_optimization_state import read_json
        result = self._candidate("baseline", self.mesh, self.mesh)
        self.assertTrue(result["row"]["fabrication_complete"], result["row"]["fabrication_reasons"])
        run = self.root / "baseline"
        shutil.copyfile(self.mesh, run / "original_target.msh")
        manifest = {**self.manifest, "recorded_run_dir": str(run), "run_id": run.name}
        atomic_json(run / "run_manifest.json", manifest)
        atomic_json(run / "RUN_COMMITTED", {"sha256": sha256(run / "run_manifest.json")})
        state = recursive._initial_state(run, manifest)
        recursive.commit_result(state, manifest, "r", [{"row": result["row"], "number": 1}], baseline=True)
        atomic_json(run / "checkpoint.json", state)
        copied = self.root / "portable"
        shutil.copytree(run, copied)
        saved = browse(copied)
        self.assertEqual(len(global_figures(saved)), 3)
        self.assertEqual(len(shape_figure(saved).data), 3)
        self.assertTrue(export_svg(saved, leaf_ids=["r"]).is_file())

    def test_second_cut_uses_separate_unmodified_reference_and_root_scale(self):
        from plane_cut_bayesian_optimization_state import read_json
        first = self._candidate("first", self.mesh, self.mesh, {"label": "x", "normal": [1, 0, 0], "point": [0, 0, 0]})
        prepared = read_json(first["references"]["parts_manifest"])
        child = prepared["recursive_children"]["positive"]
        # Separate bytes and paths force the second exact reference cut.
        design = self.root / "design.msh"
        design.write_bytes(Path(child["design"]["path"]).read_bytes() + b"\n")
        plane_path = [{"node_id": "r", "side": "positive", "plane": {"normal": [1, 0, 0], "point": [0, 0, 0]}}]
        result = self._candidate("second", design, Path(child["reference"]["path"]),
                                 {"label": "y", "normal": [0, 1, 0], "point": [0, 0, 0]}, plane_path)
        prepared = read_json(result["references"]["parts_manifest"])
        self.assertTrue(prepared["recursive_coverage"]["provenance_verified"])
        self.assertIn("reference_cut", prepared["recursive_children"]["positive"]["reference"]["path"])
        self.assertEqual(result["counts"]["cutter_launches"], 2)
        root_transform = self.manifest["root"]["input_manifest"]["common_transform"]
        self.assertEqual(prepared["common_transform"]["scale"], root_transform["scale"])
        self.assertEqual(prepared["common_transform"]["translation"], root_transform["translation"])
        self.assertTrue(prepared["recursive_children"]["positive"]["ancestor_boundaries"])

    def test_controller_runs_existing_bo_and_grid_with_mocked_solver(self):
        self._controller("grid")

    def test_controller_resumes_saved_mh_with_mocked_solver(self):
        self._controller("mh")

    def _controller(self, stage):
        from plane_cut_bayesian_optimization_state import read_json

        job = self.root / f"bo_{stage}"
        runtime = job / "runtime"
        settings = deepcopy(self.manifest["single_cut"])
        settings.update(max_attempts=2, initial_sobol_attempts=2)
        if stage == "mh":
            settings.update(local_grid=None, mh={"max_attempts": 1, "parallel_candidates": 1, "top_start_points": 1},
                            min_valid_observations=2, batch_size=2, parallel_candidates=2, prediction_resolution=4)
        else:
            settings["local_grid"].update(max_attempts=1, parallel_candidates=1)
        settings["evaluation_overrides"]["sample_count"] = 16
        context = self.manifest["root"]
        record = {"path": str(self.mesh), "sha256": sha256(self.mesh)}
        node = {"design": record, "reference": record, "plane_path": [], "seed": 142, "moments": None}
        plan = plan_for_job(settings, node, context, {"attempts": 3, "launches": 6}, [], job, baseline=False)
        bo_run = job / ("bo_" + "d" * 32)
        request = {"plan": plan, "design": record, "reference": record, "bo_run": str(bo_run),
                   "environment_fingerprint": context["environment"]["fingerprint"],
                   "evaluation_spec": {**context["comparison_conditions"]["evaluation_spec"], "sample_count": 16}}
        atomic_json(job / "request.json", request)
        command = f"""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, {str(ROOT / "python")!r})
from recursive_plane_cut_single_search import RecursiveBackend, native, node_worker
from plane_cut_bayesian_optimization_backend import CampaignBackend
from threading import Lock
source_lock = Lock()
def invoke(self, *args, **kwargs):
    with source_lock, patch.object(native, "SOURCE", Path({str(self.mock_worker)!r})):
        return CampaignBackend._invoke(self, *args, **kwargs)
request = Path({str(job / "request.json")!r})
with patch.object(RecursiveBackend, "_invoke", invoke):
    if sys.argv[1] == "pause":
        original = RecursiveBackend.evaluate
        def pause(self, trial, proposal):
            if proposal.get("stage") == "mh":
                raise KeyboardInterrupt
            return original(self, trial, proposal)
        with patch.object(RecursiveBackend, "evaluate", pause):
            assert node_worker(request) == "interrupted"
    else:
        assert node_worker(request) == "finished"
"""
        def launch(action, work):
            complete = subprocess.run([settings["runtime_python"], "-B", "-c", command, action],
                                      env=isolated_environment(work), cwd=work, text=True, capture_output=True, timeout=90)
            self.assertEqual(complete.returncode, 0, complete.stdout + complete.stderr)

        if stage == "mh":
            launch("pause", runtime)
            digest = sha256(bo_run / "mh_plan.json")
            launch("resume", job / "resume_runtime")
            self.assertEqual(digest, sha256(bo_run / "mh_plan.json"))
        else:
            launch("run", runtime)
        self.assertEqual(read_json(job / "session.json")["status"], "finished")
        nested = {"request": str((job / "request.json").relative_to(self.root)), "bo_run": str(bo_run.relative_to(self.root))}
        status, candidates, cost = recursive._read_outcome(self.root, nested)
        self.assertEqual(status, "finished")
        self.assertEqual(cost["attempts"], 3)
        self.assertEqual(len(candidates), 3)
        self.assertEqual(cost["reserved_part_launches_used"], 6)
        self.assertEqual(read_json(bo_run / f"{stage}_plan.json")["proposals"][0]["stage"], stage)
        if stage == "mh":
            from plane_cut_bayesian_optimization_display import plots_page
            self.assertFalse((bo_run / "grid_plan.json").exists())
            copied = self.root / "copied"
            shutil.copytree(job, copied / job.name)
            saved = {"run": copied, "recorded": self.root,
                     "state": {"jobs": {"r": nested}, "nodes": {"r": node}}}
            search = node_search(saved, "r")
            self.assertEqual(mh_summary(search)["確定候補数"], 1)
            self.assertEqual(search["trials"][-1]["proposal"]["stage"], "mh")
            self.assertEqual(search["trials"][-1]["result"]["resumed"], True)
            self.assertTrue(Path(search["trials"][-1]["result"]["references"]["campaign_dir"]).is_relative_to(copied))
            self.assertIn("MH", plots_page(search, through_step=3)["page"])


if __name__ == "__main__":
    unittest.main()

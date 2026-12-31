"""Lightweight BO controller and storage tests. No native solver or GP required."""

import copy
from functools import partial
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from plane_cut_bayesian_optimization import (
    _dependency_errors, _new_ledger, adopt_observation, browse_run, launch_run, load_settings, run_trials,
    runtime_metadata, training_observations,
)
from plane_cut_bayesian_optimization_state import (
    StateError, atomic_json, ensure_inside, initialize_root, isolated_environment,
    read_json, sha256, validate_output_root, writer_lock,
)


GROUP = {"comparison_group": "test-group", "group_signature": {"K": 2, "profile": "test"},
         "evaluation_spec": {"seed": 20261025}}
RMS = (12.5 ** .5) / 10


class PowerLoss(BaseException):
    pass


class MockBackend:
    """Persist a mock comparison receipt so the real BO state can resume it."""

    def __init__(self):
        self.launches = []

    def evaluate(self, trial_dir, proposal):
        step = proposal["trial_number"]
        receipt = trial_dir / "mock_comparison.json"
        if not receipt.exists():
            self.launches.append(step)
            row = {**GROUP, "candidate_id": proposal["plane"]["candidate_id"], "K": 2,
                   "observed_eligible": True, "verified_eligible": False, "normalized_rms": RMS / step,
                   "observed_rank": 1, "forward_mean_squared": 13, "reverse_mean_squared": 12}
            atomic_json(receipt, row)
        return {"row": read_json(receipt), "geometry_status": "accepted", "evaluation_status": "returned",
                "artifacts": [str(receipt)], "counts": {"cutter_launches": 1, "heavy_launches": 1, "part_launches": 2}}


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="bo-fixture-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name).resolve()
        self.root = initialize_root(self.directory / "output")
        self.run = self.root / ("bo_" + "a" * 32)
        self.run.mkdir()
        self.manifest = {"schema_version": 1, "run_id": self.run.name, "settings": {
            "output_root": str(self.root), "max_attempts": 4, "min_valid_observations": 2, "target_part_count": 2,
        }, "inspection": {"comparison_conditions": GROUP}}
        _new_ledger(self.run, self.manifest)
        self.backend = MockBackend()
        self.presented = []

    def proposer(self, prior, observations, *, trial_number, sobol_cursor):
        self.presented.append((trial_number, [obs["trial_number"] for obs in observations]))
        status = "no_intersection" if trial_number == 2 else "ready"
        plane = {"candidate_id": f"p{trial_number}", "unit": [trial_number / 10, 0.5, 0.5],
                 "geometry_status": status, "geometry_reason": "empty cut" if status != "ready" else None}
        return {"plane": plane, "proposal_source": "mock", "sobol_cursor_before": sobol_cursor,
                "sobol_cursor_after": sobol_cursor + 1}

    def resume(self, interrupt=None, *, proposer=None):
        with writer_lock(self.root):
            return run_trials(self.run, self.manifest, self.backend, proposer or self.proposer,
                              on_transition=interrupt)

    def test_resume_before_evaluation_after_evaluation_and_after_commit(self):
        for phase, trial_number in (("proposed", 1), ("evaluated", 3), ("committed", 4)):
            def interrupt(transition, proposal):
                if transition == phase and proposal["trial_number"] == trial_number:
                    raise PowerLoss
            with self.assertRaises(PowerLoss):
                self.resume(interrupt)
            view = browse_run(self.run)
            self.assertEqual(view["checkpoint"]["total_attempted"], trial_number)
            self.assertEqual(view["checkpoint"]["sobol_cursor"], trial_number)
        complete = self.resume()
        self.assertEqual(self.backend.launches, [1, 3, 4])
        self.assertEqual(self.presented, [(1, []), (2, [1]), (3, [1, 2]), (4, [1, 2, 3])])
        self.assertEqual(complete["reason"], "budget_exhausted")
        self.assertEqual(complete["total_attempted"], 4)
        self.assertEqual(complete["observed_count"], 3)
        self.assertEqual(complete["verified_count"], 0)
        self.assertEqual(complete["heavy_candidate_count"], 3)
        self.assertEqual(complete["part_launches"], 6)

    def batch_fixture(self, **settings):
        run = self.root / ("bo_" + "c" * 32)
        run.mkdir()
        plan = {**self.manifest["settings"], "max_attempts": 5, "batch_size": 3, "parallel_candidates": 2,
                **settings}
        mesh = self.directory / "sample.msh"
        mesh.write_text("mock input mesh", encoding="utf-8")
        inspection = {**self.manifest["inspection"], "input_manifest": {
            "original_mesh": str(mesh), "mesh_sha256": sha256(mesh)}}
        manifest = {**self.manifest, "run_id": run.name, "settings": plan, "inspection": inspection}
        _new_ledger(run, manifest)
        proposed = []

        def choose(prior, observations, *, trial_number, sobol_cursor, batch_size):
            proposed.append((trial_number, batch_size, [o["trial_number"] for o in observations]))
            return [{"proposal_source": "test_batch", "sobol_cursor_before": sobol_cursor + offset,
                     "sobol_cursor_after": sobol_cursor + offset + 1,
                     "plane": {"candidate_id": f"batch-{number}", "unit": [number / 10, .5, .5],
                               "geometry_status": "ready"}}
                    for offset, number in enumerate(range(trial_number, trial_number + batch_size))]

        return run, manifest, choose, proposed

    def test_batched_pause_preserves_out_of_order_commit_and_only_resumes_remaining(self):
        run, manifest, choose, proposed = self.batch_fixture()
        started, stop = Event(), Event()
        launches = []

        class InterruptedBackend(MockBackend):
            def evaluate(self, trial_dir, proposal):
                number = proposal["trial_number"]
                launches.append(number)
                if number == 1:
                    started.set()
                    if not stop.wait(timeout=10):
                        raise AssertionError("controller did not signal its running candidate")
                    raise KeyboardInterrupt
                if not started.wait(timeout=10):
                    raise AssertionError("candidate 2 did not run alongside candidate 1")
                return super().evaluate(trial_dir, proposal)

        def pause(phase, proposal):
            if phase == "committed" and proposal["trial_number"] == 2:
                running = browse_run(run)["checkpoint"]
                self.assertEqual(running["running_trials"], [1])
                self.assertEqual(running["pending_trials"], [1, 3])
                raise KeyboardInterrupt

        with writer_lock(self.root):
            with self.assertRaises(KeyboardInterrupt):
                run_trials(run, manifest, InterruptedBackend(), self.proposer, batch_proposer=choose,
                           stop_event=stop, on_transition=pause)
            paused = browse_run(run, strict_artifacts=True)
            self.assertEqual(paused["checkpoint"]["status"], "interrupted")
            self.assertEqual(paused["checkpoint"]["pending_trials"], [1, 3])
            self.assertEqual(paused["checkpoint"]["completed"], 1)
            self.assertEqual(paused["trials"][1]["result"]["trial_number"], 2)
            checkpoint = run_trials(run, manifest, self.backend, self.proposer, batch_proposer=choose)

        self.assertCountEqual(launches, [1, 2])
        self.assertCountEqual(self.backend.launches, [1, 3, 4, 5])
        self.assertEqual(proposed, [(1, 3, []), (4, 2, [1, 2, 3])])
        self.assertEqual(checkpoint["pending_trials"], [])
        self.assertEqual(checkpoint["observed_count"], 5)

    def test_batch_plan_is_recoverable_before_per_trial_files_are_published(self):
        run, manifest, choose, proposed = self.batch_fixture()
        from plane_cut_bayesian_optimization import _checkpoint

        def fail_before_checkpoint(run, trials, status, *args, **kwargs):
            if len(trials) == 3:
                raise PowerLoss
            return _checkpoint(run, trials, status, *args, **kwargs)

        with writer_lock(self.root):
            with patch("plane_cut_bayesian_optimization._checkpoint", side_effect=fail_before_checkpoint):
                with self.assertRaises(PowerLoss):
                    run_trials(run, manifest, self.backend, self.proposer, batch_proposer=choose)
            self.assertEqual(list((run / "attempts").iterdir()), [])
            self.assertEqual(browse_run(run)["checkpoint"]["pending_trials"], [1, 2, 3])
            self.assertEqual(run_trials(run, manifest, self.backend, self.proposer,
                                        batch_proposer=choose)["completed"], 5)
        self.assertEqual(proposed, [(1, 3, []), (4, 2, [1, 2, 3])])

    def test_batch_plan_tamper_is_rejected_by_read_only_browse(self):
        run, manifest, choose, _ = self.batch_fixture()

        def pause(phase, proposal):
            if phase == "proposed":
                raise KeyboardInterrupt

        with writer_lock(self.root):
            with self.assertRaises(KeyboardInterrupt):
                run_trials(run, manifest, self.backend, self.proposer, batch_proposer=choose, on_transition=pause)
        path = run / "batches/batch_0001.json"
        data = read_json(path)
        data["proposals"][0]["plane"]["candidate_id"] = "changed"
        atomic_json(path, data, replace=True)
        with self.assertRaisesRegex(StateError, "Checkpoint hashes"):
            browse_run(run)

    def test_observed_only_bo_then_grid_resume_does_not_replan(self):
        run, manifest, choose, proposed = self.batch_fixture(max_attempts=4, batch_size=2,
            local_grid={"max_attempts": 3, "parallel_candidates": 1})
        planned_from = []
        baseline = self.backend.evaluate

        def evaluate(trial_dir, proposal):
            result = baseline(trial_dir, proposal)
            number = proposal["trial_number"]
            if number == 2:
                result["row"].update(observed_eligible=False, normalized_rms=1e-9)
            if number == 7:
                result["row"]["normalized_rms"] = 1.0
            return result

        def planner(observations, prior):
            planned_from.append(([row["trial_number"] for row in observations], len(prior)))
            return {"regions": [{"region_id": 1, "budget": 3}], "reason": None, "proposals": [
                {"proposal_source": "local_grid", "region_id": 1,
                 "plane": {"candidate_id": f"grid-{n}", "unit": [n/10, .6, .5], "geometry_status": "ready"}}
                for n in range(5, 8)]}

        def interrupt(transition, proposal):
            if transition == "committed" and proposal["trial_number"] == 5:
                raise KeyboardInterrupt

        self.backend.evaluate = evaluate
        with writer_lock(self.root):
            with self.assertRaises(KeyboardInterrupt):
                run_trials(run, manifest, self.backend, None, batch_proposer=choose,
                           grid_planner=planner, on_transition=interrupt)
            paused = browse_run(run)
            self.assertEqual(paused["checkpoint"]["pending_trials"], [6, 7])
            self.assertEqual(paused["checkpoint"]["stage"], "grid")
            self.assertEqual(paused["grid"]["status"], "interrupted")
            self.assertEqual(paused["grid"]["best_trial_number"], 5)
            digest = sha256(run / "grid_plan.json")
            run_trials(run, manifest, self.backend, None, batch_proposer=choose, grid_planner=planner)
            self.assertEqual(sha256(run / "grid_plan.json"), digest)
        self.assertEqual(proposed, [(1, 2, []), (3, 2, [1])])
        self.assertEqual(planned_from, [([1, 3, 4], 4)])
        final = browse_run(run, strict_artifacts=True)
        self.assertEqual(final["checkpoint"]["completed"], 7)
        self.assertEqual(final["checkpoint"]["sobol_cursor"], 4)
        self.assertEqual(final["grid"]["best_trial_number"], 6)
        self.assertEqual(final["grid"]["bo_best_trial_number"], 4)
        self.assertCountEqual(self.backend.launches, list(range(1, 8)))
        from plane_cut_bayesian_optimization_archive import bundle_original_mesh, open_archive

        with writer_lock(self.root):
            bundle_original_mesh(run)
        downloaded = self.directory / "download" / run.name
        shutil.copytree(run, downloaded)
        viewed = open_archive(downloaded)
        self.assertEqual(viewed["grid"], final["grid"])
        self.assertEqual(viewed["run_dir"], downloaded)

    @unittest.skipUnless(find_spec("emcee"), "MH tests require emcee in the BO environment")
    def test_mh_uses_observed_bo_starts_and_resumes_saved_parallel_evaluations(self):
        import numpy as np

        from plane_cut_bayesian_optimization_archive import bundle_original_mesh, open_archive
        from plane_cut_bayesian_optimization_mh import plan_mh

        options = {"max_attempts": 3, "top_start_points": 1, "parallel_candidates": 2}
        run, manifest, choose, _ = self.batch_fixture(max_attempts=4, batch_size=2, parallel_candidates=1,
                                                      seed=5, mh=options)
        plan = manifest["settings"]
        stop, first_mh_started = Event(), Event()
        starts = []

        class Geometry:
            def from_unit(self, unit):
                return {"candidate_id": f"mh-{tuple(unit)}", "unit": unit, "geometry_status": "ready"}

            def duplicate(self, plane, prior):
                return next((proposal for proposal in prior if plane["unit"] == proposal["plane"]["unit"]), None)

        class GP:
            def posterior(self, points):
                values = np.asarray(points)[:, 0]
                return -.1 - values ** 2, np.zeros(len(values))

        class InterruptedBackend(MockBackend):
            def evaluate(self, trial_dir, proposal):
                number = proposal["trial_number"]
                if number == 5:
                    first_mh_started.set()
                    if not stop.wait(timeout=5):
                        raise AssertionError("MH evaluations did not overlap")
                    raise KeyboardInterrupt
                if number == 6 and not first_mh_started.wait(timeout=5):
                    raise AssertionError("MH evaluations did not overlap")
                result = super().evaluate(trial_dir, proposal)
                if number == 4:
                    result["row"]["observed_eligible"] = False
                return result

        def planner(observations, prior):
            starts.append([row["trial_number"] for row in observations])
            draft = plan_mh(Geometry(), plan, observations, prior, GP(), stop_event=stop)
            self.assertEqual(draft, plan_mh(Geometry(), plan, observations, prior, GP(), stop_event=stop))
            return draft

        def pause(transition, proposal):
            if transition == "committed" and proposal["trial_number"] == 6:
                raise KeyboardInterrupt

        with writer_lock(self.root):
            with self.assertRaises(KeyboardInterrupt):
                run_trials(run, manifest, InterruptedBackend(), None, batch_proposer=choose,
                           mh_planner=planner, stop_event=stop, on_transition=pause)
            paused = browse_run(run, strict_artifacts=True)
            self.assertEqual(paused["checkpoint"]["pending_trials"], [5, 7])
            self.assertEqual(paused["mh"]["start_trial_numbers"], [3])
            self.assertEqual(paused["mh"]["completed"], 1)
            digest = sha256(run / "mh_plan.json")
            run_trials(run, manifest, self.backend, None, batch_proposer=choose, mh_planner=planner)
            self.assertEqual(sha256(run / "mh_plan.json"), digest)
            bundle_original_mesh(run)

        self.assertEqual(starts, [[1, 2, 3]])
        self.assertCountEqual(self.backend.launches, [5, 7])
        final = browse_run(run, strict_artifacts=True)
        self.assertEqual(final["checkpoint"]["reason"], "bo_mh_completed")
        self.assertEqual(final["mh"]["best_trial_number"], 7)
        self.assertEqual(final["checkpoint"]["sobol_cursor"], 4)
        downloaded = self.directory / "download" / run.name
        shutil.copytree(run, downloaded)
        self.assertEqual(open_archive(downloaded)["mh"], final["mh"])

    def test_grid_plan_written_before_start_is_recoverable_and_verified(self):
        run, manifest, choose, _ = self.batch_fixture(max_attempts=2, batch_size=1,
            local_grid={"max_attempts": 1, "parallel_candidates": 1})
        from plane_cut_bayesian_optimization import _publish_batch

        def planner(observations, prior):
            return {"regions": [], "proposals": [{"proposal_source": "local_grid", "plane": {
                "candidate_id": "grid-1", "unit": [.5, .5, .5], "geometry_status": "ready"}}]}

        def interrupt(run_dir, trials, proposals):
            if proposals[0]["stage"] == "grid":
                raise PowerLoss
            return _publish_batch(run_dir, trials, proposals)

        with writer_lock(self.root):
            with patch("plane_cut_bayesian_optimization._publish_batch", side_effect=interrupt):
                with self.assertRaises(PowerLoss):
                    run_trials(run, manifest, self.backend, None, batch_proposer=choose, grid_planner=planner)
            self.assertEqual(browse_run(run)["grid"]["planned"], 1)
            run_trials(run, manifest, self.backend, None, batch_proposer=choose, grid_planner=None)
        self.assertEqual(browse_run(run)["grid"]["completed"], 1)
        path = run / "grid_plan.json"
        atomic_json(path, {**read_json(path), "regions": [{"region_id": 3}]}, replace=True)
        with self.assertRaisesRegex(StateError, "grid plan disagrees"):
            browse_run(run)

    def test_all_failed_keeps_budget_and_history(self):
        def proposer(*args, **kwargs):
            proposal = self.proposer(*args, **kwargs)
            proposal["proposal_source"] = "proposal_exhausted"
            return proposal

        complete = self.resume(proposer=proposer)
        self.assertEqual(self.backend.launches, [])
        self.assertEqual(complete["completed"], 4)
        self.assertEqual(complete["observed_count"], 0)
        self.assertTrue(all(trial["result"]["geometry_status"] == "proposal_exhausted"
                            for trial in browse_run(self.run)["trials"]))

    def test_all_fixed_evaluates_one_plane_across_interruption_and_resume(self):
        from plane_cut_bayesian_optimization_proposals import PlaneGeometry, propose

        run = self.root / ("bo_" + "b" * 32)
        run.mkdir()
        plan = {**self.manifest["settings"], "fixed_parameters": {"phi_deg": 270, "psi_deg": 0, "u": .27},
                "u_bounds": [.05, .4], "max_attempts": 1, "initial_sobol_attempts": 0,
                "min_valid_observations": None, "seed": 11}
        manifest = {**self.manifest, "run_id": run.name, "settings": plan}
        _new_ledger(run, manifest)
        geometry = PlaneGeometry([[-1, -1, -1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]],
                                 [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
                                 {"bbox_center": [0, 0, 0], "epsilon": 1e-9, "L_input": 12 ** .5},
                                 plan["u_bounds"])

        def unexpected(*args, **kwargs):
            self.fail("A single fixed plane requires no Sobol proposal, GP fit or repeat proposal.")

        def interrupt(phase, proposal):
            if phase == "proposed":
                raise PowerLoss

        chooser = partial(propose, plan, geometry, sobol_draw=unexpected, fit_gp=unexpected)
        with writer_lock(self.root):
            with self.assertRaises(PowerLoss):
                run_trials(run, manifest, self.backend, chooser, on_transition=interrupt)
            checkpoint = run_trials(run, manifest, self.backend, unexpected)
        self.assertEqual(checkpoint["reason"], "fixed_parameters_evaluated")
        self.assertEqual(checkpoint["completed"], 1)
        self.assertEqual(checkpoint["observed_count"], 1)
        self.assertEqual(checkpoint["sobol_cursor"], 0)
        self.assertEqual(self.backend.launches, [1])
        snapshot = browse_run(run)
        proposal = snapshot["trials"][0]["proposal"]
        self.assertEqual(proposal["plane"]["raw"], plan["fixed_parameters"])
        self.assertEqual(proposal["plane"]["canonical"], {"phi_deg": 90, "psi_deg": 0, "u": .73})
        self.assertEqual(training_observations(snapshot["trials"], use_raw=True)[0]["unit"],
                         proposal["plane"]["raw_unit"])

    def test_ineligible_candidates_use_the_current_worst_observed_rms(self):
        recorded_training = {}
        evaluate = self.backend.evaluate

        def evaluate_with_failure(trial_dir, proposal):
            evaluated = evaluate(trial_dir, proposal)
            step = proposal["trial_number"]
            measured = {1: 9.0, 3: 0.2, 4: 0.6}
            evaluated["row"].update(observed_eligible=step != 1, normalized_rms=measured[step])
            return evaluated

        def capture(prior, observations, *, trial_number, sobol_cursor):
            recorded_training[trial_number] = observations
            return self.proposer(prior, observations, trial_number=trial_number, sobol_cursor=sobol_cursor)

        self.backend.evaluate = evaluate_with_failure

        def pause_after_first_measurement(transition, proposal):
            if transition == "committed" and proposal["trial_number"] == 3:
                raise PowerLoss

        with self.assertRaises(PowerLoss):
            self.resume(pause_after_first_measurement, proposer=capture)
        complete = self.resume(proposer=capture)
        self.assertEqual(self.backend.launches, [1, 3, 4])
        self.assertEqual(complete["observed_count"], 2)
        self.assertEqual([recorded_training[step] for step in (1, 2, 3)], [[], [], []])

        def targets(observations):
            return [(obs["trial_number"], obs["normalized_rms"], obs["imputed"]) for obs in observations]

        self.assertEqual(targets(recorded_training[4]), [(1, 0.2, True), (2, 0.2, True), (3, 0.2, False)])
        trials = browse_run(self.run)["trials"]
        self.assertEqual(targets(training_observations(trials)),
                         [(1, 0.6, True), (2, 0.6, True), (3, 0.2, False), (4, 0.6, False)])
        self.assertEqual([trial["result"]["normalized_rms"] for trial in trials], [None, None, 0.2, 0.6])

    def test_browse_does_not_mutate_and_refuses_corrupted_marker(self):
        self.resume()
        before = {path: sha256(path) for path in self.run.rglob("*") if path.is_file()}
        self.assertEqual(len(browse_run(self.run)["trials"]), 4)
        self.assertEqual(before, {path: sha256(path) for path in before})
        marker = self.run / "attempts" / "trial_0001" / "RESULT_COMMITTED"
        invalid = {**read_json(marker), "result_sha256": "1" * 64}
        atomic_json(marker, invalid, replace=True)
        with self.assertRaises(StateError):
            browse_run(self.run)
        with self.assertRaises(StateError):
            self.resume()
        self.assertEqual(self.backend.launches, [1, 3, 4])

    def test_competing_writer_is_rejected(self):
        with writer_lock(self.root):
            with self.assertRaises(StateError), writer_lock(self.root):
                self.fail("two writers acquired the root")

    def test_missing_selected_evidence_keeps_table_available_but_stops_resume(self):
        self.resume()
        artifact = self.run / "attempts" / "trial_0001" / "mock_comparison.json"
        artifact.unlink()
        view = browse_run(self.run)
        self.assertEqual(len(view["trials"]), 4)
        self.assertIn(str(artifact), view["trials"][0]["artifact_diagnostics"][0])
        with self.assertRaises(StateError):
            self.resume()

    def test_nonfinite_backend_score_commits_a_diagnostic_row(self):
        evaluate = self.backend.evaluate

        def bad_score(trial_dir, proposal):
            response = evaluate(trial_dir, proposal)
            return {**response, "row": {**response["row"], "normalized_rms": float("nan")}}

        self.backend.evaluate = bad_score
        self.assertEqual(self.resume()["observed_count"], 0)
        result = browse_run(self.run)["trials"][0]["result"]
        self.assertIsNone(result["row"]["normalized_rms"])
        self.assertEqual(result["nonfinite_fields"], ["result.row.normalized_rms"])

    def test_paths_and_isolated_child_environment(self):
        fixtures = self.directory / "mock-grid"
        fixtures.mkdir()
        for filename in ("grid_manifest.json", "binary", "mesh", "cache"):
            (fixtures / filename).write_text(filename, encoding="utf-8")
        hashes = {file: sha256(file) for file in fixtures.iterdir()}
        for path in (fixtures, fixtures / "new", self.directory, self.directory / ".." / "escape"):
            with self.assertRaises(StateError):
                validate_output_root(path, [fixtures])
        (self.root / "redirect").symlink_to(fixtures, target_is_directory=True)
        with self.assertRaises(StateError):
            ensure_inside(self.root, self.root / "redirect" / "cache")
        with self.assertRaises(StateError):
            ensure_inside(self.root, fixtures / "grid_manifest.json")
        with self.assertRaises(StateError):
            ensure_inside(self.root, "relative/escape")
        work = self.run / "runtime"
        env = isolated_environment(work, 2, native=True)
        program = "import json, os, tempfile; print(json.dumps([os.getcwd(), tempfile.gettempdir(), dict(os.environ)]))"
        completed = subprocess.run([sys.executable, "-B", "-s", "-c", program],
                                   cwd=work, env=env, check=True, capture_output=True, text=True)
        cwd, temporary, child = json.loads(completed.stdout)
        self.assertEqual(cwd, str(work))
        self.assertEqual(temporary, str(work / "tmp"))
        self.assertEqual(child["GIT_OPTIONAL_LOCKS"], "0")
        self.assertEqual(child["PYTHONDONTWRITEBYTECODE"], "1")
        for key in ("HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME"):
            self.assertTrue(Path(child[key]).is_relative_to(work))
        self.assertEqual({file: sha256(file) for file in hashes}, hashes)


class ObservationTest(unittest.TestCase):
    def test_only_existing_observed_same_group_rms_is_adopted(self):
        proposal = {"plane": {"candidate_id": "candidate"}}
        row = {**GROUP, "candidate_id": "candidate", "K": 2, "observed_eligible": True,
               "verified_eligible": False, "normalized_rms": RMS, "observed_rank": 1, "forward_rms": 3}
        self.assertEqual(adopt_observation(row, proposal, GROUP, 2), (RMS, None))
        self.assertEqual(adopt_observation(None, proposal, GROUP, 2)[0], None)
        for key, value in (("normalized_rms", float("nan")), ("normalized_rms", None), ("normalized_rms", -1),
                           ("observed_eligible", False), ("evaluation_spec", {}), ("K", 3),
                           ("comparison_group", "different"), ("group_signature", {}), ("candidate_id", "other")):
            changed = {**copy.deepcopy(row), key: value}
            self.assertIsNone(adopt_observation(changed, proposal, GROUP, 2)[0])

    def test_training_omits_uncommitted_and_exhausted_slots_and_repeated_coordinates(self):
        def trial(number, unit, *, source="mock", rms=None, pending=False, raw_unit=None):
            return {"proposal": {"trial_number": number, "proposal_source": source,
                                 "plane": {"candidate_id": f"p{number}", "unit": unit, "raw_unit": raw_unit}},
                    "result": None if pending else {"normalized_rms": rms}}

        x, y, z = [0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.3, 0.3, 0.3]
        ledger = [trial(1, x), trial(2, x, rms=0.0), trial(3, None, raw_unit=y), trial(4, y), trial(5, z,
                   source="proposal_exhausted"), trial(6, z, pending=True)]
        training = training_observations(ledger)
        self.assertEqual([(row["trial_number"], row["normalized_rms"], row["imputed"]) for row in training],
                         [(2, 0.0, False), (3, 0.0, True)])


class SettingsTest(unittest.TestCase):
    def test_settings_freeze_coordinates_and_plan_a_single_evaluation_when_none_are_free(self):
        with tempfile.TemporaryDirectory(prefix="bo-fixed-settings-") as temp:
            base = Path(temp).resolve()
            settings = base / "settings.json"
            atomic_json(base / "campaign.json", {"batch_template": "batch.json"})
            atomic_json(base / "batch.json", {})
            (base / "input.msh").touch()
            fixture = {"campaign_template": "campaign.json", "original_mesh": "input.msh",
                       "evaluation_python": sys.executable, "runtime_python": sys.executable,
                       "cutter_executable": sys.executable, "output_root": "bo"}
            atomic_json(settings, fixture)
            defaults = load_settings(settings)
            self.assertEqual(defaults["fixed_parameters"], {})
            self.assertEqual((defaults["batch_size"], defaults["parallel_candidates"]), (1, 1))

            def resolve(fixed, **overrides):
                atomic_json(settings, {**fixture, "fixed_parameters": fixed, **overrides}, replace=True)
                return load_settings(settings)

            self.assertEqual(resolve({"phi_deg": 360, "psi_deg": 45})["fixed_parameters"],
                             {"phi_deg": 0, "psi_deg": 45})
            self.assertEqual(resolve({"psi_deg": 90})["fixed_parameters"], {"phi_deg": 0, "psi_deg": 90})
            batched = resolve({"u": .5}, batch_size=4, parallel_candidates=2)
            self.assertEqual((batched["batch_size"], batched["parallel_candidates"]), (4, 2))
            for key, value in (("batch_size", 0), ("parallel_candidates", True)):
                with self.assertRaisesRegex(ValueError, key):
                    resolve({}, **{key: value})
            all_fixed = resolve({"psi_deg": 90, "u": .5}, max_attempts=1)
            self.assertEqual(all_fixed["fixed_parameters"], {"phi_deg": 0, "psi_deg": 90, "u": .5})
            self.assertEqual(all_fixed["max_attempts"], 1)
            self.assertEqual(all_fixed["initial_sobol_attempts"], 0)
            self.assertIsNone(all_fixed["min_valid_observations"])
            for value in ({"d_input": 0}, {"psi_deg": -1}, {"phi_deg": 360.1}, {"phi_deg": True},
                          {"u": .96}, {"u": "0.5"}, ["phi_deg"]):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "fixed_parameters"):
                    resolve(value)

    def test_single_fixed_evaluation_runtime_requires_only_numpy(self):
        versions = {"python": [3, 10], "packages": {"numpy": "2"}}
        self.assertEqual(_dependency_errors(versions, require_gp=False), [])
        self.assertEqual(_dependency_errors(versions), ["botorch", "torch", "gpytorch"])

    def test_template_relative_paths_are_resolved_and_missing_runtime_creates_no_root(self):
        with tempfile.TemporaryDirectory(prefix="bo-settings-") as temp:
            base = Path(temp).resolve()
            sub = base / "templates"
            sub.mkdir()
            batch = sub / "batch.json"
            campaign = sub / "campaign.json"
            mesh = base / "mesh.msh"
            batch.write_text("{}", encoding="utf-8")
            mesh.write_text("fixture", encoding="utf-8")
            atomic_json(campaign, {"batch_template": "batch.json", "cutter": {"repair_boundary": False}})
            settings = base / "settings.json"
            fixture = {"campaign_template": "templates/campaign.json", "original_mesh": "mesh.msh",
                       "evaluation_python": sys.executable, "cutter_executable": sys.executable,
                       "runtime_python": "future-environment/bin/python", "output_root": "new-bo"}
            atomic_json(settings, fixture)
            plan = load_settings(settings, allow_missing_runtime=True)
            self.assertEqual(plan["campaign_config"]["batch_template"], str(batch))
            self.assertEqual(plan["campaign_config"]["original_mesh"], str(mesh))
            self.assertFalse(plan["campaign_config"]["cutter"]["repair_boundary"])
            self.assertEqual(plan["campaign_config"]["reuse"]["search_campaigns"], [])
            self.assertEqual(plan["campaign_config"]["execution"]["max_candidates"], 1)
            self.assertGreaterEqual(runtime_metadata(sys.executable)["python"], [3, 10])
            with self.assertRaisesRegex(StateError, "BO Python is unavailable"):
                launch_run(settings)
            self.assertFalse((base / "new-bo").exists())
            atomic_json(settings, {**fixture, "campaign_overrides": {
                "cutter": {"repair_boundary": True, "repair_method": "qem-flip"}}}, replace=True)
            cutter = load_settings(settings, allow_missing_runtime=True)["campaign_config"]["cutter"]
            self.assertTrue(cutter["repair_boundary"])
            self.assertEqual(cutter["repair_method"], "qem-flip")
            atomic_json(settings, {**fixture, "output_root": "../escape"}, replace=True)
            with self.assertRaises(StateError):
                load_settings(settings, allow_missing_runtime=True)


if __name__ == "__main__":
    unittest.main()

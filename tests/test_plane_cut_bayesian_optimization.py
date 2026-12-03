"""Lightweight BO controller and storage tests. No native solver or GP required."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from plane_cut_bayesian_optimization import (
    _new_ledger, adopt_observation, browse_run, launch_run, load_settings, run_trials, runtime_metadata,
    training_observations,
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

"""Experiment boundaries and preservation of the existing comparison contract."""
import csv
import math
from os.path import relpath
from pathlib import Path
from shutil import copyfile
import unittest
from unittest.mock import patch

from cut_configuration_cache import atomic_write_json, file_sha256, read_json
from cut_configuration_comparison import _aggregate, compare_campaign
import plane_cut_grid_search as grid_search
from plane_cut_grid_search_visualization import build_candidate_scene
import test_cut_configuration_batch as fixtures
import test_inverse_design_batch_metrics as metric_fixtures


class GridExperimentTests(unittest.TestCase):
    setUp = fixtures.CampaignTests.setUp

    def settings(self, **overrides):
        template_dir = self.root / "template"
        template_dir.mkdir(exist_ok=True)
        template = dict(self.config)
        template["batch_template"] = relpath(self.config["batch_template"], template_dir.resolve())
        template["batch_overrides"]["fabrication"] = {"enabled": False}
        atomic_write_json(template_dir / "campaign.json", template)
        path = self.root / "grid.json"
        atomic_write_json(path, {
            "schema_version": 1, "original_mesh": relpath(self.config["original_mesh"], self.root.resolve()),
            "campaign_template": "template/campaign.json", "experiment_root": "experiments",
            "grid": {"phi_deg": [0, 360], "psi_deg": [0],
                     "offset": {"mode": "input_length", "values": [-.2, 4]}},
            "campaign_overrides": overrides,
        })
        return path

    def test_plan_and_prepared_part_budget(self):
        path = self.settings(execution={"max_candidates": 2, "max_total_parts": 1})
        with patch.object(grid_search.campaign, "run_process", side_effect=AssertionError("worker ran")):
            plan = grid_search.plan_experiment(path)
        self.assertFalse((self.root / "experiments").exists())
        self.assertEqual(plan["budget"]["raw_grid_points"], 4)
        self.assertEqual(plan["budget"]["alias_grid_points"], 2)
        self.assertTrue(plan["config"]["cutter"]["repair_boundary"])
        self.assertTrue(plan["config"]["batch_config"]["fabrication"]["enabled"])
        self.assertEqual(plan["config"]["batch_template"], self.config["batch_template"])
        experiment = grid_search.prepare_experiment(path)
        self.assertEqual((experiment["accepted"], experiment["rejected"]), (1, 1))
        self.assertTrue(experiment["budget_exceeded"])
        self.assertEqual(experiment["budget"]["actual_total_parts"], 2)
        with self.assertRaisesRegex(ValueError, "part budget exceeded"):
            grid_search.run_experiment(experiment["experiment_dir"])
        path = self.settings(execution={"max_candidates": 1})
        with self.assertRaisesRegex(ValueError, "Candidate budget exceeded"):
            grid_search.plan_experiment(path)

    def test_repair_can_be_disabled_in_settings(self):
        path = self.settings(cutter={"repair_boundary": False})
        prepared = grid_search.prepare_experiment(path)
        accepted = next(row for row in prepared["candidates"] if row["precheck"] == "accepted")
        self.assertEqual(accepted["boundary_repair"]["status"], "disabled")
        path = self.settings(cutter={"repair_boundary": "false"})
        with self.assertRaisesRegex(ValueError, "repair_boundary must be boolean"):
            grid_search.plan_experiment(path)

    def test_repair_method_comes_from_grid_settings(self):
        path = self.settings(cutter={"repair_method": "qem-flip"})
        self.assertEqual(grid_search.plan_experiment(path)["config"]["cutter"]["repair_method"], "qem-flip")
        path = self.settings(cutter={"repair_method": "unknown"})
        with self.assertRaisesRegex(ValueError, "cutter.repair_method"):
            grid_search.plan_experiment(path)

    def test_projection_fraction_is_preserved_in_saved_report_and_csv(self):
        path = self.settings(cutter={"repair_boundary": True, "repair_method": "qem-flip"})
        settings = read_json(path)
        settings["grid"]["offset"] = {"mode": "projection_fraction", "values": [0.4]}
        atomic_write_json(path, settings)
        prepared = grid_search.prepare_experiment(path)
        self.assertEqual(prepared["accepted"], 1)
        experiment = prepared["experiment_dir"]
        run_campaign = grid_search.campaign.run_campaign
        with patch.object(grid_search.campaign, "run_campaign",
                          side_effect=lambda directory, **options: run_campaign(
                              directory, candidate_runner=fixtures.saved_adapter, **options)):
            grid_search.run_experiment(experiment)
        report = grid_search.create_grid_report(experiment)
        row, = report["rows"]
        self.assertEqual(row["display_grid"]["u"], 0.4)
        self.assertEqual(row["observed_rank"], 1)
        with (Path(report["report_dir"]) / "grid_summary.csv").open(newline="") as stream:
            csv_row, = csv.DictReader(stream)
        self.assertEqual(csv_row["u"], "0.4")
        self.assertNotIn("d", csv_row)
        self.assertAlmostEqual(float(csv_row["d_input"]), -0.2)

    def test_report_freezes_adoption_and_keeps_default_comparison(self):
        prepared = grid_search.prepare_experiment(self.settings())
        experiment, campaign_dir = prepared["experiment_dir"], Path(prepared["campaign_dir"])
        run_campaign = grid_search.campaign.run_campaign
        with patch.object(grid_search.campaign, "run_campaign",
                          side_effect=lambda directory, **options: run_campaign(
                              directory, candidate_runner=fixtures.saved_adapter, **options)):
            grid_search.run_experiment(experiment)
        default = compare_campaign(campaign_dir, campaign_dir / "reports" / "legacy")
        with patch("cut_configuration_comparison.materialize_candidate_view", side_effect=AssertionError("bundle")), \
             patch("cut_configuration_comparison._common_previews", side_effect=AssertionError("preview")):
            report = grid_search.create_grid_report(experiment)
        report_dir = Path(report["report_dir"])
        self.assertFalse((report_dir / "comparison/candidate_views").exists())
        self.assertTrue(all(Path(row["view_dir"]).is_dir() for row in default["candidates"]))
        self.assertTrue(all((Path(default["report_dir"]) / "plots" / f"preview_{row['candidate_id']}.png").is_file()
                            for row in default["candidates"]))
        by_id = {row["candidate_id"]: row for row in default["candidates"]}
        for row in report["rows"]:
            for key in ("normalized_rms", "observed_eligible", "verified_eligible", "observed_rank",
                        "verified_rank", "coverage_input", "comparison_group"):
                self.assertEqual(row[key], by_id[row["candidate_id"]][key])
        valid = next(row for row in report["rows"] if row["observed_eligible"])
        self.assertFalse(valid["fabrication_complete"])
        self.assertEqual(len(valid["part_references"]), 2)
        self.assertEqual(valid["comparison_target_source"], "unrepaired_reference_cut")
        for part in valid["part_references"]:
            self.assertNotEqual(part["reference_target_path"], part["input_target_path"])
            self.assertEqual(file_sha256(part["reference_target_path"]), part["reference_target_sha256"])
        report_hash = file_sha256(report_dir / "grid_report.json")
        base = campaign_dir / "campaign_manifest.json"
        manifest = read_json(base)
        state = manifest["candidate_states"][valid["candidate_id"]]
        state["selected_parts"].clear()
        atomic_write_json(base, manifest)
        atomic_write_json(Path(state["candidate_dir"]) / "candidate_result.json", state)
        with patch.object(grid_search, "compare_campaign", side_effect=AssertionError("evaluation ran")):
            reopened = grid_search.load_grid_report(experiment, report_dir / "grid_report.json")
        self.assertEqual(reopened["rows"], report["rows"])
        self.assertEqual(file_sha256(report_dir / "grid_report.json"), report_hash)
        # Removing an adopted geometry reference does not change the stored rank or switch attempts.
        missing = valid["part_references"][0]
        Path(missing["shape_path"]).unlink()
        reopened = grid_search.load_grid_report(experiment, report_dir)
        row = next(row for row in reopened["rows"] if row["candidate_id"] == valid["candidate_id"])
        self.assertEqual(row["observed_rank"], valid["observed_rank"])
        self.assertEqual(row["reference_diagnostics"][0]["part_id"], missing["part_id"])
        payload = report_dir / "comparison/comparison.json"
        payload.write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed committed file"):
            grid_search.load_grid_report(experiment, report_dir)

    def test_read_only_view_of_moved_experiment_uses_local_geometry(self):
        original_mesh = self.root / "original.msh"
        copyfile(self.config["original_mesh"], original_mesh)
        self.config["original_mesh"] = str(original_mesh)
        prepared = grid_search.prepare_experiment(self.settings())
        experiment = Path(prepared["experiment_dir"])
        run_campaign = grid_search.campaign.run_campaign
        with patch.object(grid_search.campaign, "run_campaign",
                          side_effect=lambda directory, **options: run_campaign(
                              directory, candidate_runner=fixtures.saved_adapter, **options)):
            grid_search.run_experiment(experiment)
        report = grid_search.create_grid_report(experiment)
        ranked = next(row for row in report["rows"] if row["observed_eligible"])
        destination = self.root / "download"
        destination.mkdir()
        local_experiment = experiment.rename(destination / experiment.name)
        local_mesh = original_mesh.rename(destination / original_mesh.name)
        local_report = local_experiment / "reports" / report["report_id"]
        report_json = local_report / "grid_report.json"
        report_hash = file_sha256(report_json)
        with self.assertRaisesRegex(ValueError, "commit records disagree"):
            grid_search.load_grid_report(local_experiment, local_report)

        reopened = grid_search.load_grid_report(
            local_experiment, report["report_id"], allow_relocation=True, original_mesh=local_mesh)
        row = next(row for row in reopened["rows"] if row["candidate_id"] == ranked["candidate_id"])
        self.assertEqual(row["observed_rank"], ranked["observed_rank"])
        self.assertEqual(row["reference_diagnostics"], [])
        for part, saved in zip(row["part_references"], ranked["part_references"]):
            relative = Path(saved["shape_path"]).relative_to(experiment)
            self.assertEqual(Path(part["shape_path"]), (local_experiment / relative).resolve())
        scene = build_candidate_scene(reopened, row["candidate_id"])
        self.assertCountEqual(scene["loadable_ids"], row["expected_ids"])
        self.assertTrue(scene["original_target"]["verified"])
        self.assertEqual(file_sha256(report_json), report_hash)
        self.assertEqual(read_json(report_json)["experiment_dir"], str(experiment))

        (local_report / "grid_summary.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "Grid summary differs"):
            grid_search.load_grid_report(local_experiment, local_report, allow_relocation=True)

    def test_resume_checks_frozen_settings_and_computational_environment(self):
        prepared = grid_search.prepare_experiment(self.settings())
        experiment = prepared["experiment_dir"]
        with patch("cut_configuration_batch.collect_environment", return_value={"fingerprint": "changed"}):
            with self.assertRaisesRegex(ValueError, "environment changed"):
                grid_search.resume_experiment(experiment)
        frozen = Path(prepared["campaign_dir"]) / "campaign_config.json"
        config = read_json(frozen)
        config["execution"]["threads"] = 2
        atomic_write_json(frozen, config)
        with self.assertRaisesRegex(ValueError, "changed committed file"):
            grid_search.resume_experiment(experiment)

    def test_normalized_symmetric_rms_uses_both_source_area_weights(self):
        result = metric_fixtures.AggregationTests.result
        parts = [result("a", 1, 2, reverse_area=3, reverse_error=2),
                 result("b", 3, 4, reverse_area=1, reverse_error=6)]
        for part, area in zip(parts, (3, 1)):
            part["expected_area_design"] = area
        combined = _aggregate(parts, "metrics", "mm")
        forward, reverse = combined["forward_rms"], combined["reverse_rms"]
        self.assertAlmostEqual(forward ** 2, 13)
        self.assertAlmostEqual(reverse ** 2, 12)
        self.assertAlmostEqual(math.hypot(forward, reverse) / math.sqrt(2) / 10, math.sqrt(12.5) / 10)


if __name__ == "__main__":
    unittest.main()

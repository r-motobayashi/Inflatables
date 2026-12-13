"""Saved-result presentation fixtures. No cutter, inverse design or BoTorch."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import signal
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np

from cut_configuration_cache import file_sha256
from plane_cut_grid_search import _part_reference
from plane_cut_grid_search_export import REQUIRED_SVGS
import plane_cut_bayesian_optimization_display as display
import test_plane_cut_grid_search_export as svg_fixture


def trial(index, rms=None, *, verified=False, failed=False, pending=False):
    coords = {"phi_deg": 20 * index, "psi_deg": 30, "u": .5}
    unit = [index / 18, 1 / 3, .5]
    proposal = {
        "trial_number": index,
        "plane": {"canonical": coords, "raw": coords.copy(), "unit": unit, "raw_unit": unit.copy(),
                  "effective_d": 0., "candidate_id": f"cut_{index}"},
    }
    row = {"normalized_rms": rms, "observed_eligible": not failed, "verified_eligible": verified}
    return {"proposal": proposal, "result": None if pending else {
        "normalized_rms": None if failed else rms, "row": row,
    }}


class HistoryDisplayTests(unittest.TestCase):
    def test_batch_rows_distinguish_running_queued_and_out_of_order_results(self):
        saved = {"checkpoint": {"status": "running", "running_trials": [1]},
                 "manifest": {"settings": {"batch_size": 3, "parallel_candidates": 2}}, "run_dir": "/run",
                 "trials": [trial(1, pending=True), trial(2, .2), trial(3, pending=True)]}
        for index, entry in enumerate(saved["trials"], 1):
            entry["proposal"].update(batch_number=1, batch_position=index, batch_size=3)
        rows = display.trial_rows(saved)
        self.assertEqual([row["batch_position"] for row in rows], [1, 2, 3])
        self.assertEqual([row["state"] for row in rows], ["running", "finished", "queued"])
        self.assertEqual([row["trial_number"] for row in display.best_so_far(rows)], [2])
        self.assertEqual(display.comparison_ledger(saved)["declaration"]["algorithm"], "scrambled Sobol, SingleTaskGP, qLogEI")
        saved["checkpoint"]["status"] = "interrupted"
        self.assertEqual([row["state"] for row in display.trial_rows(saved)], ["interrupted", "finished", "interrupted"])

    def test_steps_keep_initial_missing_and_ignore_partial_and_pending(self):
        saved = {"trials": [trial(1, .1, failed=True), trial(2, .2), trial(3, .01, failed=True),
                            trial(4, .12, verified=True), trial(5, pending=True)]}
        rows = display.trial_rows(saved)
        self.assertEqual([row["normalized_rms"] for row in rows], [None, .2, None, .12, None])
        self.assertFalse(rows[1]["verified"])
        self.assertTrue(rows[3]["verified"])
        self.assertIsNone(rows[1]["fabrication_complete"])
        self.assertEqual([item["best_rms"] for item in display.best_so_far(rows)], [None, .2, .2, .12])
        figure = display._scatter_figure(rows, through_step=3)
        self.assertEqual(figure.layout.coloraxis.cmin, .12)
        self.assertEqual(figure.layout.coloraxis.cmax, .2)
        self.assertEqual(sum(len(trace.x) for trace in figure.data), 3)

    def test_all_failures_render_and_show_missing_gp_reason(self):
        saved = {"trials": [trial(1, failed=True), trial(2, failed=True)]}
        rows = display.trial_rows(saved)
        self.assertTrue(all(step["failed"] for step in display.best_so_far(rows)))
        plotted = display.plots_page(saved, through_step=2)
        self.assertIn("保存されたGP予測がありません", plotted["page"])
        self.assertTrue("Plotly.newPlot" in plotted["page"])

    def test_training_rms_leaves_observed_history_and_old_runs_intact(self):
        saved = {"manifest": {"training_policy": "worst_observed_rms"},
                 "trials": [trial(1, .1, failed=True), trial(2, .2), trial(3, .35), trial(4, pending=True)]}
        failed_only = display.trial_rows({**saved, "trials": saved["trials"][:1]})
        self.assertIsNone(failed_only[0]["gp_training_rms"])
        earlier = display.trial_rows({**saved, "trials": saved["trials"][:2]})
        self.assertEqual(earlier[0]["gp_training_rms"], .2)
        rows = display.trial_rows(saved)
        self.assertEqual([row["gp_training_rms"] for row in rows], [.35, .2, .35, None])
        self.assertEqual([row["gp_training_imputed"] for row in rows], [True, False, False, None])
        self.assertEqual([item["best_rms"] for item in display.best_so_far(rows)], [None, .2, .2])
        self.assertIsNone(rows[0]["normalized_rms"])
        self.assertFalse(rows[0]["observed"])
        historical = display.trial_rows({**saved, "manifest": {}})
        self.assertNotIn("gp_training_rms", historical[0])

    def test_prediction_values_pass_through_in_rms_scale(self):
        saved = {"trials": [trial(1, .2), trial(2, pending=True)]}
        proposal = saved["trials"][1]["proposal"]
        proposal["model"] = {"training_observations": [{"trial_number": 1}]}
        section = {
            "x_name": "phi_deg", "y_name": "psi_deg", "fixed_name": "u",
            "fixed_normalized": .5, "fixed_value": .4,
            "x_values": [0, 360], "y_values": [0, 90],
            "mean_rms": [[.1, .2], [.2, .3]], "std_rms": [[.02, .01], [.02, .03]],
        }
        proposal["predictions"] = {"fit_through_trial": 1, "observation_count": 1,
                                   "model_ref": "fixture", "sections": [section]}
        figure, note = display._prediction_figure(saved, 1, None, ("phi_deg", "psi_deg"), .5)
        means, deviations = [trace.z for trace in figure.data if trace.type == "heatmap"]
        self.assertEqual(means[0], [.1, .2])
        self.assertEqual(deviations[0], [.02, .01])
        self.assertIn("投影", next(trace.name for trace in figure.data if trace.type == "scatter"))
        self.assertIn("学習観測 1 件", note)
        self.assertIn("LogEIは保存情報から復元できません", note)

    def test_log_ei_surface_stays_finite_in_both_negative_tail_branches(self):
        section = {"x_values": [0, 1], "y_values": [0, 1], "mean_rms": [[0, 0], [38, 1]],
                   "std_rms": [[1, 0], [1, 0]]}
        acquisition = {"type": "LogExpectedImprovement", "q": 1, "maximize": True, "best_f": 0.0}
        zero_improvement = -math.log(2 * math.pi) / 2
        values = display._log_ei_surface(section, acquisition)
        np.testing.assert_allclose(values, [[zero_improvement, zero_improvement + math.log(1e-6)],
                                             [-730.196183402114, -5e11 + zero_improvement + 3 * math.log(1e-6)]],
                                   atol=1e-10, rtol=1e-14)

    def test_prediction_markers_use_saved_fit_values_and_unit_positions(self):
        from plotly.graph_objects import Heatmap

        saved = {"manifest": {"training_policy": "worst_observed_rms", "settings": {"u_bounds": [.05, .95]}},
                 "trials": [trial(1, .01, failed=True), trial(2, .2), trial(3, .4)]}
        saved["trials"][0]["proposal"]["plane"].update(canonical=None, unit=None, raw_unit=[.1, .2, .5])
        proposal = saved["trials"][2]["proposal"]
        proposal["model"] = {"training_observations": [
            {"trial_number": 1, "unit": [.1, .2, .5], "normalized_rms": .2, "imputed": True},
            {"trial_number": 2, "unit": [.2, .3, .5], "normalized_rms": .2, "imputed": False},
        ], "log_ei": {"type": "LogExpectedImprovement", "q": 1, "maximize": True, "best_f": -.2}}
        proposal["predictions"] = {
            "fit_through_trial": 2, "observation_count": 2, "observed_count": 1, "imputed_count": 1,
            "model_ref": "fixture", "sections": [{
                "x_name": "phi_deg", "y_name": "psi_deg", "fixed_name": "u",
                "fixed_normalized": .5, "fixed_value": .5,
                "x_values": [0, 360], "y_values": [0, 90],
                "mean_rms": [[.1, .2], [.2, .3]], "std_rms": [[.02, .01], [.02, .03]],
            }],
        }
        self.assertEqual(display.trial_rows(saved)[0]["gp_training_rms"], .4)
        figure, note = display._prediction_figure(saved, 3, 3, ("phi_deg", "psi_deg"), .5)
        maps = [trace for trace in figure.data if trace.type == "heatmap"]
        self.assertEqual(len(maps), 3)
        jet = Heatmap(colorscale="Jet").colorscale
        for trace in maps:
            self.assertEqual(trace.colorscale, jet)
            self.assertIsNone(trace.coloraxis)
        self.assertAlmostEqual(maps[2].z[0][1], math.log(.01) - math.log(2 * math.pi) / 2)
        self.assertGreater(figure.layout.height, 475)
        observed = next(trace for trace in figure.data if trace.type == "scatter" and "観測RMS" in trace.name)
        imputed = next(trace for trace in figure.data if trace.type == "scatter" and "補完RMS" in trace.name)
        self.assertNotEqual(imputed.marker.symbol, observed.marker.symbol)
        self.assertEqual((imputed.x[0], imputed.y[0]), (36, 18))
        self.assertIn("補完RMS 0.2", imputed.text[0])
        self.assertIn("学習観測 1 件、補完した学習点 1 件", note)


class FixedParameterDisplayTests(unittest.TestCase):
    def test_trial_rows_display_fixed_domain_angles_and_skip_gp_for_one_plane(self):
        saved = {"manifest": {"training_policy": "worst_observed_rms",
                              "settings": {"fixed_parameters": {"phi_deg": 250., "psi_deg": 0., "u": .24}}},
                 "trials": [trial(1, .2)]}
        saved["trials"][0]["proposal"]["plane"].update(
            raw={"phi_deg": 250., "psi_deg": 0., "u": .24},
            canonical={"phi_deg": 70., "psi_deg": 0., "u": .76},
        )
        row = display.trial_rows(saved)[0]
        self.assertEqual((row["phi_deg"], row["psi_deg"], row["u"]), (250., 0., .24))
        self.assertNotIn("gp_training_rms", row)
        figure, note = display._prediction_figure(saved, 1, None, (), None)
        self.assertIsNone(figure)
        self.assertIn("1回評価", note)
        legacy = display.trial_rows({**saved, "manifest": {}})[0]
        self.assertEqual((legacy["phi_deg"], legacy["u"]), (70., .76))

    def test_two_free_axes_use_saved_physical_fixed_position(self):
        parameters = {"psi_deg": 36.9}
        saved = {"manifest": {"settings": {"u_bounds": [.05, .95], "fixed_parameters": parameters}},
                 "trials": [trial(1, .2), trial(2, pending=True)]}
        proposal = saved["trials"][1]["proposal"]
        proposal["predictions"] = {
            "fit_through_trial": 1, "observation_count": 1, "model_ref": "fixture",
            "fixed_parameters": parameters, "sections": [{
                "x_name": "phi_deg", "y_name": "u", "fixed_name": "psi_deg",
                "fixed_normalized": .41, "fixed_value": 36.9,
                "x_values": [0, 360], "y_values": [.05, .95],
                "mean_rms": [[.1, .2], [.2, .3]], "std_rms": [[.02, .01], [.02, .03]],
            }],
        }
        figure, _ = display._prediction_figure(saved, 1, None, ("phi_deg", "psi_deg"), .5)
        self.assertIn("ψ = 36.9°", figure.layout.title.text)
        heatmap = next(trace for trace in figure.data if trace.type == "heatmap")
        self.assertEqual((heatmap.x, heatmap.y), ((0, 360), (.05, .95)))

    def test_one_free_axis_draws_curves_and_places_observations_in_search_coordinates(self):
        parameters = {"psi_deg": 0, "u": .75}
        saved = {"manifest": {"settings": {"u_bounds": [.05, .95], "fixed_parameters": parameters}},
                 "trials": [trial(1, .2), trial(2, pending=True)]}
        proposal = saved["trials"][1]["proposal"]
        proposal["model"] = {
            "training_observations": [{"trial_number": 1, "unit": [.75, 0, 7 / 9], "normalized_rms": .2}],
            "log_ei": {"type": "LogExpectedImprovement", "q": 1, "maximize": True, "best_f": -.2},
        }
        proposal["predictions"] = {
            "fit_through_trial": 1, "observation_count": 1, "model_ref": "fixture",
            "fixed_parameters": parameters, "sections": [], "curve": {
                "x_name": "phi_deg", "x_values": [0, 180, 360], "fixed_parameters": parameters,
                "mean_rms": [.1, .2, .3], "std_rms": [.02, .01, .03],
            },
        }
        figure, note = display._prediction_figure(saved, 1, None, ("phi_deg",), None)
        self.assertIn("u = 0.75", figure.layout.title.text)
        curves = [trace for trace in figure.data if trace.mode == "lines"]
        self.assertEqual(len(curves), 3)
        self.assertEqual(curves[0].y, (.1, .2, .3))
        self.assertEqual(curves[1].y, (.02, .01, .03))
        self.assertAlmostEqual(curves[2].y[1], math.log(.01) - math.log(2 * math.pi) / 2)
        markers = next(trace for trace in figure.data if trace.mode == "markers")
        self.assertEqual((markers.x, markers.y), ((270.,), (.2,)))
        self.assertNotIn("復元できません", note)


class ComparisonDisplayTests(unittest.TestCase):
    def test_conditions_costs_and_incomplete_grid_history(self):
        rows = display.trial_rows({"trials": [trial(1, .2), trial(2, failed=True)]})
        conditions = dict.fromkeys(display._COMPARISON_KEYS, "frozen-condition")
        bo = {"method": "BO", "conditions": conditions, "declaration": {"budget": 2, "seed": 123}, "trials": rows}
        random = {**copy.deepcopy(bo), "method": "Random"}
        self.assertTrue(display.compare_ledgers(bo, random, budget=2)["comparable"])
        random["conditions"]["domain"] = "different-box"
        mismatch = display.compare_ledgers(bo, random, budget=2)
        self.assertFalse(mismatch["comparable"])
        self.assertEqual(mismatch["differences"][0]["条件"], "domain")
        self.assertIsNone(mismatch["summaries"][0]["成立した起動・再利用"]["part_launches"])
        grid = {**bo, "method": "Grid", "trials": None}
        reference = display.compare_ledgers(bo, grid, budget=2)
        self.assertEqual(list(reference["history"]), ["BO"])
        self.assertFalse(reference["complete_history"])

    def test_fixed_domain_is_distinct_and_empty_map_preserves_legacy_domain(self):
        settings = {"u_bounds": [.05, .95]}
        saved = {"manifest": {"settings": settings}}
        legacy = display._resolved_comparison_conditions(saved)["domain"]
        settings["fixed_parameters"] = {}
        self.assertEqual(display._resolved_comparison_conditions(saved)["domain"], legacy)
        settings["fixed_parameters"] = {"phi_deg": 45}
        constrained = display._resolved_comparison_conditions(saved)["domain"]
        self.assertEqual(constrained, {**legacy, "fixed_parameters": {"phi_deg": 45}})


class NotebookControlTests(unittest.TestCase):
    def test_archive_mode_has_only_saved_actions_and_keeps_selected_paths(self):
        archives = ModuleType("plane_cut_bayesian_optimization_archive")
        archives.open_archive = Mock(return_value={
            "checkpoint": {}, "run_dir": Path("/download/bo_job"), "manifest": {"settings": {}},
            "trials": [trial(1, .4), trial(2, .2)],
        })
        with patch.dict(sys.modules, {archives.__name__: archives}), patch.object(
            display, "isolated_archive_display", return_value={}
        ) as render:
            controls = display.archive_notebook_controls("/download/bo_job", original_mesh="/mesh/original.msh")
            self.addCleanup(controls.close)
            children = controls.children
            buttons = [widget.description for top in children for widget in getattr(top, "children", (top,))
                       if getattr(widget, "description", None)]
            for label in ("Setup / Preview", "Run", "Resume"):
                self.assertNotIn(label, buttons)
            self.assertIn("製作用SVGの状態", buttons)
            children[2].click()
            archives.open_archive.assert_called_once_with("/download/bo_job", original_mesh="/mesh/original.msh")
            children[1].value = "/other.msh"
            plot = next(widget for widget in children if getattr(widget, "description", None) == "履歴・断面を表示")
            plot.click()
            self.assertEqual(render.call_args.args, (Path("/download/bo_job"), "plots"))
            self.assertEqual(render.call_args.kwargs["original_mesh"], "/mesh/original.msh")

    def test_archive_worker_uses_local_python_and_temp_directory(self):
        with patch.object(display, "_display_worker", return_value={}) as worker:
            display.isolated_archive_display("/download/bo_job", "plots", original_mesh="/source.msh", through_step=1)
        interpreter, args, scratch_parent, threads = worker.call_args.args
        self.assertEqual(interpreter, sys.executable)
        self.assertEqual(args[:3], ["--archive", "plots", "/download/bo_job"])
        self.assertEqual(json.loads(args[3]), {"original_mesh": "/source.msh", "options": {"through_step": 1}})
        self.assertEqual(scratch_parent, Path("/tmp").resolve())
        self.assertEqual(threads, 1)

    def test_browse_menus_follow_fixed_axes_and_restore_legacy_options(self):
        import ipywidgets as widgets

        cases = (
            ({"psi_deg": 36.9}, ("phi_deg", "u"), "GP断面", "ψ = 36.9°"),
            ({"phi_deg": 45, "u": .4}, ("psi_deg",), "GP曲線", "φ = 45° · u = 0.4"),
            ({"phi_deg": 45, "psi_deg": 36.9, "u": .4}, (), "GP断面", "φ = 45° · ψ = 36.9° · u = 0.4"),
            ({}, ("phi_deg", "psi_deg"), "GP断面", ""),
        )
        runs = [{"checkpoint": {}, "run_dir": "/bo/bo_example",
                 "manifest": {"settings": {"fixed_parameters": parameters, "prediction_slices": [.25, .5, .75]}},
                 "trials": [trial(1, .2)]} for parameters, *_ in cases]
        del runs[-1]["manifest"]["settings"]["fixed_parameters"]
        with patch("plane_cut_bayesian_optimization.browse_run", side_effect=runs), patch.object(
            display, "isolated_display", return_value={}
        ) as render:
            controls = display.notebook_controls("/settings.json")
            self.addCleanup(controls.close)
            controls.children[1].value = "/bo/bo_example"
            browse = controls.children[2].children[3]
            plot_controls = next(widget for widget in controls.children if isinstance(widget, widgets.HBox)
                                 and any(getattr(child, "description", None) == "GPのfit" for child in widget.children))
            _, fit, section, fixed = plot_controls.children
            plot = next(widget for widget in controls.children if getattr(widget, "description", None) == "履歴・断面を表示")
            for parameters, expected_axes, label, expected_position in cases:
                with self.subTest(parameters=parameters):
                    browse.click()
                    self.assertEqual((section.value, section.description), (expected_axes, label))
                    self.assertEqual(section.disabled, bool(parameters))
                    self.assertEqual(fixed.disabled, bool(parameters))
                    self.assertEqual(fit.disabled, not expected_axes)
                    if expected_position:
                        self.assertEqual(fixed.options, ((expected_position, None),))
                    else:
                        self.assertEqual(len(section.options), 3)
                        self.assertEqual(fixed.value, .5)
                    plot.click()
                    self.assertEqual(render.call_args.kwargs["axes"], expected_axes)

    def test_browse_sorts_by_observed_rms_and_keeps_selected_trial(self):
        import ipywidgets as widgets

        saved = {"checkpoint": {}, "manifest": {"training_policy": "worst_observed_rms"},
                 "trials": [trial(1, .3), trial(2, .01, failed=True), trial(3, .2),
                            trial(4, .2, verified=True), trial(5, pending=True)]}
        with patch("plane_cut_bayesian_optimization.browse_run", return_value=saved) as browse:
            controls = display.notebook_controls("/settings.json")
            self.addCleanup(controls.close)
            children = controls.children
            children[1].value = "/bo/bo_example"
            sort = next(widget for widget in children if isinstance(widget, widgets.Dropdown))
            table = next(widget for widget in children if isinstance(widget, widgets.HTML))
            selector = next(child for widget in children if isinstance(widget, widgets.HBox)
                            for child in widget.children if getattr(child, "description", None) == "試行・候補")
            self.assertTrue(sort.disabled)
            children[2].children[3].click()
            self.assertFalse(sort.disabled)
            selector.value = 4

            def assert_order(expected):
                self.assertEqual([value for _, value in selector.options][1:], expected)
                positions = [table.value.index(f">cut_{number}</td>") for number in expected]
                self.assertEqual(positions, sorted(positions))
                self.assertEqual(selector.value, 4)

            sort.value = "accuracy"
            assert_order([3, 4, 1, 2, 5])
            self.assertIn("精度順位", table.value)
            self.assertIn("overflow-x:auto", table.value)
            self.assertIn("tabindex='0'", table.value)
            sort.value = "trial"
            assert_order([1, 2, 3, 4, 5])
            browse.assert_called_once_with("/bo/bo_example")

    def test_missing_runtime_keeps_run_and_resume_inactive(self):
        plan = {"settings": {"original_mesh": "/mesh", "output_root": "/bo", "max_attempts": 20,
                             "initial_sobol_attempts": 8, "min_valid_observations": 5,
                             "target_part_count": 2, "runtime_python": "/missing", "evaluation_python": "/python"},
                "runtime": None, "resolved": {}, "dependency_errors": ["BO Python path does not exist"]}
        with patch("plane_cut_bayesian_optimization.preview", return_value=plan), patch(
            "plane_cut_bayesian_optimization.launch_run"
        ) as launch:
            controls = display.notebook_controls("/settings.json")
            self.addCleanup(controls.close)
            run_path, buttons = controls.children[1:3]
            run_path.value = "/bo/bo_example"
            setup, run, resume, *_ = buttons.children
            setup.click()
            run.click()
            resume.click()
            launch.assert_not_called()

    def test_stop_signals_only_the_active_notebook_process_once(self):
        plan = {"settings": {"original_mesh": "/mesh", "output_root": "/bo", "max_attempts": 20,
                             "initial_sobol_attempts": 8, "min_valid_observations": 5, "batch_size": 4,
                             "parallel_candidates": 2, "target_part_count": 2,
                             "runtime_python": "/python", "evaluation_python": "/python"},
                "runtime": None, "resolved": {}, "dependency_errors": []}
        process = Mock()
        process.poll.return_value = None
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        run_dir = Path(scratch.name) / "bo_example"
        run_dir.mkdir()
        launched = {"process": process, "run_dir": run_dir}
        with patch("plane_cut_bayesian_optimization.preview", return_value=plan), patch(
            "plane_cut_bayesian_optimization.launch_run", return_value=launched
        ) as launch:
            controls = display.notebook_controls("/settings.json")
            self.addCleanup(controls.close)
            setup, run, resume, _, stop = controls.children[2].children
            stop.click()
            process.send_signal.assert_not_called()
            setup.click()
            run.click()
            stop.click()
            process.send_signal.assert_not_called()
            (run_dir / "RUN_COMMITTED").touch()
            stop.click()
            stop.click()
            process.send_signal.assert_called_once_with(signal.SIGINT)
            resume.click()
            launch.assert_called_once_with("/settings.json", run_dir=None)


class SelectedArtifactsTests(unittest.TestCase):
    def setUp(self):
        self.fixture = svg_fixture.FabricationExportTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.negative = self.fixture.add_part("negative", 0)
        self.positive = self.fixture.add_part("positive", 0, optional=True)
        self.saved = {
            "run_dir": self.fixture.root,
            "manifest": {"run_id": "bo_test", "inspection": {"input_manifest": {}}},
            "trials": [trial(1, failed=True), trial(2, failed=True)],
        }
        self.saved["trials"][0]["result"].update(references={}, row=self.fixture.freeze())

    def test_explicit_export_publishes_only_selected_frozen_svg_files(self):
        value = display.export_selected(self.saved, trial_number=1)
        self.assertIsNotNone(value["path"])
        with ZipFile(value["path"]) as archive:
            manifest = json.loads(archive.read("cut_parameters.json"))
            self.assertEqual(manifest["bo_trial_number"], 1)
            self.assertEqual(manifest["candidate_id"], self.fixture.cid)
            self.assertEqual(len(archive.namelist()), 8)
        self.assertEqual(len(list((self.fixture.root / "exports").rglob("*.zip"))), 1)

    def test_archive_export_targets_only_sibling_and_forwards_relocation(self):
        saved = {**self.saved, "recorded_run_dir": Path("/miyabi/bo_source")}
        sibling = self.fixture.root.with_name(f"{self.fixture.root.name}_exports")
        with patch("plane_cut_grid_search_export.export_fabrication_zip", return_value={}) as export:
            display.export_selected(saved, trial_number=1)
        self.assertEqual(export.call_args.kwargs["output_root"], sibling)
        self.assertEqual(export.call_args.kwargs["source_relocation"], (saved["recorded_run_dir"], self.fixture.root))
        self.assertFalse(sibling.exists())
        with self.assertRaisesRegex(ValueError, "専用フォルダ"):
            display.export_selected(saved, trial_number=1, output_root=self.fixture.root / "exports")
        sibling.symlink_to(self.fixture.root, target_is_directory=True)
        try:
            with self.assertRaisesRegex(RuntimeError, "Symbolic link"):
                display.export_selected(saved, trial_number=1)
        finally:
            sibling.unlink()

    def test_export_detects_missing_mutated_and_outside_sources(self):
        path = self.positive / "fabrication" / REQUIRED_SVGS[0]
        path.write_bytes(svg_fixture.SVG + b"\n")
        self.assertIsNone(display.export_selected(self.saved, trial_number=1)["path"])
        path.unlink()
        self.assertIsNone(display.export_selected(self.saved, trial_number=1)["path"])
        frozen = self.saved["trials"][0]["result"]["row"]["fabrication_parts"][0]
        frozen["files"][0]["source_file"] = str(self.fixture.root.parent / "outside.svg")
        with self.assertRaisesRegex(RuntimeError, "escapes BO output"):
            display.export_selected(self.saved, trial_number=1)
        self.assertFalse((self.fixture.root / "exports").exists())

    def test_viewer_from_part_reference_contract_and_missing_diagnosis(self):
        root = self.fixture.root
        report = root / "report"
        report.mkdir()
        mesh = root / "source.msh"
        mesh.write_text("\n".join((
            "$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes", "3", "1 0 0 0", "2 0 1 0",
            "3 0 0 1", "$EndNodes", "$Elements", "1", "1 2 0 1 2 3", "$EndElements", "",
        )), encoding="utf-8")
        result = self.saved["trials"][0]["result"]
        row = result["row"]
        row["parts_manifest_path"] = str(report / "parts.json")
        result["references"]["report_dir"] = str(report)
        manifest = self.saved["manifest"]["inspection"]["input_manifest"]
        manifest.update(original_mesh=str(mesh), mesh_sha256=file_sha256(mesh))
        for part in row["parts"]:
            selection = self.fixture.selections[part["part_id"]]
            source = Path(selection["source_dir"])
            part.update(geometry="final_valid", evaluation="valid")
            manifest["common_transform"] = json.loads((source / "input_info.json").read_text())["common_transform"]
            path = source / "final_surface.npz"
            with np.load(path, allow_pickle=False) as archive:
                vertices, faces = archive["vertices"], archive["faces"]
            border = np.array([.05, .0, .0])
            if part["part_id"] == "negative_0":
                # Verify on-demand membrane scene preparation with a valid saved pair.
                np.savez(path, vertices=vertices, faces=faces, upper_vertices=vertices + border,
                         lower_vertices=vertices - border)
                from cut_configuration_cache import commit_artifact
                from plane_cut_grid_search_export import PAYLOAD_FILES
                marker = source / "COMMITTED.json"
                artifact_manifest = source / "artifact_manifest.json"
                stored = json.loads(artifact_manifest.read_text())
                marker.unlink()
                artifact_manifest.unlink()
                commit_artifact(source, layer="design", key=selection["design_key"],
                                paths=PAYLOAD_FILES.values(), metadata=stored["metadata"])
                part["hashes"]["final_surface"] = file_sha256(path)
        row["part_references"] = [
            _part_reference(row, part, self.fixture.selections[part["part_id"]], expected, [])
            for part, expected in zip(row["parts"], self.fixture.expected)
        ]
        row["part_references"][1]["shape_sha256"] = "invalid"
        page = display.candidate_page(self.saved, trial_number=1)
        self.assertIn("jupyter.widget-state", page["page"])
        self.assertIn("File SHA-256 differs", page["page"])
        self.assertIn("negative_0", page["page"])
        # A second view exercises separate scene creation and widget graph teardown.
        self.assertIn("jupyter.widget-state", display.candidate_page(
            self.saved, trial_number=1, coordinates="input", surface_mode="both", show_original=False,
        )["page"])


if __name__ == "__main__":
    unittest.main()

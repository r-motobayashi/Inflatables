"""Inspect frozen grid views without an inverse-design worker."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from cut_configuration_cache import commit_artifact, file_sha256
import plane_cut_grid_search_visualization as vis
from test_inverse_design_batch_visualization import SavedRunFixture


def row(candidate_id, group, i, j, k, *, rms=None, ranked=False, quality="unknown", **extra):
    return {"candidate_id": candidate_id, "comparison_group": group, "display_grid_index": [i, j, k],
            "display_grid": {"phi_deg": [0, 30, 360, 90][i], "psi_deg": [0, 11][j], "d": [-1, 4][k]},
            "K": 2, "normalized_rms": rms, "observed_eligible": ranked, "verified_eligible": False,
            "observed_rank": 1 if ranked else None, "verified_rank": None, "coverage_input": 1 if ranked else .5,
            "optimization_quality": quality, **extra}


def report_fixture():
    rows = [
        row("good", "G1", 0, 0, 0, rms=.2, ranked=True, quality="converged"),
        row("partial", "G1", 1, 0, 0, rms=.15, execution={"status": "timeout", "timed_out": True}),
        row("rejected", "G1", 0, 1, 0, precheck="rejected", cut="no_effective_split"),
        row("other", "G2", 1, 1, 0, rms=300, ranked=True, quality="converged"),
        row("provisional", "G1", 0, 0, 1, rms=.7, ranked=True, quality="nonconverged",
            reasons=["positive: STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"]),
        row("unrun", "G3", 1, 0, 1, execution={"status": "not_run"}),
    ]
    points = [{"grid_index": r["display_grid_index"], "representative_grid_index": r["display_grid_index"],
               "candidate_id": r["candidate_id"], **r["display_grid"]} for r in rows]
    points.extend([
        {"grid_index": [2, 0, 0], "representative_grid_index": [0, 0, 0], "candidate_id": "good",
         "phi_deg": 360, "psi_deg": 0, "d": -1},
        {"grid_index": [2, 0, 1], "representative_grid_index": [0, 0, 1], "candidate_id": "provisional",
         "phi_deg": 360, "psi_deg": 0, "d": 4},
    ])
    return {"rows": rows, "report_id": "r1", "comparison_sha256": "comparison-hash",
            "grid": {"axes": {"phi_deg": [0, 30, 360, 90], "psi_deg": [0, 11],
                              "offset": {"mode": "input_length", "values": [-1, 4], "unit": "mm"}},
                     "grid_points": points}}


class ReportVisualizationTests(unittest.TestCase):
    def test_ranking_keeps_partial_rms_and_separate_failure_states(self):
        ranked = {r["candidate_id"]: r for r in vis.ranking_rows(report_fixture())}
        self.assertIsNone(ranked["partial"]["normalized_rms"])
        self.assertEqual(ranked["partial"]["diagnostic_partial_normalized_rms"], .15)
        self.assertEqual(ranked["partial"]["state"], "timeout")
        self.assertEqual(ranked["unrun"]["state"], "not_run")
        self.assertEqual(ranked["rejected"]["failure_stages"], ["cut"])
        self.assertEqual(ranked["provisional"]["state"], "not_converged")
        self.assertEqual(ranked["provisional"]["observed_rank"], 1)
        self.assertIsNone(ranked["provisional"]["verified_rank"])

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly dependency unavailable")
    def test_sparse_slices_and_group_colors_roundtrip(self):
        report = json.loads(json.dumps(report_fixture()))
        first = vis.build_grid_figures(report, comparison_group="G1", offset_index=0)
        second = vis.build_grid_figures(report, comparison_group="G1", offset_index=1)
        self.assertEqual(first["heatmap"].data[0].z, ([.2, None, None, None], [None, None, None, None]))
        self.assertEqual(second["heatmap"].data[0].z, ([.7, None, None, None], [None, None, None, None]))
        for figures in (first, second):
            for name, base_height in (("scatter", 520), ("heatmap", 460)):
                figure = figures[name]
                entries = sum(trace.showlegend is not False for trace in figure.data)
                self.assertEqual(figure.layout.height - base_height, 24 * entries + 16)
                self.assertEqual(figure.layout.margin.b, 80 + figure.layout.height - base_height)
                self.assertEqual(figure.layout.legend.orientation, "v")
                self.assertEqual(figure.layout.legend.yref, "container")
                self.assertEqual(figure.layout.legend.yanchor, "bottom")
            heatmap = figures["heatmap"].data[0]
            self.assertFalse(heatmap.zsmooth)
            self.assertFalse(heatmap.connectgaps)
            self.assertFalse(heatmap.hoverongaps)
            self.assertEqual(figures["heatmap"].layout.xaxis.ticktext, ("0", "30", "360", "90"))
            self.assertEqual(figures["scatter"].layout.coloraxis.cmin, .2)
            self.assertEqual(figures["heatmap"].layout.coloraxis.cmax, .7)
            scatter_traces = figures["scatter"].data
            self.assertEqual(figures["scatter"].layout.scene.xaxis.title.text, "方位角 φ（度）")
            self.assertEqual(figures["scatter"].layout.scene.zaxis.title.text, "オフセット d [mm]")
            self.assertEqual(figures["heatmap"].layout.yaxis.title.text, "仰角 ψ（度）")
            self.assertEqual(sum(len(trace.x) for trace in scatter_traces), len(report["rows"]))
            provisional = next(trace for trace in scatter_traces if trace.name == "逆設計未収束")
            self.assertEqual(provisional.marker.symbol, "diamond")
            self.assertEqual(provisional.marker.color, (.7,))
            self.assertIn("暫定順位（Observed） 1", provisional.text[0])
            self.assertIn("設計の収束 未収束", provisional.text[0])
            self.assertIn("positive: 反復回数の上限に達しました", provisional.text[0])
            other = next(trace for trace in scatter_traces if trace.name == "比較グループ外")
            self.assertIsNone(other.marker.coloraxis)
        alias = next(trace for trace in first["heatmap"].data if trace.name == "同じ平面の格子点")
        self.assertEqual(alias.x, (2,))
        self.assertIn("代表点 φ=0°", alias.text[0])
        self.assertIn("good", alias.text[0])
        with tempfile.TemporaryDirectory() as directory:
            paths = vis.save_grid_figures(report, Path(directory) / "figures", comparison_group="G1", offset_index=1)
            document = json.loads(paths["heatmap"].read_text())
            self.assertEqual(document["layout"]["meta"]["comparison_sha256"], "comparison-hash")
            self.assertEqual(document["layout"]["meta"]["offset_index"], 1)

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly dependency unavailable")
    def test_projection_fraction_uses_u_in_figures_and_tables(self):
        from plane_cut_grid_search_report_display import report_tables_ja

        report = report_fixture()
        report["groups"] = []
        grid = report["grid"]
        grid["axes"]["offset"] = {"mode": "projection_fraction", "values": [.25, .75], "unit": "dimensionless"}
        for point in [*grid["grid_points"], *(row["display_grid"] for row in report["rows"])]:
            point["u"] = {-1: .25, 4: .75}[point.pop("d")]
            point["d_over_L_input"] = .02
        figures = vis.build_grid_figures(report, comparison_group="G1", offset_index=0)
        self.assertEqual(figures["scatter"].layout.scene.zaxis.title.text, "オフセット u")
        self.assertEqual({z for trace in figures["scatter"].data for z in trace.z}, {.25, .75})
        heatmap = figures["heatmap"]
        self.assertEqual(heatmap.data[0].z, ([.2, None, None, None], [None, None, None, None]))
        self.assertIn("u = 0.25", heatmap.layout.title.text)
        self.assertIn("u=0.25", heatmap.data[0].text[0][0])
        self.assertIn("対応する d / L_input 0.02", heatmap.data[0].text[0][0])
        alias = next(trace for trace in heatmap.data if trace.name == "同じ平面の格子点")
        self.assertIn("代表点 φ=0°, ψ=0°, u=0.25", alias.text[0])
        _, candidates, _ = report_tables_ja(report)
        self.assertEqual(candidates[0]["オフセット u（投影範囲の比）"], .25)
        self.assertNotIn("オフセット d（指定単位）", candidates[0])

    @unittest.skipUnless(importlib.util.find_spec("plotly"), "optional Plotly dependency unavailable")
    def test_all_unrun_group_has_markers_and_no_color_scale(self):
        figures = vis.build_grid_figures(report_fixture(), comparison_group="G3", offset_index=1)
        self.assertFalse(figures["scatter"].layout.coloraxis.showscale)
        self.assertFalse(figures["heatmap"].layout.coloraxis.showscale)
        self.assertIn("未実行", {trace.name for trace in figures["scatter"].data})
        self.assertIn("未実行", {trace.name for trace in figures["heatmap"].data})
        with self.assertRaisesRegex(ValueError, "OFFSET_INDEX"):
            vis.build_grid_figures(report_fixture(), comparison_group="G3", offset_index=4.0)
        with self.assertRaisesRegex(ValueError, "COMPARISON_GROUP"):
            vis.build_grid_figures(report_fixture(), comparison_group="absent", offset_index=1)

    def test_notebook_figures_pass_japanese_toolbar_locale(self):
        figures = {name: Mock(**{"to_html.return_value": name, "layout.height": height})
                   for name, height in (("scatter", 612), ("heatmap", 540))}
        html = vis.grid_figures_html(figures)
        self.assertIn("切断面のグリッド分析", html)
        self.assertIn("height:1162px", html)
        for figure in figures.values():
            config = figure.to_html.call_args.kwargs["config"]
            self.assertEqual(config["locale"], "ja")
            self.assertEqual(config["locales"]["ja"]["dictionary"]["Pan"], "移動")

    def test_candidate_selection_reports_unavailable_geometry_in_japanese(self):
        report = {"rows": [{"candidate_id": "missing", "expected_ids": [],
                            "reasons": ["missing_selected_design_artifact"]}]}
        with self.assertRaisesRegex(ValueError, "候補IDが保存済みレポートに見つかりません"):
            vis.build_candidate_scene(report, "unknown")
        with self.assertRaisesRegex(ValueError, "採用された逆設計結果がありません"):
            vis.build_candidate_scene(report, "missing")

    def test_viewer_selection_starts_empty_and_closes_on_change_or_clear(self):
        report = report_fixture()
        first, second = Mock(), Mock()
        with patch.object(vis, "build_candidate_scene", side_effect=[{"id": "good"}, {"id": "other"}]) as scene, \
                patch("plane_cut_grid_search_viewer_display.build_candidate_viewer",
                      side_effect=[first, second]) as view:
            selection = vis.CandidateViewerSelection(report)
            self.assertIsNone(selection.select(None))
            view.assert_not_called()
            self.assertIs(selection.select("good"), first)
            self.assertIs(selection.select("good"), first)
            self.assertIs(selection.select("other"), second)
            first.close.assert_called_once()
            selection.select(None)
            second.close.assert_called_once()
            self.assertEqual([call.args[1] for call in scene.call_args_list], ["good", "other"])


class SavedReferenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.fixture = SavedRunFixture(root)
        parts, refs = [], []
        for i, (pid, directory) in enumerate(self.fixture.directories.items()):
            attempt = f"attempt_{i:03d}"
            actual_files = ["final_surface.npz", "input_info.json", "input_target.npz"]
            key = f"design_{pid}"
            commit_artifact(directory, layer="design", key=key, paths=actual_files,
                            metadata={"candidate_id": "candidate", "part_id": pid, "attempt_id": attempt})
            target = root / f"target_{pid}.npz"
            # Include a pre-correction evaluation target distinct from the solver target.
            np.savez(target, vertices=self.fixture.raw[pid] * 2 + self.fixture.translation + [0, 0, -.4],
                     faces=self.fixture.faces)
            refs.append({
                "part_id": pid, "source_dir": str(directory), "artifact_dir": str(directory), "design_key": key,
                "attempt_id": attempt, "artifact_manifest_sha256": file_sha256(directory / "artifact_manifest.json"),
                "shape_path": str(directory / "final_surface.npz"), "shape_sha256": file_sha256(directory / "final_surface.npz"),
                "input_info_path": str(directory / "input_info.json"), "input_info_sha256": file_sha256(directory / "input_info.json"),
                "reference_target_path": str(target), "reference_target_sha256": file_sha256(target),
            })
            parts.append({"part_id": pid, "geometry": "final_valid", "evaluation": "valid"})
        self.report = {
            "report_dir": str(root),
            "rows": [{"candidate_id": "candidate", "expected_ids": list(self.fixture.directories),
                      "evaluated_ids": list(self.fixture.directories), "parts": parts, "part_references": refs}],
            "input_manifest": {"original_mesh": str(self.fixture.original), "mesh_sha256": self.fixture.original_hash,
                               "common_transform": self.fixture.transform},
        }

    def test_reads_mixed_attempts_with_saved_membranes_and_evaluation_targets(self):
        scene = vis.build_candidate_scene(self.report, "candidate", surface_mode="both")
        self.assertTrue(scene["original_target"]["verified"])
        self.assertEqual(scene["target_kind"], "S_input")
        for part in scene["parts"]:
            pid = part["part_id"]
            base = self.fixture.raw[pid] * 2 + self.fixture.translation
            np.testing.assert_allclose(part["vertices"], base + [0, 0, self.fixture.offsets[pid]])
            np.testing.assert_allclose(part["upper_vertices"] - part["lower_vertices"], np.tile([0, 0, .4], (3, 1)))
            np.testing.assert_allclose(part["target"][0], base + [0, 0, -.4])

    def test_changed_attempt_or_target_is_diagnosed_without_substitution(self):
        report = copy.deepcopy(self.report)
        refs = report["rows"][0]["part_references"]
        refs[0]["attempt_id"] = refs[1]["attempt_id"]
        Path(refs[1]["reference_target_path"]).write_bytes(b"changed")
        scene = vis.build_candidate_scene(report, "candidate")
        self.assertFalse(scene["parts"][0]["valid"])
        self.assertIn("attempt ID", scene["parts"][0]["reason"])
        self.assertTrue(scene["parts"][1]["valid"])
        self.assertIsNone(scene["parts"][1]["target"])
        self.assertIn("invalid_saved_target_reference", {d["code"] for d in scene["parts"][1]["diagnostics"]})

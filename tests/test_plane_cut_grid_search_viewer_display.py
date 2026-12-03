"""Japanese annotations in the grid's 3D viewer."""
from base64 import b64decode
import json
import re
import unittest
from unittest.mock import patch

import numpy as np

from inverse_design_batch_visualization_viewer import _color
import plane_cut_grid_search_viewer_display as viewer_display
from plane_cut_grid_search_viewer_display import _metrics_html, localize_viewer_reason


class JapaneseGridViewerTest(unittest.TestCase):
    def test_table_localizes_values_and_keeps_part_ids_and_numeric_metrics(self):
        scene = {
            "unit": "design_unit",
            "target_kind": "S_input",
            "parts": [{
                "part_id": "positive",
                "metrics_source": "committed comparison report",
                "metrics": {"sample_count": 200, "seed": 0, "forward": {"rms": 0.25}},
                "record": {"status": "completed", "fabrication": {"status": "completed"},
                           "boundary_conditions": "boundaries.getBoundaryVars: sheet 0, all mesh boundary vertices, xyz"},
                "final_stage": "confirmed",
            }, {
                "part_id": "negative",
                "reason": "Missing adopted source directory in the committed report",
                "diagnostics": [{"code": "invalid_saved_reference", "message": "Unexpected <native> detail"}],
            }],
            "aggregate": {"groups": [{"target_area_coverage": .5}], "missing_part_ids": ["negative"]},
        }
        rendered = _metrics_html(scene)
        for value in ("設計単位", "入力パーツの目標面（S_input）", "保存済みの比較レポート",
                      "サンプル数 200、乱数シード 0", "膜0の全境界頂点をxyz方向に固定",
                      "確認済み", "完了", "0.25", "評価範囲の面積比 50 %",
                      "positive", "negative", "保存済みレポートに採用元フォルダの記録がありません",
                      "Unexpected &lt;native&gt; detail"):
            self.assertIn(value, rendered)
        for value in ("design_unit", "mid_surface", "committed comparison report"):
            self.assertNotIn(value, rendered)

    def test_no_usable_geometry_explains_missing_references(self):
        raw = ("No readable surface has a verified common transform: "
               "positive: Missing adopted source directory in the committed report; "
               "negative: File missing or changed: /tmp/final_surface.npz")
        translated = localize_viewer_reason(raw)
        self.assertIn("座標変換を確認できる保存形状がありません", translated)
        self.assertIn("positive 保存済みレポートに採用元フォルダの記録がありません", translated)
        self.assertIn("negative ファイルが見つからないか、内容が変わっています", translated)
        self.assertIn("/tmp/final_surface.npz", translated)


class ObservedCandidateGalleryTest(unittest.TestCase):
    @staticmethod
    def _row(candidate_id, group, rank):
        return {
            "candidate_id": candidate_id,
            "comparison_group": group,
            "display_grid": {},
            "observed_rank": rank,
            "observed_eligible": rank is not None,
            "normalized_rms": 0.1 if rank is not None else None,
            "verified_rank": None,
        }

    @staticmethod
    def _scene(offset=0):
        vertices = np.array([[0., 0., 0.], [1., 0., 1.], [0., 1., 0.]])
        faces = np.array([[0, 1, 2]])
        return {
            "expected_ids": ["positive", "negative"],
            "parts": [
                {"part_id": "positive", "valid": True, "vertices": vertices + offset, "faces": faces},
                {"part_id": "negative", "valid": True, "vertices": vertices - offset, "faces": faces},
            ],
            "original_target": {"vertices": vertices, "faces": faces, "verified": True},
        }

    def setUp(self):
        unranked = self._row("cut_unranked", "group_a", None)
        unranked.update(observed_eligible=True, normalized_rms=0.2)
        self.report = {
            "rows": [
                self._row("cut_second", "group_a", 2),
                self._row("cut_other_group", "group_b", 1),
                unranked,
                self._row("cut_first", "group_a", 1),
            ],
            "groups": [{"group_id": "group_a"}, {"group_id": "group_b"}],
            "reference_rows": [self._row("reference_only", "group_a", 1)],
        }

    @patch("plane_cut_grid_search_viewer_display._threejs_source", return_value=None)
    @patch("plane_cut_grid_search_viewer_display._candidate_preview_png", return_value=b"png")
    @patch("plane_cut_grid_search_visualization.build_candidate_scene")
    def test_group_and_rank_order_keep_part_colors_and_target_overlay(self, build_scene, preview, three_source):
        build_scene.side_effect = [self._scene(1), self._scene(2), self._scene()]
        rendered = viewer_display.observed_candidate_gallery_html(self.report)
        expected = ["cut_first", "cut_second", "cut_other_group"]
        self.assertEqual([call.args[1] for call in build_scene.call_args_list], expected)
        self.assertEqual(sorted(expected, key=rendered.index), expected)
        self.assertNotIn("cut_unranked", rendered)
        self.assertNotIn("reference_only", rendered)
        self.assertIn("group_a", rendered)
        self.assertIn("group_b", rendered)
        self.assertIn("1位", rendered)
        self.assertIn("2位", rendered)
        self.assertEqual(rendered.count("data:image/png;base64,"), len(expected))
        for call in preview.call_args_list:
            meshes, _ = call.args
            self.assertCountEqual([(color, opacity) for _, _, color, opacity in meshes],
                                  [(_color("positive"), 1.0), (_color("negative"), 1.0), ("#999999", 0.2)])
        np.testing.assert_allclose(preview.call_args_list[0].args[1], preview.call_args_list[1].args[1])

    @patch("plane_cut_grid_search_viewer_display._threejs_source", return_value=None)
    @patch("plane_cut_grid_search_viewer_display._candidate_preview_png", return_value=b"png")
    @patch("plane_cut_grid_search_visualization.build_candidate_scene")
    def test_selected_group_retains_labeled_slots_for_missing_results(self, build_scene, preview, three_source):
        partial = self._scene()
        partial["parts"][1] = {
            "part_id": "negative", "valid": False,
            "reason": "Missing adopted source directory in the committed report",
        }
        build_scene.side_effect = [OSError("File missing or changed: <adopted path>"), partial]
        rendered = viewer_display.observed_candidate_gallery_html(self.report, comparison_group="group_a")
        self.assertEqual([call.args[1] for call in build_scene.call_args_list], ["cut_first", "cut_second"])
        self.assertNotIn("cut_other_group", rendered)
        self.assertLess(rendered.index("cut_first"), rendered.index("cut_second"))
        self.assertIn("&lt;adopted path&gt;", rendered)
        self.assertIn("negative", rendered)
        self.assertEqual(rendered.count("data:image/png;base64,"), 1)
        preview.assert_called_once()

    @patch("plane_cut_grid_search_viewer_display._threejs_source", return_value="/* three.js */")
    @patch("plane_cut_grid_search_visualization.build_candidate_scene")
    def test_interactive_cards_keep_size_and_share_the_target_mesh(self, build_scene, three_source):
        build_scene.side_effect = [self._scene(1), self._scene(2)]
        rendered = viewer_display.observed_candidate_gallery_html(self.report, comparison_group="group_a")
        self.assertEqual(rendered.count('<canvas width="374" height="319"'), 2)
        self.assertIn("repeat(auto-fill,minmax(min(100%,255px),1fr))", rendered)
        self.assertLess(rendered.index("cut_first"), rendered.index("cut_second"))
        self.assertIn("mountCandidateGallery(bundle.exports, gallery,", rendered)
        data = re.search(r'<script type="application/json">([^<]+)</script>', rendered)
        geometries, views = json.loads(data[1])
        self.assertEqual(len(views), 2)
        self.assertEqual(len(geometries), 5)
        self.assertEqual(views[0][2], views[1][2])
        target_id, color, opacity = views[0][2]
        self.assertEqual((color, opacity), ("#999999", .2))
        target = geometries[target_id]
        np.testing.assert_array_equal(np.frombuffer(b64decode(target["indices"]), dtype="<u4"), [0, 1, 2])
        np.testing.assert_allclose(np.frombuffer(b64decode(target["positions"]), dtype="<f4")[:3], [-2/11]*3)


if __name__ == "__main__":
    unittest.main()

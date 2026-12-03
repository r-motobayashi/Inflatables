"""Saved-geometry integration tests; no inverse design or native state restore."""
from __future__ import annotations

import builtins
import copy
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY / "python"))
import inverse_design_batch_visualization as vis
from inverse_design_batch_metrics import evaluate_shape_error


def write_json(path, data):
    Path(path).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


def hashes(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(directory).rglob("*")) if path.is_file()}


class SavedRunFixture:
    """Two disconnected target regions with known, different planar offsets."""

    def __init__(self, directory):
        self.root = Path(directory)
        self.run = self.root / "run_explicit"
        self.run.mkdir()
        self.scale = 2.
        self.translation = np.array([4., 5., 6.])
        self.faces = np.array([[0, 1, 2]], dtype=np.int64)
        self.raw = {
            "zeta": np.array([[0., 0, 0], [2, 0, 0], [0, 2, 0]]),
            "alpha": np.array([[10., 0, 0], [14, 0, 0], [10, 4, 0]]),
        }
        self.offsets = {"zeta": 1., "alpha": 3.}
        self.directories = {"zeta": self.run / "part_907", "alpha": self.run / "part_014"}
        self.original = self.root / "original.msh"
        original_vertices = np.vstack(list(self.raw.values()))
        self.write_msh(self.original, original_vertices, np.array([[0, 1, 2], [3, 4, 5]]))
        self.original_hash = hashlib.sha256(self.original.read_bytes()).hexdigest()
        self.transform = {
            "mode": "explicit", "scale": self.scale, "translation": self.translation.tolist(),
            "formula": "x_design_input = scale * x_file + translation",
            "input_unit": "test_unit", "distance_unit": "design_unit",
            "normalization_source": {"path": str(self.original), "sha256": self.original_hash},
        }
        self.config = {
            "parts": [{"id": "zeta", "path": "first.msh"}, {"id": "alpha", "path": "second.msh"},
                      {"id": "not_in_this_run", "path": "third.msh"}],
            "original_mesh": str(self.original), "coordinates": {
                "mode": "explicit", "scale": self.scale, "translation": self.translation.tolist(),
                "input_unit": "test_unit", "distance_unit": "design_unit"},
            "evaluation": {"sample_count": 60, "seed": 13},
            "pipeline": {"final_attraction_weight": 1e-8},
        }
        write_json(self.run / "config.json", self.config)
        self.results = []
        for part_id in ("zeta", "alpha"):
            directory = self.directories[part_id]
            directory.mkdir()
            target = self.raw[part_id] * self.scale + self.translation
            final = target + [0, 0, self.offsets[part_id]]
            np.savez(directory / "input_target.npz", vertices=target, faces=self.faces)
            np.savez(directory / "design_target.npz", vertices=target, faces=self.faces)
            self.write_final(part_id, final)
            info = {"part_id": part_id, "input_id": part_id,
                    "common_transform": self.transform, "provenance": {"available": False}}
            write_json(directory / "input_info.json", info)
            metrics = evaluate_shape_error(final, self.faces, target, self.faces,
                sample_count=60, seed=13, unit="design_unit", surface_kind="mid_surface")
            metrics["target_kind"] = "S_design"
            metrics["evaluation_context"] = {"fitting_weight": 1e-8,
                "evaluation_recomputes_closest_points": True, "alignment": "none; shared input transform only"}
            write_json(directory / "metrics.json", metrics)
            record = {"part_id": part_id, "output_dir": str(directory), "status": "failed",
                "completed": True, "stage": "fabrication", "interrupted_stage": "fabrication",
                "convergence": {"status": "unknown", "final_equilibrium": {"success": True}},
                "evaluation_valid": True, "fabrication": {"status": "failed", "message": "test fixture"},
                "final_surface_path": str(directory / "final_surface.npz"),
                "design_target_path": str(directory / "design_target.npz"),
                "target_area": metrics["target_area"], "surface_kind": "mid_surface", "unit": "design_unit",
                "final_fitting_weight": 1e-8, "metrics": metrics,
                "diagnostics": {"final_tube_volume": 1.},
                "stages": [{"stage": "final_reequilibration_result", "solver": {"success": True}},
                           {"stage": "final_diagnostics", "diagnostics": {"final_tube_volume": 1.}},
                           {"stage": "save_optimizer"}, {"stage": "fabrication"}]}
            write_json(directory / "pipeline_result.json", {k: v for k, v in record.items() if k != "stages"})
            write_json(directory / "status.json", record)
            # A fake marker confirms that visualization never attempts unpickling.
            (directory / "sheet_opt.pkl.gz").write_bytes(b"never deserialize this marker")
            self.results.append(record)
        self.write_summary()

    @staticmethod
    def write_msh(path, vertices, faces):
        lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes", str(len(vertices))]
        lines += [f"{i+1} {x:.17g} {y:.17g} {z:.17g}" for i, (x, y, z) in enumerate(vertices)]
        lines += ["$EndNodes", "$Elements", str(len(faces))]
        lines += [f"{i+1} 2 0 {a+1} {b+1} {c+1}" for i, (a, b, c) in enumerate(faces)]
        lines += ["$EndElements"]
        Path(path).write_text("\n".join(lines) + "\n")

    def write_final(self, part_id, vertices, **overrides):
        arrays = {"vertices": vertices, "faces": self.faces,
                  "upper_vertices": vertices + [0, 0, .2], "lower_vertices": vertices - [0, 0, .2],
                  "fused_vertices": np.zeros(len(vertices), dtype=bool),
                  "target_attracted_variables": np.array([42.]), "sheet_variables": np.array([43.])}
        arrays.update(overrides)
        np.savez(self.directories[part_id] / "final_surface.npz", **arrays)

    def write_summary(self):
        write_json(self.run / "summary.json", {"schema_version": 1, "run_dir": str(self.run),
            "part_count": len(self.results), "results": self.results, "aggregate": {}})


class IntegratedVisualizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = SavedRunFixture(self.tmp.name)

    def scene(self, **kwargs):
        return vis.prepare_scene_data(vis.load_saved_run(self.fixture.run), **kwargs)

    @staticmethod
    def by_id(scene):
        return {part["part_id"]: part for part in scene["parts"]}

    def test_summary_scope_id_order_and_failed_fabrication_remain_visible(self):
        self.fixture.results.reverse()
        self.fixture.write_summary()
        scene = self.scene()
        self.assertEqual(scene["expected_ids"], ["alpha", "zeta"])
        self.assertEqual(set(self.by_id(scene)), {"alpha", "zeta"})
        self.assertNotIn("not_in_this_run", scene["expected_ids"])
        for part_id, part in self.by_id(scene).items():
            self.assertTrue(part["valid"])
            self.assertEqual(part["final_stage"], "confirmed")
            self.assertEqual(part["record"]["status"], "failed")
            self.assertEqual(part["record"]["fabrication"]["status"], "failed")
            self.assertEqual(part["record"]["convergence"]["status"], "unknown")
            expected = self.fixture.raw[part_id] * 2 + self.fixture.translation + [0, 0, self.fixture.offsets[part_id]]
            np.testing.assert_allclose(part["vertices"], expected)

    def test_one_common_transform_and_original_overlay_are_not_applied_twice(self):
        scene = self.scene()
        overlay = scene["original_target"]
        self.assertIsNotNone(overlay)
        self.assertTrue(overlay["verified"])
        np.testing.assert_allclose(overlay["vertices"], np.vstack(list(self.fixture.raw.values())) * 2 + self.fixture.translation)
        np.testing.assert_allclose(self.by_id(scene)["zeta"]["vertices"][0], [4, 5, 7])

    def test_input_coordinates_apply_inverse_transform_and_distance_units(self):
        scene = self.scene(coordinates="input")
        np.testing.assert_allclose(scene["original_target"]["vertices"], np.vstack(list(self.fixture.raw.values())))
        np.testing.assert_allclose(self.by_id(scene)["zeta"]["vertices"][0], [0, 0, .5])
        vis.compute_display_distances(scene)
        np.testing.assert_allclose(self.by_id(scene)["zeta"]["display_distances"], .5)
        self.assertEqual(scene["unit"], "test_unit")

    def test_center_and_two_membranes_use_correspondence_and_bad_midpoint_is_diagnosed(self):
        scene = self.scene()
        part = self.by_id(scene)["zeta"]
        mid = vis.surface_arrays(part, "mid_surface")
        self.assertEqual(len(mid), 1)
        both = vis.surface_arrays(part, "both")
        self.assertEqual(len(both), 2)
        np.testing.assert_allclose((both[0][1] + both[1][1]) / 2, mid[0][1])
        bad = part["vertices"].copy()
        self.fixture.write_final("zeta", bad, upper_vertices=bad + [0, 0, 9])
        part = self.by_id(self.scene())["zeta"]
        with self.assertRaises(ValueError):
            vis.surface_arrays(part, "both")
        self.assertTrue(part["valid"])
        self.assertTrue(part["diagnostics"])

    def test_invalid_membrane_shape_and_fused_correspondence_are_diagnosed(self):
        base = self.by_id(self.scene())["zeta"]["vertices"]
        self.fixture.write_final("zeta", base, lower_vertices=np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            vis.surface_arrays(self.by_id(self.scene())["zeta"], "lower")
        self.fixture.write_final("zeta", base, fused_vertices=np.ones(3, dtype=bool))
        with self.assertRaises(ValueError):
            vis.surface_arrays(self.by_id(self.scene())["zeta"], "both")

    def test_lazy_membranes_refuse_a_changed_file_after_midpoint_loading(self):
        scene = self.scene()
        part = self.by_id(scene)["zeta"]
        self.assertIsNone(part["upper_vertices"])
        self.assertIsNone(part["lower_vertices"])
        old_midpoint = part["vertices"].copy()
        self.fixture.write_final("zeta", old_midpoint + [0, 0, 1])
        with self.assertRaises(ValueError):
            vis.surface_arrays(part, "both")
        np.testing.assert_array_equal(part["vertices"], old_midpoint)

    def test_exact_triangle_distance_shared_color_scale_and_area_weighted_metrics(self):
        scene = self.scene()
        self.assertIs(vis.compute_display_distances(scene), scene)
        parts = self.by_id(scene)
        np.testing.assert_allclose(parts["zeta"]["display_distances"], 1)
        np.testing.assert_allclose(parts["alpha"]["display_distances"], 3)
        self.assertEqual(tuple(scene["color_range"]), (0., 3.))
        self.assertAlmostEqual(scene["aggregate"]["forward_rms"], math.sqrt((8 * 1 + 32 * 9) / 40))
        self.assertEqual(parts["zeta"]["metrics_source"], "saved_validated")
        self.assertEqual(parts["alpha"]["metrics_source"], "saved_validated")

    def test_color_cache_reuses_same_geometry_but_not_modified_content(self):
        scene = self.scene()
        with patch.object(vis, "triangle_surface_closest_points", wraps=vis.triangle_surface_closest_points) as query:
            vis.compute_display_distances(scene)
            first_count = query.call_count
            first = self.by_id(scene)["zeta"]["display_distances"].copy()
            vis.compute_display_distances(scene)
            self.assertEqual(query.call_count, first_count)
            self.by_id(scene)["zeta"]["vertices"][:, 2] += 2
            vis.compute_display_distances(scene)
            self.assertGreater(query.call_count, first_count)
            np.testing.assert_allclose(self.by_id(scene)["zeta"]["display_distances"], first + 2)
            geometry_count = query.call_count
            self.by_id(scene)["zeta"]["target"][0][:, 2] -= 1
            vis.compute_display_distances(scene)
            self.assertGreater(query.call_count, geometry_count)
            np.testing.assert_allclose(self.by_id(scene)["zeta"]["display_distances"], first + 3)

    def test_display_distance_projects_to_triangle_interior_not_target_vertices(self):
        directory = self.fixture.directories["zeta"]
        target = np.array([[0., 0, 6], [100, 0, 6], [0, 100, 6]])
        np.savez(directory / "design_target.npz", vertices=target, faces=self.fixture.faces)
        scene = self.scene()
        vis.compute_display_distances(scene)
        part = self.by_id(scene)["zeta"]
        np.testing.assert_allclose(part["display_distances"], 1., atol=1e-12)
        # Every source point is far from the target vertices while directly over its face.
        self.assertGreater(np.linalg.norm(part["vertices"][0] - target, axis=1).min(), 5)

    def test_zero_distance_has_finite_nonzero_color_range(self):
        for part_id, raw in self.fixture.raw.items():
            self.fixture.write_final(part_id, raw * 2 + self.fixture.translation)
        scene = self.scene()
        vis.compute_display_distances(scene, recompute_metrics=True)
        self.assertTrue(np.isfinite(scene["color_range"]).all())
        self.assertGreater(scene["color_range"][1], scene["color_range"][0])
        self.assertLess(scene["aggregate"]["forward_rms"], 1e-12)

    def test_wrong_saved_metric_target_is_not_reused(self):
        directory = self.fixture.directories["zeta"]
        metrics = json.loads((directory / "metrics.json").read_text())
        metrics["target_kind"] = "S_input"
        metrics["forward"]["rms"] = 1000
        write_json(directory / "metrics.json", metrics)
        scene = self.scene()
        vis.compute_display_distances(scene)
        part = self.by_id(scene)["zeta"]
        self.assertEqual(part["metrics_source"], "recomputed")
        self.assertAlmostEqual(part["metrics"]["forward"]["rms"], 1.)

    def test_saved_metric_definition_unit_and_surface_kind_must_match(self):
        path = self.fixture.directories["zeta"] / "metrics.json"
        original = json.loads(path.read_text())
        for key, value in (("definition", "optimizer_energy"), ("unit", "mm"), ("surface_kind", "upper_membrane")):
            with self.subTest(key=key):
                changed = copy.deepcopy(original)
                changed[key] = value
                write_json(path, changed)
                scene = self.scene()
                vis.compute_display_distances(scene)
                self.assertEqual(self.by_id(scene)["zeta"]["metrics_source"], "recomputed")

    def test_contradictory_saved_sampling_direction_and_area_are_not_reused(self):
        path = self.fixture.directories["zeta"] / "metrics.json"
        original = json.loads(path.read_text())
        cases = [("sampling", "vertex_uniform"), ("source_area", 999999.),
                 ("forward.valid", False), ("reverse.sampling_stream", "forward"),
                 ("forward.seed", 999), ("reverse.sample_count", 7),
                 ("forward", None), ("reverse", [])]
        for field, value in cases:
            with self.subTest(field=field):
                changed = copy.deepcopy(original)
                location = changed
                keys = field.split(".")
                for key in keys[:-1]:
                    location = location[key]
                location[keys[-1]] = value
                write_json(path, changed)
                scene = self.scene()
                vis.compute_display_distances(scene)
                part = self.by_id(scene)["zeta"]
                self.assertEqual(part["metrics_source"], "recomputed")
                self.assertTrue(part["metrics"]["valid"])
                self.assertTrue(part["metrics"]["forward"]["valid"])
                self.assertNotIn("zeta", scene["aggregate"]["missing_part_ids"])

    def test_manual_color_clipping_is_reported_and_fixed_across_parts(self):
        scene = self.scene()
        vis.compute_display_distances(scene, vmin=0, vmax=2)
        self.assertEqual(tuple(scene["color_range"]), (0, 2))
        self.assertEqual(scene["color_clipped_count"], 3)
        np.testing.assert_allclose(self.by_id(scene)["alpha"]["display_distances"], 3)

    def test_unknown_stage_is_visible_but_excluded_from_final_aggregate(self):
        directory = self.fixture.directories["zeta"]
        (directory / "pipeline_result.json").unlink()
        write_json(directory / "status.json", {"part_id": "zeta", "status": "unknown", "stages": []})
        self.fixture.results[0] = {"part_id": "zeta", "output_dir": str(directory), "status": "unknown"}
        self.fixture.write_summary()
        scene = self.scene()
        self.assertTrue(self.by_id(scene)["zeta"]["valid"])
        self.assertEqual(self.by_id(scene)["zeta"]["final_stage"], "unknown")
        vis.compute_display_distances(scene)
        self.assertIn("zeta", scene["aggregate"]["missing_part_ids"])

    def test_missing_invalid_and_all_unusable_shapes_are_explicit(self):
        (self.fixture.directories["zeta"] / "final_surface.npz").unlink()
        loaded = vis.load_saved_run(self.fixture.run)
        self.assertFalse(self.by_id(loaded)["zeta"]["valid"])
        scene = vis.prepare_scene_data(loaded)
        vis.compute_display_distances(scene)
        self.assertIn("zeta", scene["aggregate"]["missing_part_ids"])
        np.savez(self.fixture.directories["alpha"] / "final_surface.npz",
                 vertices=np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]), faces=np.array([[0, 1, 9]]))
        with self.assertRaises(ValueError):
            self.scene()

    def test_duplicate_ids_and_degenerate_faces_are_not_silently_repaired(self):
        self.fixture.results.append(copy.deepcopy(self.fixture.results[0]))
        self.fixture.write_summary()
        with self.assertRaises(ValueError):
            vis.load_saved_run(self.fixture.run)
        self.fixture.results.pop()
        self.fixture.write_summary()
        directory = self.fixture.directories["zeta"]
        original_vertices = self.by_id(self.scene())["zeta"]["vertices"]
        self.fixture.write_final("zeta", original_vertices, faces=np.array([[0, 0, 2]]))
        before = (directory / "final_surface.npz").read_bytes()
        loaded = vis.load_saved_run(self.fixture.run)
        self.assertFalse(self.by_id(loaded)["zeta"]["valid"])
        self.assertEqual((directory / "final_surface.npz").read_bytes(), before)

    def test_transform_conflict_is_not_silently_combined(self):
        path = self.fixture.directories["alpha"] / "input_info.json"
        info = json.loads(path.read_text())
        info["common_transform"]["scale"] = 99
        write_json(path, info)
        try:
            scene = self.scene()
        except ValueError as error:
            self.assertIn("transform", str(error).lower())
            return
        usable = [part for part in scene["parts"] if part["valid"]]
        self.assertLess(len(usable), 2)
        self.assertTrue(scene["diagnostics"])

    def test_changed_original_hash_disables_overlay_instead_of_silent_replacement(self):
        with self.fixture.original.open("a") as stream:
            stream.write("\n")
        scene = self.scene()
        self.assertIsNone(scene["original_target"])
        self.assertTrue(scene["diagnostics"])

    def test_corrupt_npz_and_missing_transform_are_diagnosed_without_state_fallback(self):
        directory = self.fixture.directories["zeta"]
        (directory / "final_surface.npz").write_bytes(b"corrupted saved array archive")
        loaded = vis.load_saved_run(self.fixture.run)
        self.assertFalse(self.by_id(loaded)["zeta"]["valid"])
        scene = vis.prepare_scene_data(loaded)
        self.assertTrue(self.by_id(scene)["alpha"]["valid"])
        # No native-state/pickle fallback repairs the corrupt source file.
        self.assertEqual((directory / "final_surface.npz").read_bytes(), b"corrupted saved array archive")
        info_path = self.fixture.directories["alpha"] / "input_info.json"
        info = json.loads(info_path.read_text())
        info.pop("common_transform")
        write_json(info_path, info)
        with self.assertRaises(ValueError):
            self.scene()

    def test_missing_original_overlay_keeps_independent_parts_with_diagnostic(self):
        self.fixture.original.unlink()
        scene = self.scene()
        self.assertIsNone(scene["original_target"])
        self.assertTrue(all(part["valid"] for part in scene["parts"]))
        self.assertTrue(scene["diagnostics"])

    def test_run_relocation_uses_explicit_mapping_and_never_another_run(self):
        moved = Path(self.tmp.name) / "moved_run"
        shutil.copytree(self.fixture.run, moved)
        original_prefix = str(self.fixture.run)
        shutil.rmtree(self.fixture.run)
        scene = vis.prepare_scene_data(vis.load_saved_run(moved, path_replacements={original_prefix: str(moved)}))
        self.assertTrue(all(part["valid"] for part in scene["parts"]))
        for part in scene["parts"]:
            self.assertTrue(str(part["paths"]["final_surface"]).startswith(str(moved.resolve())))

    def test_no_solver_pickle_or_widget_initialization_and_sources_unchanged(self):
        before = hashes(self.fixture.run)
        code = r'''
import builtins, pickle, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
old_import = builtins.__import__
def guard(name, *args, **kwargs):
    if name.split('.')[0] in {'inflation','sheet_optimizer','inverse_design_batch_pipeline','ipywidgets','pythreejs'}:
        raise AssertionError('forbidden visualization import: ' + name)
    return old_import(name, *args, **kwargs)
builtins.__import__ = guard
def forbidden(*a, **k):
    raise AssertionError('pickle/native state loading forbidden')
pickle.load = forbidden
pickle.loads = forbidden
import inverse_design_batch_visualization as vis
scene = vis.prepare_scene_data(vis.load_saved_run(sys.argv[2]))
vis.compute_display_distances(scene)
assert all(part['valid'] for part in scene['parts'])
'''
        process = subprocess.run([sys.executable, "-c", code, str(REPOSITORY / "python"), str(self.fixture.run)],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30, check=False)
        self.assertEqual(process.returncode, 0, process.stdout)
        self.assertEqual(hashes(self.fixture.run), before)

    def test_export_is_exclusive_json_safe_and_does_not_modify_run(self):
        before = hashes(self.fixture.run)
        scene = self.scene()
        vis.compute_display_distances(scene)
        output = Path(self.tmp.name) / "visualization_export"
        vis.export_visualization_report(scene, output)
        self.assertTrue((output / "visualization_config.json").is_file())
        self.assertTrue((output / "load_report.json").is_file())
        with self.assertRaises(FileExistsError):
            vis.export_visualization_report(scene, output)
        self.assertEqual(hashes(self.fixture.run), before)
        for path in output.glob("*.json"):
            json.loads(path.read_text(), parse_constant=lambda token: self.fail("Nonfinite JSON " + token))
        with self.assertRaises(ValueError):
            vis.export_visualization_report(scene, self.fixture.run / "forbidden_new_output")

    def test_only_new_notebook_cells_run_in_a_clean_namespace(self):
        notebook = json.loads((REPOSITORY / "python" / "Demos" / "InverseDesignBatch.ipynb").read_text())
        new = [cell for cell in notebook["cells"] if "integrated-visualization" in cell.get("metadata", {}).get("tags", [])]
        self.assertGreaterEqual(len(new), 6)
        sources = ["".join(cell["source"]) for cell in new if cell["cell_type"] == "code"]
        self.assertTrue(sources)
        self.assertNotIn("run_batch(", "\n".join(sources))
        self.assertNotIn("recover_saved_part(", "\n".join(sources))
        before = hashes(self.fixture.run)

        class StubViewer:
            def __init__(self):
                self.widget = object()
                self.closed = False

            def close(self):
                self.closed = True

        created = []

        def build(*args, **kwargs):
            viewer = StubViewer()
            created.append(viewer)
            return viewer

        namespace = {"display": lambda widget: None}
        viewer_source = None
        with patch.object(vis, "build_integrated_viewer", side_effect=build), contextlib.redirect_stdout(io.StringIO()):
            for source in sources:
                exec(compile(source, "InverseDesignBatch.ipynb:new_visualization_cell", "exec"), namespace)
                if source.startswith("vis_run_dir ="):
                    namespace["vis_run_dir"] = self.fixture.run
                if "batch_vis.build_integrated_viewer(" in source:
                    viewer_source = source
            self.assertIsNotNone(namespace["vis_data"])
            self.assertIsNotNone(viewer_source)
            exec(compile(viewer_source, "InverseDesignBatch.ipynb:viewer_rerun", "exec"), namespace)
        self.assertEqual(len(created), 2)
        self.assertTrue(created[0].closed)
        self.assertFalse(created[1].closed)
        self.assertTrue(all(key not in namespace for key in ("config", "parts", "summary", "active_summary", "sheet_opt")))
        self.assertEqual(hashes(self.fixture.run), before)

    @unittest.skipUnless(all(importlib.util.find_spec(package) is not None
                             for package in ("ipywidgets", "pythreejs", "tri_mesh_viewer")),
                         "Optional Jupyter/pythreejs viewer dependencies unavailable")
    def test_python_widget_shared_scene_controls_and_lifecycle(self):
        """Exercise Python widget state only; browser rendering is separate QA."""
        scene = self.scene()
        vis.compute_display_distances(scene)
        controller = vis.build_integrated_viewer(scene, width=360, height=300)
        self.addCleanup(controller.close)
        parent = controller.viewer
        colors = controller.colors.copy()
        limits = scene["color_range"]
        parent.setCameraParams(([1., 2., 8.], [0., 1., 0.], [0., 0., 0.]))
        camera = parent.getCameraParams()

        def check_camera():
            for before, after in zip(camera, parent.getCameraParams()):
                np.testing.assert_allclose(before, after)

        self.assertEqual(set(controller.part_controls), {"zeta", "alpha"})
        for groups in controller._surfaces.values():
            for label, child in groups:
                self.assertIs(child.scene, parent.scene)
                self.assertIs(child.cam, parent.cam)
                self.assertIs(child.renderer, parent.renderer)
                self.assertIs(child.controls, parent.controls)
                np.testing.assert_allclose(child.meshes.position, [0, 0, 0])
                np.testing.assert_allclose(child.meshes.scale, [1, 1, 1])
        controller.hide_all()
        self.assertFalse(any(controller.visible.values()))
        check_camera()
        controller.show_all()
        self.assertTrue(all(controller.visible.values()))
        controller.set_target_opacity(.7)
        self.assertAlmostEqual(controller.target_view.currMesh.material.opacity, .7)
        self.assertFalse(controller.target_view.currMesh.material.depthWrite)
        controller.set_target_visible(False)
        self.assertFalse(controller.target_view.meshes.visible)
        check_camera()
        controller.set_surface_mode("both")
        self.assertEqual(controller.color_mode, "part")
        with self.assertRaises(ValueError):
            controller.set_color_mode("error")
        controller.set_surface_mode("mid_surface")
        controller.set_color_mode("error")
        controller.set_visible("zeta", False)
        self.assertEqual(scene["color_range"], limits)
        self.assertEqual(controller.colors, colors)
        check_camera()
        self.assertGreater(len(controller._observers), 0)
        controller.close()
        controller.close()
        self.assertTrue(controller.closed)
        self.assertEqual(controller._observers, [])
        self.assertEqual(controller._clicks, [])

    @unittest.skipUnless(all(importlib.util.find_spec(package) is not None
                             for package in ("ipywidgets", "pythreejs", "tri_mesh_viewer")),
                         "Optional Jupyter/pythreejs viewer dependencies unavailable")
    def test_python_widget_missing_membranes_are_not_selectable(self):
        for part_id in self.fixture.raw:
            directory = self.fixture.directories[part_id]
            with np.load(directory / "final_surface.npz", allow_pickle=False) as saved:
                vertices, faces = saved["vertices"].copy(), saved["faces"].copy()
            np.savez(directory / "final_surface.npz", vertices=vertices, faces=faces)
        scene = self.scene()
        controller = vis.build_integrated_viewer(scene, width=360, height=300)
        self.addCleanup(controller.close)
        option_values = {item[1] if isinstance(item, (list, tuple)) else item
                         for item in controller.surface_control.options}
        self.assertEqual(option_values, {"mid_surface"})
        with self.assertRaises(ValueError):
            controller.set_surface_mode("both")
        self.assertEqual(controller.surface_mode, "mid_surface")
        with self.assertRaises(ValueError):
            vis.build_integrated_viewer(scene, surface_mode="both", width=360, height=300)

    @unittest.skipUnless(all(importlib.util.find_spec(package) is not None
                             for package in ("ipywidgets", "pythreejs", "tri_mesh_viewer")),
                         "Optional Jupyter/pythreejs viewer dependencies unavailable")
    def test_python_widget_all_broken_membranes_revert_to_usable_center(self):
        scene = self.scene()
        controller = vis.build_integrated_viewer(scene, width=360, height=300)
        self.addCleanup(controller.close)
        # Mutate every archive after midpoint loading: lazy paired arrays must
        # fail their SHA check, without replacing the already loaded midpoint.
        for part in scene["parts"]:
            self.fixture.write_final(part["part_id"], part["vertices"],
                                     upper_vertices=part["vertices"] + [0, 0, 9])
        controller.set_surface_mode("both")
        self.assertEqual(controller.surface_mode, "mid_surface")
        choices = {item[1] if isinstance(item, (tuple, list)) else item
                   for item in controller.surface_control.options}
        self.assertEqual(choices, {"mid_surface"})
        color_choices = {item[1] if isinstance(item, (tuple, list)) else item
                         for item in controller.color_control.options}
        self.assertEqual(color_choices, {"part", "error"})
        for part in scene["parts"]:
            groups = controller._surfaces[(part["part_id"], "mid_surface")]
            self.assertTrue(groups)
            self.assertTrue(any(view.meshes.visible for label, view in groups))
        self.assertTrue(controller._render_errors)


if __name__ == "__main__":
    unittest.main()

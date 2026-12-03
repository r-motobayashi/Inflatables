"""Lightweight metrics tests; run with unittest and NumPy, no native solver."""

import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import inverse_design_batch_metrics as metrics


class ShapeErrorTests(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
        self.faces = np.array([[0, 1, 2]], dtype=int)

    def test_identical_surface_is_zero_in_both_directions(self):
        result = metrics.evaluate_shape_error(self.vertices, self.faces, self.vertices, self.faces,
                                              sample_count=400, seed=7, unit="mm")
        self.assertTrue(result["valid"], result)
        for name in ("forward", "reverse"):
            self.assertLess(result[name]["sample_max"], 1e-12)
            self.assertAlmostEqual(result[name]["source_area"], 2.)
        json.dumps(result, allow_nan=False)

    def test_parallel_planes_known_distance(self):
        result = metrics.evaluate_shape_error(self.vertices + [0, 0, 3], self.faces,
                                              self.vertices, self.faces, sample_count=1000)
        self.assertTrue(result["valid"], result)
        for name in ("forward", "reverse"):
            for measure in ("rms", "p95", "sample_max"):
                self.assertAlmostEqual(result[name][measure], 3., places=12)
        self.assertFalse(result["sample_max_is_hausdorff"])

    def test_closest_point_is_triangle_interior(self):
        q, distance, face = metrics.triangle_surface_closest_points(
            np.array([[0.5, 0.5, 1.], [-1., 0., 0.], [2., 2., 0.]]), self.vertices, self.faces)
        np.testing.assert_allclose(q, [[0.5, 0.5, 0.], [0., 0., 0.], [1., 1., 0.]])
        np.testing.assert_allclose(distance, [1., 1., math.sqrt(2)])
        np.testing.assert_array_equal(face, [0, 0, 0])

    def test_numpy_bvh_matches_all_triangles(self):
        rng = np.random.default_rng(3)
        vertices = rng.random((189, 3))
        faces = np.arange(189).reshape(-1, 3)
        points = rng.random((87, 3)) * 2 - 0.5
        with patch.dict(sys.modules, {"field_sampler": None}):
            q, distances, ids = metrics.triangle_surface_closest_points(points, vertices, faces)
            _, pairs = metrics._closest_pairs(points, vertices[faces])
        np.testing.assert_allclose(distances ** 2, pairs.min(axis=1), atol=1e-14)
        np.testing.assert_allclose(np.linalg.norm(points - q, axis=1), distances)
        self.assertTrue(np.all((ids >= 0) & (ids < len(faces))))

    def test_native_matches_numpy_when_available(self):
        try:
            import field_sampler  # noqa: F401
        except ImportError:
            self.skipTest("MeshFEM FieldSampler is optional")
        rng = np.random.default_rng(18)
        vertices = rng.random((123, 3))
        faces = np.arange(123).reshape(-1, 3)
        points = rng.random((1027, 3))
        _, native, _ = metrics.triangle_surface_closest_points(points, vertices, faces)
        with patch.dict(sys.modules, {"field_sampler": None}):
            _, fallback, _ = metrics.triangle_surface_closest_points(points, vertices, faces)
        np.testing.assert_allclose(native, fallback, atol=1e-13)

    def test_sampling_is_area_uniform_and_repeatable(self):
        vertices = np.vstack((self.vertices, self.vertices * 2 + [10, 0, 0]))
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        a = metrics.sample_surface_points(vertices, faces, sample_count=20000, seed=17)
        b = metrics.sample_surface_points(vertices, faces, sample_count=20000, seed=17)
        np.testing.assert_array_equal(a, b)
        self.assertAlmostEqual(float(np.mean(a[:, 0] > 5)), 0.8, delta=0.015)
        one = metrics.sample_surface_points(self.vertices, self.faces, sample_count=20000, seed=18)
        np.testing.assert_allclose(one.mean(axis=0), self.vertices.mean(axis=0), atol=0.02)

    def test_reproducible_metric(self):
        a = metrics.evaluate_shape_error(self.vertices * 1.5, self.faces, self.vertices, self.faces,
                                         sample_count=50, seed=123)
        b = metrics.evaluate_shape_error(self.vertices * 1.5, self.faces, self.vertices, self.faces,
                                         sample_count=50, seed=123)
        self.assertEqual(a, b)
        self.assertGreater(a["forward"]["rms"], a["reverse"]["rms"])

    def test_invalid_meshes_are_json_safe(self):
        cases = [(np.array([[0., 0., np.nan], [1., 0., 0.], [0., 1., 0.]]), self.faces),
                 (self.vertices, np.array([[0, 1, 4]])),
                 (self.vertices, np.array([[0, 0, 1]])),
                 (self.vertices, np.empty((0, 3), dtype=int)),
                 (self.vertices, np.array([[0., 1., 2.]]))]
        for vertices, faces in cases:
            with self.subTest(vertices=vertices, faces=faces):
                result = metrics.evaluate_shape_error(vertices, faces, self.vertices, self.faces)
                self.assertFalse(result["valid"])
                self.assertIsNone(result["forward"])
                self.assertIn("reason", result)
                json.dumps(result, allow_nan=False)

    def test_invalid_sampling_is_explicit(self):
        for settings in ({"sample_count": 0}, {"sample_count": 2.5}, {"seed": -1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                metrics.evaluate_shape_error(self.vertices, self.faces, self.vertices, self.faces, **settings)


class AggregationTests(unittest.TestCase):
    @staticmethod
    def result(part_id, area, error, *, unit="mm", reverse_area=None, reverse_error=None):
        reverse_area = area if reverse_area is None else reverse_area
        reverse_error = error if reverse_error is None else reverse_error
        metric = {"valid": True, "definition": metrics.DISTANCE_DEFINITION,
                  "unit": unit, "surface_kind": "mid_surface", "target_area": reverse_area,
                  "forward": {"valid": True, "rms": error, "source_area": area,
                              "target_area": reverse_area, "sample_count": 10},
                  "reverse": {"valid": True, "rms": reverse_error, "source_area": reverse_area,
                              "target_area": area, "sample_count": 10}}
        return {"part_id": part_id, "metrics": metric, "target_area": reverse_area}

    def test_unequal_areas_use_directional_area_weights(self):
        results = [self.result("a", 1, 1, reverse_area=2, reverse_error=3),
                   self.result("b", 3, 3, reverse_area=8, reverse_error=1)]
        summary = metrics.aggregate_results(results)
        group = summary["groups"][0]
        self.assertAlmostEqual(summary["forward_rms"], math.sqrt(7))
        self.assertAlmostEqual(summary["reverse_rms"], math.sqrt(2.6))
        self.assertEqual(group["target_area_coverage"], 1.)
        self.assertNotIn("p95", group["forward"])
        json.dumps(summary, allow_nan=False)

    def test_missing_invalid_parts_and_coverage(self):
        results = [self.result("done", 3, 2),
                   {"part_id": "failed", "target_area": 1, "metrics": None},
                   {"part_id": "invalid", "target_area": 2,
                    "metrics": {"valid": False, "forward": {"rms": float("nan")}}}]
        summary = metrics.aggregate_results(results)
        self.assertEqual(summary["missing_part_ids"], ["failed", "invalid"])
        self.assertAlmostEqual(summary["groups"][0]["target_area_coverage"], 0.5)
        json.dumps(summary, allow_nan=False)

    def test_unknown_area_and_all_invalid(self):
        summary = metrics.aggregate_results([self.result("done", 2, 3), {"part_id": "missing"}])
        self.assertIsNone(summary["groups"][0]["target_area_coverage"])
        self.assertEqual(summary["groups"][0]["unknown_target_area_part_ids"], ["missing"])
        empty = metrics.aggregate_results([{"part_id": "failed", "metrics": None}])
        self.assertFalse(empty["valid"])
        self.assertIsNone(empty["forward_rms"])
        self.assertEqual(empty["missing_part_ids"], ["failed"])
        json.dumps(empty, allow_nan=False)

    def test_incompatible_units_are_separate(self):
        summary = metrics.aggregate_results([self.result("mm", 2, 3), self.result("cm", 7, 1, unit="cm")])
        self.assertEqual(len(summary["groups"]), 2)
        self.assertIsNone(summary["forward_rms"])
        for group in summary["groups"]:
            self.assertEqual(group["target_area_coverage"], 1)

    def test_duplicate_part_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            metrics.aggregate_results([self.result("a", 2, 3), self.result("a", 2, 3)])

    def test_nonfinite_metrics_are_omitted_and_huge_sums_stay_json_safe(self):
        bad = self.result("bad", 2, float("nan"))
        good = self.result("good", 2, 1)
        summary = metrics.aggregate_results([bad, good])
        self.assertEqual(summary["missing_part_ids"], ["bad"])
        self.assertEqual(summary["groups"][0]["forward"]["missing_part_ids"], ["bad"])
        json.dumps(summary, allow_nan=False)
        huge = metrics.aggregate_results([self.result("a", 1e308, 1e308), self.result("b", 1e308, 1e308)])
        self.assertTrue(math.isfinite(huge["forward_rms"]))
        json.dumps(huge, allow_nan=False)


if __name__ == "__main__":
    unittest.main()

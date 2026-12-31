"""Automatic local grid geometry with a lightweight synthetic posterior."""

from pathlib import Path
import math
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from plane_cut_bayesian_optimization_grid import _allocate, _axis_counts, _contains_cap, plan_grid
from plane_cut_bayesian_optimization_proposals import PlaneGeometry


class LocalGridTests(unittest.TestCase):
    def setUp(self):
        self.geometry = PlaneGeometry([[0, 0, 0], [3, 0, 0], [0, 2, 0], [0, 0, 1]],
                                      [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]],
                                      {"bbox_center": [1.5, 1, .5], "epsilon": 1e-8, "L_input": math.sqrt(14)},
                                      (.05, .95))
        self.settings = {"u_bounds": [.05, .95], "local_grid": {
            "angle_radius_degrees": 4.0, "u_radius": .02, "alpha": .1, "prediction_resolution": 8,
            "max_centers": 3, "min_points_per_region": 2, "max_attempts": 12, "parallel_candidates": 2}}

    def observation(self, phi, psi, u, number=1, rms=.3):
        plane = self.geometry.from_angles(phi, psi, u)
        return ({"trial_number": number, "unit": plane["unit"], "normalized_rms": rms},
                {"trial_number": number, "plane": plane})

    def test_threshold_and_two_regions_around_periodic_cell_and_isolated_observation(self):
        class Posterior:
            def posterior(self, points):
                seam = (points[:, 0] < .125) | (points[:, 0] > .875)
                low = seam & (points[:, 1] > .5) & (points[:, 1] < .625) & (points[:, 2] < .125)
                return -np.where(low, .1, .8), np.zeros(len(points))

        row, previous = self.observation(182.0, 45.0, .65)
        result = plan_grid(self.geometry, self.settings, [row], [previous], Posterior())
        self.assertEqual(result["prediction"]["selected_cells"], 2)
        self.assertAlmostEqual(result["prediction"]["threshold_rms"], .17)
        self.assertEqual(len(result["regions"]), 2)
        self.assertEqual(result["regions"][0]["bounds"]["phi_deg"], [315.0, 405.0])
        self.assertEqual(result["regions"][1]["measured_centers"], [1])
        self.assertEqual(sum(region["budget"] for region in result["regions"]), 12)
        self.assertEqual(len(result["proposals"]), 12)
        self.assertEqual(len({p["plane"]["full_hash"] for p in result["proposals"]}), 12)

        self.settings["local_grid"]["max_attempts"] = 1
        constrained = plan_grid(self.geometry, self.settings, [row], [previous], Posterior())
        self.assertEqual(len(constrained["proposals"]), 1)
        self.assertEqual(constrained["regions"][0]["measured_centers"], [1])

    def test_without_gp_narrow_cap_fills_budget_without_reevaluating_bo(self):
        self.settings["local_grid"].update(angle_radius_degrees=.36, u_radius=.002)
        first, previous = self.observation(355.0, 41.0, .461)
        second, discarded = self.observation(170.0, 46.0, .41, number=2, rms=.8)
        result = plan_grid(self.geometry, self.settings, [first, second], [previous, discarded], None)
        self.assertIsNone(result["prediction"])
        self.assertEqual(len(result["regions"]), 1)
        self.assertEqual(result["regions"][0]["measured_centers"], [1])
        self.assertEqual(len(result["proposals"]), 12)
        points = np.asarray([list(p["plane"]["canonical"].values()) for p in result["proposals"]])
        self.assertTrue(_contains_cap(points, np.array([355, 41, .461]), math.cos(math.radians(.36)), .002).all())
        self.assertTrue(all(self.geometry.duplicate(p["plane"], [previous, discarded]) is None for p in result["proposals"]))

    def test_missing_observations_produces_no_grid(self):
        result = plan_grid(self.geometry, self.settings, [], [], None)
        self.assertEqual(result["proposals"], [])
        self.assertEqual(result["reason"], "no_valid_rms")

    def test_plane_sign_reverses_position_for_neighborhood_membership(self):
        center = np.array([2, 2, .20])
        points = np.array([[181, 1, .79], [181, 1, .20], [359, 2, .21]])
        mask = _contains_cap(points, center, math.cos(math.radians(5)), .02)
        self.assertEqual(mask.tolist(), [True, False, True])

    def test_resource_allocation_is_proportional_and_axis_resolution_accounts_for_extent(self):
        self.assertEqual(_allocate([{"size": size} for size in (1, 2, 3)], 36, 6), [9, 12, 15])
        box = np.array([[0, 0, .1], [60, 20, .1]])
        self.assertEqual(_axis_counts(box, 12, 20, .1), (6, 2, 1))


if __name__ == "__main__":
    unittest.main()

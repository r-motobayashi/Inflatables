"""Lightweight geometry and proposal tests. No cutter or solver is called."""
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from plane_cut_bayesian_optimization_proposals import PlaneGeometry, propose, propose_batch


VERTICES = np.asarray([[0, 0, 0], [4, 0, 0], [0, 2, 0], [0, 0, 1]], dtype=float)
FACES = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]]


def geometry(vertices=VERTICES, faces=FACES, epsilon=1e-8, u_bounds=(0.05, 0.95), **kwargs):
    vertices = np.asarray(vertices, dtype=float)
    used = vertices[np.unique(faces)]
    low, high = used.min(axis=0), used.max(axis=0)
    manifest = {"bbox_center": (low + (high - low) * 0.5).tolist(),
                "L_input": math.hypot(*(high - low)), "epsilon": epsilon}
    return PlaneGeometry(vertices, faces, manifest, u_bounds, **kwargs)


def settings(**overrides):
    return {"u_bounds": (0.05, 0.95), "seed": 11, "evaluation_seed": 23, "max_attempts": 20,
            "initial_sobol_attempts": 8, "min_valid_observations": 5,
            "num_restarts": 2, "raw_samples": 8, "max_sobol_fallback": 3,
            "prediction_resolution": 3, "prediction_slices": [0.25, 0.5, 0.75], "threads": 1,
            **overrides}


def draw(seed, cursor):
    generator = random.Random(f"{seed}/{cursor}")
    return [0.05 + 0.9 * generator.random() for _ in range(3)]


def has_botorch():
    try:
        for package in ("botorch", "torch", "gpytorch"):
            version(package)
    except PackageNotFoundError:
        return False
    return True


class GeometryTests(unittest.TestCase):
    def test_projection_and_translation_ignore_unused_vertex(self):
        original = geometry()
        shifted_vertices = np.vstack((VERTICES + (8, -10, 2), [[-1000, 0, 0]]))
        shifted = geometry(shifted_vertices)
        axis = original.from_angles(0, 0, .25)
        self.assertEqual((axis["dmin"], axis["dmax"], axis["d"]), (-2, 2, -1))
        self.assertEqual(axis["point"], [1, 1, .5])
        oblique = original.from_angles(45, 0, .25)
        translated = shifted.from_angles(45, 0, .25)
        self.assertAlmostEqual(oblique["dmin"], -3 / math.sqrt(2))
        self.assertAlmostEqual(oblique["dmax"], 1 / math.sqrt(2))
        self.assertAlmostEqual(oblique["d"], -2 / math.sqrt(2))
        self.assertAlmostEqual(oblique["effective_d"], translated["effective_d"])
        np.testing.assert_allclose(np.asarray(oblique["point"]) + [8, -10, 2], translated["point"])

    def test_periodic_poles_equator_and_signed_grid_offset(self):
        subject = geometry()
        for a, b in (
            ((0, 15, .65), (360, 15, .65)), ((28, 90, .65), (275, 90, .65)),
            ((8, 90, .65), (90, -90, .35)), ((63, 0, .16), (243, 0, .84)),
            ((210, 50, .60), (30, -50, .40)),
        ):
            first, second = subject.from_angles(*a), subject.from_angles(*b)
            self.assertEqual(first["canonical"], second["canonical"])
            self.assertEqual(first["full_hash"], second["full_hash"])
        old_grid = subject.from_grid_offset(180, 0, 1 / subject.length, mode="bbox_fraction")
        self.assertAlmostEqual(old_grid["canonical"]["u"], .25)
        self.assertAlmostEqual(old_grid["effective_d"], -1)
        self.assertEqual(old_grid["side_mapping"]["positive_maps_to"], "negative")
        self.assertEqual(subject.from_unit([1, 1, .5])["unit"], [0, 1, .5])

    def test_invalid_missing_and_touching_planes(self):
        subject = geometry()
        self.assertEqual(subject.from_angles(0, 0, 1.1)["geometry_status"], "no_intersection")
        touching = subject.from_angles(0, 0, 0)
        self.assertEqual(touching["geometry_status"], "ready")
        self.assertGreater(touching["intersection_diagnostics"]["possible_coplanar_faces"], 0)
        flat = geometry(VERTICES[:3], [[0, 1, 2]])
        failed = flat.from_unit([.1, 1, .6])
        self.assertEqual(failed["geometry_status"], "invalid_plane")
        self.assertIn("projection width", failed["geometry_reason"])
        self.assertIsNone(failed["d"])
        np.testing.assert_allclose(failed["unit"], [0, 1, .6])
        separate = geometry([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                             [3, 0, 0], [4, 0, 0], [3, 1, 0]], [[0, 1, 2], [3, 4, 5]])
        self.assertEqual(separate.from_angles(0, 0, .5)["geometry_status"], "no_intersection")

    def test_duplicates_respect_roundoff_and_epsilon_classification(self):
        subject = geometry(epsilon=.125)
        exact_identity = subject.from_grid_offset(0, 0, .4)
        prior = [{"trial_number": 1, "plane": exact_identity}]
        self.assertEqual(subject.duplicate(exact_identity, prior)["kind"], "catalog_exact")
        rounded = subject.from_grid_offset(0, 0, math.nextafter(.4, math.inf))
        self.assertEqual(subject.duplicate(rounded, prior)["kind"], "roundoff_equivalent")
        near = subject.from_grid_offset(0, 0, .4 + 1e-12)
        self.assertIsNone(subject.duplicate(near, prior))
        on = subject.from_grid_offset(0, 0, 1.875)
        out = subject.from_grid_offset(0, 0, math.nextafter(1.875, -math.inf))
        self.assertIsNone(subject.duplicate(out, [{"trial_number": 1, "plane": on}]))

    def test_duplicate_when_cut_plane_is_undefined(self):
        subject = geometry(VERTICES[:3], [[0, 1, 2]])
        first = subject.from_unit([.1, 1, .6])
        same_pole = subject.from_unit([.2, 1, .6])
        later_u = subject.from_unit([.2, 1, .7])
        prior = [{"trial_number": 1, "plane": first}]
        match = subject.duplicate(same_pole, prior)
        self.assertEqual(match["kind"], "coordinate_exact")
        self.assertEqual(match["coordinate_field"], "unit")
        self.assertIsNone(match["distance_bound"])
        self.assertIsNone(subject.duplicate(later_u, prior))

    def test_catalog_sign_and_unrepresentable_point(self):
        def flipped(explicit):
            return {"candidate_id": "cut_fixture", "full_hash": "fixture",
                    "plane": {"normal": [-n for n in explicit["normal"]], "point": explicit["point"]}}

        plane = geometry(catalog_candidate=flipped).from_angles(0, 0, .25)
        self.assertEqual(plane["effective_normal"][0], -1)
        self.assertEqual(plane["effective_d"], 1)
        self.assertEqual(plane["candidate_id"], "cut_fixture")
        self.assertEqual(plane["side_mapping"]["positive_maps_to"], "negative")
        far = geometry(VERTICES + 2**48).from_angles(0, 0, .403)
        self.assertEqual(far["geometry_status"], "invalid_plane")
        self.assertIn("materially", far["geometry_reason"])

    def test_fixed_raw_equatorial_plane_survives_asymmetric_bounds(self):
        fixed = {"phi_deg": math.nextafter(205.0, -math.inf), "psi_deg": 0.0, "u": .23}
        subject = geometry(u_bounds=(.1, .3))
        plane = subject.from_unit([.2, .4, .6], fixed_parameters=fixed)
        self.assertEqual(plane["raw"], fixed)
        self.assertEqual(plane["raw_unit"], [fixed["phi_deg"] / 360, 0.0, (.23 - .1) / (.3 - .1)])
        self.assertEqual(plane["geometry_status"], "ready")
        self.assertEqual(plane["canonical"]["u"], .77)
        self.assertIsNone(plane["unit"])
        alias = subject.from_angles(plane["canonical"]["phi_deg"], 0.0, .77)
        self.assertIsNotNone(subject.duplicate(alias, [{"trial_number": 1, "plane": plane}]))


class _MockGP:
    model_info = {"kernel": "fixture"}

    def __init__(self, point, score=1):
        self.point = point
        self.acquisition_value = score

    def optimize(self):
        return self.point, self.acquisition_value

    def score(self, points):
        return [point[0] for point in points]

    def posterior(self, points):
        return [-.24] * len(points), [.03] * len(points)


class ProposalTests(unittest.TestCase):
    def propose(self, settings_, predictions=(), observations=(), *, trial=1, cursor=0,
                draw_=draw, fit=None):
        return propose(settings_, geometry(u_bounds=settings_["u_bounds"]), predictions, observations, trial_number=trial,
                       sobol_cursor=cursor, sobol_draw=draw_, fit_gp=fit)

    def mock_observations(self):
        one_geometry = geometry()
        prior = []
        observations = []
        for index in range(1, 6):
            plane = one_geometry.from_unit([.2, .4, .1 * index])
            prior.append({"trial_number": index, "plane": plane})
            observations.append({"trial_number": index, "candidate_id": plane["candidate_id"],
                                 "unit": plane["unit"], "normalized_rms": .06 + index * .01})
        return prior, observations

    def test_seed_cursor_and_all_failure_budget(self):
        settings_ = settings()
        first = self.propose(settings_)
        restart = self.propose(settings_)
        self.assertEqual(first["plane"], restart["plane"])
        self.assertEqual(first["seeds"], restart["seeds"])
        prior, cursor = [], 0
        for trial in range(1, settings_["max_attempts"] + 1):
            result = self.propose(settings_, prior, trial=trial, cursor=cursor)
            prior.append({"trial_number": trial, "plane": result["plane"]})
            self.assertIsNone(result["model"])
            self.assertEqual(result["proposal_source"], "initial_sobol" if trial <= 8 else "sobol_completion")
            cursor = result["sobol_cursor_after"]
        self.assertEqual(cursor, 20)
        self.assertEqual(len({p["plane"]["candidate_id"] for p in prior}), 20)
        self.assertNotEqual(first["plane"], self.propose(settings(seed=18))["plane"])

    def test_initial_batch_respects_budget_and_rejects_duplicates_within_batch(self):
        settings_ = settings(max_attempts=2, initial_sobol_attempts=2, min_valid_observations=2)
        first = [.25, .35, .45]
        second = [.65, .55, .45]
        reserve = [first, first, second]
        batch = propose_batch(settings_, geometry(), [], [], trial_number=1, sobol_cursor=0, batch_size=4,
                              sobol_draw=lambda _seed, cursor: reserve[cursor])
        self.assertEqual([p["proposal_source"] for p in batch], ["initial_sobol", "initial_sobol"])
        self.assertEqual([p["plane"]["raw_unit"] for p in batch], [first, second])
        self.assertEqual([(p["sobol_cursor_before"], p["sobol_cursor_after"]) for p in batch], [(0, 1), (1, 3)])
        self.assertEqual(batch[1]["diagnostics"]["rejected_proposals"][0]["match"]["trial_number"], 1)

    def test_batch_fits_once_and_conditions_on_pending_peers_including_fallbacks(self):
        prior, observations = self.mock_observations()
        first = [.32, .42, .52]
        other = [.71, .53, .41]
        fits = []
        pending_history = []

        class BatchGP(_MockGP):
            def batch_acquisition(self, pending, seed):
                pending_history.append((pending, seed))
                return len(pending)

            def optimize(self, *, acquisition, seed):
                return first if acquisition < 2 else other, .6

            def score(self, points, *, acquisition):
                return super().score(points)

        def fit(settings_, x, y, **kwargs):
            fits.append((len(x), kwargs["fit_seed"]))
            return BatchGP(first)

        batch = propose_batch(settings(), geometry(), prior, observations, trial_number=9, sobol_cursor=8,
                              batch_size=3, fit_gp=fit, sobol_draw=draw)
        self.assertEqual(fits, [(5, batch[0]["seeds"]["fit"])])
        self.assertEqual([p["proposal_source"] for p in batch], ["qlog_ei", "qlog_ei_sobol_fallback", "qlog_ei"])
        self.assertEqual(len({p["plane"]["candidate_id"] for p in batch}), 3)
        self.assertEqual([pending for pending, _ in pending_history],
                         [[], [batch[0]["plane"]["unit"]], [p["plane"]["unit"] for p in batch[:2]]])
        self.assertEqual(len({seed for _, seed in pending_history}), 3)
        self.assertEqual([p["fit_trial_number"] for p in batch], [9] * 3)
        self.assertEqual([p["diagnostics"]["acquisition_pending_trials"] for p in batch], [[], [9], [9, 10]])
        self.assertEqual(batch[0]["model"]["log_ei"]["q"], 1)
        self.assertEqual(batch[0]["model"]["batch_acquisition"]["type"], "qLogExpectedImprovement")
        self.assertEqual(batch[0]["predictions"]["fit_through_trial"], 8)
        self.assertTrue(all(p["predictions"] is None and p["model"] is None for p in batch[1:]))
        json.dumps(batch, allow_nan=False)

        # When a batch straddles the initial Sobol quota, the GP still uses
        # only the results that existed before the first member was proposed.
        pending_history.clear()
        fits.clear()
        crossing = propose_batch(settings(), geometry(), prior, observations, trial_number=8, sobol_cursor=7,
                                 batch_size=2, fit_gp=fit, sobol_draw=draw)
        self.assertEqual(crossing[0]["proposal_source"], "initial_sobol")
        self.assertEqual(crossing[1]["fit_trial_number"], 9)
        self.assertEqual(crossing[1]["predictions"]["fit_through_trial"], 7)
        self.assertEqual(crossing[1]["diagnostics"]["acquisition_pending_trials"], [8])

    def test_logei_trains_in_trial_order_on_negative_rms_and_predicts_physical_units(self):
        prior, observations = self.mock_observations()

        def fit(settings_, x, y, **seeds):
            self.assertEqual(x.dtype, np.float64)
            np.testing.assert_allclose(x, [row["unit"] for row in observations])
            np.testing.assert_allclose(y, [[-row["normalized_rms"]] for row in observations])
            self.assertNotEqual(seeds["fit_seed"], seeds["acquisition_seed"])
            return _MockGP([.32, .42, .52])

        selected = self.propose(settings(), prior, observations[::-1], trial=9, cursor=8, fit=fit)
        self.assertEqual(selected["proposal_source"], "log_ei")
        self.assertEqual(selected["sobol_cursor_after"], 8)
        self.assertAlmostEqual(selected["model"]["log_ei"]["best_f"], -.07)
        self.assertEqual(selected["model"]["log_ei"]["q"], 1)
        fixture = selected["predictions"]
        self.assertEqual(fixture["observation_count"], 5)
        self.assertEqual(fixture["fit_through_trial"], 8)
        self.assertEqual(len(fixture["sections"]), 9)
        self.assertEqual(fixture["sections"][0]["mean_rms"][0][0], .24)
        self.assertEqual(fixture["sections"][0]["std_rms"][2][2], .03)
        self.assertAlmostEqual(fixture["sections"][0]["fixed_value"], .275)
        json.dumps(selected, allow_nan=False)

    def test_imputed_rows_train_but_do_not_count_toward_readiness_or_incumbent(self):
        prior, observed = self.mock_observations()
        worst_rms = max(row["normalized_rms"] for row in observed)
        imputed = [
            {"trial_number": 6, "candidate_id": None, "unit": [.4, .5, .6],
             "normalized_rms": worst_rms, "imputed": True},
            {"trial_number": 7, "candidate_id": "cut_failure", "unit": [.5, .6, .7],
             "normalized_rms": worst_rms, "imputed": True},
        ]

        def fit(settings_, x, y, *, best_f, **seeds):
            np.testing.assert_allclose(x, [row["unit"] for row in observed + imputed])
            np.testing.assert_allclose(y, [[-row["normalized_rms"]] for row in observed + imputed])
            self.assertAlmostEqual(best_f, -.07)
            return _MockGP([.32, .42, .52])

        insufficient = self.propose(settings(), prior, observed[:4] + imputed, trial=9, cursor=8, fit=fit)
        self.assertEqual(insufficient["proposal_source"], "sobol_completion")
        self.assertIsNone(insufficient["model"])
        self.assertEqual(insufficient["diagnostics"]["observed_count"], 4)
        selected = self.propose(settings(), prior, imputed + observed, trial=9, cursor=8, fit=fit)
        self.assertEqual(selected["proposal_source"], "log_ei")
        self.assertEqual(selected["model"]["training_observations"], observed + imputed)
        self.assertEqual(selected["model"]["observed_count"], 5)
        self.assertEqual(selected["predictions"]["observation_count"], 7)
        self.assertEqual(selected["predictions"]["imputed_count"], 2)

    def test_fallback_order_for_duplicate_fit_error_and_nonfinite(self):
        prior, observations = self.mock_observations()
        duplicate = prior[0]["plane"]["raw_unit"]
        reserve = [duplicate, [.53, .51, .41], [.83, .51, .51]]
        draw_ = lambda seed, cursor: reserve[cursor - 8]
        for point in (duplicate, [float("nan"), .2, .3]):
            fit = lambda *args, **kwargs: _MockGP(point)
            selected = self.propose(settings(), prior, observations, trial=9, cursor=8, draw_=draw_, fit=fit)
            self.assertEqual(selected["proposal_source"], "log_ei_sobol_fallback")
            self.assertEqual(selected["plane"]["raw_unit"], reserve[2])
            self.assertEqual(selected["sobol_cursor_after"], 11)
            self.assertEqual(len(selected["diagnostics"]["rejected_proposals"]), 2)
            json.dumps(selected, allow_nan=False)

        def error(*args, **kwargs):
            raise RuntimeError("mock fit failed")

        fallback = self.propose(settings(), prior, observations, trial=9, cursor=8, draw_=draw_, fit=error)
        self.assertEqual(fallback["proposal_source"], "sobol_fallback")
        self.assertEqual(fallback["plane"]["raw_unit"], reserve[1])
        self.assertEqual(fallback["sobol_cursor_after"], 10)
        self.assertIn("mock fit failed", fallback["diagnostics"]["fit_reason"])
        exhausted = self.propose(settings(), prior, observations, trial=9, cursor=8,
                                 draw_=lambda *_: duplicate, fit=error)
        self.assertEqual(exhausted["proposal_source"], "proposal_exhausted")
        self.assertEqual(exhausted["sobol_cursor_after"], 11)
        self.assertEqual(exhausted["plane"]["candidate_id"], prior[0]["plane"]["candidate_id"])
        nonfinite = self.propose(settings(), draw_=lambda *_: [.51, math.inf, .41])
        self.assertEqual(nonfinite["proposal_source"], "proposal_exhausted")
        self.assertIsNone(nonfinite["plane"]["candidate_id"])
        self.assertEqual(nonfinite["sobol_cursor_after"], 4)
        json.dumps(nonfinite, allow_nan=False)

    def fixed_observations(self, settings_):
        subject = geometry(u_bounds=settings_["u_bounds"])
        prior, observations = [], []
        for index in range(1, 6):
            plane = subject.from_unit([.12 * index, .78 - .1 * index, .1 * index],
                                      fixed_parameters=settings_["fixed_parameters"])
            prior.append({"trial_number": index, "plane": plane})
            observations.append({"trial_number": index, "candidate_id": plane["candidate_id"],
                                 "unit": plane["raw_unit"], "normalized_rms": .06 + index * .01})
        return prior, observations

    def test_all_fixed_proposal_does_not_use_gp_or_sobol(self):
        fixed = {"phi_deg": 73.25, "psi_deg": 24.2, "u": .38}
        settings_ = settings(fixed_parameters=fixed, max_attempts=1, initial_sobol_attempts=0,
                             min_valid_observations=None)

        def unexpected(*args, **kwargs):
            self.fail("All-fixed proposal must not use GP or Sobol")

        selected = self.propose(settings_, draw_=unexpected, fit=unexpected)
        self.assertEqual(selected["proposal_source"], "fixed_parameters")
        self.assertEqual(selected["plane"]["raw"], fixed)
        self.assertEqual(selected["sobol_cursor_after"], 0)
        self.assertIsNone(selected["predictions"])
        self.assertIsNone(selected["model"])

    def test_two_free_plane_parameters_emit_only_the_actual_slice(self):
        fixed = {"phi_deg": math.nextafter(205.0, -math.inf)}
        settings_ = settings(fixed_parameters=fixed)
        prior, observations = self.fixed_observations(settings_)

        def fit(settings_, x, y, **kwargs):
            np.testing.assert_array_equal(x[:, 0], [fixed["phi_deg"] / 360] * len(x))
            return _MockGP([.17, .29, .63])

        selected = self.propose(settings_, prior, observations, trial=9, cursor=8, fit=fit)
        self.assertEqual(selected["proposal_source"], "log_ei")
        self.assertEqual(selected["plane"]["raw"]["phi_deg"], fixed["phi_deg"])
        self.assertEqual(selected["model"]["active_parameters"], ["psi_deg", "u"])
        self.assertEqual(selected["model"]["log_ei"]["bounds"], [[0, 0], [1, 1]])
        prediction = selected["predictions"]
        self.assertNotIn("curve", prediction)
        self.assertEqual(len(prediction["sections"]), 1)
        section = prediction["sections"][0]
        self.assertEqual((section["x_name"], section["y_name"]), ("psi_deg", "u"))
        self.assertEqual(section["fixed_value"], fixed["phi_deg"])
        self.assertEqual(section["fixed_normalized"], fixed["phi_deg"] / 360)
        json.dumps(selected, allow_nan=False)

    def test_one_free_axis_scores_raw_fallback_and_saves_curve(self):
        fixed = {"psi_deg": 0.0, "u": .23}
        settings_ = settings(fixed_parameters=fixed, u_bounds=(.1, .3))
        prior, observations = self.fixed_observations(settings_)
        reserve = [[.71], [.83], [.92]]

        def fit(settings_, x, y, **kwargs):
            return _MockGP(prior[0]["plane"]["raw_unit"])

        selected = self.propose(settings_, prior, observations, trial=9, cursor=8,
                                draw_=lambda _, cursor: reserve[cursor - 8], fit=fit)
        self.assertEqual(selected["proposal_source"], "log_ei_sobol_fallback")
        self.assertEqual(selected["acquisition_value"], .92)
        self.assertEqual(selected["plane"]["raw"]["phi_deg"], 360 * .92)
        self.assertIsNone(selected["plane"]["unit"])
        self.assertEqual(selected["plane"]["geometry_status"], "ready")
        self.assertEqual(selected["sobol_cursor_after"], 11)
        self.assertEqual(selected["predictions"]["sections"], [])
        curve = selected["predictions"]["curve"]
        self.assertEqual(curve["x_name"], "phi_deg")
        self.assertEqual(curve["x_values"], [0, 180, 360])
        self.assertEqual(curve["fixed_parameters"], fixed)
        self.assertEqual(curve["mean_rms"], [.24] * 3)
        json.dumps(selected, allow_nan=False)

    @unittest.skipUnless(has_botorch(), "BoTorch, Torch and GPyTorch required for a real toy fit")
    def test_real_botorch_uses_only_free_dimensions_and_replays_sobol(self):
        for fixed in ({"phi_deg": 31.3}, {"phi_deg": 31.3, "psi_deg": 54.7}):
            with self.subTest(fixed=fixed):
                settings_ = settings(fixed_parameters=fixed)
                prior, observations = self.fixed_observations(settings_)
                first = self.propose(settings_, cursor=4, draw_=None)
                replayed = self.propose(settings_, cursor=4, draw_=None)
                self.assertEqual(first["plane"], replayed["plane"])
                self.assertEqual(first["sobol_cursor_after"], 5)
                for key, value in fixed.items():
                    self.assertEqual(first["plane"]["raw"][key], value)
                selected = self.propose(settings_, prior, observations, trial=9, cursor=8, draw_=None)
                self.assertEqual(selected["model"]["fit_status"], "fitted", selected["diagnostics"])
                self.assertIn(selected["proposal_source"], ("log_ei", "log_ei_sobol_fallback"))
                self.assertEqual(len(selected["model"]["hyperparameters"]["lengthscale"]), 3 - len(fixed))
                for key, value in fixed.items():
                    self.assertEqual(selected["plane"]["raw"][key], value)
                json.dumps(selected, allow_nan=False)

    @unittest.skipUnless(has_botorch(), "BoTorch, Torch and GPyTorch required for a real toy fit")
    def test_real_qlogei_batch_respects_a_fixed_axis(self):
        settings_ = settings(fixed_parameters={"u": .5})
        prior, observations = self.fixed_observations(settings_)
        batch = propose_batch(settings_, geometry(), prior, observations, trial_number=9, sobol_cursor=8, batch_size=2)
        self.assertEqual(batch[0]["model"]["fit_status"], "fitted", batch[0]["diagnostics"])
        for proposal in batch:
            self.assertIn(proposal["proposal_source"], ("qlog_ei", "qlog_ei_sobol_fallback"), proposal["diagnostics"])
            self.assertEqual(proposal["plane"]["raw"]["u"], .5)
        self.assertNotEqual(batch[0]["plane"]["candidate_id"], batch[1]["plane"]["candidate_id"])
        self.assertEqual(batch[1]["diagnostics"]["acquisition_pending_trials"], [9])
        json.dumps(batch, allow_nan=False)

    @unittest.skipUnless(has_botorch(), "BoTorch, Torch and GPyTorch required for a real toy fit")
    def test_real_botorch_on_mock_observations(self):
        prior, observations = self.mock_observations()
        sobol = self.propose(settings(), draw_=None)
        repeat = self.propose(settings(), draw_=None, cursor=1)
        self.assertEqual(repeat["sobol_cursor_after"], 2)
        self.assertNotEqual(sobol["plane"]["raw_unit"], repeat["plane"]["raw_unit"])
        selected = self.propose(settings(), prior, observations, trial=9, cursor=8, draw_=None)
        self.assertEqual(selected["model"]["fit_status"], "fitted", selected["diagnostics"])
        self.assertIn(selected["proposal_source"], ("log_ei", "log_ei_sobol_fallback"))
        self.assertEqual(len(selected["predictions"]["sections"]), 9)
        json.dumps(selected, allow_nan=False)


if __name__ == "__main__":
    unittest.main()

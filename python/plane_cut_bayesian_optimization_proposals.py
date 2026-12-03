"""Plane coordinates and sequential proposals for the isolated BO process."""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import hashlib
import math
import time
import warnings

import numpy as np


_EPS64 = np.finfo(np.float64).eps
_AXES = ("phi_deg", "psi_deg", "u")


def _coordinates(phi, psi, u):
    return {"phi_deg": float(phi), "psi_deg": float(psi), "u": None if u is None else float(u)}


def _finite_vector(values):
    try:
        vector = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if vector.shape == (3,) and np.isfinite(vector).all():
        return vector
    return None


def _sincos_degrees(angle):
    # Reduce around a cardinal direction before converting to radians.
    quadrant = (angle + 45) // 90
    reduced = angle - 90 * quadrant
    if abs(reduced) == 45:
        cosine = math.sqrt(0.5)
        sine = math.copysign(cosine, reduced)
    else:
        radians = math.radians(float(reduced))
        sine, cosine = math.sin(radians), math.cos(radians)
    return ((sine, cosine), (cosine, -sine), (-sine, -cosine),
            (-cosine, sine))[quadrant % 4]


def _unit_normal(values):
    normal = _finite_vector(values)
    if normal is None or not np.any(normal):
        raise ValueError("Plane normal is nonfinite or zero")
    scaled = normal / np.max(np.abs(normal))
    return scaled / math.hypot(*scaled)


def _angular_representative(phi, psi):
    phi = Fraction(str(float(phi))) % 360
    psi = Fraction(str(float(psi)))
    flip = psi < 0 or (psi == 0 and phi >= 180)
    if flip:
        phi, psi = (phi + 180) % 360, -psi
    if psi == 90:
        phi = Fraction(0)
    return phi, psi, -1 if flip else 1


class PlaneGeometry:
    """Project the original mesh and interpret existing catalog/cutter planes."""

    def __init__(self, vertices, faces, input_manifest, u_bounds, *, catalog_candidate=None):
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or
                faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or
                faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError("Expected a nonempty indexed triangle surface")
        used, remap = np.unique(faces, return_inverse=True)
        self.vertices = vertices[used]
        self.faces = remap.reshape(faces.shape)
        self.center = _finite_vector(input_manifest["bbox_center"])
        self.epsilon = float(input_manifest["epsilon"])
        self.length = float(input_manifest["L_input"])
        self.u_bounds = tuple(map(float, u_bounds))
        if (self.center is None or not np.isfinite(self.vertices).all() or
                not math.isfinite(self.epsilon) or self.epsilon <= 0 or
                not math.isfinite(self.length) or self.length <= 0 or
                len(self.u_bounds) != 2 or not 0 < self.u_bounds[0] < self.u_bounds[1] < 1):
            raise ValueError("Invalid input manifest or search bounds")
        self.centered = self.vertices - self.center
        self.radius = float(np.max(np.hypot.reduce(self.centered, axis=1)))
        if not math.isfinite(self.radius) or self.radius == 0:
            raise ValueError("Referenced mesh radius is nonfinite or zero")
        self.catalog_candidate = catalog_candidate

    def from_unit(self, unit):
        unit = _finite_vector(unit)
        if unit is None or np.any((unit < 0) | (unit > 1)):
            raise ValueError("Proposal must lie in the closed unit box")
        low, high = self.u_bounds
        raw_u = (low, high)[int(unit[2])] if unit[2] in (0, 1) else low + (high - low) * unit[2]
        plane = self.from_angles(360 * unit[0], 90 * unit[1], raw_u)
        plane["raw_unit"] = unit.tolist()
        canonical = plane["canonical"]
        if canonical is not None and not low <= canonical["u"] <= high:
            plane.update(geometry_status="invalid_plane",
                         geometry_reason="Canonical reflection leaves the frozen u bounds")
        return plane

    def from_grid_offset(self, phi, psi, d, *, mode="input_length"):
        """Interpret the signed offset at the raw angles used by a grid."""
        if mode not in ("input_length", "bbox_fraction"):
            raise ValueError("Unknown grid offset mode")
        offset = float(d)
        if mode == "bbox_fraction":
            offset *= self.length
        if not math.isfinite(offset):
            raise ValueError("Grid offset is nonfinite in input units")
        return self._resolve(phi, psi, None, raw_offset=offset)

    def from_angles(self, phi, psi, u):
        return self._resolve(phi, psi, u)

    def _record_canonical(self, plane, phi, psi, u):
        plane["canonical"] = _coordinates(phi, psi, u)
        low, high = self.u_bounds
        if u is not None and low <= u <= high:
            plane["unit"] = [phi / 360, float(psi) / 90, (u - low) / (high - low)]

    def _resolve(self, phi, psi, u, *, raw_offset=None):
        plane = dict.fromkeys((
            "raw", "canonical", "unit", "raw_unit", "d", "dmin", "dmax", "d_over_L_input",
            "point", "normal", "effective_d", "effective_normal", "effective_point", "candidate_id",
            "full_hash", "candidate", "explicit", "side_mapping", "placement_error",
            "placement_tolerance", "intersection_diagnostics", "geometry_reason",
        ))
        plane.update(epsilon=self.epsilon, geometry_status="invalid_plane")
        values = _finite_vector((phi, psi, 0 if u is None else u))
        if values is None or abs(values[1]) > 90:
            plane["geometry_reason"] = "Angles and u must be finite with -90 <= psi <= 90"
            return plane
        phi, psi, value = values
        canonical_phi, canonical_psi, sign = _angular_representative(phi, psi)
        s_phi, c_phi = _sincos_degrees(canonical_phi)
        s_psi, c_psi = _sincos_degrees(canonical_psi)
        normal = _unit_normal((c_psi * c_phi, c_psi * s_phi, s_psi))
        # Preserve the displayed half-open azimuth even immediately below 360°.
        phi_display = min(float(canonical_phi), math.nextafter(360.0, 0.0))
        plane["raw"] = _coordinates(phi, psi, None if u is None else value)
        canonical_u = None
        if u is None:
            plane["raw"]["d"] = raw_offset
        else:
            exact_u = Fraction(str(float(value)))
            canonical_u = float(exact_u if sign > 0 else 1 - exact_u)
        self._record_canonical(plane, phi_display, canonical_psi, canonical_u)
        projection = np.einsum("ij,j->i", self.centered, normal)
        dmin, dmax = float(projection.min()), float(projection.max())
        width = dmax - dmin
        if not math.isfinite(width) or width <= 0:
            plane["geometry_reason"] = "Referenced vertices have zero or nonfinite projection width"
            return plane
        if raw_offset is None:
            offset = dmin + canonical_u * width
        else:
            offset = sign * raw_offset
            canonical_u = (offset - dmin) / width
        if not math.isfinite(canonical_u) or not math.isfinite(offset) or not math.isfinite(offset / self.length):
            plane["geometry_reason"] = "Requested placement is unrepresentable in input coordinates"
            return plane
        if raw_offset is not None:
            plane["raw"]["u"] = canonical_u if sign > 0 else 1 - canonical_u
            self._record_canonical(plane, phi_display, canonical_psi, canonical_u)
        with np.errstate(over="ignore", invalid="ignore"):
            point = self.center + offset * normal
        plane.update(d=offset, dmin=dmin, dmax=dmax, d_over_L_input=offset / self.length,
                     normal=normal.tolist())
        if not np.isfinite(point).all():
            plane["geometry_reason"] = "Plane point is unrepresentable in input coordinates"
            return plane
        plane["point"] = point.tolist()
        explicit = {"label": "bo_plane", "point": plane["point"], "normal": plane["normal"]}
        plane["explicit"] = explicit
        if self.catalog_candidate is None:
            # Stable identity for lightweight mock runs. Production supplies the existing catalog.
            identity = "|".join(float(v).hex() for v in (*normal, offset))
            digest = hashlib.sha256(identity.encode("ascii")).hexdigest()
            identifier = "mock_cut_" + digest[:20]
            candidate = {"candidate_id": identifier, "full_hash": digest, "plane": explicit}
        else:
            candidate = self.catalog_candidate(explicit)
        cutter_plane = candidate["plane"]
        effective_normal = _unit_normal(cutter_plane["normal"])
        effective_point = _finite_vector(cutter_plane["point"])
        if effective_point is None:
            raise ValueError("Catalog returned a nonfinite plane point")
        alignment = 1 if np.dot(normal, effective_normal) >= 0 else -1
        effective_d = math.fsum(float(n) * float(p - c)
                                for n, p, c in zip(effective_normal, effective_point, self.center))
        if not math.isfinite(effective_d):
            plane["geometry_reason"] = "Effective cutter offset is nonfinite"
            return plane
        placement_error = math.hypot(*(normal - alignment * effective_normal)) * self.radius
        placement_error += abs(offset - alignment * effective_d)
        tolerance = min(self.epsilon / 16, width / 2**20, 128 * _EPS64 * self.length)
        raw_to_cutter = sign * alignment
        plane.update(candidate=candidate, candidate_id=candidate["candidate_id"], full_hash=candidate["full_hash"],
                     effective_d=effective_d, effective_normal=effective_normal.tolist(),
                     effective_point=effective_point.tolist(), placement_error=placement_error,
                     placement_tolerance=tolerance,
                     side_mapping={"raw_to_canonical_sign": sign, "canonical_to_cutter_sign": alignment,
                                   "positive_maps_to": "positive" if raw_to_cutter == 1 else "negative",
                                   "negative_maps_to": "negative" if raw_to_cutter == 1 else "positive"})
        if placement_error > tolerance:
            plane["geometry_reason"] = "Effective placement differs materially from the requested plane"
            return plane
        distances = self._distances(plane)
        if not np.isfinite(distances).all():
            plane["geometry_reason"] = "Referenced vertex distance is nonfinite"
            return plane
        guard = self._arithmetic_guard(plane)
        threshold = self.epsilon + guard
        on_band = np.abs(distances) <= threshold
        face_distances = distances[self.faces]
        crossing = (face_distances.min(axis=1) < -threshold) & (face_distances.max(axis=1) > threshold)
        plane["intersection_diagnostics"] = {
            "on_band_vertices": int(on_band.sum()),
            "possible_coplanar_faces": int(on_band[self.faces].all(axis=1).sum()),
            "strict_crossing_triangles": int(crossing.sum()),
            "arithmetic_guard": guard,
        }
        if not on_band.any() and not crossing.any():
            plane.update(geometry_status="no_intersection",
                         geometry_reason="Every triangle lies strictly on one side of the plane")
        else:
            plane["geometry_status"] = "ready"
        return plane

    def _distances(self, plane):
        return np.einsum("ij,j->i", self.vertices - plane["effective_point"], plane["effective_normal"])

    def _arithmetic_guard(self, plane):
        # Include tangent displacement of the actual point in the dot-product error bound.
        point_displacement = math.hypot(*(np.asarray(plane["effective_point"]) - self.center))
        return 16 * _EPS64 * max(self.radius, point_displacement, self.epsilon)

    def duplicate(self, plane, prior_proposals):
        """Check physical planes when available and exact coordinates before a cut exists."""
        for previous in prior_proposals:
            other = previous["plane"]
            if other is None:
                continue
            if plane["effective_normal"] is None or other["effective_normal"] is None:
                for key in ("unit", "raw_unit"):
                    if plane.get(key) is not None and plane[key] == other.get(key):
                        return {"kind": "coordinate_exact", "coordinate_field": key,
                                "trial_number": previous["trial_number"], "candidate_id": other["candidate_id"],
                                "distance_bound": None, "tolerance": None}
                continue
            n = np.asarray(plane["effective_normal"])
            d = plane["effective_d"]
            other_n = np.asarray(other["effective_normal"])
            other_d = other["effective_d"]
            sign = 1 if np.dot(n, other_n) >= 0 else -1
            delta = math.hypot(*(n - sign * other_n)) * self.radius + abs(d - sign * other_d)
            tolerance = min(self.epsilon / 64, 8 * _EPS64 * max(self.radius, abs(d), abs(other_d)))
            exact = plane["full_hash"] == other["full_hash"]
            if not exact:
                if delta > tolerance or plane["placement_error"] + other["placement_error"] > tolerance:
                    continue
                distances = self._distances(plane)
                other_distances = sign * self._distances(other)
                uncertain = delta + self._arithmetic_guard(plane) + self._arithmetic_guard(other)
                boundary = np.minimum(abs(abs(distances) - self.epsilon),
                                      abs(abs(other_distances) - self.epsilon))
                same_positive = np.array_equal(distances > self.epsilon, other_distances > self.epsilon)
                same_negative = np.array_equal(distances < -self.epsilon, other_distances < -self.epsilon)
                if np.any(boundary <= uncertain) or not (same_positive and same_negative):
                    continue
            return {"kind": "catalog_exact" if exact else "roundoff_equivalent",
                    "trial_number": previous["trial_number"], "candidate_id": other["candidate_id"],
                    "distance_bound": delta, "tolerance": tolerance}
        return None


def _seed(master, stream, trial=0):
    encoded = f"plane-cut-bo/v1/{master}/{stream}/{trial}".encode("ascii")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big") % 2**31


def _sobol_stream():
    import torch

    engine = None
    position = 0

    def draw(seed, cursor):
        nonlocal engine, position
        if engine is None:
            # SobolEngine caches its first point using the current default dtype.
            dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float64)
                engine = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=seed)
            finally:
                torch.set_default_dtype(dtype)
        if cursor > position:
            engine.fast_forward(cursor - position)
        position = cursor + 1
        return engine.draw(1, dtype=torch.float64)[0].tolist()

    return draw


@contextmanager
def _botorch_failures():
    from botorch.exceptions.errors import BotorchError, ModelFittingError

    try:
        yield
    except (BotorchError, ModelFittingError) as error:
        raise RuntimeError(f"{type(error).__name__}: {error}") from error


class _BoTorchGP:
    def __init__(self, settings, train_x, train_y, *, best_f, fit_seed, acquisition_seed):
        import torch
        from botorch.acquisition.analytic import LogExpectedImprovement
        from botorch.fit import fit_gpytorch_mll
        from botorch.models.gp_regression import SingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from botorch.optim.optimize import optimize_acqf
        from gpytorch.mlls import ExactMarginalLogLikelihood

        self.torch = torch
        self.settings = settings
        self.acquisition_seed = acquisition_seed
        self.optimize_acqf = optimize_acqf
        torch.set_num_threads(settings["threads"])
        x, y = self.tensor(train_x), self.tensor(train_y)
        self.bounds = self.tensor([[0, 0, 0], [1, 1, 1]])
        with _botorch_failures(), torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(fit_seed)
            self.model = SingleTaskGP(x, y, outcome_transform=Standardize(m=1))
            mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
            fit_gpytorch_mll(mll)
        self.model.eval()
        self.acquisition = LogExpectedImprovement(self.model, best_f=self.tensor(best_f), maximize=True)
        covariance = self.model.covar_module
        kernel = getattr(covariance, "base_kernel", covariance)
        transform = self.model.outcome_transform
        effective_parameters = {
            "lengthscale": kernel.lengthscale,
            "outputscale": getattr(covariance, "outputscale", None),
            "noise_in_standardized_space": self.model.likelihood.noise,
            "standardize_mean": transform.means,
            "standardize_std": transform.stdvs,
        }
        if any(value is not None and not torch.isfinite(value).all()
               for value in effective_parameters.values()):
            raise ValueError("GP fit returned nonfinite hyperparameters")
        self.model_info = {
            "model_type": type(self.model).__name__,
            "mll": type(mll).__name__,
            "kernel": type(kernel).__name__,
            "covariance_module": type(covariance).__name__,
            "outcome_transform": "Standardize(m=1)",
            "likelihood": type(self.model.likelihood).__name__,
            "noise_policy": "inferred",
            "fit_options": "fit_gpytorch_mll defaults",
            "hyperparameters": {
                key: value.detach().flatten().tolist() if value is not None else None
                for key, value in effective_parameters.items()
            },
        }

    def tensor(self, values):
        return self.torch.as_tensor(values, device="cpu", dtype=self.torch.float64)

    def optimize(self):
        with _botorch_failures(), self.torch.random.fork_rng(devices=[]):
            self.torch.random.default_generator.manual_seed(self.acquisition_seed)
            point, value = self.optimize_acqf(
                self.acquisition, bounds=self.bounds, q=1,
                num_restarts=self.settings["num_restarts"], raw_samples=self.settings["raw_samples"],
                options={"seed": self.acquisition_seed},
            )
        return point.detach().flatten().tolist(), float(value.detach().item())

    def score(self, unit_points):
        with _botorch_failures(), self.torch.no_grad():
            return self.acquisition(self.tensor(unit_points)[:, None, :]).flatten().tolist()

    def posterior(self, unit_points):
        # Batch q=1 queries to avoid constructing a full covariance matrix for a section.
        with _botorch_failures(), self.torch.no_grad():
            latent = self.model.posterior(self.tensor(unit_points)[:, None, :], observation_noise=False)
            return latent.mean.flatten().tolist(), latent.variance.sqrt().flatten().tolist()


def _predictions(gp, settings, observed_count, imputed_count, trial_number):
    resolution = settings["prediction_resolution"]
    axis = np.linspace(0, 1, resolution, dtype=np.float64)
    mesh_x, mesh_y = np.meshgrid(axis, axis)
    low_u, high_u = settings["u_bounds"]
    minima = np.asarray([0, 0, low_u])
    ranges = np.asarray([360, 90, high_u - low_u])
    sections = []
    for x_index, y_index, fixed_index in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        for position in settings["prediction_slices"]:
            points = np.empty((resolution**2, 3), dtype=np.float64)
            points[:, x_index], points[:, y_index] = mesh_x.ravel(), mesh_y.ravel()
            points[:, fixed_index] = position
            mean_y, std_y = gp.posterior(points)
            mean = -np.asarray(mean_y, dtype=np.float64).reshape(mesh_x.shape)
            std = np.asarray(std_y, dtype=np.float64).reshape(mesh_x.shape)
            if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 0):
                raise ValueError("GP produced nonfinite or negative-variance predictions")
            sections.append({
                "x_name": _AXES[x_index], "y_name": _AXES[y_index], "fixed_name": _AXES[fixed_index],
                "fixed_normalized": position, "fixed_value": float(minima[fixed_index] + ranges[fixed_index] * position),
                "x_values": (minima[x_index] + ranges[x_index] * axis).tolist(),
                "y_values": (minima[y_index] + ranges[y_index] * axis).tolist(),
                "mean_rms": mean.tolist(), "std_rms": std.tolist(),
            })
    return {"trial_number": trial_number, "fit_through_trial": trial_number - 1,
            "observation_count": observed_count + imputed_count,
            "observed_count": observed_count, "imputed_count": imputed_count,
            "model_ref": f"attempts/trial_{trial_number:04d}/proposal.json",
            "sections": sections}


def _training_data(observations):
    x = np.asarray([row["unit"] for row in observations], dtype=np.float64)
    y = -np.asarray([[row["normalized_rms"]] for row in observations], dtype=np.float64)
    if (x.shape != (len(observations), 3) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)) or
            not np.isfinite(y).all() or np.any(y > 0)):
        raise ValueError("Invalid committed GP training data")
    if len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Duplicate GP training coordinates")
    with np.errstate(over="ignore", invalid="ignore"):
        std = float(y.std(ddof=1))
    if not math.isfinite(std) or std < max(1e-8, 64 * _EPS64 * abs(y).max()):
        raise ValueError("Observation scale is flat or unstable for Standardize(m=1)")
    return x, y


def propose(settings, geometry, prior_proposals, observations, *, trial_number, sobol_cursor,
            sobol_draw=None, fit_gp=None):
    """Select one trial and return its JSON-compatible proposal and model evidence.

    The supplied training rows represent committed trials. Observed-ineligible
    rows carry an imputed value and imputed=True. Test callbacks implement
    draw(seed, cursor) or fit(settings, X, Y, best_f=..., fit_seed=..., acquisition_seed=...).
    X and Y are CPU binary64 arrays and the fit result exposes optimize, score and posterior.
    """
    started = time.monotonic()
    observations = sorted(observations, key=lambda row: row["trial_number"])
    observed_mask = np.asarray([not row.get("imputed", False) for row in observations], dtype=bool)
    observed_count = int(observed_mask.sum())
    imputed_count = len(observations) - observed_count
    seeds = {"master": settings["seed"], "sobol": _seed(settings["seed"], "sobol"),
             "fit": _seed(settings["seed"], "fit", trial_number),
             "acquisition": _seed(settings["seed"], "acquisition", trial_number),
             "evaluation": settings.get("evaluation_seed")}
    diagnostic = {"observed_count": observed_count, "imputed_count": imputed_count,
                  "rejected_proposals": [], "fit_reason": None, "acquisition_reason": None,
                  "prediction_reason": None, "warnings": []}
    proposal = {"plane": None, "model": None, "predictions": None, "proposal_source": None,
                "proposal_reason": None, "sobol_cursor_before": sobol_cursor, "seeds": seeds,
                "diagnostics": diagnostic, "fit_elapsed_seconds": None, "acquisition_value": None}
    cursor = sobol_cursor
    last_plane = None
    draw = sobol_draw

    def select(unit, source):
        nonlocal last_plane
        values = _finite_vector(unit)
        if values is None or np.any((values < 0) | (values > 1)):
            rejected = ([float(v) if math.isfinite(v) else None for v in unit]
                        if isinstance(unit, (list, tuple)) and
                        all(isinstance(v, (float, int)) for v in unit) else None)
            diagnostic["rejected_proposals"].append({"source": source, "raw_unit": rejected,
                                                      "reason": "nonfinite_or_outside_unit_box"})
            return None
        plane = geometry.from_unit(values)
        last_plane = plane
        duplicate = geometry.duplicate(plane, prior_proposals)
        if duplicate is not None:
            diagnostic["rejected_proposals"].append({"source": source, "raw_unit": values.tolist(),
                                                      "reason": "duplicate", "match": duplicate})
            return None
        return plane

    def next_sobol(source):
        nonlocal cursor, draw
        if draw is None:
            draw = _sobol_stream()
        unit = draw(seeds["sobol"], cursor)
        cursor += 1
        return select(unit, source)

    def finish(plane, source, score=None):
        if plane is None:
            proposal["proposal_reason"] = "No distinct, finite proposal within the configured search limit"
            plane = last_plane
            if plane is None:
                plane = geometry.from_angles(math.nan, math.nan, math.nan)
                plane.update(geometry_status="proposal_exhausted", geometry_reason=proposal["proposal_reason"])
        proposal.update(plane=plane, proposal_source=source, acquisition_value=score,
                        sobol_cursor_after=cursor, proposal_elapsed_seconds=time.monotonic() - started)
        return proposal

    if trial_number <= settings["initial_sobol_attempts"] or observed_count < settings["min_valid_observations"]:
        initial = trial_number <= settings["initial_sobol_attempts"]
        source = "initial_sobol" if initial else "sobol_completion"
        diagnostic["prediction_reason"] = ("Initial Sobol budget" if initial else
                                           "Fewer than the required Observed-eligible results")
        for _ in range(1 + settings["max_sobol_fallback"]):
            plane = next_sobol(source)
            if plane is not None:
                return finish(plane, source)
        return finish(None, "proposal_exhausted")

    gp = None
    fit_started = time.monotonic()
    model = {"training_observations": observations, "target": "-normalized_rms",
             "observed_count": observed_count, "imputed_count": imputed_count,
             "model_type": "SingleTaskGP", "fit_status": "failed", "fit_reason": None,
             "log_ei": {"type": "LogExpectedImprovement", "q": 1, "maximize": True,
                        "bounds": [[0, 0, 0], [1, 1, 1]], "best_f": None,
                        "num_restarts": settings["num_restarts"], "raw_samples": settings["raw_samples"]},
             "distance_limitations": "Euclidean box distances do not identify the azimuth seam, pole or equatorial reflections"}
    proposal["model"] = model
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            x, y = _training_data(observations)
            best_f = float(y[observed_mask].max())
            model["log_ei"]["best_f"] = best_f
            gp = (fit_gp or _BoTorchGP)(settings, x, y, best_f=best_f, fit_seed=seeds["fit"],
                                        acquisition_seed=seeds["acquisition"])
            model.update(gp.model_info, fit_status="fitted")
        except ImportError:
            raise
        except (ArithmeticError, RuntimeError, ValueError) as error:
            diagnostic["fit_reason"] = model["fit_reason"] = f"{type(error).__name__}: {error}"
        finally:
            proposal["fit_elapsed_seconds"] = time.monotonic() - fit_started
        if gp is not None:
            try:
                proposal["predictions"] = _predictions(gp, settings, observed_count, imputed_count, trial_number)
            except (ArithmeticError, RuntimeError, ValueError) as error:
                diagnostic["prediction_reason"] = f"{type(error).__name__}: {error}"
            try:
                unit, score = gp.optimize()
                if not math.isfinite(score):
                    raise ValueError("LogEI optimizer returned a nonfinite acquisition value")
                diagnostic["acquisition_raw_value"] = score
            except (ArithmeticError, RuntimeError, ValueError) as error:
                diagnostic["acquisition_reason"] = f"{type(error).__name__}: {error}"
            else:
                plane = select(unit, "log_ei")
                if plane is not None:
                    try:
                        canonical_score = float(gp.score([plane["unit"]])[0]) if plane["unit"] is not None else score
                        if not math.isfinite(canonical_score):
                            raise ValueError("LogEI at the canonical proposal is nonfinite")
                    except (ArithmeticError, RuntimeError, ValueError) as error:
                        diagnostic["acquisition_reason"] = f"{type(error).__name__}: {error}"
                    else:
                        diagnostic["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
                        return finish(plane, "log_ei", canonical_score)
                else:
                    diagnostic["acquisition_reason"] = "LogEI optimizer proposed a duplicate or invalid box coordinate"
        else:
            diagnostic["prediction_reason"] = diagnostic["fit_reason"]

        alternatives = []
        for _ in range(settings["max_sobol_fallback"]):
            plane = next_sobol("sobol_fallback")
            if plane is not None:
                if gp is None:
                    diagnostic["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
                    return finish(plane, "sobol_fallback")
                alternatives.append(plane)
        if alternatives:
            indexed = [(i, p["unit"]) for i, p in enumerate(alternatives) if p["unit"] is not None]
            finite_scores = []
            if indexed:
                try:
                    scores = gp.score([unit for _, unit in indexed])
                    finite_scores = [(float(score), index) for score, (index, _) in zip(scores, indexed)
                                     if math.isfinite(score)]
                except (ArithmeticError, RuntimeError, ValueError) as error:
                    diagnostic["fallback_score_reason"] = f"{type(error).__name__}: {error}"
            by_index = {index: score for score, index in finite_scores}
            diagnostic["fallback_candidates"] = [
                {"raw_unit": plane["raw_unit"], "candidate_id": plane["candidate_id"],
                 "acquisition_value": by_index.get(index)}
                for index, plane in enumerate(alternatives)
            ]
            if finite_scores:
                score, index = max(finite_scores, key=lambda pair: (pair[0], -pair[1]))
                diagnostic["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
                return finish(alternatives[index], "log_ei_sobol_fallback", score)
            diagnostic.setdefault("fallback_score_reason", "No finite LogEI value on the Sobol reserve")
            diagnostic["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
            return finish(alternatives[0], "sobol_fallback")
        diagnostic["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
    return finish(None, "proposal_exhausted")

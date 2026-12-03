"""Reproducible area-sampled distances to triangle surfaces for batch design.

Only NumPy is required. MeshFEM's triangle FieldSampler is used when importable;
otherwise a NumPy bounding-volume hierarchy keeps queries bounded in memory.
Closest points are on triangle interiors or edges, never just mesh vertices.
The reported maximum is a sample maximum, not a Hausdorff distance.
"""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np


DISTANCE_DEFINITION = "area_uniform_triangle_surface_distance_v1"


def _positive_finite(value):
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) > 0)


def _nonnegative_finite(value):
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(float(value)) and float(value) >= 0)


def _validate_sampling(sample_count, seed):
    if not isinstance(sample_count, Integral) or isinstance(sample_count, bool) or sample_count < 1:
        raise ValueError("sample_count must be a positive integer")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")


def _closest_pairs(points, triangles):
    """Closest points for the Cartesian product of points and valid triangles."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    ap = points[:, None, :] - a[None, :, :]
    normal = np.cross(ab, ac)
    normal2 = np.einsum("ij,ij->i", normal, normal)
    v = np.einsum("mnj,nj->mn", np.cross(ap, ac), normal) / normal2
    w = np.einsum("mnj,nj->mn", np.cross(ab, ap), normal) / normal2
    projected = a + v[:, :, None] * ab + w[:, :, None] * ac
    delta = points[:, None, :] - projected
    best = np.einsum("mnj,mnj->mn", delta, delta)
    interior = (v >= 0) & (w >= 0) & (v + w <= 1)
    best = np.where(interior, best, np.inf)
    closest = projected
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        offset = points[:, None, :] - start
        t = np.einsum("mnj,nj->mn", offset, edge) / np.einsum("ij,ij->i", edge, edge)
        q = start + np.clip(t, 0, 1)[:, :, None] * edge
        d = points[:, None, :] - q
        d2 = np.einsum("mnj,mnj->mn", d, d)
        improve = d2 < best
        closest = np.where(improve[:, :, None], q, closest)
        best = np.minimum(best, d2)
    return closest, best


class _TriangleSurface:
    def __init__(self, vertices, faces):
        self.vertices = np.asarray(vertices, dtype=float)
        raw_faces = np.asarray(faces)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or len(self.vertices) < 3:
            raise ValueError("vertices must have shape (N, 3), with N >= 3")
        if not np.isfinite(self.vertices).all():
            raise ValueError("vertices contain non-finite coordinates")
        if raw_faces.ndim != 2 or raw_faces.shape[1] != 3 or len(raw_faces) < 1:
            raise ValueError("faces must have shape (M, 3), with M >= 1")
        if raw_faces.dtype.kind not in "iu":
            raise ValueError("face indices must be integers")
        if np.any(raw_faces < 0) or np.any(raw_faces >= len(self.vertices)):
            raise ValueError("face indices are out of bounds")
        self.faces = raw_faces.astype(np.int64, copy=False)
        self.triangles = self.vertices[self.faces]
        edges = self.triangles[:, 1:] - self.triangles[:, :1]
        with np.errstate(over="ignore", invalid="ignore"):
            normals = np.cross(edges[:, 0], edges[:, 1])
            self.areas = 0.5 * np.linalg.norm(normals, axis=1)
            self.area = float(np.sum(self.areas))
        if not np.isfinite(self.areas).all() or not math.isfinite(self.area):
            raise ValueError("triangle area is not finite")
        if np.any(self.areas <= 0) or self.area <= 0:
            raise ValueError("surface contains a degenerate triangle or has zero area")
        self.native = None
        self.backend = "triangle_bvh_numpy"
        try:
            import field_sampler
            self.native = field_sampler.FieldSampler(self.vertices, self.faces)
        except (ImportError, OSError, TypeError, ValueError, RuntimeError):
            pass
        if self.native is not None:
            self.backend = "meshfem_field_sampler_triangle_surface"
            return
        self.nodes = []
        lower = self.triangles.min(axis=1)
        upper = self.triangles.max(axis=1)
        centers = lower * 0.5 + upper * 0.5

        def build(ids):
            node_id = len(self.nodes)
            node = [lower[ids].min(axis=0), upper[ids].max(axis=0), None, None, None]
            self.nodes.append(node)
            if len(ids) <= 16:
                node[4] = ids
            else:
                axis = int(np.argmax(np.ptp(centers[ids], axis=0)))
                split = len(ids) // 2
                order = ids[np.argpartition(centers[ids, axis], split)]
                node[2], node[3] = build(order[:split]), build(order[split:])
            return node_id

        build(np.arange(len(self.faces)))

    def sample(self, sample_count, rng):
        triangle_ids = rng.choice(len(self.faces), size=sample_count, p=self.areas / self.area)
        triangles = self.triangles[triangle_ids]
        r = rng.random((sample_count, 2))
        root = np.sqrt(r[:, 0])
        bary = np.column_stack((1 - root, root * (1 - r[:, 1]), root * r[:, 1]))
        return np.einsum("ij,ijk->ik", bary, triangles)

    def closest(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("query points must be a finite array of shape (N, 3)")
        if self.native is not None and len(points):
            face_ids, nearest = self.native.closestElementAndPoint(points)
            nearest, face_ids = np.asarray(nearest), np.asarray(face_ids)
            if (nearest.shape != points.shape or face_ids.shape != (len(points),)
                    or not np.isfinite(nearest).all()
                    or np.any(face_ids < 0) or np.any(face_ids >= len(self.faces))):
                raise ValueError("FieldSampler returned invalid closest points")
            return nearest, np.linalg.norm(points - nearest, axis=1), face_ids
        nearest = np.empty_like(points)
        distances2 = np.empty(len(points))
        face_ids = np.empty(len(points), dtype=np.int64)

        def box_distance2(query, node):
            d = np.maximum(np.maximum(node[0] - query, query - node[1]), 0)
            return np.einsum("ij,ij->i", d, d)

        for begin in range(0, len(points), 1024):
            p = points[begin:begin + 1024]
            q, d2 = _closest_pairs(p, self.triangles[:1])
            best = d2[:, 0].copy()
            best_q = q[:, 0].copy()
            best_ids = np.zeros(len(p), dtype=np.int64)
            stack = [(0, np.arange(len(p)))]
            while stack:
                node_id, ids = stack.pop()
                if not len(ids):
                    continue
                node = self.nodes[node_id]
                # Roundoff at an AABB boundary must not discard the true minimum.
                bound = box_distance2(p[ids], node)
                ids = ids[bound <= best[ids] * (1 + 1e-14) + np.finfo(float).tiny]
                if not len(ids):
                    continue
                if node[4] is not None:
                    triangle_ids = node[4]
                    candidates, d2 = _closest_pairs(p[ids], self.triangles[triangle_ids])
                    local = np.argmin(d2, axis=1)
                    row = np.arange(len(ids))
                    improve = d2[row, local] < best[ids]
                    changed = ids[improve]
                    best[changed] = d2[row[improve], local[improve]]
                    best_q[changed] = candidates[row[improve], local[improve]]
                    best_ids[changed] = triangle_ids[local[improve]]
                else:
                    left, right = node[2], node[3]
                    left_first = box_distance2(p[ids], self.nodes[left]) <= box_distance2(p[ids], self.nodes[right])
                    near_left, near_right = ids[left_first], ids[~left_first]
                    # Each point visits its closer child before its farther child.
                    stack.extend(((right, near_left), (left, near_right),
                                  (left, near_left), (right, near_right)))
            nearest[begin:begin + len(p)] = best_q
            distances2[begin:begin + len(p)] = best
            face_ids[begin:begin + len(p)] = best_ids
        return nearest, np.sqrt(distances2), face_ids


def triangle_surface_closest_points(points, vertices, faces):
    """Return ``(closest_points, distances, face_indices)`` for exact triangles.

    Invalid/empty/degenerate meshes raise ValueError. The BVH is rebuilt on each
    call; evaluate_shape_error shares one hierarchy per surface internally.
    """
    return _TriangleSurface(vertices, faces).closest(points)


def sample_surface_points(vertices, faces, *, sample_count=10000, seed=0):
    """Sample a triangle mesh uniformly in area; return an (N, 3) array."""
    _validate_sampling(sample_count, seed)
    return _TriangleSurface(vertices, faces).sample(int(sample_count), np.random.default_rng(int(seed)))


def evaluate_shape_error(source_vertices, source_faces, target_vertices, target_faces,
                         *, sample_count=10000, seed=0, unit="unspecified",
                         surface_kind="mid_surface"):
    """Evaluate both directions with independent, reproducible area samples.

    ``forward`` is the final evaluation surface to its corresponding target;
    ``reverse`` samples that target and measures coverage by the final surface.
    Mesh/numeric errors produce a JSON-safe invalid result; invalid sampling
    settings raise ValueError. No alignment or registration is performed.
    """
    _validate_sampling(sample_count, seed)
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit must be a nonempty string")
    if not isinstance(surface_kind, str) or not surface_kind.strip():
        raise ValueError("surface_kind must be a nonempty string")
    result = {
        "valid": False, "definition": DISTANCE_DEFINITION,
        "unit": unit, "surface_kind": surface_kind,
        "seed": int(seed), "sample_count": int(sample_count),
        "sampling": "uniform_surface_area", "closest_point_method": None,
        "sample_max_is_hausdorff": False, "source_area": None, "target_area": None,
        "forward": None, "reverse": None,
    }
    try:
        source = _TriangleSurface(source_vertices, source_faces)
        result["source_area"] = source.area
        target = _TriangleSurface(target_vertices, target_faces)
        result["target_area"] = target.area
        result["closest_point_method"] = target.backend if target.backend == source.backend else "triangle_surface_mixed"
        for stream, (name, start, end) in enumerate((("forward", source, target), ("reverse", target, source))):
            rng = np.random.default_rng(np.random.SeedSequence([int(seed), stream]))
            samples = start.sample(int(sample_count), rng)
            _, distances, _ = end.closest(samples)
            # Scaling avoids intermediate overflow in mean(d**2).
            maximum = float(np.max(distances))
            rms = maximum * math.sqrt(float(np.mean((distances / maximum) ** 2))) if maximum else 0.0
            p95 = float(np.percentile(distances, 95))
            if not all(math.isfinite(x) for x in (rms, p95, maximum)):
                raise ValueError("distance evaluation produced non-finite values")
            result[name] = {
                "valid": True, "rms": rms, "p95": p95, "sample_max": maximum,
                "sample_count": int(sample_count), "seed": int(seed), "sampling_stream": name,
                "source_area": start.area, "target_area": end.area,
                "closest_point_method": end.backend,
            }
        result["valid"] = True
    except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
        result["reason"] = str(exc)
        result["forward"] = result["reverse"] = None
    return result


def _valid_direction(metric, name):
    direction = metric.get(name)
    return (isinstance(direction, dict) and direction.get("valid", True)
            and _nonnegative_finite(direction.get("rms"))
            and _positive_finite(direction.get("source_area")))


def _weighted_direction(records, name, intended_ids):
    valid = [(part_id, metric[name]) for part_id, metric in records if _valid_direction(metric, name)]
    selected_ids = [part_id for part_id, _ in valid]
    missing_ids = [part_id for part_id in intended_ids if part_id not in selected_ids]
    if not valid:
        return {"valid": False, "rms": None, "source_area": 0.0, "sample_count": 0,
                "part_ids": [], "missing_part_ids": missing_ids}
    areas = [float(direction["source_area"]) for _, direction in valid]
    total = _finite_sum(areas)
    area_scale = max(areas)
    normalized_total = math.fsum(area / area_scale for area in areas)
    largest = max(float(direction["rms"]) for _, direction in valid)
    rms = (largest * math.sqrt(math.fsum((area / area_scale / normalized_total) * (float(direction["rms"]) / largest) ** 2
                                        for area, (_, direction) in zip(areas, valid)))) if largest else 0.0
    return {"valid": True, "rms": rms, "source_area": total,
            "sample_count": sum(int(direction["sample_count"]) for _, direction in valid
                                if isinstance(direction.get("sample_count"), Integral)
                                and direction["sample_count"] >= 0),
            "part_ids": selected_ids, "missing_part_ids": missing_ids}


def _finite_sum(values):
    try:
        total = math.fsum(values)
        return total if math.isfinite(total) else None
    except OverflowError:
        return None


def _target_area(record, metric):
    # Evaluated target geometry is authoritative after optional subdivision.
    for value in (metric.get("target_area"), (metric.get("forward") or {}).get("target_area"),
                  record.get("target_area")):
        if _positive_finite(value):
            return float(value)
    return None


def aggregate_results(results):
    """Area-weight valid metrics, grouped by definition, unit, and surface kind.

    Each record has ``part_id``, ``metrics`` (or None), and ``target_area`` when
    known. Set ``unit``/``surface_kind`` on failed records when mixing settings.
    Coverage is null if any compatible intended target area is unknown. No
    pooled percentile is claimed from per-part percentiles.
    """
    results = list(results)
    records = []
    ids = []
    grouped = {}
    for index, record in enumerate(results):
        part_id = str(record.get("part_id", index))
        if part_id in ids:
            raise ValueError("duplicate part_id: " + part_id)
        ids.append(part_id)
        metric = record.get("metrics")
        metric = metric if isinstance(metric, dict) else {}
        records.append((part_id, record, metric))
        if not metric.get("valid") or not _valid_direction(metric, "forward"):
            continue
        key = (metric.get("definition", DISTANCE_DEFINITION), metric.get("unit"), metric.get("surface_kind"))
        if not all(isinstance(value, str) and value for value in key):
            continue
        grouped.setdefault(key, []).append((part_id, metric))

    groups = []
    valid_ids = set()
    for (definition, unit, kind), selected in grouped.items():
        selected_ids = [part_id for part_id, _ in selected]
        valid_ids.update(selected_ids)
        known_areas, unknown_ids = [], []
        compatible_ids = []
        for part_id, record, metric in records:
            record_unit = metric.get("unit", record.get("unit"))
            record_kind = metric.get("surface_kind", record.get("surface_kind"))
            record_definition = metric.get("definition", record.get("definition"))
            if ((record_unit is not None and record_unit != unit)
                    or (record_kind is not None and record_kind != kind)
                    or (record_definition is not None and record_definition != definition)):
                continue
            compatible_ids.append(part_id)
            area = _target_area(record, metric)
            if area is not None:
                known_areas.append(area)
            else:
                unknown_ids.append(part_id)
        evaluated_areas = [_target_area(record, metric) for part_id, record, metric in records if part_id in selected_ids]
        evaluated_area = _finite_sum(evaluated_areas) if all(area is not None for area in evaluated_areas) else None
        expected_area = _finite_sum(known_areas) if not unknown_ids else None
        coverage = (min(1., evaluated_area / expected_area)
                    if expected_area and evaluated_area is not None else None)
        groups.append({
            "definition": definition, "unit": unit, "surface_kind": kind,
            "part_ids": selected_ids, "missing_part_ids": [part_id for part_id in ids if part_id not in selected_ids],
            "compatible_part_ids": compatible_ids,
            "forward": _weighted_direction(selected, "forward", compatible_ids),
            "reverse": _weighted_direction(selected, "reverse", compatible_ids),
            "evaluated_target_area": evaluated_area, "expected_target_area": expected_area,
            "target_area_coverage": coverage, "unknown_target_area_part_ids": unknown_ids,
        })
    return {"valid": bool(groups), "groups": groups, "part_ids": ids,
            "missing_part_ids": [part_id for part_id in ids if part_id not in valid_ids],
            "forward_rms": groups[0]["forward"]["rms"] if len(groups) == 1 else None,
            "reverse_rms": groups[0]["reverse"]["rms"] if len(groups) == 1 else None}

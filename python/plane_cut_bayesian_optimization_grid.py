"""Plan a bounded grid inside the union of predicted and observed low-RMS regions."""
from __future__ import annotations

from itertools import product
import math

import numpy as np
from scipy.ndimage import label


_AXES = ("phi_deg", "psi_deg", "u")
_TOLERANCE = 1e-12


def _normals(points):
    phi, psi = np.deg2rad(points[:, :2]).T
    cosine = np.cos(psi)
    return np.column_stack((cosine * np.cos(phi), cosine * np.sin(phi), np.sin(psi)))


def _unit(points, u_bounds):
    low, high = u_bounds
    return (points - (0.0, 0.0, low)) / (360.0, 90.0, high - low)


def _canonical(points):
    """Convert an array of angle/position coordinates into the BO plane convention."""
    points = points.copy()
    points[:, 0] %= 360.0
    flip = (points[:, 1] < 0) | ((points[:, 1] == 0) & (points[:, 0] >= 180))
    points[flip] = ((points[flip] * (1.0, -1.0, -1.0)) + (180.0, 0.0, 1.0))
    points[:, 0] %= 360.0
    points[points[:, 1] == 90, 0] = 0.0
    return points


def _prediction(centers, settings, gp):
    if gp is None:
        return None, None, None
    units = _unit(centers, settings["u_bounds"])
    try:
        predicted = -np.concatenate([np.asarray(gp.posterior(units[i:i + 1024])[0], dtype=float)
                                     for i in range(0, len(units), 1024)])
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        return None, None, str(exc)
    finite = np.isfinite(predicted)
    if predicted.shape != (len(centers),) or not finite.any():
        return None, None, "No finite predicted RMS on the coarse grid"
    minimum = float(predicted[finite].min())
    upper = float(np.percentile(predicted[finite], 95))
    alpha = settings["local_grid"]["alpha"]
    threshold = minimum + alpha * (upper - minimum)
    chosen = finite & (predicted <= threshold)
    return {"min_rms": minimum, "percentile_95_rms": upper, "threshold_rms": threshold,
            "alpha": alpha, "selected_cells": int(chosen.sum()),
            "resolution": settings["local_grid"]["prediction_resolution"]}, (predicted, chosen), None


def _contains_cap(points, center, cos_radius, u_radius):
    dots = _normals(points) @ _normals(center[None, :])[0]
    return (((dots >= cos_radius - _TOLERANCE) & (abs(points[:, 2] - center[2]) <= u_radius + _TOLERANCE))
            | ((dots <= -cos_radius + _TOLERANCE)
               & (abs(points[:, 2] - (1.0 - center[2])) <= u_radius + _TOLERANCE)))


def _centers(observations, settings, cos_radius, limit):
    if limit <= 0:
        return []
    observed = sorted(observations, key=lambda row: (row["normalized_rms"], row["trial_number"]))
    unit = np.asarray([row["unit"] for row in observed], dtype=float)
    low, high = settings["u_bounds"]
    points = unit * (360.0, 90.0, high - low) + (0.0, 0.0, low)
    result = []
    for row, point in zip(observed, points):
        if not any(_contains_cap(point[None, :], center, cos_radius, settings["local_grid"]["u_radius"])[0]
                   for _, center, _ in result):
            result.append((row["trial_number"], point, row["normalized_rms"]))
            if len(result) == limit:
                break
    return result


def _union(parents, a, b):
    if a and b:
        a, b = _root(parents, a), _root(parents, b)
        parents[max(a, b)] = min(a, b)


def _root(parents, index):
    while index != parents[index]:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


def _angular_connections(labels, edges, parents):
    """Join the azimuth seam and the equivalent pole and equatorial boundaries."""
    for a, b in zip(labels[0].flat, labels[-1].flat):
        _union(parents, a, b)
    for row in labels[:, -1, :].T:
        present = row[row > 0]
        if len(present):
            for other in present[1:]:
                _union(parents, present[0], other)
    phi, _, u = edges
    for i, k in np.argwhere(labels[:, 0, :]):
        a = labels[i, 0, k]
        lo, hi = (phi[i] + 180) % 360, (phi[i] + 180) % 360 + (phi[i + 1] - phi[i])
        angular = (((phi[1:] >= lo - _TOLERANCE) & (phi[:-1] <= hi + _TOLERANCE))
                   | ((phi[1:] + 360 >= lo - _TOLERANCE) & (phi[:-1] + 360 <= hi + _TOLERANCE)))
        positions = (u[1:] >= 1 - u[k + 1] - _TOLERANCE) & (u[:-1] <= 1 - u[k] + _TOLERANCE)
        for b in np.unique(labels[angular, 0, :][:, positions]):
            _union(parents, a, b)


def _cap_charts(center, radius, u_radius, u_bounds):
    """Upper-hemisphere charts for both orientations of one physical cap."""
    phi, psi, u = center
    for oriented in (center, np.array(((phi + 180) % 360, -psi, 1 - u))):
        p, s, t = oriented
        low, high = max(u_bounds[0], t - u_radius), min(u_bounds[1], t + u_radius)
        bottom, top = max(0.0, s - radius), min(90.0, s + radius)
        if low > high or bottom > top:
            continue
        if s + radius >= 90 or s - radius <= -90:
            azimuth = (0.0, 360.0)
        else:
            half = math.degrees(math.asin(min(1.0, math.sin(math.radians(radius)) / math.cos(math.radians(s)))))
            azimuth = (p - half, p + half)
        yield oriented, np.array(((azimuth[0], bottom, low), (azimuth[1], top, high)))


def _touching_cells(boxes, chart, cos_radius):
    center, cap_bounds = chart
    middle_phi = boxes[:, :, 0].mean(axis=1)
    delta = abs((center[0] - middle_phi + 180) % 360 - 180)
    delta = np.maximum(0.0, delta - ((boxes[:, 1, 0] - boxes[:, 0, 0]) / 2))
    psi = math.radians(center[1])
    a, b = math.sin(psi), math.cos(psi) * np.cos(np.deg2rad(delta))
    bottom, top = np.deg2rad(boxes[:, :, 1]).T
    stationary = np.clip(np.arctan2(a, b), bottom, top)
    maximum = np.maximum.reduce([a * np.sin(x) + b * np.cos(x) for x in (bottom, stationary, top)])
    return ((maximum >= cos_radius - _TOLERANCE)
            & (boxes[:, 1, 2] >= cap_bounds[0, 2] - _TOLERANCE)
            & (boxes[:, 0, 2] <= cap_bounds[1, 2] + _TOLERANCE))


def _caps_intersect(first, second, cos_radius):
    """Check cap overlap on the exposed hemisphere and common position interval."""
    for c1, b1 in first:
        for c2, b2 in second:
            if max(b1[0, 2], b2[0, 2]) > min(b1[1, 2], b2[1, 2]) + _TOLERANCE:
                continue
            n1, n2 = _normals(np.vstack((c1, c2)))
            dot = float(n1 @ n2)
            if dot < 2 * cos_radius**2 - 1 - _TOLERANCE:
                continue
            # Maximum height on an intersection occurs at the pole, on one
            # cap's top edge, or on the intersection of both circular edges.
            if min(n1[2], n2[2]) >= cos_radius - _TOLERANCE:
                return True
            radial = math.sqrt(max(0.0, 1 - cos_radius**2))
            for own, other in ((n1, n2), (n2, n1)):
                tangent = np.array((0.0, 0.0, 1.0)) - own[2] * own
                norm = float(np.linalg.norm(tangent))
                if norm > _TOLERANCE:
                    top = own * cos_radius + tangent * (radial / norm)
                    if top[2] >= -_TOLERANCE and other @ top >= cos_radius - _TOLERANCE:
                        return True
            cross = np.cross(n1, n2)
            span = float(np.linalg.norm(cross))
            if span <= _TOLERANCE or 1 + dot <= _TOLERANCE:
                # Parallel admitted charts have a common upper point, even
                # when coincident or opposite 90° caps meet only on an edge.
                return True
            midpoint = (n1 + n2) * (cos_radius / (1 + dot))
            side = math.sqrt(max(0.0, 1 - float(midpoint @ midpoint)))
            if midpoint[2] + abs(cross[2]) * (side / span) >= -_TOLERANCE:
                return True
    return False


def _cell_contains(points, lookup, edges):
    if not len(points):
        return np.zeros(0, dtype=bool)
    # Include both incident cells whenever a coordinate is on a cell edge.
    low = np.array([axis[0] for axis in edges])
    step = np.array([axis[1] - axis[0] for axis in edges])
    scaled = (points - low) / step
    lower = np.floor(scaled - _TOLERANCE).astype(int)
    upper = np.floor(scaled + _TOLERANCE).astype(int)
    found = np.zeros(len(points), dtype=bool)
    for use_upper in product((False, True), repeat=3):
        i, j, k = np.where(use_upper, upper, lower).T
        found |= lookup[i % lookup.shape[0], np.clip(j, 0, lookup.shape[1] - 1), np.clip(k, 0, lookup.shape[2] - 1)]
    return found


def _inside(points, lookup, edges, centers, cos_radius, u_radius):
    # The edges of folded charts remain part of the same physical region.
    found = _cell_contains(points, lookup, edges)
    at_equator = (abs(points[:, 1]) <= _TOLERANCE) & ~found
    if at_equator.any():
        opposite = points[at_equator] * (1, 1, -1) + (180, 0, 1)
        found[at_equator] = ((opposite[:, 2] >= edges[2][0]) & (opposite[:, 2] <= edges[2][-1])
                             & _cell_contains(opposite, lookup, edges))
    at_pole = (abs(points[:, 1] - 90) <= _TOLERANCE) & ~found
    if at_pole.any():
        offsets = points[at_pole, 2]
        boundaries = edges[2]
        incident = (offsets[:, None] >= boundaries[:-1] - _TOLERANCE) & (offsets[:, None] <= boundaries[1:] + _TOLERANCE)
        found[at_pole] = np.any(incident & lookup[:, -1, :].any(axis=0), axis=1)
    for center in centers:
        found |= _contains_cap(points, center, cos_radius, u_radius)
    return found


def _cap_points(center, theta, bearing, u):
    normal = _normals(center[None, :])[0]
    p, s = np.deg2rad(center[:2])
    across = np.array((-math.sin(p), math.cos(p), 0.0))
    upwards = np.array((-math.sin(s) * math.cos(p), -math.sin(s) * math.sin(p), math.cos(s)))
    points = (np.cos(theta)[:, None] * normal +
              np.sin(theta)[:, None] * (np.cos(bearing)[:, None] * across + np.sin(bearing)[:, None] * upwards))
    azimuth = np.rad2deg(np.arctan2(points[:, 1], points[:, 0]))
    elevation = np.rad2deg(np.arctan2(points[:, 2], np.hypot(points[:, 0], points[:, 1])))
    return _canonical(np.column_stack((azimuth, elevation, u)))


def _cap_size(center, prior_centers, lookup, edges, cos_radius, u_radius):
    # Deterministic quadrature of the cap portion not already in the union.
    count = 256
    index = np.arange(count, dtype=float) + 0.5
    theta = np.arccos(1 - (1 - cos_radius) * index / count)
    bearing = (index * (math.sqrt(5) - 1) / 2 % 1) * 2 * math.pi
    u = center[2] - u_radius + 2 * u_radius * (index * (math.sqrt(2) - 1) % 1)
    points = _cap_points(center, theta, bearing, u)
    eligible = (points[:, 2] >= edges[2][0]) & (points[:, 2] <= edges[2][-1])
    covered = _inside(points, lookup, edges, prior_centers, cos_radius, u_radius)
    return 4 * math.pi * (1 - cos_radius) * u_radius * float(np.mean(eligible & ~covered))


def _unwrap_interval(intervals):
    """Find the shortest containing interval by cutting at the largest uncovered gap."""
    pieces = []
    for low, high in intervals:
        if high - low >= 360 - _TOLERANCE:
            return (0.0, 360.0)
        start, stop = low % 360, low % 360 + (high - low)
        pieces.append((start, min(stop, 360.0)))
        if stop > 360:
            pieces.append((0.0, stop - 360))
    merged = []
    for start, stop in sorted(pieces):
        if merged and start <= merged[-1][1] + _TOLERANCE:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    _, begin, end = max((begin - end, begin, end) for end, begin in
                        zip([p[1] for p in merged], [p[0] for p in merged[1:]] + [merged[0][0] + 360]))
    start = begin % 360
    return (float(start), float(start + (end - begin + 360)))


def _regions(labels, edges, prediction, anchors, charts, cos_radius, u_radius):
    count = int(labels.max())
    parents = np.arange(count + len(anchors) + 1, dtype=int)
    _angular_connections(labels, edges, parents)
    indices = np.argwhere(labels > 0)
    ids = tuple(indices.T)
    box_low = np.column_stack([axis[i] for axis, i in zip(edges, ids)])
    box_high = np.column_stack([axis[i + 1] for axis, i in zip(edges, ids)])
    boxes = np.stack((box_low, box_high), axis=1)
    cell_labels = labels[ids]
    for i, cap in enumerate(charts):
        for chart in cap:
            for index in np.unique(cell_labels[_touching_cells(boxes, chart, cos_radius)]):
                _union(parents, count + i + 1, index)
        for j, other in enumerate(charts[:i]):
            if _caps_intersect(cap, other, cos_radius):
                _union(parents, count + i + 1, count + j + 1)

    roots = np.array([_root(parents, i) for i in range(len(parents))], dtype=int)
    components = roots[labels]
    component = roots[cell_labels]
    sorted_indices = np.argsort(component, kind="stable")
    groups = np.split(sorted_indices, np.flatnonzero(np.diff(component[sorted_indices])) + 1)
    cell_groups = {int(component[order[0]]): order for order in groups if len(order)}
    cap_groups = {}
    for i in range(len(anchors)):
        cap_groups.setdefault(int(roots[count + i + 1]), []).append(i)
    output = []
    no_cells = np.empty(0, dtype=int)
    for group in sorted(cell_groups.keys() | cap_groups.keys()):
        cell_order = cell_groups.get(group, no_cells)
        group_ids = tuple(indices[cell_order].T)
        cells = boxes[cell_order]
        attached = cap_groups.get(group, ())
        chart_boxes = [bounds for i in attached for _, bounds in charts[i]]
        cover = np.concatenate((cells, np.asarray(chart_boxes).reshape((-1, 2, 3))))
        if not len(cover):
            continue
        lo, hi = cover[:, 0].min(axis=0), cover[:, 1].max(axis=0)
        lo[0], hi[0] = _unwrap_interval(cover[:, :, 0])
        interval = cells[:, 1] - cells[:, 0]
        area = np.diff(np.sin(np.deg2rad(cells[:, :, 1])), axis=1).ravel()
        size = float(np.sum(np.deg2rad(interval[:, 0]) * area * interval[:, 2]))
        centers = []
        for i in attached:
            center = anchors[i][1]
            size += _cap_size(center, centers, components == group, edges, cos_radius, u_radius)
            centers.append(center)
        best = min((anchors[i][2] for i in attached), default=math.inf)
        predicted_best = float(prediction[group_ids].min()) if len(cells) else math.inf
        output.append({"box": np.stack((lo, hi)), "centers": centers,
                       "measured_centers": [anchors[i][0] for i in attached], "component": group,
                       "cells": cells, "size": size, "priority": (min(best, predicted_best), best, group),
                       "best_observed": best})
    return sorted(output, key=lambda region: region["priority"]), components


def _allocate(regions, budget, minimum):
    if not regions:
        return []
    count = len(regions)
    base = min(minimum, budget // count)
    sizes = np.array([region["size"] for region in regions], dtype=float)
    remainder = budget - base * count
    weights = sizes / sizes.sum() if sizes.any() else np.full(count, 1 / count)
    exact = weights * remainder
    allocated = np.floor(exact).astype(int)
    for index in np.argsort(-(exact - allocated), kind="stable")[:remainder - int(allocated.sum())]:
        allocated[index] += 1
    return (allocated + base).tolist()


def _axis_counts(box, budget, radius, u_radius):
    spread = box[1] - box[0]
    width = spread * (math.cos(math.radians(box[:, 1].mean())) / radius, 1 / radius, 1 / u_radius)
    best_score = (math.inf,)
    best = (1, 1, 1)
    for i in range(1, budget + 1 if width[0] > 0 else 2):
        for j in range(1, budget // i + 1 if width[1] > 0 else 2):
            k = budget // (i * j) if width[2] > 0 else 1
            counts = (i, j, k)
            spacings = width / counts
            score = (max(spacings), float(spacings @ spacings), -math.prod(counts), counts)
            if score < best_score:
                best_score, best = score, counts
    return best


def _lattice(box, counts):
    axes = [np.linspace(a, b, n) if n > 1 else np.array([(a + b) / 2])
            for a, b, n in zip(*box, counts)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def _refined_candidates(region, budget, radius, u_radius):
    yield _lattice(region["box"], _axis_counts(region["box"], budget * 8, radius, u_radius))
    cells = region["cells"]
    if len(cells):
        indices = np.linspace(0, len(cells) - 1, min(len(cells), budget * 8), dtype=int)
        yield cells[indices].mean(axis=1)
    for center in region["centers"]:
        scale = max(3, min(12, math.ceil((budget * 2) ** (1 / 3))))
        theta, bearing, u = np.meshgrid(
            np.deg2rad(np.linspace(0, radius * .95, scale)), np.linspace(0, 2 * math.pi, 4 * scale, endpoint=False),
            center[2] + np.linspace(-u_radius * .95, u_radius * .95, scale), indexing="ij")
        yield _cap_points(center, theta.ravel(), bearing.ravel(), u.ravel())


def _spread_points(pool, seeds, radius, u_radius):
    """Refine a region with grid points farthest from the ones already selected."""
    if not len(pool):
        return

    def scaled(points):
        return np.column_stack((_normals(points) / math.radians(radius), (points[:, 2] - .5) / u_radius))

    vectors = scaled(pool)
    distance = np.full(len(pool), math.inf)

    def include(vector):
        squared = np.minimum(np.sum((vectors - vector)**2, axis=1), np.sum((vectors + vector)**2, axis=1))
        np.minimum(distance, squared, out=distance)

    for vector in scaled(np.asarray(seeds, dtype=float).reshape((-1, 3))):
        include(vector)
    for _ in range(len(pool)):
        index = int(np.argmax(distance))
        yield pool[index]
        include(vectors[index])
        distance[index] = -math.inf


def _ready_planes(geometry, settings, candidates, prior, seen, limit, region_id, level):
    planned = []
    for point in candidates:
        key = tuple(point)
        if key in seen:
            continue
        seen.add(key)
        plane = geometry.from_unit(_unit(point, settings["u_bounds"]).clip(0, 1).tolist())
        if plane["geometry_status"] != "ready" or geometry.duplicate(plane, prior) is not None:
            continue
        proposal = {"plane": plane, "proposal_source": "local_grid", "region_id": region_id, "grid_level": level}
        prior.append({**proposal, "trial_number": len(prior) + 1})
        planned.append(proposal)
        if len(planned) >= limit:
            break
    return planned


def plan_grid(geometry, settings, observations, prior_proposals, gp):
    """Plan distinct, catalog-valid cut planes using an existing geometry and GP."""
    result = {"proposals": [], "regions": [], "prediction": None, "reason": None}
    if not observations:
        return {**result, "reason": "no_valid_rms"}
    options = settings["local_grid"]
    radius, u_radius = options["angle_radius_degrees"], options["u_radius"]
    cos_radius = math.cos(math.radians(radius))
    low, high = settings["u_bounds"]
    resolution = options["prediction_resolution"]
    edges = [np.linspace(a, b, resolution + 1) for a, b in ((0, 360), (0, 90), (low, high))]
    centers = [0.5 * (a[1:] + a[:-1]) for a in edges]
    coarse_points = np.stack(np.meshgrid(*centers, indexing="ij"), axis=-1).reshape(-1, 3)
    prediction, sampled, error = _prediction(coarse_points, settings, gp)
    result["prediction"] = prediction
    if error:
        result["prediction_error"] = error
    shape = (resolution,) * 3
    predicted, chosen = sampled if sampled is not None else (np.zeros(len(coarse_points)),
                                                             np.zeros(len(coarse_points), dtype=bool))
    labels, _ = label(chosen.reshape(shape))
    anchors = _centers(observations, settings, cos_radius, options["max_centers"] if prediction is not None else 1)
    charts = [list(_cap_charts(center, radius, u_radius, (low, high))) for _, center, _ in anchors]
    regions, components = _regions(labels, edges, predicted.reshape(shape), anchors, charts, cos_radius, u_radius)
    budget = options["max_attempts"]
    if len(regions) > budget:
        # The best measured plane always retains a neighborhood when candidate
        # regions outnumber the entire evaluation budget.
        regions = sorted(regions, key=lambda region: (region["best_observed"], region["priority"]))[:budget]
    allocations = _allocate(regions, budget, options["min_points_per_region"])
    prior = list(prior_proposals)
    seen = set()
    for region_id, (region, allocation) in enumerate(zip(regions, allocations), 1):
        center_list = region["centers"]
        lookup = components == region["component"]

        def eligible(points):
            points = _canonical(points)
            points = points[(points[:, 2] >= low) & (points[:, 2] <= high)]
            return points[_inside(points, lookup, edges, center_list, cos_radius, u_radius)]

        counts = _axis_counts(region["box"], allocation, radius, u_radius) if allocation else (0, 0, 0)
        selected = (_ready_planes(geometry, settings, eligible(_lattice(region["box"], counts)), prior, seen,
                                  allocation, region_id, "coarse") if allocation else [])
        if len(selected) < allocation:
            pool = np.concatenate([eligible(points) for points in _refined_candidates(region, allocation, radius, u_radius)])
            if len(pool):
                pool = np.unique(pool, axis=0)
                pool = np.array([point for point in pool if tuple(point) not in seen])
                seeds = center_list + [[p["plane"]["canonical"][axis] for axis in _AXES] for p in selected]
                selected += _ready_planes(geometry, settings, _spread_points(pool, seeds, radius, u_radius), prior, seen,
                                          allocation - len(selected), region_id, "refined")
        result["proposals"].extend(selected)
        result["regions"].append({"region_id": region_id, "budget": allocation, "planned": len(selected),
                                  "measured_centers": region["measured_centers"], "size": region["size"],
                                  "bounds": dict(zip(_AXES, region["box"].T.tolist())),
                                  "axis_counts": dict(zip(_AXES, counts))})
    if not result["proposals"]:
        result["reason"] = "no_distinct_candidates"
    return result

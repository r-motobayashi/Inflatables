"""Translate an angular grid into explicit planes for the campaign catalog."""
from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from itertools import product
import math

import numpy as np


def _finite_float(value, name):
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{name} is not a finite binary64 number") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} is not a finite binary64 number")
    return number if number else 0.0


def _decimal_axis(values, name):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{name} must be a nonempty list of finite numbers")
    axis = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            raise ValueError(f"{name} must contain only finite numbers")
        decimal = Decimal(str(value))
        if decimal and not _finite_float(decimal, name):
            raise ValueError(f"{name} underflows binary64: {decimal}")
        axis.append(decimal if decimal else Decimal(0))
    return axis


def _center_and_length(input_manifest):
    center = input_manifest.get("bbox_center")
    if not isinstance(center, (list, tuple)) or len(center) != 3:
        raise ValueError("bbox_center must contain three finite coordinates")
    center = [_finite_float(value, "bbox_center") for value in center]
    length = _finite_float(input_manifest.get("L_input"), "L_input")
    if length <= 0:
        raise ValueError("L_input must be positive")
    return center, length


def _angular_representative(phi, psi, offset):
    """Use exact rational arithmetic on the input decimal values."""
    phi %= 360
    if abs(psi) == 90:
        phi = 0
    if psi < 0 or (psi == 0 and phi >= 180):
        phi = 0 if psi == -90 else (phi + 180) % 360
        return (phi, -psi, -offset), -1
    return (phi, psi, offset), 1


def _sin_cos_degrees(angle):
    # Reducing about a cardinal direction preserves small angular distances
    # to a full turn or a pole even when angle itself rounds to that direction.
    quadrant = (angle + 45) // 90
    reduced = angle - 90 * quadrant
    if abs(reduced) == 45:
        cosine = math.sqrt(0.5)
        sine = math.copysign(cosine, reduced)
    else:
        radians = math.radians(float(reduced))
        sine, cosine = math.sin(radians), math.cos(radians)
    return ((sine, cosine), (cosine, -sine), (-sine, -cosine), (-cosine, sine))[quadrant % 4]


def _normal(phi, psi):
    if psi == 90:
        return [0.0, 0.0, 1.0]
    sin_phi, cos_phi = _sin_cos_degrees(phi)
    sin_psi, cos_psi = _sin_cos_degrees(psi)
    normal = [cos_psi * cos_phi, cos_psi * sin_phi, sin_psi]
    return [value if value else 0.0 for value in normal]


def _offsets(offset, mode, length):
    if mode == "bbox_fraction":
        input_offset, fraction = offset * length, offset
    else:
        input_offset, fraction = offset, offset / length
    return (_finite_float(input_offset, "offset in input units"),
            _finite_float(fraction, "offset as a fraction of L_input"))


def resolve_plane_grid(grid, input_manifest):
    """Resolve settings and create one explicit specification per angular class.

    The input mesh's manifest determines the origin and length in input
    coordinates. No mesh cutting or native solver runs in this function.
    """
    if not isinstance(grid, dict) or set(grid) != {"phi_deg", "psi_deg", "offset"}:
        raise ValueError("grid requires phi_deg, psi_deg and offset")
    offset = grid["offset"]
    if not isinstance(offset, dict) or set(offset) != {"mode", "values"}:
        raise ValueError("grid.offset requires mode and values")
    mode = offset["mode"]
    if mode not in ("bbox_fraction", "input_length", "projection_fraction"):
        raise ValueError("grid.offset.mode must be bbox_fraction, input_length or projection_fraction")
    projected = mode == "projection_fraction"
    offset_key = "u" if projected else "d"
    phi = _decimal_axis(grid["phi_deg"], "phi_deg")
    psi = _decimal_axis(grid["psi_deg"], "psi_deg")
    offsets = _decimal_axis(offset["values"], "offset.values")
    if any(not -90 <= value <= 90 for value in psi):
        raise ValueError("psi_deg must lie between -90 and 90")
    center, length = _center_and_length(input_manifest)
    exact_length = Fraction(length)
    count = len(phi) * len(psi) * len(offsets)
    input_unit = input_manifest.get("input_unit") or "unspecified"
    offset_axis = {"mode": mode, "values": [float(value) for value in offsets],
                   "decimal_values": [str(value) for value in offsets]}
    if projected:
        if any(not 0 <= value <= 1 for value in offsets):
            raise ValueError("grid.offset.values for projection_fraction must be between 0 and 1")
        from inverse_design_batch_inputs import read_msh22
        from plane_cut_bayesian_optimization_proposals import _unit_normal

        mesh = read_msh22(input_manifest["original_mesh"])
        centered = mesh.vertices[np.unique(mesh.faces)] - center
        offset_axis["unit"] = "dimensionless"
    else:
        offset_pairs = [_offsets(Fraction(value), mode, exact_length) for value in offsets]
        offset_axis.update(values_input=[pair[0] for pair in offset_pairs],
                           values_over_L_input=[pair[1] for pair in offset_pairs],
                           unit="L_input" if mode == "bbox_fraction" else input_unit)
    axes = {
        "phi_deg": [float(value) for value in phi],
        "psi_deg": [float(value) for value in psi],
        "phi_deg_decimal_values": [str(value) for value in phi],
        "psi_deg_decimal_values": [str(value) for value in psi],
        "offset": offset_axis,
    }
    angle_grid = tuple(tuple(map(Fraction, axis)) for axis in (phi, psi, offsets))
    offset_origin = Fraction(1, 2) if projected else 0
    classes = {}
    points = []
    for i, j, k in product(range(len(phi)), range(len(psi)), range(len(offsets))):
        representative, sign = _angular_representative(
            angle_grid[0][i], angle_grid[1][j], angle_grid[2][k] - offset_origin)
        physical = {} if projected else dict(zip(("d_input", "d_over_L_input"), offset_pairs[k]))
        entry = {
            "grid_index": [i, j, k], "phi_deg": axes["phi_deg"][i],
            "psi_deg": axes["psi_deg"][j], offset_key: offset_axis["values"][k],
            **physical,
            "requested_decimal": {"phi_deg": str(phi[i]), "psi_deg": str(psi[j]), offset_key: str(offsets[k])},
            "raw_to_angular_sign": sign,
        }
        points.append(entry)
        classes.setdefault(representative, []).append(entry)

    explicit, diagnostics = [], []
    projection_frames = {}
    for index, (angular, points_in_class) in enumerate(sorted(classes.items())):
        angle_phi, angle_psi, offset = angular
        label = f"plane_grid_{index:06d}"
        if projected:
            angles = (angle_phi, angle_psi)
            if angles not in projection_frames:
                normal_vector = _unit_normal(_normal(*angles))
                projection = np.einsum("ij,j->i", centered, normal_vector)
                low, high = float(projection.min()), float(projection.max())
                projection_frames[angles] = (normal_vector.tolist(), low, high - low)
            normal, low, width = projection_frames[angles]
            u = float(offset + offset_origin)
            d_input = _finite_float(low + u * width, "projection offset in input units")
            d_fraction = _finite_float(d_input / length, "projection offset as a fraction of L_input")
            if width == 0:
                diagnostics.append({"code": "zero_projection_width", "angular_label": label,
                                    "requested_decimal": points_in_class[0]["requested_decimal"]})
            for entry in points_in_class:
                sign = entry["raw_to_angular_sign"]
                entry.update(d_input=sign * d_input or 0.0, d_over_L_input=sign * d_fraction or 0.0)
        else:
            normal = _normal(angle_phi, angle_psi)
            d_input, d_fraction = _offsets(offset, mode, exact_length)
        point = [_finite_float(c + d_input*n, f"{label} point") for c, n in zip(center, normal)]
        spec = {"label": label, "point": point, "normal": normal}
        explicit.append(spec)
        representative = {
            "phi_deg": float(angle_phi), "psi_deg": float(angle_psi),
            offset_key: float(offset + offset_origin), "d_input": d_input, "d_over_L_input": d_fraction,
        }
        for entry in points_in_class:
            entry.update(angular_label=label, angular_representative=representative)
        if not projected and offset and (not d_input or not d_fraction):
            diagnostics.append({
                "code": "offset_conversion_underflow", "angular_label": label,
                "d_input": d_input, "d_over_L_input": d_fraction,
                "requested_decimal": points_in_class[0]["requested_decimal"],
            })
    return {
        "schema_version": 1, "bbox_center": center, "L_input": length, "input_unit": input_unit,
        "input_mesh_sha256": input_manifest.get("mesh_sha256"),
        "axes": axes, "raw_point_count": count, "angular_unique_plane_count": len(explicit),
        "grid_points": points, "explicit": explicit, "diagnostics": diagnostics,
    }


def _sort_display_point(entry):
    angles = entry["requested_decimal"]
    offset_key = "u" if "u" in angles else "d"
    return (*(Decimal(angles[key]) for key in ("phi_deg", "psi_deg", offset_key)), *entry["grid_index"])


def _plane_offset(plane, center):
    # The CLI normalizes its normal again before using it for signed distances.
    normal = plane["normal"]
    largest = max(map(abs, normal))
    scaled = [value / largest for value in normal]
    norm = math.hypot(*scaled)
    offset = math.fsum((n / norm) * (p - c) for n, p, c in zip(scaled, plane["point"], center))
    return _finite_float(offset, "effective cutter offset")


def bind_plane_grid(resolved_grid, catalog):
    """Join exact angular classes to the existing catalog's candidate IDs."""
    labels = {spec["label"]: spec for spec in resolved_grid["explicit"]}
    aliases = {alias["label"]: alias for alias in catalog["aliases"]}
    catalog_candidates = {row["candidate_id"]: row for row in catalog["candidates"]}
    if (labels.keys() != aliases.keys()
            or len(aliases) != len(catalog["aliases"])
            or len(catalog_candidates) != len(catalog["candidates"])
            or set(catalog_candidates) != {alias["candidate_id"] for alias in aliases.values()}):
        raise ValueError("Grid labels do not match the campaign catalog")
    for label, alias in aliases.items():
        if (alias["input_point"] != labels[label]["point"]
                or alias["input_normal"] != labels[label]["normal"]):
            raise ValueError(f"Grid specification does not match the catalog alias: {label}")
    center, length = _center_and_length(resolved_grid)
    catalog_input = catalog["input_manifest"]
    if (center != catalog_input["bbox_center"] or length != catalog_input["L_input"]
            or resolved_grid["input_mesh_sha256"] != catalog_input.get("mesh_sha256")):
        raise ValueError("Grid input geometry does not match the campaign catalog")
    actual_offsets = {
        cid: _plane_offset(row["plane"], center) for cid, row in catalog_candidates.items()
    }
    points_by_candidate = {}
    points = []
    for requested in resolved_grid["grid_points"]:
        alias = aliases[requested["angular_label"]]
        cid = alias["candidate_id"]
        positive, negative = alias["positive_maps_to"], alias["negative_maps_to"]
        if requested["raw_to_angular_sign"] < 0:
            positive, negative = negative, positive
        actual = actual_offsets[cid] if positive == "positive" else -actual_offsets[cid]
        entry = dict(requested, candidate_id=cid, positive_maps_to=positive, negative_maps_to=negative,
                     effective_d_input=_finite_float(actual, "effective grid offset"),
                     effective_d_over_L_input=_finite_float(actual / length, "effective grid offset fraction"))
        points.append(entry)
        points_by_candidate.setdefault(cid, []).append(entry)

    rows = []
    diagnostics = list(resolved_grid["diagnostics"]) + list(catalog["diagnostics"])
    offset_key = "u" if resolved_grid["axes"]["offset"]["mode"] == "projection_fraction" else "d"
    for cid, row in catalog_candidates.items():
        entries = points_by_candidate[cid]
        display = min(entries, key=_sort_display_point)
        for entry in entries:
            entry.update(representative_grid_index=display["grid_index"],
                         is_representative=entry is display)
        class_labels = sorted({entry["angular_label"] for entry in entries})
        actual = actual_offsets[cid]
        rows.append({
            "candidate_id": cid, "display_grid_index": display["grid_index"],
            "display_grid": {key: display[key] for key in ("phi_deg", "psi_deg", offset_key, "d_input", "d_over_L_input")},
            "plane": row["plane"], "canonical_plane": row["canonical_plane"],
            "canonical_plane_exact": row["canonical_plane_exact"],
            "cutter_d_input": actual, "cutter_d_over_L_input": actual / length,
            "grid_indices": [entry["grid_index"] for entry in entries],
            "angular_labels": class_labels,
        })
        class_requests = {}
        for entry in entries:
            class_requests.setdefault(entry["angular_label"], entry)
        if len(class_labels) > 1:
            diagnostics.append({
                "code": "binary64_plane_alias", "candidate_id": cid, "angular_labels": class_labels,
                "requests": [entry["requested_decimal"] for entry in class_requests.values()],
                "cutter_d_input": actual, "cutter_d_over_L_input": actual / length, "plane": row["plane"],
            })
        for label, entry in class_requests.items():
            desired = entry["d_input"]
            effective = entry["effective_d_input"]
            # Allow small differences from unit normalization and dot products.
            # In particular, a requested nonzero offset that collapses to zero
            # must still be reported when the request is subnormal.
            if (bool(desired) != bool(effective)
                    or abs(effective - desired) > 16 * math.ulp(desired)):
                diagnostics.append({
                    "code": "offset_resolution_loss", "candidate_id": cid, "angular_label": label,
                    "grid_index": entry["grid_index"], "requested_decimal": entry["requested_decimal"],
                    "d_input": desired, "d_over_L_input": entry["d_over_L_input"],
                    "effective_d_input": effective,
                    "effective_d_over_L_input": entry["effective_d_over_L_input"],
                })
    unique = len(rows)
    return dict(resolved_grid, grid_points=points, candidates=rows, diagnostics=diagnostics,
                unique_candidate_count=unique, alias_count=resolved_grid["raw_point_count"] - unique,
                catalog_alias_count=resolved_grid["angular_unique_plane_count"] - unique)

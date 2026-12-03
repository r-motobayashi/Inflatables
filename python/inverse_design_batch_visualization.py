"""Inspect and jointly display saved batch results without running a solver.

Only NumPy and standard-library modules are imported eagerly. Widgets, rendering,
and triangle geometry queries are loaded when requested. Optimizer pickles are
never opened. See Demos/InverseDesignBatch.md, integrated visualization section.
"""
from __future__ import annotations

import copy
import colorsys
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from inverse_design_batch_visualization_data import (
    load_saved_run, prepare_scene_data, surface_arrays,
)
from inverse_design_batch_metrics import (
    DISTANCE_DEFINITION, aggregate_results, evaluate_shape_error,
    triangle_surface_closest_points,
)


VISUALIZATION_VERSION = "saved_batch_integrated_v1"
_METRICS_CODE_HASH = hashlib.sha256(
    Path(__file__).with_name("inverse_design_batch_metrics.py").read_bytes()).hexdigest()


def _part_color(part_id):
    value = int(hashlib.sha256(str(part_id).encode()).hexdigest()[:12], 16)
    rgb = colorsys.hsv_to_rgb((value % 1000003) / 1000003, .68, .86)
    return "#" + "".join(f"{round(v * 255):02x}" for v in rgb)


def _json_safe(value):
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(_json_safe(value), ensure_ascii=False,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _content_key(*arrays, conditions):
    digest = hashlib.sha256()
    digest.update(json.dumps(_json_safe(conditions), sort_keys=True, allow_nan=False).encode())
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _area(surface):
    if surface is None:
        return None
    vertices, faces = surface
    triangles = vertices[faces]
    area = float(np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                        triangles[:, 2] - triangles[:, 0]), axis=1).sum() * .5)
    return area if math.isfinite(area) and area > 0 else None


def _diagnostic(part, code, message):
    entry = {"level": "warning", "code": code, "message": message}
    if entry not in part.setdefault("diagnostics", []):
        part["diagnostics"].append(entry)


def _scaled_saved_metrics(metrics, scene):
    metrics = copy.deepcopy(metrics)
    if scene["coordinates"] == "input":
        factor = 1. / scene["common_transform"]["scale"]
        for key in ("source_area", "target_area"):
            if metrics.get(key) is not None:
                metrics[key] *= factor * factor
        for direction in ("forward", "reverse"):
            values = metrics.get(direction)
            if not isinstance(values, dict):
                continue
            for key in ("rms", "p95", "sample_max"):
                if values.get(key) is not None:
                    values[key] *= factor
            for key in ("source_area", "target_area"):
                if values.get(key) is not None:
                    values[key] *= factor * factor
        metrics["unit"] = scene["unit"]
    return metrics


def _saved_metrics_match(saved, computed, scene, part):
    if not isinstance(saved, dict) or not saved.get("valid"):
        return False
    if (saved.get("definition") != DISTANCE_DEFINITION
            or saved.get("surface_kind") != "mid_surface"
            or saved.get("unit") != part["input_info"]["common_transform"]["distance_unit"]):
        return False
    expected_target = "S_design" if scene["target_kind"] == "S_design" else "S_input_in_common_coordinates"
    if saved.get("target_kind") != expected_target:
        return False
    adjusted = _scaled_saved_metrics(saved, scene)
    if (adjusted.get("sample_count") != computed.get("sample_count")
            or adjusted.get("seed") != computed.get("seed")
            or adjusted.get("sampling") != "uniform_surface_area"):
        return False
    try:
        for key in ("source_area", "target_area"):
            if not math.isfinite(adjusted[key]) or not np.isclose(adjusted[key], computed[key], rtol=1e-7, atol=1e-9):
                return False
        for direction in ("forward", "reverse"):
            a, b = adjusted[direction], computed[direction]
            if not isinstance(a, dict) or not isinstance(b, dict):
                return False
            if (a.get("valid") is not True or a.get("sample_count") != b.get("sample_count")
                    or a.get("seed") != b.get("seed") or a.get("sampling_stream") != direction):
                return False
            for key in ("rms", "p95", "sample_max", "source_area", "target_area"):
                if not math.isfinite(a[key]) or not np.isclose(a[key], b[key], rtol=1e-7, atol=1e-9):
                    return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def compute_display_distances(scene_data, *, sample_count=None, seed=None,
                              recompute_metrics=False, vmin=0., vmax=None):
    """Cache vertex colors and independently area-sampled metrics per target.

    Returns the same scene dictionary. Saved statistics without geometry hashes
    are checked against a recomputation using their own sampling parameters;
    matching saved numbers are labelled saved_validated. This validation never
    substitutes the RMS of color vertices for area-sampled RMS.
    """
    for name, value in (("sample_count", sample_count), ("seed", seed)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                                  or value < (1 if name == "sample_count" else 0)):
            raise ValueError(f"{name} must be a valid integer or None")
    if not math.isfinite(float(vmin)) or float(vmin) < 0:
        raise ValueError("vmin must be finite and nonnegative")
    if vmax is not None and (not math.isfinite(float(vmax)) or float(vmax) <= float(vmin)):
        raise ValueError("vmax must be finite and greater than vmin")
    scene = scene_data
    scene["evaluation_options"] = {"sample_count": sample_count, "seed": seed}
    cache = scene.setdefault("_distance_cache", {})
    metric_cache = scene.setdefault("_metrics_cache", {})
    conditions = {"version": VISUALIZATION_VERSION, "metric_code_sha256": _METRICS_CODE_HASH,
                  "coordinates": scene["coordinates"], "unit": scene["unit"],
                  "surface_kind": "mid_surface", "target_kind": scene["target_kind"],
                  "definition": DISTANCE_DEFINITION}
    finite_values = []
    for part in scene["parts"]:
        part.setdefault("color", _part_color(part["part_id"]))
        if not part.get("valid"):
            continue
        target = part.get("design_target" if scene["target_kind"] == "S_design" else "input_target")
        if target is None:
            part.update(display_distances=None, metrics=None, metrics_source="unavailable")
            _diagnostic(part, "missing_evaluation_target", "Corresponding saved part target is unavailable")
            continue
        arrays = (part["vertices"], part["faces"], *target)
        key = _content_key(*arrays, conditions=conditions)
        try:
            if key not in cache:
                _, distances, _ = triangle_surface_closest_points(part["vertices"], *target)
                distances = np.array(distances, copy=True)
                if not np.isfinite(distances).all():
                    raise ValueError("Nonfinite vertex distances")
                cache[key] = distances
            part["display_distances"] = cache[key]
            part["distance_cache_key"] = key
            finite_values.append(cache[key])
            saved = part.get("saved_metrics")
            saved = saved if isinstance(saved, dict) else {}
            count = sample_count if sample_count is not None else saved.get("sample_count", 10000)
            random_seed = seed if seed is not None else saved.get("seed", 0)
            # Invalid stored sampling settings are not allowed to poison a run.
            if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
                count = 10000
            if isinstance(random_seed, bool) or not isinstance(random_seed, (int, np.integer)) or random_seed < 0:
                random_seed = 0
            metric_key = _content_key(*arrays, conditions={**conditions, "sample_count": count, "seed": random_seed})
            if metric_key not in metric_cache or recompute_metrics:
                metric_cache[metric_key] = evaluate_shape_error(*arrays, sample_count=count, seed=random_seed,
                                                               unit=scene["unit"], surface_kind="mid_surface")
            computed = copy.deepcopy(metric_cache[metric_key])
            computed["target_kind"] = scene["target_kind"]
            matching = not recompute_metrics and _saved_metrics_match(saved, computed, scene, part)
            part["metrics"] = _scaled_saved_metrics(saved, scene) if matching else computed
            part["metrics"]["target_kind"] = scene["target_kind"]
            part["metrics_source"] = "saved_validated" if matching else "recomputed"
            part["metrics_validation"] = "Compared with current geometry using the same sampling parameters; original files are unchanged"
            if saved and not matching:
                _diagnostic(part, "saved_metrics_not_reused", "Saved metrics differ in target, unit, sampling or current-geometry values; showing recomputed metrics")
        except (ValueError, RuntimeError, OverflowError) as error:
            part.update(display_distances=None, metrics=None, metrics_source="unavailable")
            _diagnostic(part, "distance_evaluation_failed", str(error))
    maximum = max((float(values.max()) for values in finite_values if len(values)), default=0.)
    upper = float(vmax) if vmax is not None else max(maximum, float(vmin) + max(1., abs(float(vmin))) * 1e-12)
    scene["color_range"] = (float(vmin), upper)
    scene["color_clipped_count"] = sum(int(np.count_nonzero((v < vmin) | (v > upper))) for v in finite_values)
    scene["distance_definition"] = "unsigned vertex-to-corresponding-triangle-surface distance; interpolated per vertex for rendering"
    scene["distance_target_kind"] = scene["target_kind"]
    scene["metrics_scope"] = "all eligible saved final parts in this run, independent of visibility"
    records = []
    for part in scene["parts"]:
        target = part.get("design_target" if scene["target_kind"] == "S_design" else "input_target")
        records.append({"part_id": part["part_id"], "unit": scene["unit"], "surface_kind": "mid_surface",
                        "target_area": _area(target),
                        "metrics": part.get("metrics") if part.get("valid") and part.get("aggregate_eligible", False) else None})
    scene["aggregate"] = aggregate_results(records)
    return scene


def scene_report(scene):
    """A JSON-safe report with no large geometry or equilibrium arrays."""
    report = {"version": VISUALIZATION_VERSION, "run_dir": str(scene["run_dir"]),
              "expected_ids": scene["expected_ids"], "coordinates": scene["coordinates"],
              "unit": scene["unit"], "common_transform": scene.get("common_transform"),
              "target_kind": scene["target_kind"], "parts": [],
              "diagnostics": scene.get("diagnostics", []), "aggregate": scene.get("aggregate"),
              "color_range": scene.get("color_range"), "color_clipped_count": scene.get("color_clipped_count"),
              "distance_definition": scene.get("distance_definition"),
              "metrics_scope": scene.get("metrics_scope"),
              "viewer_state": scene.get("viewer_state"), "render_transform": scene.get("render_transform"),
              "evaluation_options": scene.get("evaluation_options"),
              "original_target": None,
              "interpretation": "Independent boundary-fixed parts; no welding, contact, or joined equilibrium is computed"}
    original = scene.get("original_target")
    if original is not None:
        report["original_target"] = {k: v for k, v in original.items() if k not in ("vertices", "faces")}
    for part in scene["parts"]:
        record = part["record"]
        convergence = record.get("convergence") or {}
        if isinstance(convergence, dict):
            convergence = {"status": convergence.get("status", "unknown"),
                "final_equilibrium_success": (convergence.get("final_equilibrium") or {}).get("success"),
                "regularized_parameterization_success": [r.get("success") for r in convergence.get("regularized_parameterization", [])],
                "design_termination_messages": [r.get("message") for r in convergence.get("design_optimization", [])]}
        report["parts"].append({"part_id": part["part_id"], "valid": part.get("valid"),
            "source_dir": part.get("source_dir"), "paths": part.get("paths"), "hashes": part.get("hashes"),
            "final_stage": part.get("final_stage"), "aggregate_eligible": part.get("aggregate_eligible"),
            "vertex_count": len(part["vertices"]) if part.get("vertices") is not None else 0,
            "face_count": len(part["faces"]) if part.get("faces") is not None else 0,
            "status": record.get("status"), "completed": record.get("completed"),
            "convergence": convergence, "fabrication": record.get("fabrication"),
            "saved_state_verification": record.get("diagnostics", {}).get("saved_state_verification"),
            "final_fitting_weight": record.get("final_fitting_weight"),
            "diagnostics": part.get("diagnostics"), "metrics_source": part.get("metrics_source"),
            "metrics": part.get("metrics"), "display_distance_domain": "mid_surface_vertices",
            "distance_cache_key": part.get("distance_cache_key")})
    return _json_safe(report)


def _preview(scene, path, color_mode="part"):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import colormaps
    figure = Figure(figsize=(9, 7))
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(projection="3d")
    bounds = []
    low, high = scene.get("color_range", (0., 1.))
    for part in scene["parts"]:
        if not part.get("valid"):
            continue
        v, f = part["vertices"], part["faces"]
        bounds.append(v)
        view = axis.plot_trisurf(*v.T, triangles=f, color=part.get("color", "#0072B2"), shade=False, linewidth=0)
        distances = part.get("display_distances")
        if color_mode == "error" and distances is not None:
            view.set_facecolors(colormaps["viridis"](np.clip((distances[f].mean(axis=1) - low) / (high - low), 0, 1)))
    target = scene.get("original_target")
    if target is not None:
        v, f = target["vertices"], target["faces"]
        bounds.append(v)
        axis.plot_trisurf(*v.T, triangles=f, color="grey", alpha=.2, shade=False, linewidth=0)
    if not bounds:
        raise ValueError("No valid saved geometry for preview")
    all_vertices = np.vstack(bounds)
    center = (all_vertices.min(axis=0) + all_vertices.max(axis=0)) * .5
    radius = max(float(np.ptp(all_vertices, axis=0).max()) * .55, 1e-9)
    axis.set(xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius),
             zlim=(center[2]-radius, center[2]+radius), title=f"Saved independent parts ({scene['unit']})")
    axis.set_box_aspect((1, 1, 1))
    figure.savefig(path, dpi=150)


def export_visualization_report(scene_data, output_dir, *, save_distances=True, save_preview=True,
                                backend="pythreejs", surface_mode="mid_surface", color_mode="part"):
    """Write only into a new directory outside the selected source run."""
    scene = scene_data
    destination = Path(output_dir).expanduser().resolve()
    source = Path(scene["run_dir"]).resolve()
    if destination == source or source in destination.parents:
        raise ValueError("Visualization output must be outside the source run")
    if not any(p.get("valid") for p in scene["parts"]):
        raise ValueError("No valid geometry to export")
    if surface_mode not in ("mid_surface", "both", "upper", "lower") or color_mode not in ("part", "error"):
        raise ValueError("Unknown surface or color mode")
    if surface_mode != "mid_surface" and color_mode == "error":
        raise ValueError("Error colors describe the mid-surface only")
    if color_mode == "error" and "color_range" not in scene:
        compute_display_distances(scene)
    destination.mkdir(parents=True, exist_ok=False)
    _write_json(destination / "visualization_config.json", {
        "version": VISUALIZATION_VERSION, "input_run": str(source), "coordinates": scene["coordinates"],
        "common_transform": scene["common_transform"], "unit": scene["unit"], "target_kind": scene["target_kind"],
        "surface_mode": surface_mode, "color_mode": color_mode, "backend": backend,
        "viewer_state": scene.get("viewer_state"),
        "preview_surface_kind": "mid_surface", "preview_color_mode": color_mode,
        "color_range": scene.get("color_range"), "distance_definition": scene.get("distance_definition"),
        "evaluation_implementation_sha256": _METRICS_CODE_HASH,
    })
    _write_json(destination / "load_report.json", scene_report(scene))
    _write_json(destination / "metrics_visualization.json", {
        "aggregate": scene.get("aggregate"), "parts": [{"part_id": p["part_id"],
          "metrics_source": p.get("metrics_source"), "metrics": p.get("metrics")} for p in scene["parts"]]})
    if save_distances:
        arrays, domains = {}, {}
        for index, part in enumerate(scene["parts"]):
            if part.get("display_distances") is not None:
                key = f"part_{index:03d}_mid_vertex_distances"
                arrays[key] = part["display_distances"]
                domains[key] = {"part_id": part["part_id"], "domain": "mid_surface_vertices",
                                "cache_key": part.get("distance_cache_key"), "unit": scene["unit"]}
        np.savez_compressed(destination / "display_distances.npz", **arrays)
        _write_json(destination / "distance_domains.json", domains)
    if save_preview:
        # Preview is a separate static diagnostic, never claimed as widget QA.
        _preview(scene, destination / "preview.png", color_mode=color_mode)
    return destination


def build_integrated_viewer(scene_data, **options):
    from inverse_design_batch_visualization_viewer import build_integrated_viewer as build
    return build(scene_data, **options)

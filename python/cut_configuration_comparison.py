"""Saved-only cut configuration evaluation, reporting, and common-view display.

This module never calls a cutter, inverse-design runner, optimizer loader, or
pickle. Only NumPy and the standard library are imported at module import time.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from datetime import datetime, timezone
from zipfile import BadZipFile

import numpy as np

SCHEMA_VERSION = 1
QUALITY_POLICY = "final_rparam_explicit_success_all_design_passes_explicit_success_final_equilibrium_v1"
EVALUATION_POLICY = "paired_S_input_mid_surface_bidirectional_area_rms_v1"


def _safe(value):
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(path, default=None):
    path = Path(path)
    if not path.is_file() and default is not None:
        return copy.deepcopy(default)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON object required: {path}")
    return value


def _write(path, value):
    payload = {"schema_version": SCHEMA_VERSION, **value}
    Path(path).write_text(json.dumps(_safe(payload), ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024*1024), b""):
            digest.update(data)
    return digest.hexdigest()


def _key(value):
    return hashlib.sha256(json.dumps(_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _arrays_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(array.dtype.str.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _resolve(value, base):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(base)/path).resolve()


def _status(value, default="unknown"):
    return value.get("status", default) if isinstance(value, dict) else value or default


def _number(value):
    return float(value) if isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and math.isfinite(float(value)) else None


def _surface(path, name):
    from inverse_design_batch_visualization_data import validate_surface
    with np.load(path, allow_pickle=False) as archive:
        return validate_surface(archive["vertices"], archive["faces"], name=name)


def _frozen_surface(path, name, digest):
    if digest is not None and _hash(path) != digest:
        raise ValueError(f"Frozen {name} changed: {path}")
    return _surface(path, name)


def _transform_key(transform):
    return {"scale": transform.get("scale"), "translation": transform.get("translation"),
            "input_unit": transform.get("input_unit"), "distance_unit": transform.get("distance_unit")}


def _same_transform(a, b):
    try:
        return (float(a["scale"]) == float(b["scale"])
                and np.array_equal(np.asarray(a["translation"], dtype=float), np.asarray(b["translation"], dtype=float))
                and a["input_unit"] == b["input_unit"] and a["distance_unit"] == b["distance_unit"])
    except (KeyError, TypeError, ValueError):
        return False


def _finite_diagnostics(report):
    if not isinstance(report, dict):
        return False
    for key in ("energy", "gradientNorm", "freeGradientNorm", "stepLength"):
        if key in report:
            try:
                if not np.isfinite(np.asarray(report[key], dtype=float)).all():
                    return False
            except (TypeError, ValueError):
                return False
    return True


def classify_quality(record, pipeline=None, status=None):
    """Keep equilibrium evidence distinct from design-stage convergence.

    Only explicit boolean success counts as success. Recognized existing failure
    messages count as nonconvergence; positive-looking free text stays unknown.
    """
    pipeline, status = pipeline or {}, status or {}
    convergence = copy.deepcopy(record.get("convergence") or pipeline.get("convergence") or status.get("convergence") or {})
    final_reports = []
    for source in (record, pipeline, status):
        report = (source.get("convergence") or {}).get("final_equilibrium")
        if isinstance(report, dict):
            final_reports.append(report)
    for stage in status.get("stages", []):
        if isinstance(stage, dict) and stage.get("stage") == "final_reequilibration_result" and isinstance(stage.get("solver"), dict):
            final_reports.append(stage["solver"])
    if any(r.get("success") is False or not _finite_diagnostics(r) for r in final_reports):
        equilibrium = "failed"
    elif any(r.get("success") is True for r in final_reports):
        equilibrium = "success"
    else:
        equilibrium = "unknown"
    regularized = convergence.get("regularized_parameterization") or []
    if not regularized:
        regularized = [s["solver"] for s in status.get("stages", []) if isinstance(s, dict)
                       and s.get("stage") == "regularized_parameterization_result" and isinstance(s.get("solver"), dict)]
    designs = convergence.get("design_optimization") or []
    if not designs:
        designs = [s["solver"] for s in status.get("stages", []) if isinstance(s, dict)
                   and s.get("stage") == "design_optimization_result" and isinstance(s.get("solver"), dict)]
    design_states = []
    for report in designs:
        if not isinstance(report, dict):
            design_states.append("unknown")
        elif report.get("success") is True or report.get("converged") is True:
            design_states.append("converged")
        elif report.get("success") is False or report.get("converged") is False:
            design_states.append("nonconverged")
        elif str(report.get("message", "")) in (
                "Bad committed equilibrium", "STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT",
                "STOP: TOTAL NO. of ITERATIONS REACHED LIMIT"):
            design_states.append("nonconverged")
        else:
            design_states.append("unknown")
    last_rparam = regularized[-1].get("success") if regularized and isinstance(regularized[-1], dict) else None
    if last_rparam is False or "nonconverged" in design_states or equilibrium == "failed":
        quality = "nonconverged"
    elif last_rparam is True and design_states and all(s == "converged" for s in design_states) and equilibrium == "success":
        quality = "converged"
    else:
        quality = "unknown"
    return {"policy": QUALITY_POLICY, "final_equilibrium": equilibrium,
            "final_equilibrium_reports": final_reports,
            "regularized_parameterization": regularized,
            "last_regularized_success": last_rparam,
            "design_pass_states": design_states, "design_optimization": designs,
            "optimization_quality": quality}


def _final_evidence(record, pipeline, status):
    if pipeline.get("final_surface_path") and ("final_fitting_weight" in pipeline or
            isinstance((pipeline.get("convergence") or {}).get("final_equilibrium"), dict)):
        return True, "pipeline_result numerical checkpoint"
    stages = status.get("stages") or []
    names = {s.get("stage") for s in stages if isinstance(s, dict)}
    if {"final_reequilibration_result", "final_diagnostics"}.issubset(names):
        return True, "saved final reequilibration and final diagnostics stages"
    for source in (record, status):
        if source.get("final_surface_path") and source.get("final_fitting_weight") is not None and isinstance((source.get("convergence") or {}).get("final_equilibrium"), dict):
            return True, "saved final equilibrium record and fitting weight"
    return False, "final-stage evidence unavailable"


def inspect_saved_part(source_dir, expected_part=None, batch_config=None):
    """Validate a saved final array artifact without evaluating or restoring it."""
    directory = Path(source_dir).expanduser().resolve()
    result = {"valid": False, "geometry": "missing", "final_stage": "unknown", "reasons": [],
              "source_dir": str(directory), "quality": {"final_equilibrium": "unknown", "optimization_quality": "unknown"}}
    try:
        status = _json(directory/"status.json", {})
        pipeline = _json(directory/"pipeline_result.json", {})
        info = _json(directory/"input_info.json")
        vertex, faces, validation = _surface(directory/"final_surface.npz", "saved final surface")
        target_v, target_f, unused = _surface(directory/"input_target.npz", "saved S_input")
        result.update(record=status, input_info=info, geometry="final_stage_unknown",
                      geometry_hash=_arrays_hash(vertex, faces), target_hash=_arrays_hash(target_v, target_f), validation=validation)
        if expected_part is not None:
            if isinstance(expected_part, dict):
                pid = expected_part.get("part_id") or expected_part.get("id")
                ev, ef = expected_part.get("vertices"), expected_part.get("faces")
                if expected_part.get("npz_path") and not expected_part.get("solver_input_hash"):
                    ev, ef, unused = _frozen_surface(expected_part["npz_path"], "prepared solver input",
                                                      expected_part.get("npz_sha256"))
                if expected_part.get("solver_input_hash") and _arrays_hash(target_v, target_f) != expected_part["solver_input_hash"]:
                    raise ValueError("saved S_input differs from frozen solver input geometry")
            else:
                pid, ev, ef = expected_part.id, expected_part.vertices, expected_part.faces
            if pid and (info.get("part_id", pid) != pid or status.get("part_id", pid) != pid):
                raise ValueError("saved part ID differs from expected ID")
            if ev is not None and (not np.array_equal(ev, target_v) or not np.array_equal(ef, target_f)):
                raise ValueError("saved S_input differs from expected part arrays")
        if batch_config:
            from inverse_design_batch_inputs import compute_common_transform
            transform = compute_common_transform(batch_config)
            if not _same_transform(info.get("common_transform") or {}, transform):
                raise ValueError("saved common transform differs from expected batch")
        confirmed, evidence = _final_evidence(status, pipeline, status)
        result["final_stage"] = "confirmed" if confirmed else "unknown"
        result["final_stage_evidence"] = evidence
        result["quality"] = classify_quality(status, pipeline, status)
        result["final_equilibrium"] = result["quality"]["final_equilibrium"]
        if confirmed:
            result["geometry"] = "final_valid"
        result["valid"] = confirmed and result["final_equilibrium"] == "success"
        if not result["valid"]:
            result["reasons"].append("final stage or final equilibrium is not explicitly successful")
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as error:
        result["reasons"].append(str(error))
    return result


def _profile(config):
    batch = copy.deepcopy(config.get("batch_config") or config.get("resolved_batch_config") or {})
    for key in ("parts", "metadata_path", "original_mesh", "output_root", "_base_dir", "evaluation"):
        batch.pop(key, None)
    return batch


def _evaluation_spec(config, overrides):
    if overrides is not None and (not isinstance(overrides, dict) or set(overrides)-{"sample_count", "seed"}):
        raise ValueError("evaluation_overrides accepts only sample_count and seed")
    batch = config.get("batch_config") or config.get("resolved_batch_config") or {}
    raw = batch.get("evaluation") or config.get("evaluation") or {}
    spec = {"sample_count": raw.get("sample_count", 10000), "seed": raw.get("seed", 0)}
    spec.update(overrides or {})
    for key in ("sample_count", "seed"):
        value = spec[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < (1 if key == "sample_count" else 0):
            raise ValueError(f"invalid evaluation {key}")
    spec.update(target_kind="S_input", surface_kind="mid_surface", policy=EVALUATION_POLICY)
    return spec


def _part_entries(manifest):
    entries = manifest.get("parts") or []
    return list(entries.values()) if isinstance(entries, dict) else entries


def _row_candidates(campaign, catalog, manifest):
    records = manifest.get("candidate_states") or manifest.get("candidates") or []
    if isinstance(records, dict):
        records = list(records.values())
    indexed = {r.get("candidate_id"): r for r in records if isinstance(r, dict)}
    entries = catalog.get("candidates") or []
    results = []
    for candidate in entries:
        cid = candidate["candidate_id"]
        state = indexed.get(cid, {})
        directory = _resolve(state.get("candidate_dir") or candidate.get("candidate_dir") or f"candidates/{cid}", campaign)
        path = directory/"candidate_result.json"
        result = _json(path, {})
        result = {**copy.deepcopy(candidate), **copy.deepcopy(state), **result,
                  "candidate_id": cid, "candidate_dir": str(directory), "result_path": str(path)}
        results.append(result)
        for legacy in result.get("legacy_references") or []:
            reference = {**copy.deepcopy(result), **copy.deepcopy(legacy)}
            reference.pop("legacy_references", None)
            reference["legacy_unverified"] = True
            results.append(reference)
    return results


def _artifact_paths(source):
    return {name: Path(source)/filename for name, filename in (
        ("final_surface", "final_surface.npz"), ("input_target", "input_target.npz"),
        ("design_target", "design_target.npz"), ("input_info", "input_info.json"),
        ("status", "status.json"), ("pipeline_result", "pipeline_result.json"))}


def _evaluation_cache_entries(campaign, config):
    """Read only committed report indexes in explicitly allowed cache roots."""
    roots = []
    reports = campaign/"reports"
    if reports.is_dir():
        roots.extend(p for p in sorted(reports.iterdir()) if p.is_dir())
    roots.extend(_resolve(p, campaign) for p in config.get("evaluation_cache_roots", []))
    entries = []
    for root in roots:
        try:
            marker = _json(root/"COMMITTED")
            if marker.get("comparison_sha256") != _hash(root/"comparison.json"):
                continue
            report = _json(root/"comparison.json")
            if Path(report.get("campaign_dir", "")).resolve() != campaign:
                continue
            for row in report.get("candidates", []):
                for part in row.get("parts", []):
                    artifact = part.get("evaluation_artifact")
                    if artifact:
                        path = _resolve(artifact, root)
                        if root == path or root in path.parents:
                            entries.append(path)
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return entries


def _cached_evaluation(entries, content_key, spec):
    for directory in entries:
        try:
            marker = _json(directory/"COMMITTED")
            manifest = _json(directory/"evaluation_manifest.json")
            if marker.get("manifest_sha256") != _hash(directory/"evaluation_manifest.json"):
                continue
            if manifest.get("content_key") != content_key or manifest.get("spec") != spec:
                continue
            if manifest.get("metrics_file_sha256") != _hash(directory/"part_metrics.json"):
                continue
            document = _json(directory/"part_metrics.json")
            metric = document.get("metrics")
            if not isinstance(metric, dict) or not metric.get("valid"):
                continue
            if any(not isinstance(metric.get(d), dict) or metric[d].get("valid") is not True
                   or metric[d].get("sample_count") != spec["sample_count"] or metric[d].get("seed") != spec["seed"]
                   or not all(_number(metric[d].get(k)) is not None for k in ("rms", "p95", "sample_max", "source_area", "target_area"))
                   for d in ("forward", "reverse")):
                continue
            if manifest.get("display_max_distance") is None:
                continue
            return document, manifest, directory
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return None


def _evaluate_part(expected, selection, candidate, campaign, input_manifest, spec, output, cache_entries=(),
                   *, preparation_dir, require_reference=False):
    from inverse_design_batch_metrics import evaluate_shape_error, triangle_surface_closest_points
    pid = expected["part_id"]
    result = {"part_id": pid, "geometry": "missing", "evaluation": "not_run", "reasons": [],
              "metrics": None, "design_metrics": None, "quality": {"final_equilibrium": "unknown", "optimization_quality": "unknown"},
              "source_dir": None, "record": copy.deepcopy(selection.get("record") or {}),
              "expected_area_design": _number(expected.get("area_design")),
              "reuse": selection.get("reuse", "computed"), "design_key": selection.get("design_key"),
              "hashes": {}, "display_max_distance": None, "legacy_unverified": bool(candidate.get("legacy_unverified") or selection.get("legacy_unverified"))}
    source_value = selection.get("source_dir") or selection.get("artifact_dir")
    if not source_value:
        result["reasons"].append("missing_selected_design_artifact")
        return result
    source = _resolve(source_value, campaign)
    result["source_dir"] = str(source)
    paths = _artifact_paths(source)
    for key, path in paths.items():
        if path.is_file():
            result["hashes"][key] = _hash(path)
    try:
        if selection.get("artifact_dir") and not result["legacy_unverified"]:
            from cut_configuration_cache import validate_artifact
            artifact_dir = _resolve(selection["artifact_dir"], campaign)
            if artifact_dir != source:
                raise ValueError("Selected design source differs from its committed artifact directory")
            committed = validate_artifact(artifact_dir, layer="design", key=selection.get("design_key"))
            if not committed["valid"]:
                raise ValueError("Selected design artifact failed integrity validation: " + "; ".join(committed["reasons"]))
        if selection.get("reuse") == "external_saved_run":
            for name, digest in selection["source_hashes"].items():
                if Path(name).name != name or _hash(source / name) != digest:
                    raise ValueError("Imported saved-run payload changed: " + name)
        record = result["record"]
        status = _json(paths["status"], {})
        pipeline = _json(paths["pipeline_result"], {})
        info = _json(paths["input_info"])
        result["record"] = {**status, **record}
        record = result["record"]
        if info.get("part_id", pid) != pid or status.get("part_id", pid) != pid:
            raise ValueError("saved part ID differs from frozen expected ID")
        if not _same_transform(info.get("common_transform") or {}, input_manifest.get("common_transform") or {}):
            result["evaluation"] = "incompatible"
            raise ValueError("saved common transform or units differ from frozen campaign")
        for expected_key in ("design_key", "profile_key", "environment_key"):
            if candidate.get(expected_key) and selection.get(expected_key) and candidate[expected_key] != selection[expected_key]:
                result["evaluation"] = "incompatible"
                raise ValueError(f"selected artifact {expected_key} differs from candidate")
        vertex, faces, validation = _surface(paths["final_surface"], f"{pid} final")
        target_v, target_f, target_validation = _surface(paths["input_target"], f"{pid} saved solver input")
        result["geometry"] = "final_stage_unknown"
        relative = expected.get("npz_relative")
        prepared = relative or expected.get("npz_path") or expected.get("input_npz_path")
        if not prepared:
            raise ValueError("frozen expected solver input array artifact missing")
        candidate_dir = candidate.get("candidate_dir", campaign)
        prepared_path = _resolve(prepared, preparation_dir if relative else candidate_dir)
        prepared_digest = expected.get("npz_sha256")
        reference_relative = expected.get("reference_npz_relative")
        reference = reference_relative or expected.get("reference_npz_path")
        reference_digest = expected.get("reference_npz_sha256")
        solver_hash = expected.get("solver_input_hash")
        if solver_hash:
            # Older imported runs store the reference arrays in npz_path and
            # identify the repaired solver input by its array hash.
            if reference or reference_digest or not prepared_digest:
                raise ValueError("Conflicting or incomplete frozen solver and comparison target metadata")
            reference_path, reference_digest = prepared_path, prepared_digest
            input_matches = _arrays_hash(target_v, target_f) == solver_hash
        else:
            reference_path = None
            if reference or reference_digest or require_reference:
                if not reference or not reference_digest or not prepared_digest:
                    raise ValueError("Frozen repaired solver input or unmodified comparison target is missing")
                reference_path = _resolve(reference, preparation_dir if reference_relative else candidate_dir)
            pv, pf, _ = _frozen_surface(prepared_path, "prepared solver input", prepared_digest)
            input_matches = np.array_equal(target_v, pv) and np.array_equal(target_f, pf)
        if not input_matches:
            result["evaluation"] = "incompatible"
            raise ValueError("saved input target differs from frozen expected part geometry")
        if reference_path is not None:
            target_v, target_f, target_validation = _frozen_surface(reference_path, "unmodified comparison target",
                                                                    reference_digest)
            result["reference_target_path"] = str(reference_path)
            result["hashes"]["reference_target"] = reference_digest
        if result["expected_area_design"] is None or not np.isclose(target_validation["area"], result["expected_area_design"], rtol=1e-10, atol=0):
            result["evaluation"] = "incompatible"
            raise ValueError("S_input area differs from frozen preflight area")
        confirmed, evidence = _final_evidence(record, pipeline, status)
        result["final_stage_evidence"] = evidence
        result["quality"] = classify_quality(record, pipeline, status)
        expected_passes = (candidate.get("comparison_signature") or {}).get("numerical_profile", {}).get("pipeline", {}).get("design_passes")
        if expected_passes is not None and len(result["quality"]["design_pass_states"]) != expected_passes:
            if result["quality"]["optimization_quality"] == "converged":
                result["quality"]["optimization_quality"] = "unknown"
            result["reasons"].append("design_pass_evidence_incomplete")
        if confirmed:
            result["geometry"] = "final_valid"
        else:
            result["reasons"].append("final_stage_unknown")
        if result["quality"]["final_equilibrium"] != "success":
            result["reasons"].append("final_equilibrium_" + result["quality"]["final_equilibrium"])
        unit = input_manifest["common_transform"]["distance_unit"]
        metric_code_hash = _hash(Path(__file__).with_name("inverse_design_batch_metrics.py"))
        result["geometry_hash"] = _arrays_hash(vertex, faces)
        result["target_hash"] = _arrays_hash(target_v, target_f)
        content_key = _key({"shape": result["geometry_hash"], "target": result["target_hash"],
                            "design_target_file": result["hashes"].get("design_target"),
                            "spec": spec, "unit": unit, "code": metric_code_hash,
                            "environment": candidate.get("environment_key"), "numpy_version": np.__version__})
        cached = _cached_evaluation(cache_entries, content_key, spec)
        if cached is not None:
            cached_document, cached_manifest, cached_source = cached
            metric = copy.deepcopy(cached_document["metrics"])
            result["design_metrics"] = copy.deepcopy(cached_document.get("design_metrics"))
            result["display_max_distance"] = cached_manifest["display_max_distance"]
            result["evaluation_reuse"] = "reused"
            result["evaluation_reused_from"] = str(cached_source)
        else:
            metric = evaluate_shape_error(vertex, faces, target_v, target_f,
                                          sample_count=spec["sample_count"], seed=spec["seed"], unit=unit, surface_kind="mid_surface")
            metric["target_kind"] = "S_input_in_common_coordinates"
            metric["schema_version"] = 1
        result["metrics"] = metric
        result["evaluation"] = "valid" if metric.get("valid") else "invalid"
        if not metric.get("valid"):
            result["reasons"].append(metric.get("reason", "invalid_paired_evaluation"))
        if cached is None and paths["design_target"].is_file():
            dv, df, unused = _surface(paths["design_target"], f"{pid} S_design")
            dm = evaluate_shape_error(vertex, faces, dv, df, sample_count=spec["sample_count"], seed=spec["seed"], unit=unit, surface_kind="mid_surface")
            dm.update(target_kind="S_design", schema_version=1)
            result["design_metrics"] = dm
        if cached is None:
            _, distances, _ = triangle_surface_closest_points(vertex, target_v, target_f)
            result["display_max_distance"] = float(np.max(distances)) if len(distances) else 0.
        result["bounds"] = [vertex.min(axis=0).tolist(), vertex.max(axis=0).tolist()]
        with np.load(paths["final_surface"], allow_pickle=False) as archive:
            for name in ("upper_vertices", "lower_vertices"):
                if name in archive.files:
                    positions = archive[name]
                    if positions.shape == vertex.shape and np.isfinite(positions).all():
                        result["bounds"][0] = np.minimum(result["bounds"][0], positions.min(axis=0)).tolist()
                        result["bounds"][1] = np.maximum(result["bounds"][1], positions.max(axis=0)).tolist()
        evaluation_key = _key({"shape": result["geometry_hash"], "target": result["target_hash"], "spec": spec,
                               "unit": unit, "definition": metric["definition"], "code": metric_code_hash,
                               "backend": metric.get("closest_point_method")})
        result["evaluation_key"] = evaluation_key
        result.setdefault("evaluation_reuse", "re_evaluated")
        output.mkdir(parents=True, exist_ok=False)
        _write(output/"part_metrics.json", {"part_id": pid, "evaluation_key": evaluation_key,
                                            "metrics": metric, "design_metrics": result["design_metrics"]})
        _write(output/"evaluation_manifest.json", {"part_id": pid, "key": evaluation_key, "spec": spec,
                "shape_hash": result["geometry_hash"], "target_hash": result["target_hash"],
                "source_hashes": result["hashes"], "metric_code_hash": metric_code_hash,
                "content_key": content_key, "display_max_distance": result["display_max_distance"],
                "reused_from": result.get("evaluation_reused_from"),
                "metrics_file_sha256": _hash(output/"part_metrics.json")})
        _write(output/"COMMITTED", {"evaluation_key": evaluation_key,
                                   "manifest_sha256": _hash(output/"evaluation_manifest.json")})
        result["evaluation_artifact"] = str(output)
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as error:
        if result["geometry"] == "missing":
            result["geometry"] = "invalid" if paths["final_surface"].exists() else "missing"
        if result["evaluation"] not in ("incompatible", "invalid"):
            result["evaluation"] = "invalid"
        result["reasons"].append(str(error))
    return result


def _aggregate(parts, key, unit):
    from inverse_design_batch_metrics import aggregate_results
    records = [{"part_id": p["part_id"], "metrics": p.get(key), "unit": unit,
                "surface_kind": "mid_surface", "target_area": p.get("expected_area_design")} for p in parts]
    return aggregate_results(records)


def _compare_candidate(candidate, campaign, config, input_manifest, environment, spec, report_dir):
    directory = _resolve(candidate["candidate_dir"], campaign)
    manifest_path = _resolve(candidate.get("parts_manifest_path") or directory/"preparation/parts_manifest.json", campaign)
    manifest = _json(manifest_path, {})
    expected = _part_entries(manifest)
    expected_ids = manifest.get("expected_ids") or manifest.get("expected_part_ids") or candidate.get("expected_part_ids") or []
    expected_map = {p["part_id"]: p for p in expected}
    reasons = []
    if not manifest or not expected_ids or len(expected_map) != len(expected_ids) or set(expected_map) != set(expected_ids):
        reasons.append("frozen_expected_parts_manifest_missing_or_inconsistent")
    selections = candidate.get("selected_parts") or {}
    if isinstance(selections, list):
        selections = {p["part_id"]: p for p in selections}
    if set(selections)-set(expected_ids):
        reasons.append("unexpected_selected_part_ids")
    parts = []
    begin = time.monotonic()
    for index, pid in enumerate(expected_ids):
        e = expected_map.get(pid, {"part_id": pid})
        parts.append(_evaluate_part(e, selections.get(pid, {}), candidate, campaign, input_manifest, spec,
                                   report_dir/"evaluations"/candidate["candidate_id"]/f"part_{index:03d}",
                                   config.get("_evaluation_cache_entries", []), preparation_dir=manifest_path.parent,
                                   require_reference=manifest.get("comparison_target_source") == "unrepaired_reference_cut"))
    unit = input_manifest.get("common_transform", {}).get("distance_unit", "unspecified")
    aggregate = _aggregate(parts, "metrics", unit)
    auxiliary = _aggregate(parts, "design_metrics", unit)
    forward, reverse = aggregate.get("forward_rms"), aggregate.get("reverse_rms")
    symmetric = math.hypot(forward, reverse)/math.sqrt(2) if forward is not None and reverse is not None else None
    length = _number(input_manifest.get("L_design"))
    normalized = symmetric/length if symmetric is not None and length and length > 0 else None
    # The explicit loop avoids confusing an absent area with zero error.
    eligible_parts = [p for p in parts if p["geometry"] == "final_valid" and p["quality"]["final_equilibrium"] == "success"
                      and isinstance(p.get("metrics"), dict) and p["metrics"].get("valid") and p["evaluation"] == "valid"]
    evaluated_ids = [p["part_id"] for p in eligible_parts]
    missing_ids = [pid for pid in expected_ids if pid not in evaluated_ids]
    incompatible = [p["part_id"] for p in parts if p["evaluation"] == "incompatible"]
    expected_area = _number(input_manifest.get("A_design"))
    evaluated_area = math.fsum(p["expected_area_design"] for p in eligible_parts if p["expected_area_design"] is not None)
    coverage_proof = manifest.get("coverage") or {}
    coverage_verified = manifest.get("coverage_verified") is True or coverage_proof.get("verified") is True
    coverage = evaluated_area/expected_area if coverage_verified and expected_area and expected_area > 0 else None
    total_expected_area = math.fsum(p["expected_area_design"] for p in parts if p["expected_area_design"] is not None)
    if not coverage_verified:
        reasons.append("provenance_and_coverage_not_verified")
    if expected_area is None or expected_area <= 0 or not np.isclose(total_expected_area, expected_area, rtol=1e-10, atol=0):
        reasons.append("expected_target_area_not_complete")
    if missing_ids:
        reasons.append("missing_or_ineligible_expected_parts")
    if incompatible:
        reasons.append("incompatible_part_conditions")
    if coverage is None or not np.isclose(coverage, 1., rtol=1e-10, atol=0):
        reasons.append("coverage_incomplete_or_unknown")
    if not length or length <= 0:
        reasons.append("normalization_length_unknown")
    precheck = _status(candidate.get("precheck"))
    cut_status = _status(candidate.get("cut"))
    if precheck != "accepted":
        reasons.append("precheck_"+precheck)
    if cut_status not in ("valid", "baseline"):
        reasons.append("cut_"+cut_status)
    if candidate.get("legacy_unverified") or any(p["legacy_unverified"] for p in parts):
        reasons.append("legacy_unverified_conditions")
    quality_states = [p["quality"]["optimization_quality"] for p in parts]
    quality = "nonconverged" if "nonconverged" in quality_states else "converged" if quality_states and all(q == "converged" for q in quality_states) else "unknown"
    observed = not reasons and normalized is not None
    if not config.get("comparison", {}).get("allow_unknown_or_nonconverged_in_observed_rank", True) and quality != "converged":
        observed = False
        reasons.append("quality_policy_excludes_provisional_geometry")
    group_payload = {"original_mesh": input_manifest.get("mesh_sha256"),
        "transform": _transform_key(input_manifest.get("common_transform") or {}),
        "numerical_profile": candidate.get("comparison_signature") or {"profile": _profile(config), "profile_key": candidate.get("profile_key"), "environment_key": candidate.get("environment_key") or environment.get("fingerprint")},
        "evaluation": spec, "topology_policy": config.get("constraints", {}).get("topology_policy", "disk_required"),
        "quality_policy": QUALITY_POLICY}
    if config.get("comparison", {}).get("separate_part_count_groups", True):
        group_payload["K"] = len(expected_ids)
    row = {"schema_version": 1, "candidate_id": candidate["candidate_id"], "label": candidate.get("label", candidate["candidate_id"]),
        "aliases": candidate.get("aliases", []), "candidate_dir": str(directory), "result_path": candidate.get("result_path"),
        "parts_manifest_path": str(manifest_path), "plane": candidate.get("plane") or {"point": candidate.get("point"), "normal": candidate.get("normal")},
        "position_fraction": candidate.get("position_fraction"), "K": len(expected_ids),
        "expected_ids": expected_ids, "evaluated_ids": evaluated_ids, "missing_ids": missing_ids, "incompatible_ids": incompatible,
        "coverage_input": coverage, "evaluated_input_area": evaluated_area, "original_input_area_design": expected_area,
        "forward_rms": forward, "reverse_rms": reverse, "symmetric_rms": symmetric, "normalized_rms": normalized,
        "S_design_forward_rms": auxiliary.get("forward_rms"), "S_design_reverse_rms": auxiliary.get("reverse_rms"),
        "worst_part_p95": max((p["metrics"]["forward"]["p95"] for p in eligible_parts), default=None),
        "final_equilibrium": "success" if parts and all(p["quality"]["final_equilibrium"] == "success" for p in parts) else "failed" if any(p["quality"]["final_equilibrium"] == "failed" for p in parts) else "unknown",
        "optimization_quality": quality, "precheck": precheck, "cut": cut_status,
        "execution": candidate.get("execution", "not_run"), "reasons": sorted(set(reasons)),
        "observed_eligible": observed, "verified_eligible": observed and quality == "converged" and candidate.get("verified_conditions", True),
        "conditions_evidence": candidate.get("conditions_evidence", "campaign"),
        "source_run": candidate.get("source_run"),
        "observed_rank": None, "verified_rank": None, "comparison_group": _key(group_payload), "group_signature": group_payload,
        "cut_length_design": manifest.get("cut_length_design", coverage_proof.get("cut_length_design")),
        "min_part_area_ratio": min((p["expected_area_design"]/expected_area for p in parts if p["expected_area_design"] is not None), default=None) if expected_area else None,
        "side_areas": manifest.get("side_areas_design", manifest.get("side_areas")), "original_compute_seconds": candidate.get("original_compute_seconds"),
        "lookup_validation_seconds": candidate.get("lookup_validation_seconds"), "wall_seconds": candidate.get("wall_seconds"),
        "comparison_evaluation_seconds": time.monotonic()-begin, "reused_part_count": candidate.get("reused_part_count", 0),
        "total_forward_samples": len(eligible_parts)*spec["sample_count"], "total_reverse_samples": len(eligible_parts)*spec["sample_count"],
        "legacy_unverified": bool(candidate.get("legacy_unverified")), "aggregate": aggregate, "parts": parts,
        "cut_metadata_path": manifest.get("cut_metadata_path"), "common_transform": input_manifest.get("common_transform"),
        "solver_cut_metadata_path": manifest.get("solver_cut_metadata_path"),
        "boundary_repair": manifest.get("boundary_repair"),
        "comparison_target_source": manifest.get("comparison_target_source"),
        "original_mesh": config.get("original_mesh"), "evaluation_spec": spec,
        "resolved_batch_config": candidate.get("resolved_batch_config") or config.get("batch_config") or config.get("resolved_batch_config") or {}}
    return row


def materialize_candidate_view(candidate_result, output_dir):
    """Copy selected arrays into one new schema-v1 bundle; never copy a pickle."""
    row = candidate_result
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = copy.deepcopy(row.get("resolved_batch_config") or {})
    config.update(original_mesh=row.get("original_mesh"), output_root=str(output), parts=[],
                  _base_dir=str(output), derived_visualization_bundle=True)
    _write(output/"config.json", config)
    records, sources = [], []
    for index, part in enumerate(row["parts"]):
        pid = part["part_id"]
        dest = output/f"part_{index:03d}"
        dest.mkdir()
        source = Path(part["source_dir"]) if part.get("source_dir") else None
        copied = {}
        if source is not None:
            for name in ("final_surface.npz", "input_target.npz", "design_target.npz", "input_info.json", "status.json", "pipeline_result.json"):
                path = source/name
                if path.is_file():
                    shutil.copy2(path, dest/name)
                    copied[name] = {"source": str(path), "sha256": _hash(path)}
        separate_target = row.get("comparison_target_source") == "unrepaired_reference_cut" or part.get("reference_target_path")
        if separate_target and "input_target.npz" in copied:
            (dest/"input_target.npz").rename(dest/"solver_input_target.npz")
            copied["solver_input_target.npz"] = copied.pop("input_target.npz")
        if part.get("reference_target_path"):
            reference = Path(part["reference_target_path"])
            shutil.copy2(reference, dest/"input_target.npz")
            copied["input_target.npz"] = {"source": str(reference), "sha256": _hash(reference)}
        if not (dest/"input_info.json").is_file():
            _write(dest/"input_info.json", {"part_id": pid, "common_transform": row.get("common_transform"),
                                           "derived_missing_placeholder": True})
        if not (dest/"status.json").is_file():
            _write(dest/"status.json", {"part_id": pid, "status": "missing", "completed": False,
                                       "convergence": {"status": "unknown"}, "reasons": part["reasons"]})
        metric = copy.deepcopy(part.get("metrics"))
        if isinstance(metric, dict):
            metric["target_kind"] = "S_input_in_common_coordinates"
            _write(dest/"metrics_input_target.json", metric)
        if isinstance(part.get("design_metrics"), dict):
            _write(dest/"metrics.json", part["design_metrics"])
        record = copy.deepcopy(part.get("record") or {})
        record.update(part_id=pid, output_dir=str(dest), metrics=metric, evaluation_valid=bool(metric and metric.get("valid")),
                      target_area=part.get("expected_area_design"), derived_source_dir=str(source) if source else None)
        if source is None:
            record.update(status="missing", completed=False)
        records.append(record)
        sources.append({"part_id": pid, "source_dir": str(source) if source else None, "files": copied,
                        "evaluation_key": part.get("evaluation_key"), "evaluation_artifact": part.get("evaluation_artifact"),
                        "original_metrics_source": "source run; unchanged", "derived_metrics_source": "report evaluation artifact",
                        "selection_reason": "campaign-selected attempt; no minimum-error reselection"})
    _write(output/"summary.json", {"schema_version": 1, "run_dir": str(output), "part_count": len(records),
                                   "results": records, "aggregate": row["aggregate"], "derived_visualization_bundle": True})
    _write(output/"source_manifest.json", {"candidate_id": row["candidate_id"], "sources": sources,
               "evaluation_spec": row["evaluation_spec"], "derived_visualization_bundle": True,
               "interpretation": "Copied saved geometry from selected immutable artifacts; no inverse design or equilibrium was run"})
    _write(output/"COMMITTED", {"source_manifest_sha256": _hash(output/"source_manifest.json"),
        "files": {str(path.relative_to(output)): _hash(path) for path in sorted(output.rglob("*")) if path.is_file() and path.name != "COMMITTED"}})
    return output


def _csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(_safe(row.get(key)), ensure_ascii=False) if isinstance(row.get(key), (dict, list)) else _safe(row.get(key)) for key in fields})


def _plots(report, output):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir())/"inflatables-cut-comparison-mpl"))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    output.mkdir()
    rows = report["candidates"]
    def figure(name, xlabel, x, ylabel, y):
        f = Figure(figsize=(9, 5));FigureCanvasAgg(f);ax=f.add_subplot()
        for row in rows:
            xv, yv = x(row), y(row)
            if xv is not None and yv is not None:
                ax.scatter([xv], [yv], marker="*" if row["verified_eligible"] else "o", s=80,
                           label=f"{row['label']} (K={row['K']}, reuse={row['reused_part_count']})")
        ax.set(xlabel=xlabel,ylabel=ylabel,title="Finite cut candidates; observed estimates are provisional")
        if ax.collections:ax.legend(fontsize=7)
        else:ax.text(.5,.5,"No eligible complete candidate; inspect failures.json",ha="center",transform=ax.transAxes)
        f.tight_layout();f.savefig(output/name,dpi=140)
    figure("normalized_error.png","Candidate order",lambda r:rows.index(r)+1,"Symmetric RMS / original design bbox diagonal",lambda r:r["normalized_rms"] if r["observed_eligible"] else None)
    figure("error_vs_cut_length.png","Cut boundary length (design coordinates)",lambda r:r["cut_length_design"],"Normalized symmetric RMS",lambda r:r["normalized_rms"] if r["observed_eligible"] else None)
    figure("error_vs_compute_time.png","Original compute seconds (unknown omitted)",lambda r:r["original_compute_seconds"],"Normalized symmetric RMS",lambda r:r["normalized_rms"] if r["observed_eligible"] else None)
    sweep=[r for r in rows if _number(r.get("position_fraction")) is not None]
    if sweep:
        f=Figure(figsize=(9,5));FigureCanvasAgg(f);ax=f.add_subplot();groups={}
        for row in sweep:groups.setdefault(str(row["plane"].get("normal")),[]).append(row)
        for normal, group in groups.items():
            group.sort(key=lambda r:r["position_fraction"])
            ax.plot([r["position_fraction"] for r in group],[r["normalized_rms"] if r["observed_eligible"] else np.nan for r in group],"o-",label=normal)
        ax.set(xlabel="Position fraction",ylabel="Normalized symmetric RMS",title="Position sweep; failed positions break lines");ax.legend(fontsize=7);f.tight_layout();f.savefig(output/"position_sweep.png",dpi=140)


def compare_campaign(campaign_dir, output_dir, *, evaluation_overrides=None,
                     include_candidate_views=True, evaluation_cache_roots=()):
    """Evaluate saved geometry, optionally materializing the candidate viewer bundles."""
    campaign = Path(campaign_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    if output == campaign:
        raise ValueError("Report output must be a new directory")
    config = _json(campaign/"campaign_config.json")
    input_manifest = _json(campaign/"input_manifest.json")
    environment = _json(campaign/"environment.json", {})
    catalog = _json(campaign/"candidates.json")
    manifest = _json(campaign/"campaign_manifest.json")
    from cut_configuration_cache import file_sha256
    for name, expected_hash in manifest.get("frozen_files", {}).items():
        path = campaign/name
        if path.parent != campaign or file_sha256(path) != expected_hash:
            raise ValueError(f"Frozen campaign file changed: {name}")
    for state in manifest.get("candidate_states", {}).values():
        if state.get("parts_manifest_sha256") and file_sha256(state["parts_manifest_path"]) != state["parts_manifest_sha256"]:
            raise ValueError("Frozen expected parts manifest changed")
    spec = _evaluation_spec(config,evaluation_overrides)
    if evaluation_cache_roots:
        config["evaluation_cache_roots"] = [*config.get("evaluation_cache_roots", []), *evaluation_cache_roots]
    config["_evaluation_cache_entries"] = _evaluation_cache_entries(campaign, config)
    output.mkdir(parents=True,exist_ok=False)
    _write(output/"comparison_config.json", {"campaign_dir":str(campaign),"evaluation_spec":spec,
             "comparison":config.get("comparison",{}),"quality_policy":QUALITY_POLICY})
    rows=[]
    for candidate in _row_candidates(campaign,catalog,manifest):
        row=_compare_candidate(candidate,campaign,config,input_manifest,environment,spec,output)
        rows.append(row)
    groups=[]
    for group_id in sorted({r["comparison_group"] for r in rows}):
        members=[r for r in rows if r["comparison_group"]==group_id]
        observed=sorted((r for r in members if r["observed_eligible"]),key=lambda r:(r["normalized_rms"],r["candidate_id"]))
        verified=sorted((r for r in members if r["verified_eligible"]),key=lambda r:(r["normalized_rms"],r["candidate_id"]))
        for rank,row in enumerate(observed,1):row["observed_rank"]=rank
        for rank,row in enumerate(verified,1):row["verified_rank"]=rank
        groups.append({"group_id":group_id,"candidate_ids":[r["candidate_id"] for r in members],
                       "observed_best_candidate_id":observed[0]["candidate_id"] if observed else None,
                       "verified_best_candidate_id":verified[0]["candidate_id"] if verified else None,
                       "verified_best_reason":None if verified else "No candidate satisfies complete geometry, equilibrium, coverage and explicit design convergence policy"})
    common_bounds = None
    if include_candidate_views:
        view_root=output/"candidate_views";view_root.mkdir()
        for row in rows:
            row["view_dir"]=str(materialize_candidate_view(row,view_root/row["candidate_id"]))
        bounds=[p["bounds"] for r in rows for p in r["parts"] if p.get("bounds")]
        try:
            from inverse_design_batch_inputs import read_msh22
            if input_manifest.get("mesh_sha256") and _hash(config["original_mesh"]) != input_manifest["mesh_sha256"]:
                raise ValueError("Original mesh differs from frozen campaign input")
            original=read_msh22(config["original_mesh"])
            transform=input_manifest["common_transform"]
            vertices=original.vertices*transform["scale"]+np.asarray(transform["translation"])
            bounds.append([vertices.min(axis=0).tolist(),vertices.max(axis=0).tolist()])
        except (OSError,ValueError,KeyError,TypeError):
            pass
        common_bounds=[np.min([b[0] for b in bounds],axis=0).tolist(),np.max([b[1] for b in bounds],axis=0).tolist()] if bounds else None
    report={"schema_version":1,"campaign_dir":str(campaign),"report_dir":str(output),"created_at":datetime.now(timezone.utc).isoformat(),
            "evaluation_spec":spec,"quality_policy":QUALITY_POLICY,"input_manifest":input_manifest,
            "candidates":rows,"groups":groups,"common_bounds":common_bounds,
            "shared_vmax":max((p["display_max_distance"] for r in rows for p in r["parts"] if p.get("display_max_distance") is not None),default=0.) or 1e-12,
            "observed_best_candidate_id":groups[0]["observed_best_candidate_id"] if len(groups)==1 else None,
            "verified_best_candidate_id":groups[0]["verified_best_candidate_id"] if len(groups)==1 else None,
            "failures":[{"candidate_id":r["candidate_id"],"reasons":r["reasons"],"parts":[{"part_id":p["part_id"],"geometry":p["geometry"],"evaluation":p["evaluation"],"reasons":p["reasons"]} for p in r["parts"]]} for r in rows if not r["observed_eligible"]],
            "interpretation":"Observed finite-candidate Monte Carlo estimates are provisional; independent fixed-boundary parts do not predict joined equilibrium. Small differences are not statistical superiority.",
            "different_K_warning": "Different K changes constraints and total samples/optimization budget; groups remain separate by default"}
    _plots(report,output/"plots")
    if include_candidate_views:
        _common_previews(report,output/"plots")
    fields=["candidate_id","label","aliases","plane","position_fraction","comparison_group","K","cut_length_design","min_part_area_ratio","precheck","cut","comparison_target_source","expected_ids","evaluated_ids","coverage_input","forward_rms","reverse_rms","symmetric_rms","normalized_rms","S_design_forward_rms","S_design_reverse_rms","worst_part_p95","final_equilibrium","optimization_quality","execution","reasons","observed_rank","verified_rank","conditions_evidence","source_run","original_compute_seconds","lookup_validation_seconds","wall_seconds","comparison_evaluation_seconds","reused_part_count","result_path","view_dir"]
    _csv(output/"comparison.csv",rows,fields)
    _csv(output/"parts.csv",[{"candidate_id":r["candidate_id"],**p} for r in rows for p in r["parts"]],
         ["candidate_id","part_id","geometry","evaluation","source_dir","expected_area_design","quality","metrics","design_metrics","reasons","reuse","evaluation_key"])
    _write(output/"failures.json",{"failures":report["failures"]})
    _write(output/"comparison.json",report)
    lines=["# Cut configuration comparison","",report["interpretation"],"",f"Evaluation: {spec['sample_count']} samples per part per direction, seed {spec['seed']}; S_input, mid_surface.","", "| Candidate | K | Coverage | Normalized RMS | Observed rank | Verified rank | State / reason |","|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:lines.append(f"| {r['label']} | {r['K']} | {r['coverage_input']} | {r['normalized_rms']} | {r['observed_rank']} | {r['verified_rank']} | {r['optimization_quality']}; {', '.join(r['reasons'])} |")
    if any(r["conditions_evidence"] == "historical_settings_only" for r in rows):
        lines += ["", "過去のBatch runは保存設定と切断・入力形状の照合に基づく暫定順位です。実行時のコード・環境記録がない候補は、収束していてもVerified rankには入りません。"]
    if len(groups) > 1:
        lines += ["", "計算条件・環境記録・パーツ数の異なる候補は別グループ内で順位付けしています。Observed rank = 1が複数あっても、グループを跨ぐ優劣は意味しません。グループIDはcomparison.csv / comparison.jsonで確認できます。"]
    (output/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    _write(output/"COMMITTED",{"comparison_sha256":_hash(output/"comparison.json"),"evaluation_spec":spec})
    return _safe(report)


def _plane_geometry(row, bounds):
    plane = row.get("plane") or {}
    point, normal = plane.get("point"), plane.get("normal")
    if point is None or normal is None or bounds is None:
        return None
    normal = np.asarray(normal, dtype=float)
    if normal.shape != (3,) or not np.isfinite(normal).all() or not np.linalg.norm(normal)>0:
        return None
    normal /= np.linalg.norm(normal)
    transform = row.get("common_transform") or {}
    point = np.asarray(point, dtype=float)*float(transform["scale"])+np.asarray(transform["translation"])
    axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
    u = np.cross(normal, axis);u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    radius = float(np.linalg.norm(np.asarray(bounds[1])-bounds[0]))*.6
    vertices = np.array([point+radius*(a*u+b*v) for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))])
    return vertices, np.array([[0,1,2],[0,2,3]],dtype=np.int64)


def _cut_lines(row):
    path = row.get("cut_metadata_path")
    if not path:
        return None
    try:
        metadata = _json(path)
        positions = {p["global_vertex_id"]: p["position"] for p in metadata.get("vertices", [])}
        edges = sorted({tuple(sorted(b["global_vertices"])) for b in metadata.get("cut_boundary", [])})
        if not edges:
            return None
        identifiers = sorted({i for e in edges for i in e})
        mapping = {identifier:index for index,identifier in enumerate(identifiers)}
        vertex = np.array([positions[i] for i in identifiers],dtype=float)
        transform = row["common_transform"]
        vertex = vertex*transform["scale"]+np.asarray(transform["translation"])
        return vertex, np.array([[mapping[i] for i in e] for e in edges],dtype=np.int64)
    except (OSError,ValueError,TypeError,KeyError):
        return None


def _common_previews(report, output):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    bounds = report.get("common_bounds")
    for row in report["candidates"]:
        figure=Figure(figsize=(7,6));FigureCanvasAgg(figure);axis=figure.add_subplot(projection="3d")
        displayed=False
        for index,part in enumerate(row["parts"]):
            source=part.get("source_dir")
            if not source:continue
            try:
                v,f,_=_surface(Path(source)/"final_surface.npz","preview saved surface")
                axis.plot_trisurf(*v.T,triangles=f,shade=False,linewidth=0,color=("#0072B2","#D55E00","#009E73","#CC79A7")[index%4],alpha=.92)
                displayed=True
            except (OSError,ValueError,KeyError,TypeError,BadZipFile):continue
        try:
            from inverse_design_batch_inputs import read_msh22
            original=read_msh22(row["original_mesh"]);transform=row["common_transform"]
            v=original.vertices*transform["scale"]+np.asarray(transform["translation"])
            axis.plot_trisurf(*v.T,triangles=original.faces,shade=False,linewidth=0,color="grey",alpha=.15)
        except (OSError,ValueError,KeyError,TypeError):pass
        plane=_plane_geometry(row,bounds)
        if plane is not None:
            v,f=plane;axis.plot_trisurf(*v.T,triangles=f,shade=False,linewidth=0,color="#9467bd",alpha=.1)
        lines=_cut_lines(row)
        if lines is not None:
            v,edges=lines
            for a,b in edges:axis.plot(*v[[a,b]].T,color="#cc3333",linewidth=.6)
        if bounds is not None:
            low,high=np.asarray(bounds[0]),np.asarray(bounds[1]);center=(low+high)/2
            radius=max(float(np.ptp(np.vstack((low,high)),axis=0).max())*.55,1e-12)
            axis.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius))
        axis.set_box_aspect((1,1,1));axis.view_init(elev=20,azim=35)
        axis.set_title(row["label"]+" — shared coordinates / camera")
        if not displayed:axis.text2D(.05,.05,"No saved final shape; "+", ".join(row["reasons"]),transform=axis.transAxes,fontsize=8)
        figure.savefig(output/f"preview_{row['candidate_id']}.png",dpi=130)


class ComparisonView:
    """One candidate switcher with a fixed world-to-render transform and scale."""
    def __init__(self, report, *, candidate_ids=None, color_mode="part", surface_mode="mid_surface",
                 show_plane=True, show_cut_boundary=True, width=950, height=650):
        import ipywidgets as widgets
        self.report = _json(report) if isinstance(report,(str,Path)) else report
        self.rows={r["candidate_id"]:r for r in self.report["candidates"] if candidate_ids is None or r["candidate_id"] in candidate_ids}
        if not self.rows:
            raise ValueError("No candidate records selected")
        self.closed=False;self.current=None;self.scenes={};self.selected_id=None;self._changing=False
        self._show_plane=show_plane;self._show_boundary=show_cut_boundary;self._width=width;self._height=height
        self._color_mode=color_mode;self._surface_mode=surface_mode;self._aux=[]
        self.common_bounds=self.report.get("common_bounds")
        if self.common_bounds is not None:
            low,high=np.asarray(self.common_bounds[0]),np.asarray(self.common_bounds[1]);center=(low+high)/2
            extent=float((high-low).max())
            self.render_transform={"scale":4./extent if extent>0 else 1.,"translation":(-4./extent*center).tolist() if extent>0 else [0.,0.,0.]}
        else:self.render_transform={"scale":1.,"translation":[0.,0.,0.]}
        self._camera=([0.,0.,9.],[0.,1.,0.],[0.,0.,0.])
        self.candidate_control=widgets.Dropdown(description="候補",options=[(r["label"],cid) for cid,r in self.rows.items()])
        self.group_control=widgets.Dropdown(description="group",options=[("全group","")]+[(g[:10],g) for g in sorted({r["comparison_group"] for r in self.rows.values()})])
        self.k_control=widgets.Dropdown(description="K",options=[("すべて",0)]+[(str(k),k) for k in sorted({r["K"] for r in self.rows.values()})])
        self.state_control=widgets.Dropdown(description="状態",options=[("すべて",""),("観測順位対象","observed"),("収束確認済み","verified"),("順位対象外","excluded")])
        self.plane_control=widgets.Checkbox(description="候補平面",value=bool(show_plane),indent=False)
        self.boundary_control=widgets.Checkbox(description="cut境界",value=bool(show_cut_boundary),indent=False)
        self.table=widgets.HTML(layout=widgets.Layout(width="100%", min_width="0"))
        self.message=widgets.HTML(layout=widgets.Layout(width="100%", min_width="0"))
        self.body=widgets.VBox(layout=widgets.Layout(width="100%", min_width="0"))
        self.widget=widgets.VBox([widgets.HTML("<b>Cut候補の保存結果比較</b> — 逆設計・再平衡は実行しません。候補間で共通camera／描画scale／色尺度を保持します。"),
             widgets.Box([self.group_control,self.k_control,self.state_control],layout=widgets.Layout(display="flex",flex_flow="row wrap")),
             self.table,self.candidate_control,
             widgets.Box([self.plane_control,self.boundary_control],layout=widgets.Layout(display="flex",flex_flow="row wrap",width="100%")),
             self.message,self.body], layout=widgets.Layout(width="100%",min_width="0",max_width="100%"))
        self.widget.add_class("inflatables-cut-comparison")
        self.widget.children = (widgets.HTML("<style>.jp-OutputArea-output:has(>.inflatables-cut-comparison),.output_subarea:has(>.inflatables-cut-comparison){min-width:0 !important;flex:1 1 0% !important;}.inflatables-cut-comparison .widget-box{min-width:0;max-width:100%;}"
            ".inflatables-cut-comparison .widget-html{min-width:0;max-width:100%;}"
            ".inflatables-cut-comparison .widget-html-content{min-width:0;max-width:100%;overflow-wrap:break-word;overflow-x:auto;}"
            ".inflatables-cut-comparison table{white-space:nowrap;}.inflatables-cut-comparison select{max-width:100%;}</style>"),) + self.widget.children
        self._callbacks=[]
        def observe(control,fn):
            control.observe(fn,names="value");self._callbacks.append((control,fn))
        observe(self.candidate_control,lambda change:self.select_candidate(change["new"]) if change["new"] else None)
        for control in (self.group_control,self.k_control,self.state_control):observe(control,lambda change:self._filter())
        observe(self.plane_control,lambda change:self._set_aux_visibility())
        observe(self.boundary_control,lambda change:self._set_aux_visibility())
        self._filter();self.select_candidate(self.candidate_control.value)

    def _filter(self):
        selected=[]
        for cid,row in self.rows.items():
            if self.group_control.value and row["comparison_group"]!=self.group_control.value:continue
            if self.k_control.value and row["K"]!=self.k_control.value:continue
            state=self.state_control.value
            if state=="observed" and not row["observed_eligible"]:continue
            if state=="verified" and not row["verified_eligible"]:continue
            if state=="excluded" and row["observed_eligible"]:continue
            selected.append((row["label"],cid))
        self.candidate_control.options=selected
        self.table.value=("<div style='overflow:auto'><table><tr><th>候補</th><th>K</th><th>被覆</th><th>正規化RMS</th><th>観測順位</th><th>確認順位</th><th>quality / 理由</th></tr>"+
            "".join("<tr>"+"".join("<td style='padding:5px'>"+html.escape(format(x, ".6g") if isinstance(x, float) else str(x))+"</td>" for x in
                (r["label"],r["K"],r["coverage_input"],r["normalized_rms"],r["observed_rank"],r["verified_rank"],r["optimization_quality"]+"; "+", ".join(r["reasons"])))+"</tr>" for cid,r in self.rows.items() if cid in [x[1] for x in selected])+"</table></div>")
        if not selected:
            self.message.value="このfilterに一致する候補はありません。全件の診断はレポートに保持されています。"
            if self.current:self.current.close();self.current=None
            self.body.children=()

    def _set_aux_visibility(self):
        for kind,view in self._aux:
            view.meshes.visible=self.plane_control.value if kind=="plane" else self.boundary_control.value

    def select_candidate(self,candidate_id):
        if self.closed:raise RuntimeError("Comparison viewer is closed")
        if candidate_id not in self.rows:raise KeyError(candidate_id)
        if self.current is not None:
            self._camera=self.current.viewer.getCameraParams()
            self._surface_mode=self.current.surface_mode;self._color_mode=self.current.color_mode
            self.current.close();self.current=None
        self._aux=[];self.selected_id=candidate_id;row=self.rows[candidate_id]
        if self.candidate_control.value!=candidate_id:
            self.candidate_control.value=candidate_id
            return
        try:
            import inverse_design_batch_visualization as batch_vis
            if candidate_id not in self.scenes:
                scene=batch_vis.prepare_scene_data(batch_vis.load_saved_run(row["view_dir"]),original_mesh=row.get("original_mesh"),coordinates="design",target_kind="S_input")
                batch_vis.compute_display_distances(scene,sample_count=self.report["evaluation_spec"]["sample_count"],seed=self.report["evaluation_spec"]["seed"],vmin=0.,vmax=self.report["shared_vmax"])
                self.scenes[candidate_id]=scene
            scene=self.scenes[candidate_id]
            try:
                controller=batch_vis.build_integrated_viewer(scene,surface_mode=self._surface_mode,color_mode=self._color_mode,
                       vmin=0.,vmax=self.report["shared_vmax"],width=self._width,height=self._height)
            except ValueError:
                self._surface_mode="mid_surface";self._color_mode="part"
                controller=batch_vis.build_integrated_viewer(scene,vmin=0.,vmax=self.report["shared_vmax"],width=self._width,height=self._height)
            self.current=controller
            scale=self.render_transform["scale"];translation=self.render_transform["translation"]
            controller.viewer.transformModel(translation,scale,[0,0,0,1])
            controller.render_transform={"scale":[scale,scale,scale],"translation":translation,"applies_to":"all comparison candidates in saved design coordinates"}
            scene["render_transform"]=controller.render_transform
            controller.viewer.setCameraParams(self._camera)
            def reset():
                self._camera=([0.,0.,9.],[0.,1.,0.],[0.,0.,0.]);controller.viewer.setCameraParams(self._camera);controller._record_state()
            controller.reset_camera=reset
            self._add_aux(row,controller)
            self.body.children=(controller.widget,)
            self.message.value=html.escape(f"{row['label']}: quality={row['optimization_quality']}; observed rank={row['observed_rank']}; verified rank={row['verified_rank']}; "+", ".join(row["reasons"]))
        except (OSError,ValueError,TypeError,KeyError) as error:
            self.body.children=()
            self.message.value=html.escape(f"{row['label']}: 保存形状を表示できません: {error}; "+", ".join(row["reasons"]))

    def _add_aux(self,row,controller):
        from tri_mesh_viewer import TriMeshViewer,LineMeshViewer,RawMesh
        import pythreejs
        plane=_plane_geometry(row,self.common_bounds)
        if plane is not None:
            vertex,faces=plane
            normal=np.cross(vertex[1]-vertex[0],vertex[2]-vertex[0]);normal/=np.linalg.norm(normal)
            view=TriMeshViewer(RawMesh(vertex,faces,normals=np.tile(normal,(len(vertex),1))),superView=controller.viewer)
            view.currMesh.material=pythreejs.MeshLambertMaterial(color="#9467bd",side="DoubleSide",opacity=.12,transparent=True,depthWrite=False)
            view.meshes.position=[0.,0.,0.];view.meshes.scale=[1.,1.,1.];self._aux.append(("plane",view))
        lines=_cut_lines(row)
        if lines is not None:
            vertex,edges=lines;view=LineMeshViewer(RawMesh(vertex,edges,omitNormals=True),superView=controller.viewer)
            view.currMesh.material.color="#cc3333";view.meshes.position=[0.,0.,0.];view.meshes.scale=[1.,1.,1.];self._aux.append(("boundary",view))
        self._set_aux_visibility()

    def close(self):
        if self.closed:return
        self.closed=True
        if self.current:self.current.close();self.current=None
        for control,callback in self._callbacks:control.unobserve(callback,names="value")
        for control in (self.candidate_control,self.group_control,self.k_control,self.state_control,self.plane_control,self.boundary_control,self.table,self.message,self.body,self.widget):control.close()
        self._callbacks.clear();self._aux.clear()


def build_comparison_view(report, **options):
    """Build one saved-only candidate switcher with globally fixed view conditions."""
    return ComparisonView(report,**options)

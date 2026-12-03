"""Read and validate saved batch geometry without restoring native solver state.

Only the standard library and NumPy are imported here. All paths are tied to one
explicit summary; no filesystem search selects another run or a missing part.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


SURFACE_MODES = ("mid_surface", "both", "upper", "lower")
TARGET_KINDS = ("S_design", "S_input")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_content_hash(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        digest.update(str(a.dtype).encode())
        digest.update(str(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def _diagnostic(owner, code, message, level="warning"):
    item = {"code": code, "level": level, "message": str(message)}
    owner.setdefault("diagnostics", []).append(item)
    return item


def _json(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def _optional_json(part, key, filename):
    path = part["source_dir"] / filename
    if not path.is_file():
        return {}
    part["paths"][key] = path
    try:
        value = _json(path)
        part["hashes"][key] = file_sha256(path)
        return value
    except (OSError, ValueError, TypeError) as error:
        _diagnostic(part, "invalid_json", f"{filename}: {error}")
        return {}


def _mappings(value):
    if value is None:
        return []
    pairs = list(value.items()) if isinstance(value, dict) else list(value)
    if any(not isinstance(p, (list, tuple)) or len(p) != 2 for p in pairs):
        raise ValueError("path_replacements must be a mapping or pairs of old and new prefixes")
    return sorted([(Path(a).expanduser(), Path(b).expanduser()) for a, b in pairs],
                  key=lambda pair: len(str(pair[0])), reverse=True)


def _replace_path(path, mappings):
    for old, new in mappings:
        try:
            return new / path.relative_to(old)
        except ValueError:
            continue
    return path


def _inside(path, root):
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def validate_surface(vertices, faces, *, name="surface"):
    """Reject invalid geometry without changing its indices or removing faces."""
    v = np.asarray(vertices)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1:] != (3,) or len(v) < 3 or v.dtype.kind not in "fiu":
        raise ValueError(f"{name}: finite numeric vertices of shape (N,3), N>=3 required")
    if not np.isfinite(v).all():
        raise ValueError(f"{name}: nonfinite vertex coordinates")
    if f.ndim != 2 or f.shape[1:] != (3,) or len(f) < 1 or f.dtype.kind not in "iu":
        raise ValueError(f"{name}: nonempty integer triangle faces of shape (M,3) required")
    if np.any(f < 0) or np.any(f >= len(v)):
        raise ValueError(f"{name}: triangle connectivity index out of bounds")
    v, f = np.array(v, dtype=float, copy=True), np.array(f, dtype=np.int64, copy=True)
    t = v[f]
    with np.errstate(over="ignore", invalid="ignore"):
        edges = t[:, 1:] - t[:, :1]
        scales = np.max(np.abs(edges), axis=(1, 2))
        safe_scales = np.where(scales > 0, scales, 1)
        normal = np.cross(edges[:, 0] / safe_scales[:, None], edges[:, 1] / safe_scales[:, None])
        length = np.linalg.norm(normal, axis=1)
        areas = (length * safe_scales) * (0.5 * safe_scales)
    bad = (~np.isfinite(areas)) | (areas <= 0) | (~np.isfinite(scales)) | (length <= 64*np.finfo(float).eps)
    if np.any(bad):
        ids = np.flatnonzero(bad)[:12].tolist()
        raise ValueError(f"{name}: degenerate or unrepresentable triangle area at faces {ids}; no faces removed")
    try:
        area = math.fsum(float(a) for a in areas)
    except OverflowError as error:
        raise ValueError(f"{name}: total surface area exceeds floating-point range") from error
    if not math.isfinite(area) or area <= 0:
        raise ValueError(f"{name}: finite positive total surface area required")
    return v, f, {"vertex_count": len(v), "face_count": len(f), "area": area,
                  "self_intersection_checked": False, "degenerate_faces_removed": False}


def _load_surface(path, name):
    with np.load(path, allow_pickle=False) as archive:
        if "vertices" not in archive.files or "faces" not in archive.files:
            raise ValueError(f"{name}: vertices/faces arrays are missing")
        return validate_surface(archive["vertices"], archive["faces"], name=name)


def _directory_for_record(run_dir, summary, record, mappings):
    raw = record.get("output_dir")
    if not isinstance(raw, str) or not raw:
        return None, "summary result has no output_dir"
    original = Path(raw).expanduser()
    candidates = []
    mapped = _replace_path(original, mappings)
    if not mapped.is_absolute():
        mapped = run_dir / mapped
    candidates.append((mapped, "saved_or_explicitly_replaced"))
    saved_run = summary.get("run_dir")
    if saved_run:
        try:
            relative = original.relative_to(Path(saved_run).expanduser())
            candidates.insert(0, (run_dir / relative, "run_relative_relocation"))
        except ValueError:
            pass
    # A recorded directory basename is a relocation hint, never a part ID or row.
    candidates.append((run_dir / original.name, "same_run_basename_relocation"))
    visited = set()
    for candidate, resolution in candidates:
        candidate = candidate.resolve()
        if candidate in visited or not _inside(candidate, run_dir) or not candidate.is_dir():
            continue
        visited.add(candidate)
        identities = []
        for filename in ("input_info.json", "status.json"):
            path = candidate / filename
            if path.is_file():
                try:
                    identity = _json(path).get("part_id")
                    if identity is not None:
                        identities.append(identity)
                except (OSError, ValueError):
                    continue
        if not identities or any(identity != record["part_id"] for identity in identities):
            continue
        return candidate, resolution
    return None, "No same-run directory with matching saved part_id; no other run searched"


def _final_evidence(part):
    pipeline = part["pipeline_result"]
    status = part["status"]
    # Native manifest is written after final surface + diagnostics + state save.
    if pipeline.get("final_surface_path") and ("final_fitting_weight" in pipeline or
            "final_equilibrium" in pipeline.get("convergence", {})):
        return "confirmed", "pipeline_result.json: post-equilibrium numerical checkpoint"
    stages = status.get("stages", [])
    final_stage = any(s.get("stage") == "final_reequilibration_result" and isinstance(s.get("solver"), dict)
                      for s in stages if isinstance(s, dict))
    final_diagnostics = any(s.get("stage") == "final_diagnostics" and isinstance(s.get("diagnostics"), dict)
                            for s in stages if isinstance(s, dict))
    if final_stage and final_diagnostics:
        return "confirmed", "status.json: final_reequilibration_result and final_diagnostics"
    if isinstance(status.get("convergence", {}).get("final_equilibrium"), dict) and \
            status.get("final_surface_path") and status.get("final_fitting_weight") is not None:
        return "confirmed", "status.json: final equilibrium report, saved surface and fitting weight"
    return "unknown", "No saved post-equilibrium checkpoint evidence; geometry may be displayed, aggregate excluded"


def _saved_part(record):
    return {"part_id": record["part_id"], "record": copy.deepcopy(record), "valid": False,
            "source_dir": None, "directory": None, "paths": {}, "hashes": {}, "diagnostics": [],
            "vertices": None, "faces": None, "upper_vertices": None, "lower_vertices": None,
            "input_info": {}, "status": {}, "pipeline_result": {}, "saved_metrics": {},
            "saved_input_metrics": {}, "metrics": {}, "final_stage": "unknown",
            "aggregate_eligible": False, "reason": ""}


def _load_saved_part_geometry(part):
    final_path = part["paths"].get("final_surface")
    if final_path is None:
        part["reason"] = "final_surface.npz missing; optimizer pickle is not loaded or used as a fallback"
        _diagnostic(part, "missing_final_surface", part["reason"], "error")
        return False
    try:
        with np.load(final_path, allow_pickle=False) as archive:
            if "vertices" not in archive.files or "faces" not in archive.files:
                raise ValueError(f"{part['part_id']} final_surface: vertices/faces arrays are missing")
            v, f, validation = validate_surface(archive["vertices"], archive["faces"],
                                                name=f"{part['part_id']} final_surface")
            part["available_arrays"] = list(archive.files)
        part.update(vertices=v, faces=f, validation=validation, valid=True,
                    geometry_hash=array_content_hash(v, f))
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as error:
        part["reason"] = str(error)
        _diagnostic(part, "invalid_final_surface", error, "error")
        return False
    return True


def load_saved_run(run_dir, *, path_replacements=None):
    """Read exactly one explicit summary's results; retain missing/invalid entries."""
    run_dir = Path(run_dir).expanduser().resolve()
    summary = _json(run_dir / "summary.json")
    if summary.get("schema_version") != 1 or not isinstance(summary.get("results"), list):
        raise ValueError("summary.json must use schema_version=1 and contain results")
    mappings = _mappings(path_replacements)
    config = _json(run_dir / "config.json")
    records = summary["results"]
    ids = [r.get("part_id") if isinstance(r, dict) else None for r in records]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Every summary result must have a distinct nonempty part_id")
    saved = {"run_dir": run_dir, "summary": summary, "config": config, "expected_ids": ids.copy(),
             "result_ids": ids.copy(), "parts": [], "diagnostics": [],
             "path_replacements": [(str(a), str(b)) for a, b in mappings],
             "hashes": {"summary": file_sha256(run_dir / "summary.json"),
                        "config": file_sha256(run_dir / "config.json")}}
    if summary.get("part_count") != len(records):
        _diagnostic(saved, "part_count_mismatch", f"part_count={summary.get('part_count')}, result records={len(records)}; missing IDs cannot be guessed")
    for record in records:
        part = _saved_part(record)
        saved["parts"].append(part)
        directory, resolution = _directory_for_record(run_dir, summary, record, mappings)
        if directory is None:
            part["reason"] = resolution
            _diagnostic(part, "missing_part_directory", resolution, "error")
            continue
        part.update(source_dir=directory, directory=directory, path_resolution=resolution)
        for key, filename in (("input_info", "input_info.json"), ("status", "status.json"),
                              ("pipeline_result", "pipeline_result.json"), ("saved_metrics", "metrics.json"),
                              ("saved_input_metrics", "metrics_input_target.json")):
            part[key] = _optional_json(part, key, filename)
        part["metrics"] = copy.deepcopy(part["saved_metrics"])
        if not part["input_info"]:
            part["reason"] = "Missing or unreadable input_info.json; shared coordinates cannot be verified"
            _diagnostic(part, "missing_input_info", part["reason"], "error")
            continue
        for key, filename in (("final_surface", "final_surface.npz"), ("design_target", "design_target.npz"),
                              ("input_target", "input_target.npz")):
            path = directory / filename
            if path.is_file():
                part["paths"][key] = path
                try:
                    part["hashes"][key] = file_sha256(path)
                except OSError as error:
                    _diagnostic(part, "unreadable_geometry_file", f"{path}: {error}", "error")
        if not _load_saved_part_geometry(part):
            continue
        part["final_stage"], part["final_evidence"] = _final_evidence(part)
        if part["final_stage"] != "confirmed":
            _diagnostic(part, "unknown_final_stage", part["final_evidence"])
        if record.get("status") == "failed" or record.get("interrupted_stage"):
            _diagnostic(part, "postprocessing_or_worker_failure", f"Saved shape retained; status={record.get('status')}, interrupted_stage={record.get('interrupted_stage')}")
        part["aggregate_eligible"] = part["final_stage"] == "confirmed"
    saved["loadable_ids"] = [p["part_id"] for p in saved["parts"] if p["valid"]]
    return saved


def _verified_payload(path, digest, *, expected_path=None):
    if not path or not digest:
        raise ValueError("File path or SHA-256 missing from the committed report")
    path = Path(path)
    if not path.is_absolute() or path.resolve() != path or (expected_path is not None and path != expected_path):
        raise ValueError(f"Path differs from the fixed report reference: {path}")
    if file_sha256(path) != digest:
        raise ValueError(f"File SHA-256 differs from the committed report: {path}")
    return path


def load_saved_references(row, *, report_dir, input_manifest):
    """Read the explicitly adopted parts of one committed comparison row."""
    from cut_configuration_cache import validate_artifact

    ids = row["expected_ids"]
    references = row["part_references"]
    by_id = {ref["part_id"]: ref for ref in references}
    if len(ids) != len(set(ids)) or len(by_id) != len(references) or not set(by_id).issubset(ids):
        raise ValueError("Committed comparison row has inconsistent part IDs")
    compared = {entry["part_id"]: entry for entry in row["parts"]}
    transform = _transform(input_manifest["common_transform"])
    signature = _transform_signature(transform)
    saved = {"run_dir": Path(report_dir), "config": {"original_mesh": input_manifest["original_mesh"]},
             "expected_ids": list(ids), "result_ids": list(by_id), "parts": [],
             "diagnostics": [], "path_replacements": [], "hashes": {}}
    for pid in ids:
        entry = compared.get(pid, {})
        part = _saved_part({**entry.get("record", {}), "part_id": pid})
        saved["parts"].append(part)
        ref = by_id.get(pid) or {}
        try:
            if not ref.get("source_dir"):
                raise ValueError("Missing adopted source directory in the committed report")
            source = Path(ref["source_dir"])
            if source.resolve() != source:
                raise ValueError(f"Adopted source directory moved or resolves elsewhere: {source}")
            if ref.get("artifact_dir"):
                if Path(ref["artifact_dir"]) != source or not ref.get("design_key"):
                    raise ValueError("Adopted source path or key does not match the Design artifact")
                verified = validate_artifact(source, layer="design", key=ref["design_key"], validate_npz=False)
                if not verified["valid"]:
                    raise ValueError("Invalid adopted Design artifact: " + "; ".join(verified["reasons"]))
                metadata = verified["manifest"]["metadata"]
                if (metadata.get("part_id") != pid or metadata.get("candidate_id") != row["candidate_id"]
                        or metadata.get("attempt_id") != ref.get("attempt_id")):
                    raise ValueError("Design artifact candidate, part or attempt ID differs from the report")
                if ref.get("artifact_manifest_sha256"):
                    _verified_payload(source / "artifact_manifest.json", ref["artifact_manifest_sha256"])
            elif ref.get("design_key"):
                raise ValueError("Adopted Design artifact directory is missing")
            info_path = _verified_payload(ref.get("input_info_path"), ref.get("input_info_sha256"),
                                          expected_path=source / "input_info.json")
            info = _json(info_path)
            if info.get("part_id") != pid:
                raise ValueError("Saved input info part ID differs from the report")
            if _transform_signature(_transform(info.get("common_transform"))) != signature:
                raise ValueError("Saved part transform, units or normalization source differ from the report")
            final_path = _verified_payload(ref.get("shape_path"), ref.get("shape_sha256"),
                                           expected_path=source / "final_surface.npz")
            part.update(source_dir=source, directory=source, path_resolution="committed comparison report",
                        input_info=info)
            part["paths"].update(final_surface=final_path, input_info=info_path)
            part["hashes"].update(final_surface=ref["shape_sha256"], input_info=ref["input_info_sha256"])
        except (OSError, ValueError, TypeError) as error:
            part["reason"] = str(error)
            _diagnostic(part, "invalid_saved_reference", error, "error")
            continue
        if not _load_saved_part_geometry(part):
            continue
        try:
            target_path = _verified_payload(ref.get("reference_target_path"), ref.get("reference_target_sha256"))
            part["paths"]["input_target"] = target_path
            part["hashes"]["input_target"] = ref["reference_target_sha256"]
        except (OSError, ValueError, TypeError) as error:
            _diagnostic(part, "invalid_saved_target_reference", error, "error")
        part["final_stage"] = "confirmed" if entry.get("geometry") == "final_valid" else "unknown"
        part["final_evidence"] = entry.get("final_stage_evidence")
        part["aggregate_eligible"] = entry.get("evaluation") == "valid" and pid in row.get("evaluated_ids", [])
        if part["aggregate_eligible"] and part["paths"].get("input_target"):
            part["saved_input_metrics"] = copy.deepcopy(entry.get("metrics"))
            part["metrics_source"] = "committed comparison report"
    saved["loadable_ids"] = [p["part_id"] for p in saved["parts"] if p["valid"]]
    return saved


def _transform(raw):
    if not isinstance(raw, dict):
        raise ValueError("saved common_transform is missing")
    scale, translation = raw.get("scale"), np.asarray(raw.get("translation"), dtype=float)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("saved common_transform.scale must be finite and positive")
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("saved common_transform.translation must contain three finite values")
    for key in ("input_unit", "distance_unit"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise ValueError(f"saved common_transform.{key} must be declared")
    if any(key in raw for key in ("rotation", "matrix", "affine_matrix")):
        raise ValueError("unsupported saved transform includes rotation/matrix beyond scalar scale and translation")
    return copy.deepcopy(raw)


def _transform_signature(transform):
    source = transform.get("normalization_source") or {}
    identity = source.get("sha256") or source.get("path")
    return (float(transform["scale"]), tuple(float(x) for x in transform["translation"]),
            transform["input_unit"], transform["distance_unit"], identity)


def _original_path(saved, explicit):
    raw = explicit if explicit is not None else saved["config"].get("original_mesh")
    if not raw:
        return None
    p = _replace_path(Path(raw).expanduser(), _mappings(saved["path_replacements"]))
    if not p.is_absolute():
        # Saved config path contract uses its remembered configuration base.
        base = saved["config"].get("_base_dir")
        p = (Path(base) if base else saved["run_dir"]) / p
    return p.resolve()


def prepare_scene_data(saved_run, *, original_mesh=None, original_mesh_sha256=None, coordinates="design",
                       surface_mode="mid_surface", target_kind="S_design"):
    """Validate shared coordinates and overlay the original target exactly once."""
    if coordinates not in ("design", "input"):
        raise ValueError("coordinates must be 'design' or 'input'")
    if surface_mode not in SURFACE_MODES + ("membranes",):
        raise ValueError(f"surface_mode must be one of {SURFACE_MODES}")
    if target_kind not in TARGET_KINDS:
        raise ValueError(f"target_kind must be one of {TARGET_KINDS}")
    # Do not mutate reader output when preparing another coordinate/mode view.
    scene = {"saved_run": saved_run, "run_dir": saved_run["run_dir"], "config": copy.deepcopy(saved_run["config"]),
             "expected_ids": saved_run["expected_ids"].copy(), "parts": copy.deepcopy(saved_run["parts"]),
             "diagnostics": copy.deepcopy(saved_run["diagnostics"]), "original_target": None,
             "coordinates": coordinates, "surface_mode": "both" if surface_mode == "membranes" else surface_mode,
             "target_kind": target_kind, "cache": {}, "path_replacements": saved_run["path_replacements"],
             "source_hashes": saved_run["hashes"].copy()}
    grouped = {}
    for part in scene["parts"]:
        if not part["valid"]:
            continue
        try:
            transform = _transform(part["input_info"].get("common_transform"))
            part["transform"] = transform
            grouped.setdefault(_transform_signature(transform), []).append(part)
        except (ValueError, TypeError) as error:
            part.update(valid=False, aggregate_eligible=False, reason=str(error))
            _diagnostic(part, "invalid_common_transform", error, "error")
    if not grouped:
        raise ValueError("No readable surface has a verified common transform: " + "; ".join(f"{p['part_id']}: {p['reason']}" for p in scene["parts"]))
    counts = sorted((len(v) for v in grouped.values()), reverse=True)
    if len(counts) > 1 and counts[0] == counts[1]:
        raise ValueError("Conflicting saved common transforms/units/reference sources; refusing an arbitrary shared scene")
    canonical_key = max(grouped, key=lambda key: len(grouped[key]))
    accepted = grouped[canonical_key]
    transform = copy.deepcopy(accepted[0]["transform"])
    for key, group in grouped.items():
        if key != canonical_key:
            for part in group:
                part.update(valid=False, aggregate_eligible=False, reason="saved transform/unit/reference conflicts with the common scene")
                _diagnostic(part, "inconsistent_common_transform", part["reason"], "error")
    scale = float(transform["scale"])
    translation = np.asarray(transform["translation"], dtype=float)
    distance_scale = 1. if coordinates == "design" else 1./scale
    area_scale = distance_scale * distance_scale
    if not math.isfinite(distance_scale) or not math.isfinite(area_scale) or area_scale <= 0:
        raise ValueError("Input-coordinate distance/area scale cannot be represented as finite positive numbers")
    scene.update(common_transform=transform, distance_scale=distance_scale,
                 area_scale=area_scale,
                 unit=transform["distance_unit"] if coordinates == "design" else transform["input_unit"])
    for part in scene["parts"]:
        if not part["valid"]:
            continue
        part.update(saved_vertices=part["vertices"].copy(), saved_faces=part["faces"].copy(),
                    saved_unit=transform["distance_unit"], unit=scene["unit"], coordinates=coordinates,
                    distance_scale=scene["distance_scale"], area_scale=scene["area_scale"], target_kind=target_kind,
                    design_target=None, input_target=None, upper_vertices=None, lower_vertices=None)
        if coordinates == "input":
            with np.errstate(over="ignore", invalid="ignore"):
                part["vertices"] = (part["vertices"] - translation) / scale
            if not np.isfinite(part["vertices"]).all():
                part.update(valid=False, aggregate_eligible=False, reason="inverse transform gives nonfinite coordinates")
                _diagnostic(part, "unrepresentable_coordinates", part["reason"], "error")
                continue
        for key in ("design_target", "input_target"):
            path = part["paths"].get(key)
            if path is None:
                _diagnostic(part, "missing_" + key, f"{key}.npz unavailable; corresponding target cannot be evaluated")
                continue
            try:
                v, f, validation = _load_surface(path, f"{part['part_id']} {key}")
                part[key + "_saved_area"] = validation["area"]
                if coordinates == "input":
                    v = (v - translation) / scale
                    if not np.isfinite(v).all():
                        raise ValueError("inverse transform gives nonfinite target coordinates")
                part[key] = (v, f)
            except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as error:
                _diagnostic(part, "invalid_" + key, str(error), "error")
        part["target"] = part["design_target" if target_kind == "S_design" else "input_target"]
        if target_kind == "S_input":
            part["saved_metrics"] = copy.deepcopy(part["saved_input_metrics"])
            part["metrics"] = copy.deepcopy(part["saved_metrics"])
        if part["target"] is None:
            part["aggregate_eligible"] = False
        part["geometry_hash"] = array_content_hash(part["vertices"], part["faces"])
        if scene["surface_mode"] != "mid_surface":
            try:
                surface_arrays(part, scene["surface_mode"])
            except ValueError as error:
                _diagnostic(part, "unavailable_surface_mode", str(error), "error")
    try:
        path = _original_path(saved_run, original_mesh)
    except (OSError, TypeError, ValueError) as error:
        path = None
        _diagnostic(scene, "invalid_original_path", str(error), "error")
    if path is None or not path.is_file():
        _diagnostic(scene, "missing_original_target", "Unsplit original target unavailable; provide original_mesh or path_replacements. Parts remain displayed; overlay not verified.")
    else:
        expected_hash = original_mesh_sha256 or (transform.get("normalization_source") or {}).get("sha256")
        try:
            actual_hash = file_sha256(path)
        except OSError as error:
            actual_hash = None
            _diagnostic(scene, "unreadable_original_target", str(error), "error")
        if actual_hash is None:
            pass
        elif expected_hash and actual_hash != expected_hash:
            _diagnostic(scene, "original_target_hash_mismatch", f"Original target {path} differs from saved normalization source; overlay refused", "error")
        else:
            try:
                from inverse_design_batch_inputs import read_msh22
                mesh = read_msh22(path)
                v, f, validation = validate_surface(mesh.vertices, mesh.faces, name="original target")
                if coordinates == "design":
                    v = scale*v + translation
                    if not np.isfinite(v).all():
                        raise ValueError("common transform gives nonfinite original target coordinates")
                scene["original_target"] = {"vertices": v, "faces": f, "path": path, "hash": actual_hash,
                                             "kind": "S_original", "verified": bool(expected_hash),
                                             "identity_status": "sha256_verified" if expected_hash else "explicit_path_without_saved_hash",
                                             "validation": validation}
                if not expected_hash:
                    _diagnostic(scene, "unverified_original_identity", "Original target uses explicit/configured path, but no saved sha256 is available")
            except (OSError, ValueError, TypeError) as error:
                _diagnostic(scene, "invalid_original_target", str(error), "error")
    scene["loadable_ids"] = [p["part_id"] for p in scene["parts"] if p["valid"]]
    if not scene["loadable_ids"]:
        raise ValueError("No usable saved surface in this coordinate system; see input and transform diagnostics")
    scene["missing_ids"] = [p["part_id"] for p in scene["parts"] if not p["valid"]]
    scene["unknown_stage_ids"] = [p["part_id"] for p in scene["parts"] if p["valid"] and p["final_stage"] != "confirmed"]
    scene["aggregate_scope"] = "all confirmed saved parts of this explicit run, independent of visibility"
    return scene


def surface_arrays(part, mode="mid_surface"):
    """Return rendering-only surfaces; load paired membrane arrays on demand."""
    if not part.get("valid"):
        raise ValueError(f"{part['part_id']}: {part.get('reason', 'surface unavailable')}")
    if mode == "mid_surface":
        return [("mid_surface", part["vertices"], part["faces"])]
    mode = "both" if mode == "membranes" else mode
    if mode not in ("both", "upper", "lower"):
        raise ValueError(f"Unknown surface mode: {mode}")
    if part.get("upper_vertices") is None:
        try:
            saved_hash = part.get("hashes", {}).get("final_surface")
            if saved_hash and file_sha256(part["paths"]["final_surface"]) != saved_hash:
                raise ValueError("final_surface.npz changed since this scene was loaded; reload the explicit run before reading membranes")
            with np.load(part["paths"]["final_surface"], allow_pickle=False) as saved:
                if "upper_vertices" not in saved.files or "lower_vertices" not in saved.files:
                    raise ValueError("saved corresponding upper/lower membrane arrays unavailable")
                upper = np.array(saved["upper_vertices"], dtype=float, copy=True)
                lower = np.array(saved["lower_vertices"], dtype=float, copy=True)
                mid = part.get("saved_vertices", part["vertices"])
                if upper.shape != mid.shape or lower.shape != mid.shape:
                    raise ValueError("upper/lower membrane shape differs from saved midpoint surface")
                if not np.isfinite(upper).all() or not np.isfinite(lower).all():
                    raise ValueError("upper/lower membrane coordinates are not finite")
                extent = max(float(np.ptp(mid, axis=0).max()), 1.)
                if not np.allclose(mid, (upper+lower)/2, rtol=1e-10, atol=extent*1e-10):
                    raise ValueError("saved midpoint surface disagrees with (upper+lower)/2")
                fused = None
                if "fused_vertices" in saved.files:
                    fused = np.array(saved["fused_vertices"], copy=True)
                    if fused.shape != (len(mid),) or fused.dtype.kind != "b":
                        raise ValueError("fused_vertices must be a boolean mask with one value per vertex")
                    if not np.allclose(upper[fused], lower[fused], rtol=1e-10, atol=extent*1e-10):
                        raise ValueError("saved fused vertices do not coincide across sheet sides")
            validate_surface(upper, part["faces"], name="upper membrane")
            validate_surface(lower, part["faces"], name="lower membrane")
            duplicate = np.zeros(len(part["faces"]), dtype=bool)
            if fused is not None:
                coincident = np.all(upper == lower, axis=1)
                duplicate = np.all((fused & coincident)[part["faces"]], axis=1)
            if part.get("coordinates") == "input":
                transform = part["transform"]
                upper = (upper - np.asarray(transform["translation"])) / transform["scale"]
                lower = (lower - np.asarray(transform["translation"])) / transform["scale"]
            part.update(upper_vertices=upper, lower_vertices=lower, fused_vertices=fused,
                        lower_duplicate_faces=duplicate,
                        membrane_validation={"correspondence": "saved paired arrays verified against midpoint", "midpoint_checked": True,
                            "fused_vertices_checked": fused is not None, "lower_face_order": "reversed rendering copy",
                            "render_lower_duplicate_triangles_omitted": int(np.count_nonzero(duplicate))})
        except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as error:
            _diagnostic(part, "invalid_membrane_arrays", str(error), "error")
            raise ValueError(f"{part['part_id']}: {error}") from error
    faces = part["faces"]
    reversed_faces = faces[:, [0, 2, 1]].copy()
    if mode == "upper":
        return [("upper", part["upper_vertices"], faces)]
    if mode == "lower":
        return [("lower", part["lower_vertices"], reversed_faces)]
    lower_faces = reversed_faces[~part["lower_duplicate_faces"]]
    result = [("upper", part["upper_vertices"], faces)]
    if len(lower_faces):
        result.append(("lower", part["lower_vertices"], lower_faces))
    return result

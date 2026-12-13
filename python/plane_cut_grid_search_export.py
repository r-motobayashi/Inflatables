"""Freeze fabrication provenance and export one committed grid candidate."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile

from cut_configuration_cache import _provenance_identity, file_sha256, fingerprint, json_safe, read_json, validate_artifact


REQUIRED_SVGS = (
    "design.opt.wall_boundaries.svg",
    "design.orig.wall_boundaries.svg",
    "design.mapped_wall_boundaries.svg",
)
OPTIONAL_SVGS = ("design.opt.holes.svg", "design.orig.holes.svg")
PAYLOAD_FILES = {
    "final_surface": "final_surface.npz",
    "input_target": "input_target.npz",
    "design_target": "design_target.npz",
    "input_info": "input_info.json",
    "status": "status.json",
    "pipeline_result": "pipeline_result.json",
}
SIDES = ("positive", "negative")


def _reason(part_id, code, message, *, file=None):
    result = {"part_id": part_id, "stage": "fabrication", "code": code, "message": message}
    if file is not None:
        result["file"] = file
    return result


def _relative(value):
    if not isinstance(value, str) or any(char in value for char in ("\\", ":")) or any(ord(char) < 32 for char in value):
        raise ValueError("Expected a safe relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"Unsafe relative path: {value!r}")
    return path


def _identifier(value):
    if len(_relative(value).parts) != 1:
        raise ValueError(f"Expected a single path component: {value!r}")
    return value


def _direct_path(value):
    """Require a canonical existing path without any symlink components."""
    path = Path(value)
    if not path.is_absolute() or path.resolve(strict=True) != path or path.is_symlink():
        raise ValueError(f"Path must be absolute and free of symbolic links: {path}")
    return path


def _regular_file(value):
    path = _direct_path(value)
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Expected a regular file: {path}")
    return path


def _read_record(path):
    record = read_json(path)
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON record: {path}")
    return record


def _record_path(value, *, base, old_run=None, run=None, source_relocation=None):
    """Resolve a recorded path relative to its owner or a relocated whole run."""
    raw = Path(value)
    if not raw.is_absolute():
        return base / _relative(value)
    if source_relocation is not None:
        recorded, copied = map(Path, source_relocation)
        if not raw.is_relative_to(recorded):
            raise ValueError(f"Saved artifact is outside the original BO run: {raw}")
        return copied / _relative(raw.relative_to(recorded).as_posix())
    if old_run is not None and run is not None and raw.is_relative_to(old_run):
        return run / raw.relative_to(old_run)
    return raw


def _external_source(run, pid):
    summary_file = _regular_file(run / "summary.json")
    summary = _read_record(summary_file)
    if not isinstance(summary.get("results"), list) or any(not isinstance(entry, dict) for entry in summary["results"]):
        raise ValueError("The recorded source run summary lacks a results list")
    records = [entry for entry in summary["results"] if entry.get("part_id") == pid]
    if len(records) != 1:
        raise ValueError("The recorded source run must contain exactly one result for this part ID")
    record = records[0]
    old_run = Path(summary["run_dir"]) if summary.get("run_dir") else None
    source = _direct_path(_record_path(record["output_dir"], base=run, old_run=old_run, run=run))
    if source.parent != run:
        raise ValueError("The recorded part directory is outside its source run")
    return source, record, old_run, summary_file


def _resolve_source(part, *, source_relocation=None):
    pid, cid = part["part_id"], part["candidate_id"]
    if not part["artifact_dir"]:
        run = _direct_path(part["external_run"])
        source, summary, old_run, summary_file = _external_source(run, pid)
        return source, run, summary, old_run, {"summary.json": file_sha256(summary_file)}, {}

    artifact = _direct_path(part["artifact_dir"])
    if artifact != Path(part["adopted_dir"]) or not part["design_key"]:
        raise ValueError("The compared part differs from the selected Design artifact")
    marker_file = _regular_file(artifact / "COMMITTED.json")
    manifest_file = _regular_file(artifact / "artifact_manifest.json")
    check = validate_artifact(artifact, layer="design", key=part["design_key"], validate_npz=False)
    if not check["valid"]:
        raise ValueError("Design artifact validation failed: " + ", ".join(check["reasons"]))
    manifest = check["manifest"]
    metadata = manifest["metadata"]
    if metadata.get("candidate_id") != cid or metadata.get("part_id") != pid:
        raise ValueError("The Design artifact identifies a different candidate or part")
    if part.get("geometry_hash") and metadata.get("geometry_hash") != part["geometry_hash"]:
        raise ValueError("The Design artifact geometry hash differs from the prepared part")
    attempt = _identifier(metadata["attempt_id"])
    if part["selection_attempt_id"] not in (None, attempt, "explicit_selection"):
        raise ValueError("The selection and Design artifact identify different attempts")
    part.update(attempt_id=attempt, artifact_provenance_hash=metadata.get("provenance_hash"),
                artifact_manifest_sha256=file_sha256(manifest_file),
                artifact_commit_sha256=file_sha256(marker_file))
    source_path = Path(metadata["source_dir"])
    if source_relocation is not None:
        source_path = _record_path(source_path, base=artifact, source_relocation=source_relocation)
    part.update(source_part_dir=str(source_path), source_run=str(source_path.parent))
    source = _direct_path(source_path)
    run = source.parent
    attempt_dir = run.parent.parent
    if run.parent.name != "batch_results" or attempt_dir.name != attempt or attempt_dir.parent.name != "design_attempts":
        raise ValueError("The committed source part is outside the recorded campaign attempt")
    if attempt_dir.parent.parent.name != cid:
        raise ValueError("The committed source attempt belongs to a different candidate")
    return source, run, None, None, {}, manifest["files"]


def _check_payloads(part, source, committed):
    """Compare source bytes with the exact artifacts used in the report."""
    hashes = {}
    compared = part["adopted_payload_hashes"]
    for key, name in PAYLOAD_FILES.items():
        expected = compared.get(key)
        if not expected:
            if key in ("final_surface", "input_target", "input_info", "status"):
                raise ValueError(f"The compared {name} lacks a saved hash")
            continue
        if committed and committed.get(name, {}).get("sha256") != expected:
            raise ValueError(f"The committed {name} differs from the comparison report")
        if not committed:
            adopted_path = Path(part["adopted_dir"]) / name
            if file_sha256(_regular_file(adopted_path)) != expected:
                raise ValueError(f"The adopted {name} differs from the comparison report")
        actual = file_sha256(_regular_file(source / name))
        if actual != expected:
            raise ValueError(f"The source {name} differs from the adopted payload")
        hashes[name] = actual
    return hashes


def _check_prepared_provenance(part, source_info):
    provenance = source_info.get("provenance") or {}
    if part.get("artifact_provenance_hash") != fingerprint(provenance):
        raise ValueError("The source provenance differs from the Design artifact metadata")
    path = _regular_file(part["prepared_input_info_path"])
    if file_sha256(path) != part["prepared_input_info_sha256"]:
        raise ValueError("The frozen prepared part input record changed")
    prepared = _read_record(path)
    if prepared.get("part_id") != part["part_id"]:
        raise ValueError("The prepared part input identifies a different part")
    expected = prepared["input_info"]["provenance"]
    if fingerprint(expected) != part["provenance_hash"]:
        raise ValueError("The frozen prepared input provenance differs from the parts manifest")
    if _provenance_identity(expected) != _provenance_identity(provenance):
        raise ValueError("The source provenance differs from the prepared part")
    if _provenance_identity(prepared["input_info"]["common_transform"]) != _provenance_identity(source_info["common_transform"]):
        raise ValueError("The source coordinates differ from the prepared part")


def _svg_bytes(path):
    path = _regular_file(path)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("SVG is not a regular file")
        content = stream.read()
    if not content:
        raise ValueError("SVG is empty")
    if b"<!ENTITY" in content:
        raise ValueError("Unexpected entity declaration in SVG")
    if ElementTree.fromstring(content).tag not in ("svg", "{http://www.w3.org/2000/svg}svg"):
        raise ValueError("The XML root is not an SVG element")
    return content


def _inspect_svg_files(part, directory, inventory):
    pid = part["part_id"]
    reasons = []
    if not isinstance(inventory, list) or not inventory:
        return {}, [_reason(pid, "inventory_unknown", "Completion record lacks a file inventory")]
    names = {}
    for name in inventory:
        try:
            path = _relative(name)
            if path.suffix.lower() != ".svg" or name.casefold() in names:
                raise ValueError("Inventory entries must be distinct SVG paths")
            names[name.casefold()] = path
        except ValueError as error:
            reasons.append(_reason(pid, "invalid_inventory_path", str(error), file=name))
    for required in REQUIRED_SVGS:
        if required not in inventory:
            reasons.append(_reason(pid, "missing_required_svg", "Required SVG is absent from the inventory", file=required))
    for optional in OPTIONAL_SVGS:
        if optional not in inventory and os.path.lexists(directory / optional):
            reasons.append(_reason(pid, "unrecorded_optional_svg", "A conditional SVG is absent from the inventory", file=optional))
    contents = {}
    for path in sorted(names.values()):
        name = path.as_posix()
        try:
            data = _svg_bytes(directory / path)
            archive_path = f"{part['side']}/{pid}/{name}"
            contents[archive_path] = data
            part["files"].append({"path": archive_path, "source_file": str(directory / path),
                                  "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)})
        except FileNotFoundError as error:
            code = "missing_required_svg" if name in REQUIRED_SVGS else "missing_inventory_svg"
            reasons.append(_reason(pid, code, str(error), file=name))
        except OSError as error:
            reasons.append(_reason(pid, "unreadable_svg", str(error), file=name))
        except (ValueError, ElementTree.ParseError) as error:
            reasons.append(_reason(pid, "invalid_svg", str(error), file=name))
    return contents, reasons


def _inspect_part(reference, settings, *, source_relocation=None):
    part = {**reference, "files": [], "fabrication_status": "unknown"}
    pid = part["part_id"]
    try:
        _identifier(pid)
        source, run, summary, old_run, source_hashes, committed = _resolve_source(
            part, source_relocation=source_relocation)
        part.update(source_part_dir=str(source), source_run=str(run))
        source_hashes.update(_check_payloads(part, source, committed))
        config_file = _regular_file(run / "config.json")
        config = _read_record(config_file)
        source_hashes["config.json"] = file_sha256(config_file)
        part["source_hashes"] = source_hashes
        status = _read_record(source / "status.json")
        info = _read_record(source / "input_info.json")
        if info.get("part_id") != pid or status.get("part_id") != pid:
            raise ValueError("Source input or status identifies a different part")
        if part["artifact_dir"]:
            _check_prepared_provenance(part, info)
        reasons = []
        source_provenance = info.get("provenance") or {}
        if not isinstance(source_provenance, dict):
            raise ValueError("The saved input provenance is not a JSON object")
        if part["side"] not in SIDES or type(part["component_index"]) is not int or part["component_index"] < 0:
            reasons.append(_reason(pid, "provenance_unverified", "The expected parts manifest lacks a verified side or component index"))
        elif info.get("component_index") != part["component_index"] or source_provenance.get("side") != part["side"]:
            reasons.append(_reason(pid, "provenance_unverified", "Source side or component differs from the expected parts manifest"))
        fabrication = status.get("fabrication") or {}
        if not isinstance(fabrication, dict):
            raise ValueError("The saved fabrication status is not a JSON object")
        state = fabrication.get("status", "unknown")
        actual_settings = fabrication.get("settings") or config.get("fabrication")
        part.update(fabrication_status=state, settings=actual_settings)
        if state != "completed":
            code = {"disabled": "disabled", "not_run": "not_run", "failed": "fabrication_failed"}.get(state, "completion_unknown")
            reasons.append(_reason(pid, code, fabrication.get("message") or f"Recorded fabrication status: {state}"))
        if state == "failed":
            for name in REQUIRED_SVGS:
                if not os.path.lexists(source / "fabrication" / name):
                    reasons.append(_reason(pid, "missing_required_svg", "Fabrication failed before this SVG was saved", file=name))
        if reasons:
            return part, {}, reasons
        pipeline = _read_record(source / "pipeline_result.json") if "pipeline_result.json" in source_hashes else None
        records = [record for record in (pipeline, summary) if record is not None]
        if not records or any(record.get("fabrication") != fabrication for record in records):
            raise ValueError("Saved pipeline or summary does not corroborate the fabrication completion record")
        for record in (status, *records):
            final_path = _record_path(record["final_surface_path"], base=source, old_run=old_run, run=run,
                                      source_relocation=source_relocation)
            if final_path != source / "final_surface.npz":
                raise ValueError("The completion record points to a different final surface")
        if not isinstance(fabrication.get("settings"), dict) or actual_settings != config.get("fabrication"):
            raise ValueError("Completed fabrication settings disagree with the source run configuration")
        if actual_settings != settings or actual_settings.get("enabled") is not True:
            return part, {}, [_reason(pid, "settings_mismatch", "Adopted SVGs were produced with different fabrication settings")]
        destination = _record_path(fabrication["path"], base=source, old_run=old_run, run=run,
                                   source_relocation=source_relocation)
        if destination != source / "fabrication":
            raise ValueError("Fabrication path is outside the source part's own fabrication directory")
        contents, reasons = _inspect_svg_files(part, destination, fabrication.get("files"))
        return part, contents, reasons
    except FileNotFoundError as error:
        return part, {}, [_reason(pid, "source_missing", str(error), file=error.filename)]
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        return part, {}, [_reason(pid, "provenance_unverified", str(error))]


def freeze_fabrication(row, selections, expected_parts, settings):
    """Capture fabrication readiness using this report's exact selected parts."""
    cid = row["candidate_id"]
    parts, reasons = [], []
    expected_ids = row.get("expected_ids") or []
    expected = {p["part_id"]: p for p in expected_parts}
    compared = {p["part_id"]: p for p in row.get("parts", [])}
    if (not expected_ids or len(set(expected_ids)) != len(expected_ids)
            or len(expected) != len(expected_parts) or set(expected) != set(expected_ids)):
        reasons.append(_reason(None, "expected_parts_unverified", "Expected part IDs are missing or inconsistent"))
    if {p.get("side") for p in expected_parts} != set(SIDES):
        reasons.append(_reason(None, "expected_sides_unverified", "The parts manifest must identify both sides"))
    components = {(p.get("side"), p.get("component_index")) for p in expected_parts}
    if len(components) != len(expected_parts):
        reasons.append(_reason(None, "duplicate_component", "The parts manifest repeats a component"))
    for pid in expected_ids:
        selected, record = selections.get(pid), compared.get(pid) or {}
        entry = expected.get(pid) or {}
        if not selected or not record.get("source_dir"):
            reasons.append(_reason(pid, "part_not_selected", "The report has no adopted design for this part"))
            continue
        if (selected.get("part_id") != pid or selected.get("source_dir") != record["source_dir"]
                or selected.get("design_key") != record.get("design_key")):
            reasons.append(_reason(pid, "selection_mismatch", "The comparison does not match the adopted part"))
            continue
        reference = {"candidate_id": cid, "part_id": pid, "side": entry.get("side"),
                     "component_index": entry.get("component_index"), "artifact_dir": selected.get("artifact_dir"),
                     "design_key": selected.get("design_key"), "geometry_hash": entry.get("geometry_hash"),
                     "provenance_hash": entry.get("provenance_hash"), "evaluation_key": record.get("evaluation_key"),
                     "prepared_input_info_path": entry.get("input_info_path"),
                     "prepared_input_info_sha256": entry.get("input_info_sha256"),
                     "external_run": row.get("source_run"), "selection_attempt_id": selected.get("attempt_id"),
                     "adopted_dir": record["source_dir"], "adopted_payload_hashes": record.get("hashes") or {}}
        part, _, diagnostics = _inspect_part(reference, settings)
        parts.append(part)
        reasons.extend(diagnostics)
    return {"fabrication_complete": not reasons, "fabrication_reasons": reasons,
            "fabrication_parts": parts, "requested_fabrication": settings}


def export_fabrication_zip(row, *, output_root, metadata, source_relocation=None):
    """Recheck frozen evidence and atomically publish a fresh verified ZIP."""
    cid = _identifier(row["candidate_id"])
    contents, parts = {}, []
    reasons = list(row["fabrication_reasons"])
    for frozen in row["fabrication_parts"]:
        part, payload, diagnostics = _inspect_part(frozen, row["requested_fabrication"],
                                                  source_relocation=source_relocation)
        if not diagnostics:
            for field in ("source_part_dir", "source_run", "attempt_id", "source_hashes",
                          "artifact_manifest_sha256", "artifact_commit_sha256"):
                if part.get(field) != frozen.get(field):
                    diagnostics.append(_reason(part["part_id"], "source_changed", f"Frozen source field changed: {field}"))
            previous = {entry["path"]: entry for entry in frozen["files"]}
            for entry in part["files"]:
                if previous.get(entry["path"]) != entry:
                    diagnostics.append(_reason(part["part_id"], "svg_changed", "SVG differs from the committed report",
                                               file=entry["source_file"]))
            if {entry["path"] for entry in part["files"]} != set(previous):
                diagnostics.append(_reason(part["part_id"], "inventory_changed", "Inventory differs from the committed report"))
        reasons.extend(reason for reason in diagnostics if reason not in reasons)
        parts.append(part)
        contents.update(payload)
    if row["fabrication_complete"] and (
        [part["part_id"] for part in parts] != row["expected_ids"] or any(part["candidate_id"] != cid for part in parts)
    ):
        reasons.append(_reason(None, "selection_mismatch", "Frozen references differ from the candidate's expected parts"))
    if reasons or not row["fabrication_complete"]:
        return {"path": None, "fabrication_complete": False, "fabrication_reasons": reasons}

    files = [entry for part in parts for entry in part["files"]]
    compared_by_id = {entry["part_id"]: entry for entry in row["parts"]}
    for part in parts:
        compared = compared_by_id[part["part_id"]]
        record = compared.get("record") or {}
        part.update(convergence={"quality": compared.get("quality"), "saved": record.get("convergence")},
                    optimizer_reload=record.get("saved_state_verification"))
    manifest = {
        **metadata,
        "schema_version": 1,
        "candidate_id": cid,
        "plane": row["plane"],
        "requested_fabrication": row["requested_fabrication"],
        "evaluation": {key: row.get(key) for key in (
            "comparison_group", "coverage_input", "forward_rms", "reverse_rms", "symmetric_rms",
            "normalized_rms", "observed_eligible", "verified_eligible", "observed_rank", "verified_rank",
            "final_equilibrium", "optimization_quality",
        )},
        "parts": parts,
        "files": files,
    }
    export_root = Path(output_root).expanduser().absolute() / cid
    if export_root.resolve() != export_root:
        raise ValueError("The fabrication export directory must be inside the selected experiment")
    export_root.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix="export_", dir=export_root))
    final = destination / f"fabrication_{cid}.zip"
    temporary = destination / ".fabrication.zip.tmp"
    try:
        manifest["export_id"] = destination.name
        manifest_bytes = (json.dumps(json_safe(manifest), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        with ZipFile(temporary, "x", compression=ZIP_DEFLATED) as archive:
            for name, data in sorted(contents.items()):
                archive.writestr(name, data)
            archive.writestr("cut_parameters.json", manifest_bytes)
        with ZipFile(temporary) as archive:
            if (archive.testzip() is not None or sorted(archive.namelist()) != sorted([*contents, "cut_parameters.json"])
                    or archive.read("cut_parameters.json") != manifest_bytes):
                raise ValueError("Fabrication ZIP failed validation")
            for entry in files:
                digest = hashlib.sha256(archive.read(entry["path"])).hexdigest()
                if digest != entry["sha256"] or file_sha256(_regular_file(entry["source_file"])) != digest:
                    raise ValueError(f"Fabrication ZIP or source changed while exporting {entry['path']}")
        os.link(temporary, final)
    finally:
        temporary.unlink(missing_ok=True)
        if not final.exists():
            destination.rmdir()
    return {"path": str(final), "fabrication_complete": True, "fabrication_reasons": [],
            "part_counts": {side: sum(p["side"] == side for p in parts) for side in SIDES},
            "file_counts": {side: sum(len(p["files"]) for p in parts if p["side"] == side) for side in SIDES}}

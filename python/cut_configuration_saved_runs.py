"""Import independently computed Batch runs for saved-only cut comparison.

Repaired inputs require a plain geometric cut to recover the original target
regions. The saved solver outputs are used directly. Historical runs are ranked
provisionally using recorded settings.
"""
from __future__ import annotations

import copy
from pathlib import Path
import shutil

import numpy as np

from cut_configuration_comparison import (_json, _write, _hash, _arrays_hash,
    _surface, _same_transform, _transform_key, compare_campaign)
from cut_configuration_cache import numerical_profile
from cut_configuration_candidates import describe_input, match_repaired_components, run_cutter, validate_cut_output
from inverse_design_batch_inputs import load_parts

PAYLOADS = ("final_surface.npz", "input_target.npz", "design_target.npz",
            "input_info.json", "status.json", "pipeline_result.json")


def snapshot_batch_inputs(run_dir, config, parts, *, capture_environment=True):
    """Preserve comparison inputs before solving; failure does not stop Batch."""
    run = Path(run_dir)
    manifest = {"available": False, "files": {}, "parts": [],
                "config_sha256": _hash(run / "config.json")}
    try:
        metadata = config.get("metadata_path")
        if not metadata:
            paths = {p.get("metadata_path") for p in config.get("parts", []) if p.get("metadata_path")}
            metadata = next(iter(paths)) if len(paths) == 1 else None
        if not metadata or not config.get("original_mesh"):
            manifest["reason"] = "Set original_mesh and metadata_path to preserve cut comparison inputs"
            return
        dest = run / "comparison_inputs"
        dest.mkdir()
        original = Path(config["original_mesh"])
        metadata = Path(metadata)
        shutil.copy2(original, dest / "original.msh")
        shutil.copy2(metadata, dest / "cut_metadata.json")
        for item in _json(metadata)["parts"]:
            if item.get("empty"):
                continue
            name = item["file"]
            if name not in ("positive.msh", "negative.msh"):
                raise ValueError("Expected cutter positive.msh / negative.msh")
            shutil.copy2(metadata.parent / name, dest / name)
        for i, part in enumerate(parts):
            name = f"input_{i:03d}.npz"
            np.savez_compressed(dest / name, vertices=part.vertices, faces=part.faces)
            manifest["parts"].append({"part_id": part.id, "file": name})
        if capture_environment:
            from cut_configuration_cache import collect_environment
            environment = collect_environment({})
            _write(dest / "environment.json", environment)
            manifest["environment_fingerprint"] = environment["fingerprint"]
        manifest["files"] = {f.name: _hash(f) for f in dest.iterdir() if f.is_file()}
        manifest["available"] = True
    except (OSError, ValueError, KeyError, TypeError) as error:
        manifest["reason"] = str(error)
    finally:
        _write(run / "comparison_inputs.json", manifest)


def _snapshot(run):
    path = run / "comparison_inputs.json"
    if not path.is_file():
        return None
    data = _json(path)
    if not data.get("available"):
        return None
    if _hash(run / "config.json") != data["config_sha256"]:
        raise ValueError(f"Saved Batch settings changed after execution: {run}")
    required = {"original.msh", "cut_metadata.json"}
    if not required.issubset(data.get("files", {})):
        raise ValueError("Incomplete comparison input snapshot")
    for name, digest in data["files"].items():
        if Path(name).name != name or _hash(run / "comparison_inputs" / name) != digest:
            raise ValueError(f"Comparison input snapshot changed: {run} / {name}")
    return data


def _run_part(run, record, index):
    # The local layout survives moving the entire run. Never search other runs.
    local = run / f"part_{index:03d}"
    value = record.get("output_dir")
    choices = [local]
    if value:
        path = Path(value).expanduser()
        choices.append(path if path.is_absolute() else run / path)
    for path in choices:
        if path.is_dir():
            status = _json(path / "status.json", {})
            if status.get("part_id", record["part_id"]) == record["part_id"]:
                return path
    return None


def _reference_parts(candidate, batch, info, directory, frozen_original, repaired_parts):
    """Recover the exact cut and match components by their retained vertices."""
    from cut_configuration_batch import default_config

    reference_dir = directory / "reference_cut"
    log = directory / "reference_cut.log"
    cutter = default_config()
    cutter["original_mesh"] = str(frozen_original)
    process = run_cutter(candidate, cutter, reference_dir, log_path=log)
    if process.get("returncode") != 0 or process.get("timed_out"):
        detail = log.read_text(encoding="utf-8", errors="replace").strip() if log.is_file() else ""
        raise ValueError(f"Could not reconstruct the unmodified cut for {candidate['label']}: "
                         f"{detail[-1000:] or process.get('returncode')}")
    verified = validate_cut_output(candidate, {}, info, reference_dir)
    references = load_parts(dict(batch, parts=[], metadata_path=str(reference_dir / "cut_metadata.json")))
    return match_repaired_components(references, repaired_parts), verified


def prepare_saved_runs(entries, campaign_dir, *, original_mesh=None):
    """Freeze explicit Batch runs as a comparison-only campaign.

    Each entry: label, run_dir, optional metadata_path. Old runs may supply cut
    metadata afterwards, but saved input arrays must match it exactly. Expected
    coverage always comes from ALL cut parts, never just completed run records.
    """
    if not isinstance(entries, list) or not entries:
        raise ValueError("SAVED_RUNS に比較する run_dir と label を指定してください")
    labels = [e.get("label") for e in entries]
    if any(not isinstance(x, str) or not x.strip() for x in labels) or len(set(labels)) != len(labels):
        raise ValueError("Each saved run needs a unique nonempty label")
    runs = [Path(e["run_dir"]).expanduser().resolve() for e in entries]
    if len(set(runs)) != len(runs):
        raise ValueError("The same run cannot appear twice")
    campaign = Path(campaign_dir).expanduser().resolve()
    if any(campaign == run or run in campaign.parents for run in runs):
        raise ValueError("Comparison output must be outside the original Batch run folders")
    campaign.mkdir(parents=True, exist_ok=False)
    states, catalog = {}, []
    common = None
    first_batch = None
    for index, (entry, run) in enumerate(zip(entries, runs)):
        summary, batch = _json(run / "summary.json"), _json(run / "config.json")
        snapshot = _snapshot(run)
        frozen_inputs = {r["part_id"]: _arrays_hash(*_surface(run / "comparison_inputs" / r["file"],
                         "frozen Batch input")[:2]) for r in snapshot["parts"]} if snapshot else {}
        base = Path(batch.get("_base_dir", run))
        def source_path(value):
            path = Path(value).expanduser()
            return (path if path.is_absolute() else base / path).resolve()
        orig_value = original_mesh or (run / "comparison_inputs/original.msh" if snapshot else batch.get("original_mesh"))
        if not orig_value:
            raise ValueError(f"original_mesh is required for {entry['label']}")
        original = source_path(orig_value)
        if snapshot and _hash(original) != snapshot["files"]["original.msh"]:
            raise ValueError("Original mesh differs from the saved run snapshot")
        meta_value = entry.get("metadata_path") or (run / "comparison_inputs/cut_metadata.json" if snapshot else batch.get("metadata_path"))
        if not meta_value:
            paths = {p.get("metadata_path") for p in batch.get("parts", []) if p.get("metadata_path")}
            meta_value = next(iter(paths)) if len(paths) == 1 else None
        if not meta_value:
            raise ValueError(f"{entry['label']}: metadata_path に切断時の cut_metadata.json を指定してください")
        metadata = source_path(meta_value)
        if snapshot and _hash(metadata) != snapshot["files"]["cut_metadata.json"]:
            raise ValueError("Cut metadata differs from the saved run snapshot")
        batch["original_mesh"] = str(original)
        info = describe_input({"original_mesh": str(original), "batch_config": batch})
        if common is None:
            shutil.copy2(original, campaign / "original.msh")
            common = copy.deepcopy(info)
            common["original_mesh"] = str(campaign / "original.msh")
            first_batch = copy.deepcopy(batch)
        elif info["mesh_sha256"] != common["mesh_sha256"] or not _same_transform(info["common_transform"], common["common_transform"]):
            raise ValueError("All runs must use the same original mesh, shared scale/translation and units")
        cid = f"saved_{index:03d}"
        directory = campaign / "candidates" / cid
        directory.mkdir(parents=True)
        cut_dir = directory / "cut"
        cut_dir.mkdir()
        shutil.copy2(metadata, cut_dir / "cut_metadata.json")
        meta = _json(metadata)
        for part in meta["parts"]:
            if not part.get("empty"):
                name = part["file"]
                if name not in ("positive.msh", "negative.msh"):
                    raise ValueError("Expected cutter positive.msh / negative.msh")
                shutil.copy2(metadata.parent / name, cut_dir / name)
        candidate = {"candidate_id": cid, "label": entry["label"], "kind": "plane",
                     "plane": {k: meta["plane"][k] for k in ("point", "normal")}, "epsilon": meta["plane"]["epsilon"]}
        repaired = meta.get("schema_version") == 2
        verified = None if repaired else validate_cut_output(candidate, {}, info, cut_dir)
        expected_config = copy.deepcopy(batch)
        expected_config.update(parts=[], metadata_path=str(cut_dir / "cut_metadata.json"))
        parts = load_parts(expected_config)
        if not parts or any(not p.validation.get("valid") for p in parts):
            raise ValueError("Cut parts failed geometry or provenance verification")
        if repaired:
            if {p.input_info["provenance"]["side"] for p in parts} != {"positive", "negative"} or not meta.get("cut_boundary"):
                raise ValueError("Repaired cut must describe an effective split into both sides")
            reference_by_part, verified = _reference_parts(
                candidate, batch, info, directory, campaign / "original.msh", parts)
        else:
            reference_by_part = {p.id: p for p in parts}
        if len(verified["nonempty_sides"]) != 2 or not verified["cut_boundary_edge_count"]:
            raise ValueError("Cut metadata must describe an effective split into both sides")
        if not repaired and any(not p.input_info["provenance"]["verification"]["source_geometry"] for p in parts):
            raise ValueError("Cut parts failed geometry or original-region verification")
        records = summary.get("results", [])
        ids = [r["part_id"] for r in records]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate part IDs in saved run")
        expected_by_hash = {_arrays_hash(p.vertices, p.faces): p for p in parts}
        if len(expected_by_hash) != len(parts):
            raise ValueError("Ambiguous identical expected parts")
        selected, matched, saved_ids = {}, {}, set()
        # Match by unchanged S_input arrays, allowing user-chosen part IDs.
        for ri, record in enumerate(records):
            src = _run_part(run, record, ri)
            if src is None or not (src / "input_target.npz").is_file():
                continue
            v, f, unused = _surface(src / "input_target.npz", "saved Batch input")
            expected = expected_by_hash.get(_arrays_hash(v, f))
            if expected is None or expected.id in matched:
                raise ValueError(f"{entry['label']}: saved input targets do not match the complete cut partition")
            input_info = _json(src / "input_info.json")
            pid = record["part_id"]
            if snapshot and frozen_inputs.get(pid) != _arrays_hash(v, f):
                raise ValueError("Saved part differs from the input recorded before Batch execution")
            if input_info.get("part_id", pid) != pid or not _same_transform(input_info.get("common_transform", {}), common["common_transform"]):
                raise ValueError("Saved part ID or coordinate transform differs from the run")
            normalization = input_info.get("common_transform", {}).get("normalization_source") or {}
            if normalization.get("sha256") and normalization["sha256"] != common["mesh_sha256"]:
                raise ValueError("Original mesh differs from the recorded normalization source")
            provenance = input_info.get("provenance", {})
            if provenance.get("metadata_sha256") and provenance["metadata_sha256"] != _hash(metadata):
                raise ValueError("Cut metadata differs from the recorded Batch input")
            dest = directory / "saved_parts" / f"part_{ri:03d}"
            dest.mkdir(parents=True)
            for name in PAYLOADS:
                if (src / name).is_file():
                    shutil.copy2(src / name, dest / name)
            matched[expected.id] = pid
            saved_ids.add(pid)
            selected[pid] = {"part_id": pid, "source_dir": str(dest), "reuse": "external_saved_run",
                             "record": {}, "source_hashes": {f.name: _hash(f) for f in dest.iterdir()}}
        prep = directory / "preparation"
        prep.mkdir()
        expected_records = []
        for pi, part in enumerate(parts):
            pid = matched.get(part.id)
            if pid is None:
                pid = part.id if part.id not in saved_ids else f"missing_{pi:03d}_{part.id}"
            npz = prep / f"part_{pi:03d}.npz"
            reference = reference_by_part[part.id]
            np.savez_compressed(npz, vertices=reference.vertices, faces=reference.faces)
            expected = {"part_id": pid, "npz_path": str(npz), "area_design": reference.validation["area"]}
            if repaired:
                expected.update(solver_input_hash=_arrays_hash(part.vertices, part.faces), npz_sha256=_hash(npz))
            expected_records.append(expected)
        if snapshot:
            if not set(frozen_inputs.values()).issubset(expected_by_hash):
                raise ValueError("Batch input snapshot does not match cut metadata")
        manifest_path = prep / "parts_manifest.json"
        _write(manifest_path, {"parts": expected_records, "expected_ids": [p["part_id"] for p in expected_records],
                "coverage": {**verified["coverage"], "provenance_verified": True},
                "cut_metadata_path": verified["metadata_path"], "cut_length_design": verified["cut_length_design"],
                "comparison_target_source": "unrepaired_reference_cut" if repaired else "saved_input_cut"})
        profile = numerical_profile(batch)
        profile["coordinates"] = _transform_key(info["common_transform"])
        environment = snapshot.get("environment_fingerprint") if snapshot else None
        evidence = "captured_at_run_start" if environment else "historical_settings_only"
        state = {**candidate, "candidate_dir": str(directory), "parts_manifest_path": str(manifest_path),
                 "parts_manifest_sha256": _hash(manifest_path), "expected_part_ids": [p["part_id"] for p in expected_records],
                 "selected_parts": selected, "cut": {"status": "valid"}, "precheck": {"status": "accepted"},
                 "scheduling": "imported", "execution": {"status": "saved_only"},
                 "source_run": str(run), "conditions_evidence": evidence,
                 "verified_conditions": bool(environment), "resolved_batch_config": batch,
                 "comparison_signature": {"numerical_profile": profile, "environment": environment,
                                          "conditions_evidence": evidence, "scope": "external_saved_runs_v1"}}
        states[cid] = state
        catalog.append(candidate)
    config = {"original_mesh": common["original_mesh"], "batch_config": first_batch,
              "comparison": {"separate_part_count_groups": True}, "comparison_only": True}
    _write(campaign / "campaign_config.json", config)
    _write(campaign / "input_manifest.json", common)
    _write(campaign / "environment.json", {"kind": "saved_run_import; current environment is not historical evidence"})
    _write(campaign / "candidates.json", {"candidates": catalog})
    _write(campaign / "campaign_manifest.json", {"comparison_only": True, "candidate_states": states,
            "frozen_files": {n: _hash(campaign / n) for n in ("campaign_config.json", "input_manifest.json", "environment.json", "candidates.json")}})
    return campaign


def compare_saved_runs(entries, output_dir, *, original_mesh=None, evaluation_overrides=None):
    """Create output_dir/inputs and output_dir/report; all sources stay unchanged."""
    if not isinstance(entries, list) or not entries:
        raise ValueError("SAVED_RUNS に比較する run_dir と label を指定してください")
    output = Path(output_dir).expanduser().resolve()
    for entry in entries:
        run = Path(entry["run_dir"]).expanduser().resolve()
        if output == run or run in output.parents:
            raise ValueError("Comparison output must be outside the original Batch run folders")
    output.mkdir(parents=True, exist_ok=False)
    try:
        campaign = prepare_saved_runs(entries, output / "inputs", original_mesh=original_mesh)
    except Exception:
        # Only our newly created copies exist here; leave original runs untouched
        # and allow correcting a path and rerunning the same notebook cell.
        shutil.rmtree(output)
        raise
    return compare_campaign(campaign, output / "report", evaluation_overrides=evaluation_overrides)

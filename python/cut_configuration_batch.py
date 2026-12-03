"""Finite, reproducible one-plane cut experiments around the existing batch.

Planning, preparation, numerical execution and saved-only comparison are separate
entry points. Existing notebooks, native algorithms and source runs are read-only.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np

from cut_configuration_cache import (CampaignLock, ProcessInterrupted, array_hash,
    atomic_write_json, canonical_json, collect_environment, commit_artifact,
    design_fingerprint, file_sha256, find_artifacts, fingerprint, json_safe,
    numerical_profile, read_json, register_artifact, run_process, validate_artifact)
from cut_configuration_candidates import (build_candidate_catalog, describe_input,
    load_prepared_parts, prepare_candidate, cut_fingerprint)


REPOSITORY = Path(__file__).resolve().parents[1]
QUALITY_POLICY = {"last_regularized_parameterization_success": True,
                  "all_design_passes_explicit_convergence": True, "final_equilibrium_success": True}


def _now():
    return datetime.now(timezone.utc).isoformat()


def default_config():
    return {"schema_version": 1, "original_mesh": None, "batch_template": None,
        "python_executable": sys.executable,
        "cutter": {"executable": str(REPOSITORY / "mesh_plane_cut/build/mesh_plane_cut"),
                   "epsilon_relative_to_input_bbox_diagonal": 1e-9, "timeout_seconds": 120,
                   "repair_boundary": False, "repair_method": "short-edge"},
        "candidate_sources": {"explicit": [], "grid": {"normals": [], "position_fractions": []},
                              "include_uncut_baseline": False},
        "constraints": {"require_both_sides": True, "require_cut_boundary": True,
            "topology_policy": "disk_required", "min_part_area_ratio": .01, "max_parts": 8,
            "max_faces_per_part": None, "min_triangle_quality": None,
            "min_angle_degrees": None, "min_edge_length_design": None, "area_relative_tolerance": 1e-10},
        "batch_overrides": {},
        "execution": {"max_candidates": 20, "max_total_parts": 80,
                      "candidate_timeout_seconds": None, "fail_fast": False, "threads": 1},
        "comparison": {"target_kind": "S_input", "surface_kind": "mid_surface",
            "rank_metric": "symmetric_rms_over_original_bbox_diagonal",
            "separate_part_count_groups": True, "allow_unknown_or_nonconverged_in_observed_rank": True},
        "reuse": {"enabled": True, "search_campaigns": [], "legacy_runs": [],
                  "allow_unknown_or_nonconverged_geometry": True, "retry_failed": False},
        "output_root": "cut_comparison_results"}


def _merge_strict(base, supplied, name="config"):
    if not isinstance(supplied, dict):
        raise ValueError(f"{name} must be an object")
    unknown = set(supplied) - set(base)
    if unknown:
        raise ValueError(f"Unknown {name} keys: {sorted(unknown)}")
    for key, value in supplied.items():
        if key == "batch_overrides":
            base[key] = copy.deepcopy(value)
        elif isinstance(base[key], dict):
            _merge_strict(base[key], value, f"{name}.{key}")
        else:
            base[key] = copy.deepcopy(value)
    return base


def _path(value, base, *, interpreter=False):
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = Path(base) / p
    # Resolving the .venv interpreter symlink loses its site-packages context.
    return str(Path(os.path.abspath(p)) if interpreter else p.resolve())


def _number(value, name, minimum=0., *, strictly=False, integer=False, nullable=False):
    if value is None and nullable:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum or (strictly and value <= minimum):
        raise ValueError(f"{name} is outside its allowed range")


def resolve_config(config, *, base_dir=None):
    """Validate a new specification and resolve paths without running a cutter."""
    if config.get("_resolved_campaign_config"):
        return copy.deepcopy(config)
    base_dir = str(Path(base_dir or config.get("_base_dir", ".")).expanduser().resolve())
    raw = {k: v for k, v in config.items() if k != "_base_dir"}
    result = _merge_strict(default_config(), raw)
    if result["schema_version"] != 1 or isinstance(result["schema_version"], bool):
        raise ValueError("schema_version must be 1")
    for key in ("original_mesh", "batch_template", "python_executable", "output_root"):
        if not isinstance(result.get(key), str) or not result[key]:
            raise ValueError(f"{key} must be a nonempty path string")
        result[key] = _path(result[key], base_dir, interpreter=key == "python_executable")
    result["cutter"]["executable"] = _path(result["cutter"]["executable"], base_dir)
    for key in ("original_mesh", "batch_template", "python_executable"):
        if not Path(result[key]).is_file():
            raise ValueError(f"{key} does not exist: {result[key]}")
    if not os.access(result["python_executable"], os.X_OK):
        raise ValueError("python_executable must be executable")
    for key in ("require_both_sides", "require_cut_boundary"):
        if not isinstance(result["constraints"][key], bool):
            raise ValueError(f"constraints.{key} must be boolean")
    if result["constraints"]["topology_policy"] not in ("disk_required", "allow_with_warning"):
        raise ValueError("Unknown topology_policy")
    _number(result["constraints"]["min_part_area_ratio"], "min_part_area_ratio")
    if result["constraints"]["min_part_area_ratio"] >= 1:
        raise ValueError("min_part_area_ratio must be less than 1")
    _number(result["constraints"]["max_parts"], "max_parts", strictly=True, integer=True)
    for key in ("max_faces_per_part", "min_triangle_quality", "min_angle_degrees", "min_edge_length_design"):
        _number(result["constraints"][key], key, nullable=True)
    _number(result["constraints"]["area_relative_tolerance"], "area_relative_tolerance", strictly=True)
    if result["constraints"]["area_relative_tolerance"] != 1e-10:
        raise ValueError("area_relative_tolerance is fixed at 1e-10 for this coverage policy")
    value = result["constraints"]["max_faces_per_part"]
    if value is not None:
        _number(value, "max_faces_per_part", strictly=True, integer=True)
    for key, maximum in (("min_triangle_quality", 1.), ("min_angle_degrees", 60.)):
        value = result["constraints"][key]
        if value is not None and value > maximum:
            raise ValueError(f"{key} exceeds {maximum}")
    _number(result["cutter"]["epsilon_relative_to_input_bbox_diagonal"], "epsilon_relative", strictly=True)
    if not isinstance(result["cutter"]["repair_boundary"], bool):
        raise ValueError("cutter.repair_boundary must be boolean")
    if result["cutter"]["repair_method"] not in ("short-edge", "qem-flip"):
        raise ValueError("cutter.repair_method must be short-edge or qem-flip")
    for obj, key in ((result["cutter"], "timeout_seconds"), (result["execution"], "candidate_timeout_seconds")):
        _number(obj[key], key, strictly=True, nullable=True)
    for key in ("max_candidates", "max_total_parts", "threads"):
        _number(result["execution"][key], key, strictly=True, integer=True)
    if not isinstance(result["execution"]["fail_fast"], bool):
        raise ValueError("execution.fail_fast must be boolean")
    for key in ("enabled", "allow_unknown_or_nonconverged_geometry", "retry_failed"):
        if not isinstance(result["reuse"][key], bool):
            raise ValueError(f"reuse.{key} must be boolean")
    if result["comparison"]["target_kind"] != "S_input" or result["comparison"]["surface_kind"] != "mid_surface":
        raise ValueError("Primary comparison requires S_input and mid_surface")
    if result["comparison"]["rank_metric"] != "symmetric_rms_over_original_bbox_diagonal":
        raise ValueError("Unknown comparison rank_metric")
    for key in ("separate_part_count_groups", "allow_unknown_or_nonconverged_in_observed_rank"):
        if not isinstance(result["comparison"][key], bool):
            raise ValueError(f"comparison.{key} must be boolean")
    if not isinstance(result["reuse"]["search_campaigns"], list) or not isinstance(result["reuse"]["legacy_runs"], list):
        raise ValueError("reuse search_campaigns and legacy_runs must be lists")
    result["reuse"]["search_campaigns"] = [_path(v, base_dir) for v in result["reuse"]["search_campaigns"]]
    for entry in result["reuse"]["legacy_runs"]:
        if not isinstance(entry, dict) or set(entry) - {"run_dir", "candidate_id", "label"} or "run_dir" not in entry:
            raise ValueError("legacy_runs entries require run_dir and optional candidate_id/label")
        entry["run_dir"] = _path(entry["run_dir"], base_dir)
    import inverse_design_batch as batch
    template = batch.load_config(result["batch_template"])
    overrides = result["batch_overrides"]
    if not isinstance(overrides, dict) or set(overrides) & {"parts", "original_mesh", "metadata_path", "output_root", "_base_dir"}:
        raise ValueError("batch_overrides cannot replace candidate-owned input/output paths")
    allowed = batch.default_config()
    allowed["coordinates"].update(object_scale=240., place_atop_floor=False, scale=1., translation=[0., 0., 0.])
    _merge_strict(allowed, overrides, "batch_overrides")
    standard = {"execution": {"isolate_parts": True}, "pipeline": {"display": False, "verify_saved_state": False},
                "fabrication": {"enabled": False}, "evaluation": {"evaluate_input_target": True}}
    def merge(a, b):
        for key, value in b.items():
            if isinstance(value, dict) and isinstance(a.get(key), dict):
                merge(a[key], value)
            else:
                a[key] = copy.deepcopy(value)
        return a
    template = merge(merge(template, standard), overrides)
    template.update(parts=[], metadata_path=None, original_mesh=result["original_mesh"])
    template = batch.resolve_config(template)
    if not template["execution"]["isolate_parts"] or template["pipeline"]["display"]:
        raise ValueError("Campaigns require fresh isolated headless part workers")
    if not template["evaluation"]["evaluate_input_target"]:
        raise ValueError("Campaigns require S_input evaluation")
    result.update(batch_config=template, quality_policy=copy.deepcopy(QUALITY_POLICY),
                  _base_dir=base_dir, _resolved_campaign_config=True)
    return result


def load_config(path):
    path = Path(path).expanduser().resolve()
    return resolve_config(read_json(path), base_dir=path.parent)


def plan_campaign(config):
    config = resolve_config(config)
    input_manifest = describe_input(config)
    catalog = build_candidate_catalog(config, input_manifest)
    count = len(catalog["candidates"])
    if count > config["execution"]["max_candidates"]:
        raise ValueError(f"Candidate budget exceeded: {count} > {config['execution']['max_candidates']}; no candidates dropped")
    return {"schema_version": 1, "config": config, "input_manifest": input_manifest, "catalog": catalog,
            "budget": {"unique_candidates": count, "max_candidates": config["execution"]["max_candidates"],
                       "max_total_parts": config["execution"]["max_total_parts"],
                       "estimated_max_parts": count * config["constraints"]["max_parts"],
                       "actual_parts_known_after_prepare": True,
                       "candidate_timeout_seconds": config["execution"]["candidate_timeout_seconds"],
                       "part_timeout_seconds": config["batch_config"]["execution"]["part_timeout_seconds"]},
            "solver_executed": False, "cut_executed": False}


def _event(campaign, event, **data):
    with (Path(campaign) / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(canonical_json({"schema_version": 1, "at": _now(), "event": event, **data}) + "\n")


def _candidate_dir(campaign, candidate_id):
    return Path(campaign) / "candidates" / candidate_id


def _campaign_directory(campaign_dir):
    directory = Path(campaign_dir).expanduser().resolve()
    if not (directory / "campaign_manifest.json").is_file():
        raise FileNotFoundError(f"Campaign manifest not found: {directory}")
    return directory


def _comparison_signature(config, input_manifest, environment, part_count):
    cutter = config["cutter"]
    repair_method = cutter.get("repair_method", "short-edge")
    repair_profile = {"repair_cut_boundary": cutter.get("repair_boundary", False)}
    if repair_profile["repair_cut_boundary"] and repair_method != "short-edge":
        repair_profile["repair_method"] = repair_method
    return {"schema_version": 1, "mesh_sha256": input_manifest["mesh_sha256"],
            "common_transform": input_manifest["common_transform"],
            "numerical_profile": numerical_profile(config["batch_config"]),
            "environment_fingerprint": environment["fingerprint"],
            "execution_profile": {"fabrication": config["batch_config"]["fabrication"],
                "verify_saved_state": config["batch_config"]["pipeline"]["verify_saved_state"],
                **repair_profile,
                "candidate_timeout_seconds": config["execution"]["candidate_timeout_seconds"],
                "part_timeout_seconds": config["batch_config"]["execution"]["part_timeout_seconds"]},
            "quality_policy": config["quality_policy"], "constraints": config["constraints"],
            "part_count": part_count if config["comparison"]["separate_part_count_groups"] else None}


def prepare_campaign(config, *, checkpoint_candidates=1):
    """Create an exclusive campaign, cut/precheck every unique candidate, freeze IDs."""
    if checkpoint_candidates < 1:
        raise ValueError("checkpoint_candidates must be positive")
    plan = plan_campaign(config)
    config, original, catalog = plan["config"], plan["input_manifest"], plan["catalog"]
    root = Path(config["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    campaign = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("campaign_%Y%m%dT%H%M%SZ_"), dir=root))
    environment = collect_environment(config, repository_root=REPOSITORY)
    atomic_write_json(campaign / "campaign_config.json", config)
    atomic_write_json(campaign / "environment.json", environment)
    atomic_write_json(campaign / "input_manifest.json", original)
    atomic_write_json(campaign / "candidates.json", catalog)
    manifest = {"schema_version": 1, "campaign_dir": str(campaign), "created_at": _now(),
                "candidate_ids": [c["candidate_id"] for c in catalog["candidates"]],
                "candidate_states": {}, "budget": plan["budget"], "scheduling": "preparing"}
    _event(campaign, "prepare_started", candidate_count=len(catalog["candidates"]))
    total = 0
    for index, candidate in enumerate(catalog["candidates"], start=1):
        cid = candidate["candidate_id"]
        directory = _candidate_dir(campaign, cid)
        directory.mkdir(parents=True, exist_ok=False)
        atomic_write_json(directory / "candidate.json", candidate)
        key = cut_fingerprint(candidate, config, original)
        hits = find_artifacts(config["reuse"]["search_campaigns"], layer="cut", key=key) if config["reuse"]["enabled"] else []
        try:
            prepared = prepare_candidate(candidate, config, directory, original,
                       **({"reuse_cut_artifact": hits[0]["directory"]} if hits else {}))
        except Exception as error:
            prepared = {"schema_version": 1, "candidate_id": cid, "expected_ids": [], "parts": [],
                        "cut": {"status": "failed"}, "precheck": {"status": "rejected", "reasons": [{"code": "prepare_exception", "message": str(error)}]},
                        "traceback": traceback.format_exc()}
            (directory / "preparation").mkdir(exist_ok=True)
            atomic_write_json(directory / "preparation/parts_manifest.json", prepared)
        expected = prepared.get("expected_ids", prepared.get("expected_part_ids", []))
        cut_artifact = prepared.get("cut", {}).get("artifact_dir")
        if cut_artifact and (Path(cut_artifact) / "COMMITTED.json").is_file():
            register_artifact(campaign, cut_artifact, layer="cut", key=key)
        if prepared.get("precheck", {}).get("status") == "accepted":
            total += len(expected)
        state = {"schema_version": 1, "candidate_id": cid, "label": candidate["label"],
            "aliases": candidate.get("aliases", []), "candidate_dir": str(directory),
            "parts_manifest_path": str(directory / "preparation/parts_manifest.json"),
            "expected_part_ids": expected, "selected_parts": {}, "attempts": [], "failures": {},
            "cut": prepared.get("cut", {}), "precheck": prepared.get("precheck", {}),
            "boundary_repair": prepared.get("boundary_repair", {}),
            "execution": {"status": "not_run"}, "scheduling": "pending", "cut_key": key,
            "profile_key": fingerprint(numerical_profile(config["batch_config"])), "environment_key": environment["fingerprint"],
            "comparison_signature": _comparison_signature(config, original, environment, len(expected)),
            "parts_manifest_sha256": file_sha256(directory / "preparation/parts_manifest.json"),
            "candidate_sha256": file_sha256(directory / "candidate.json"),
            "original_compute_seconds": None, "lookup_validation_seconds": 0., "wall_seconds": 0., "reused_part_count": 0}
        atomic_write_json(directory / "candidate_result.json", state)
        manifest["candidate_states"][cid] = state
        if index == 1 or index % checkpoint_candidates == 0:
            atomic_write_json(campaign / "campaign_manifest.json", manifest)
        _event(campaign, "candidate_prepared", candidate_id=cid, cut=state["cut"].get("status"), precheck=state["precheck"].get("status"))
    manifest["budget"]["actual_total_parts"] = total
    manifest["budget_exceeded"] = total > config["execution"]["max_total_parts"]
    manifest["scheduling"] = "prepared" if not manifest["budget_exceeded"] else "budget_rejected"
    manifest["frozen_files"] = {name: file_sha256(campaign / name) for name in
                               ("campaign_config.json", "environment.json", "input_manifest.json", "candidates.json")}
    manifest["prepared_at"] = _now()
    atomic_write_json(campaign / "campaign_manifest.json", manifest)
    _event(campaign, "prepare_finished", total_parts=total, budget_exceeded=manifest["budget_exceeded"])
    for entry in config["reuse"]["legacy_runs"]:
        cid = entry.get("candidate_id")
        if cid is None:
            matches = [c["candidate_id"] for c in catalog["candidates"]
                       if c["label"] == entry.get("label") or
                       any(a.get("label") == entry.get("label") for a in c.get("aliases", []))]
            if len(matches) != 1:
                raise ValueError("legacy_runs requires a unique candidate_id or label")
            cid = matches[0]
        import_legacy_run(campaign, cid, entry["run_dir"])
    return read_json(campaign / "campaign_manifest.json")


def _load_campaign(campaign_dir, *, validate_environment=True):
    campaign = Path(campaign_dir).expanduser().resolve()
    manifest = read_json(campaign / "campaign_manifest.json")
    if manifest.get("comparison_only"):
        raise ValueError("Imported saved-run campaigns are comparison-only; use InverseDesignBatch for new calculations")
    required = {"campaign_config.json", "environment.json", "input_manifest.json", "candidates.json"}
    if set(manifest.get("frozen_files", {})) != required:
        raise ValueError("Campaign preparation was not completely frozen; prepare a new campaign")
    for name, digest in manifest.get("frozen_files", {}).items():
        if file_sha256(campaign / name) != digest:
            raise ValueError(f"Frozen campaign file changed: {name}; prepare a new campaign")
    config = read_json(campaign / "campaign_config.json")
    original = read_json(campaign / "input_manifest.json")
    environment = read_json(campaign / "environment.json")
    if file_sha256(config["original_mesh"]) != original["mesh_sha256"]:
        raise ValueError("Original mesh changed; prepare a new campaign")
    if validate_environment:
        current = collect_environment(config, repository_root=REPOSITORY)
        if current["fingerprint"] != environment["fingerprint"]:
            raise ValueError("Code, native libraries, interpreter or environment changed; prepare a new campaign")
    for cid, state in manifest["candidate_states"].items():
        directory = _candidate_dir(campaign, cid)
        for relative, digest in (("candidate.json", state["candidate_sha256"]),
                                 ("preparation/parts_manifest.json", state["parts_manifest_sha256"])):
            if file_sha256(directory / relative) != digest:
                raise ValueError(f"Frozen candidate preparation changed: {cid}/{relative}")
        if state["precheck"].get("status") == "accepted":
            load_prepared_parts(directory / "preparation/parts_manifest.json")
            if state["cut"].get("artifact_dir"):
                checked = validate_artifact(state["cut"]["artifact_dir"], layer="cut", key=state["cut_key"])
                if not checked["valid"]:
                    raise ValueError(f"Frozen cut artifact is invalid: {checked['reasons']}")
    return campaign, config, original, environment, manifest


def _part_key(state, expected, config, original, environment):
    info = read_json(expected["input_info_path"])
    provenance = info.get("input_info", {}).get("provenance", expected.get("provenance_hash"))
    return design_fingerprint(state["candidate_id"], expected["part_id"], expected["geometry_hash"],
        provenance, original["common_transform"], config["batch_config"], environment,
        quality_policy=config["quality_policy"])


def _save_state(campaign, manifest, state, *, checkpoint=True):
    atomic_write_json(_candidate_dir(campaign, state["candidate_id"]) / "candidate_result.json", state)
    manifest["candidate_states"][state["candidate_id"]] = state
    manifest["updated_at"] = _now()
    if checkpoint:
        atomic_write_json(campaign / "campaign_manifest.json", manifest)


def _inspect(source, expected, config):
    from cut_configuration_comparison import inspect_saved_part
    return inspect_saved_part(source, expected, config["batch_config"])


def _adopt_source(campaign, state, expected, source, config, original, environment, *, attempt_id,
                  elapsed=None, reuse="computed", cached_artifact=None):
    source = Path(source).resolve()
    inspection = _inspect(source, expected, config)
    if not inspection["valid"]:
        return None, inspection
    key = _part_key(state, expected, config, original, environment)
    if cached_artifact:
        artifact = Path(cached_artifact)
        checked = validate_artifact(artifact, layer="design", key=key)
        if not checked["valid"]:
            return None, {"valid": False, "reasons": checked["reasons"]}
        metadata = checked["manifest"]["metadata"]
        elapsed = metadata.get("original_compute_seconds")
    else:
        root = _candidate_dir(campaign, state["candidate_id"]) / "design_artifacts" / fingerprint(expected["part_id"])[:16]
        root.mkdir(parents=True, exist_ok=True)
        artifact = Path(tempfile.mkdtemp(prefix="artifact_", dir=root))
        names = ("final_surface.npz", "input_target.npz", "design_target.npz", "input_info.json",
                 "status.json", "pipeline_result.json", "metrics.json", "metrics_input_target.json")
        payloads = []
        for name in names:
            if (source / name).is_file():
                shutil.copy2(source / name, artifact / name)
                payloads.append(name)
        commit_artifact(artifact, layer="design", key=key, paths=payloads, metadata={
            "candidate_id": state["candidate_id"], "part_id": expected["part_id"], "source_dir": str(source),
            "record": inspection["record"], "attempt_id": attempt_id,
            "original_compute_seconds": elapsed, "quality": inspection["quality"],
            "geometry_hash": expected["geometry_hash"], "provenance_hash": expected.get("provenance_hash")})
        register_artifact(campaign, artifact, layer="design", key=key)
    selected = {"schema_version": 1, "part_id": expected["part_id"], "source_dir": str(artifact),
        "artifact_dir": str(artifact), "original_source_dir": str(source), "attempt_id": attempt_id,
        "record": inspection["record"], "quality": inspection["quality"], "design_key": key,
        "reuse": reuse, "original_compute_seconds": elapsed}
    return selected, inspection


def _worker_sources(attempt):
    """Inspect only this attempt's single, explicitly owned batch output root."""
    root = Path(attempt) / "batch_results"
    sources = {}
    if not root.is_dir():
        return sources
    for run in sorted(root.iterdir()):
        if not run.is_dir() or not (run / "config.json").is_file():
            continue
        for directory in sorted(run.iterdir()):
            if not directory.is_dir() or not (directory / "input_info.json").is_file():
                continue
            try:
                info = read_json(directory / "input_info.json")
                pid = info.get("part_id")
                if pid and pid not in sources:
                    sources[pid] = directory
            except (OSError, ValueError):
                pass
    return sources


def _candidate_worker(request_path):
    request = read_json(request_path)
    attempt = Path(request["attempt_dir"])
    atomic_write_json(attempt / "worker_identity.json", {"schema_version": 1, "pid": os.getpid(),
        "process_group": os.getpgrp(), "started_at": _now()})
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, OSError, ValueError):
        pass
    from inverse_design_batch import run_batch
    all_parts = load_prepared_parts(request["parts_manifest_path"])
    selected = set(request["remaining_ids"])
    parts = [p for p in all_parts if p.id in selected]
    if {p.id for p in parts} != selected:
        raise ValueError("Candidate worker expected IDs do not match frozen preparation")
    batch = copy.deepcopy(request["batch_config"])
    batch["output_root"] = str(attempt / "batch_results")
    summary = run_batch(batch, parts=parts)
    atomic_write_json(attempt / "worker_result.json", {"schema_version": 1, "summary": summary})


def _ensure_previous_workers_dead(state):
    from cut_configuration_cache import process_is_alive
    for attempt in state.get("attempts", []):
        if attempt.get("scheduling") not in ("running", "interrupted"):
            continue
        identity_path = Path(attempt["attempt_dir"]) / "worker_identity.json"
        if identity_path.is_file():
            worker = read_json(identity_path)
            if process_is_alive(worker.get("pid")):
                raise RuntimeError(f"Previous candidate worker {worker.get('pid')} is still alive; stop it before resume")


def run_campaign(campaign_dir, *, retry_failed=False, candidate_runner=None, recover_stale_lock=False):
    """Run only missing parts in fresh candidate and existing part subprocesses.

    candidate_runner is an explicit test adapter(config, parts, attempt_dir) and
    executes in-process; normal operation always uses an isolated interpreter.
    """
    campaign = _campaign_directory(campaign_dir)
    with CampaignLock(campaign, recover_stale=recover_stale_lock):
        campaign, config, original, environment, manifest = _load_campaign(campaign)
        if manifest.get("budget_exceeded"):
            raise ValueError("Prepared part budget exceeded; choose a smaller explicit catalog and prepare a new campaign")
        manifest["scheduling"] = "running"
        atomic_write_json(campaign / "campaign_manifest.json", manifest)
        for cid in manifest["candidate_ids"]:
            state = manifest["candidate_states"][cid]
            if state["precheck"].get("status") != "accepted":
                state["scheduling"] = "finished"
                _save_state(campaign, manifest, state)
                continue
            _ensure_previous_workers_dead(state)
            started = time.monotonic()
            preparation = read_json(state["parts_manifest_path"])
            expected = {p["part_id"]: p for p in preparation["parts"]}
            # Committed partial progress survives an interrupted candidate worker.
            for attempt in state.get("attempts", []):
                if attempt.get("scheduling") == "running":
                    for pid, source in _worker_sources(attempt["attempt_dir"]).items():
                        if pid in expected and pid not in state["selected_parts"]:
                            adopted, unused = _adopt_source(campaign, state, expected[pid], source, config, original, environment,
                                attempt_id=attempt["attempt_id"], reuse="computed")
                            if adopted:
                                state["selected_parts"][pid] = adopted
                    attempt["scheduling"] = "interrupted"
            reused = 0
            for pid, entry in expected.items():
                current = state["selected_parts"].get(pid)
                key = _part_key(state, entry, config, original, environment)
                if current:
                    check = validate_artifact(current["artifact_dir"], layer="design", key=key)
                    if check["valid"] and _inspect(current["source_dir"], entry, config)["valid"]:
                        reused += 1
                        continue
                    state.setdefault("selection_history", []).append({"part_id": pid, "previous": current,
                        "reason": "artifact invalidated; source left unchanged", "at": _now()})
                    del state["selected_parts"][pid]
                    state["failures"].pop(pid, None)
                if config["reuse"]["enabled"]:
                    diagnostics = []
                    hits = find_artifacts([campaign, *config["reuse"]["search_campaigns"]], layer="design", key=key,
                                          diagnostics=diagnostics)
                    state.setdefault("cache_diagnostics", []).extend(diagnostics)
                    for hit in hits:
                        quality = hit["manifest"]["metadata"].get("quality", {})
                        if not config["reuse"]["allow_unknown_or_nonconverged_geometry"] and quality.get("optimization_quality") != "converged":
                            continue
                        adopted, unused = _adopt_source(campaign, state, entry, hit["directory"], config, original, environment,
                            attempt_id=hit["manifest"]["metadata"].get("attempt_id"), reuse="reused", cached_artifact=hit["directory"])
                        if adopted:
                            state["selected_parts"][pid] = adopted
                            reused += 1
                            break
            state["lookup_validation_seconds"] = time.monotonic() - started
            state["reused_part_count"] = reused
            remaining = [pid for pid in state["expected_part_ids"] if pid not in state["selected_parts"]
                and (retry_failed or pid not in state["failures"] or state["failures"][pid].get("retryable_without_flag"))]
            if not remaining:
                state["scheduling"] = "finished"
                _save_state(campaign, manifest, state)
                continue
            index = len(state["attempts"])
            attempt_dir = _candidate_dir(campaign, cid) / "design_attempts" / f"attempt_{index:03d}"
            attempt_dir.mkdir(parents=True, exist_ok=False)
            attempt = {"schema_version": 1, "attempt_id": f"attempt_{index:03d}", "attempt_dir": str(attempt_dir),
                       "part_ids": remaining, "scheduling": "running", "started_at": _now()}
            state["attempts"].append(attempt)
            state["scheduling"] = "running"
            batch = copy.deepcopy(config["batch_config"])
            batch.update(parts=[], original_mesh=config["original_mesh"],
                         metadata_path=preparation.get("solver_cut_metadata_path") or preparation.get("cut_metadata_path"),
                         output_root=str(attempt_dir / "batch_results"))
            atomic_write_json(attempt_dir / "resolved_batch_config.json", batch)
            request = {"schema_version": 1, "attempt_dir": str(attempt_dir), "parts_manifest_path": state["parts_manifest_path"],
                       "remaining_ids": remaining, "batch_config": batch}
            atomic_write_json(attempt_dir / "worker_request.json", request)
            _save_state(campaign, manifest, state)
            _event(campaign, "candidate_started", candidate_id=cid, attempt_id=attempt["attempt_id"], part_ids=remaining)
            interrupted = False
            process_start = time.monotonic()
            try:
                if candidate_runner is not None:
                    candidate_runner(batch, [p for p in load_prepared_parts(preparation) if p.id in remaining], attempt_dir)
                    process = {"execution": "returned", "returncode": 0, "signal": None,
                               "elapsed_seconds": time.monotonic()-process_start, "test_adapter": True}
                else:
                    env = os.environ.copy()
                    for name in ("MESHFEM_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                        env[name] = str(config["execution"]["threads"])
                    env["PYTHONPATH"] = os.pathsep.join([str(REPOSITORY / "python"), str(REPOSITORY / "3rdparty/MeshFEM/python"), env.get("PYTHONPATH", "")])
                    env.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "inflatables-cut-matplotlib"))
                    process = run_process([config["python_executable"], "-X", "faulthandler", str(Path(__file__).resolve()),
                        "_candidate-worker", str(attempt_dir / "worker_request.json")], cwd=REPOSITORY, env=env,
                        log_path=attempt_dir / "worker.log", timeout=config["execution"]["candidate_timeout_seconds"])
            except ProcessInterrupted as error:
                process, interrupted = error.result, True
            except KeyboardInterrupt:
                process, interrupted = {"execution": "interrupted", "elapsed_seconds": time.monotonic()-process_start}, True
            except Exception as error:
                process = {"execution": "exception", "message": str(error), "traceback": traceback.format_exc(),
                           "elapsed_seconds": time.monotonic()-process_start}
            attempt.update(process=process, scheduling="interrupted" if interrupted else "finished", finished_at=_now())
            state["execution"] = {"status": process["execution"], **process}
            sources = _worker_sources(attempt_dir)
            for pid in remaining:
                source = sources.get(pid)
                adopted, inspection = (None, {"valid": False, "reasons": ["No saved numerical artifact"]})
                if source:
                    elapsed = None
                    status_path = source / "status.json"
                    if status_path.is_file():
                        raw = read_json(status_path)
                        try:
                            elapsed = (datetime.fromisoformat(raw["finished_at"]) - datetime.fromisoformat(raw["started_at"])).total_seconds()
                        except (KeyError, ValueError, TypeError):
                            pass
                    adopted, inspection = _adopt_source(campaign, state, expected[pid], source, config, original, environment,
                        attempt_id=attempt["attempt_id"], elapsed=elapsed)
                if adopted:
                    state["selected_parts"].setdefault(pid, adopted)
                    state["failures"].pop(pid, None)
                else:
                    state["failures"][pid] = {"stage": "design", "attempt_id": attempt["attempt_id"],
                        "process": process, "inspection": inspection, "source_dir": str(source) if source else None,
                        "retryable_without_flag": interrupted, "at": _now()}
            seconds = [p.get("original_compute_seconds") for p in state["selected_parts"].values()]
            state["original_compute_seconds"] = sum(seconds) if seconds and all(s is not None for s in seconds) else None
            state["wall_seconds"] = state.get("wall_seconds", 0.) + time.monotonic()-started
            state["scheduling"] = "interrupted" if interrupted else "finished"
            _save_state(campaign, manifest, state)
            _event(campaign, "candidate_finished", candidate_id=cid, attempt_id=attempt["attempt_id"], execution=process["execution"],
                   selected_ids=list(state["selected_parts"]), missing_ids=[p for p in state["expected_part_ids"] if p not in state["selected_parts"]])
            if interrupted:
                manifest["scheduling"] = "interrupted"
                atomic_write_json(campaign / "campaign_manifest.json", manifest)
                raise KeyboardInterrupt
            if config["execution"]["fail_fast"] and state["failures"]:
                break
        manifest["scheduling"] = "finished"
        atomic_write_json(campaign / "campaign_manifest.json", manifest)
    return manifest


def resume_campaign(campaign_dir, *, retry_failed=False, candidate_runner=None):
    return run_campaign(campaign_dir, retry_failed=retry_failed, candidate_runner=candidate_runner, recover_stale_lock=True)


def select_part_artifact(campaign_dir, candidate_id, part_id, artifact_dir, *, reason):
    """Explicit reselection with a reason; never choose the smallest error automatically."""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("An explicit selection reason is required")
    campaign = _campaign_directory(campaign_dir)
    with CampaignLock(campaign):
        campaign, config, original, environment, manifest = _load_campaign(campaign)
        state = manifest["candidate_states"][candidate_id]
        preparation = read_json(state["parts_manifest_path"])
        expected = next(p for p in preparation["parts"] if p["part_id"] == part_id)
        chosen, check = _adopt_source(campaign, state, expected, artifact_dir, config, original, environment,
                                      attempt_id="explicit_selection", reuse="reused", cached_artifact=artifact_dir)
        if chosen is None:
            raise ValueError(f"Selected artifact is incompatible: {check}")
        state.setdefault("selection_history", []).append({"schema_version": 1, "at": _now(), "part_id": part_id,
            "previous": state["selected_parts"].get(part_id), "selected": chosen, "reason": reason})
        state["selected_parts"][part_id] = chosen
        _save_state(campaign, manifest, state)
        _event(campaign, "explicit_selection", candidate_id=candidate_id, part_id=part_id, reason=reason)
    return chosen


def import_legacy_run(campaign_dir, candidate_id, run_dir):
    """Attach a read-only reference; incomplete historical fingerprints never become hits."""
    campaign = _campaign_directory(campaign_dir)
    source_run = Path(run_dir).expanduser().resolve()
    summary = read_json(source_run / "summary.json")
    with CampaignLock(campaign):
        campaign, config, original, environment, manifest = _load_campaign(campaign, validate_environment=False)
        state = manifest["candidate_states"][candidate_id]
        expected = {p["part_id"]: p for p in read_json(state["parts_manifest_path"])["parts"]}
        legacy_id = candidate_id + "__legacy_" + fingerprint({"summary": file_sha256(source_run / "summary.json")})[:16]
        reference = {"schema_version": 1, "candidate_id": legacy_id, "base_candidate_id": candidate_id,
            "label": state["label"] + " (legacy_unverified)", "legacy_unverified": True,
            "expected_part_ids": state["expected_part_ids"], "parts_manifest_path": state["parts_manifest_path"],
            "selected_parts": {}, "cut": state["cut"], "precheck": state["precheck"],
            "execution": {"status": "not_run"}, "source_run": str(source_run),
            "comparison_signature": state["comparison_signature"], "reasons": ["Historical code/environment fingerprint is incomplete; reference only"]}
        for record in summary.get("results", []):
            pid = record.get("part_id")
            if pid not in expected or not record.get("output_dir"):
                continue
            source = Path(record["output_dir"])
            if not source.is_absolute():
                source = source_run / source
            # Only the explicitly named run, never another run with the same ID.
            if source_run not in source.resolve().parents:
                continue
            check = _inspect(source, expected[pid], config)
            reference["selected_parts"][pid] = {"part_id": pid, "source_dir": str(source), "record": record,
                "reuse": "legacy_unverified", "legacy_unverified": True, "inspection": check,
                "source_hashes": {p.name: file_sha256(p) for p in source.iterdir() if p.is_file() and p.suffix in (".npz", ".json")}}
        refs = state.setdefault("legacy_references", [])
        if not any(r["candidate_id"] == legacy_id for r in refs):
            refs.append(reference)
        _save_state(campaign, manifest, state)
        _event(campaign, "legacy_reference_imported", candidate_id=candidate_id, source_run=str(source_run))
    return reference


def _has_incomplete(manifest):
    for state in manifest.get("candidate_states", {}).values():
        if (state.get("precheck", {}).get("status") != "accepted"
                or set(state.get("selected_parts", {})) != set(state.get("expected_part_ids", []))):
            return True
        for part in state.get("selected_parts", {}).values():
            record = part.get("record") or {}
            if (record.get("fabrication") or {}).get("status") == "failed":
                return True
    return False


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) == 2 and arguments[0] == "_candidate-worker":
        _candidate_worker(arguments[1])
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "prepare"):
        sub = commands.add_parser(command)
        sub.add_argument("config")
    for command in ("run", "resume"):
        sub = commands.add_parser(command)
        sub.add_argument("--campaign", required=True)
        sub.add_argument("--retry-failed", action="store_true")
    sub = commands.add_parser("compare")
    sub.add_argument("--campaign", required=True)
    sub.add_argument("--output-dir", required=True)
    sub.add_argument("--evaluation-config")
    args = parser.parse_args(arguments)
    try:
        if args.command == "plan":
            plan = plan_campaign(load_config(args.config))
            print(json.dumps(json_safe(plan), ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.command == "prepare":
            result = prepare_campaign(load_config(args.config))
            print("CAMPAIGN", result["campaign_dir"])
            for cid, state in result["candidate_states"].items():
                print(cid, state["label"], state["cut"].get("status"), state["precheck"].get("status"), len(state["expected_part_ids"]))
            return 2 if any(s["precheck"].get("status") != "accepted" for s in result["candidate_states"].values()) or result.get("budget_exceeded") else 0
        if args.command in ("run", "resume"):
            function = resume_campaign if args.command == "resume" else run_campaign
            result = function(args.campaign, retry_failed=args.retry_failed)
            print("CAMPAIGN", result["campaign_dir"])
            return 2 if _has_incomplete(result) else 0
        from cut_configuration_comparison import compare_campaign
        result = compare_campaign(args.campaign, args.output_dir,
             evaluation_overrides=read_json(args.evaluation_config) if args.evaluation_config else None)
        print("REPORT", result["report_dir"])
        return 2 if any(not r["observed_eligible"] for r in result["candidates"]) else 0
    except KeyboardInterrupt:
        print("Interrupted; completed artifacts were retained", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"cut_configuration_batch: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

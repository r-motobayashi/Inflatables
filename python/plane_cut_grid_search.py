"""Plan, run, and reopen finite plane searches through the cut campaign API."""
from __future__ import annotations

import copy
import csv
from datetime import datetime, timezone
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile

import cut_configuration_batch as campaign
from cut_configuration_cache import (
    CampaignLock, atomic_write_json, canonical_json, file_sha256, read_json, validate_artifact,
)
from cut_configuration_candidates import describe_input
from cut_configuration_comparison import _row_candidates, compare_campaign
from plane_cut_grid_search_grid import bind_plane_grid, resolve_plane_grid


def _absolute(value, base, *, interpreter=False):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a nonempty path string")
    path = Path(base) / Path(value).expanduser()
    return str(Path(os.path.abspath(path)) if interpreter else path.resolve())


def _merge(base, overrides):
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _campaign_paths(specification, base):
    """Resolve paths at each setting's origin before combining the two documents."""
    specification = copy.deepcopy(specification)
    for key in ("batch_template", "python_executable"):
        if key in specification:
            specification[key] = _absolute(specification[key], base, interpreter=key == "python_executable")
    cutter = specification.get("cutter")
    if isinstance(cutter, dict) and "executable" in cutter:
        cutter["executable"] = _absolute(cutter["executable"], base)
    reuse = specification.get("reuse")
    if isinstance(reuse, dict):
        if isinstance(reuse.get("search_campaigns"), list):
            reuse["search_campaigns"] = [_absolute(path, base) for path in reuse["search_campaigns"]]
        if isinstance(reuse.get("legacy_runs"), list):
            for run in reuse["legacy_runs"]:
                if isinstance(run, dict) and "run_dir" in run:
                    run["run_dir"] = _absolute(run["run_dir"], base)
    return specification


def _invalid_constant(token):
    raise ValueError(f"Nonstandard JSON number: {token}")


def plan_experiment(settings_path):
    """Resolve the angle grid and campaign budgets without running cut or design workers."""
    path = Path(settings_path).expanduser().resolve()
    specification = path.read_text(encoding="utf-8")
    settings = json.loads(specification, parse_constant=_invalid_constant)
    allowed = {"schema_version", "original_mesh", "campaign_template", "experiment_root",
               "grid", "campaign_overrides"}
    if not isinstance(settings, dict) or set(settings) - allowed:
        raise ValueError("Unknown plane grid settings")
    if type(settings.get("schema_version")) is not int or settings["schema_version"] != 1:
        raise ValueError("Plane grid schema_version must be 1")
    missing = allowed - {"campaign_overrides"} - settings.keys()
    if missing:
        raise ValueError(f"Missing plane grid settings: {sorted(missing)}")
    overrides = settings.get("campaign_overrides", {})
    if not isinstance(overrides, dict):
        raise ValueError("campaign_overrides must be an object")
    reserved = {"_base_dir", "_resolved_campaign_config", "original_mesh", "output_root", "candidate_sources"}
    if reserved & overrides.keys():
        raise ValueError(f"Grid owns campaign keys: {sorted(reserved & overrides.keys())}")
    template_path = Path(_absolute(settings["campaign_template"], path.parent))
    template = read_json(template_path)
    if not isinstance(template, dict) or template.keys() & {"_base_dir", "_resolved_campaign_config"}:
        raise ValueError("Use an unresolved campaign template")
    root = _absolute(settings["experiment_root"], path.parent)
    template = _merge({"cutter": {"repair_boundary": True}}, _campaign_paths(template, template_path.parent))
    raw = _merge(template, _campaign_paths(overrides, path.parent))
    raw.update(original_mesh=_absolute(settings["original_mesh"], path.parent),
               output_root=root, candidate_sources={})
    batch_overrides = raw.get("batch_overrides", {})
    if not isinstance(batch_overrides, dict) or not isinstance(batch_overrides.get("fabrication", {}), dict):
        raise ValueError("batch_overrides and its fabrication settings must be objects")
    raw["batch_overrides"] = _merge(batch_overrides, {"fabrication": {"enabled": True}})
    preliminary = campaign.resolve_config(raw, base_dir=template_path.parent)
    input_manifest = describe_input(preliminary)
    # Retain the decimal literals for the angular equivalence calculation.
    precise_grid = json.loads(specification, parse_float=Decimal)["grid"]
    resolved_grid = resolve_plane_grid(precise_grid, input_manifest)
    raw["candidate_sources"] = {"explicit": resolved_grid["explicit"]}
    plan = campaign.plan_campaign(campaign.resolve_config(raw, base_dir=template_path.parent))
    if plan["input_manifest"] != input_manifest:
        raise ValueError("Input mesh changed during planning")
    if plan["config"]["batch_config"]["fabrication"]["enabled"] is not True:
        raise ValueError("Grid campaigns require fabrication output")
    grid = bind_plane_grid(resolved_grid, plan["catalog"])
    plan["budget"].update(raw_grid_points=len(grid["grid_points"]),
                          alias_grid_points=len(grid["grid_points"]) - len(grid["candidates"]))
    return {**plan, "settings": settings, "settings_path": str(path),
            "campaign_template": str(template_path), "experiment_root": root, "grid": grid,
            "unresolved_campaign_config": raw}


def _new_directory(root, prefix):
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(tempfile.mkdtemp(prefix=f"{prefix}_{stamp}_", dir=root))


def _write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: canonical_json(value) if isinstance(value, (dict, list)) else value
                             for key, value in row.items() if key in fields})


def prepare_experiment(settings_path, *, checkpoint_candidates=1):
    """Prepare cuts in a new experiment and publish its reference after campaign freeze."""
    plan = plan_experiment(settings_path)
    experiment = _new_directory(Path(plan["experiment_root"]), "experiment")
    raw = {**plan["unresolved_campaign_config"], "output_root": str(experiment / "campaign")}
    config = campaign.resolve_config(raw, base_dir=Path(plan["campaign_template"]).parent)
    settings_record = {"schema_version": 1, "experiment_id": experiment.name,
                       "settings_path": plan["settings_path"], "settings": plan["settings"],
                       "unresolved_campaign_config": raw, "campaign_config": config,
                       "input_manifest": plan["input_manifest"], "budget": plan["budget"]}
    atomic_write_json(experiment / "experiment_config.json", settings_record)
    atomic_write_json(experiment / "grid_points.json", plan["grid"])
    try:
        prepared = campaign.prepare_campaign(config, checkpoint_candidates=checkpoint_candidates)
        campaign_dir = Path(prepared["campaign_dir"])
        catalog = read_json(campaign_dir / "candidates.json")
        if catalog != plan["catalog"] or read_json(campaign_dir / "campaign_config.json") != config:
            raise ValueError("Prepared campaign differs from the preview")
        states = prepared["candidate_states"]
        candidates = [
            {**row, "cut": states[row["candidate_id"]]["cut"].get("status"),
             "precheck": states[row["candidate_id"]]["precheck"].get("status"),
             "boundary_repair": states[row["candidate_id"]].get("boundary_repair", {}),
             "reasons": states[row["candidate_id"]]["precheck"].get("reasons", []),
             "expected_ids": states[row["candidate_id"]]["expected_part_ids"]}
            for row in plan["grid"]["candidates"]
        ]
        _write_csv(experiment / "candidates.csv", candidates,
                   ["candidate_id", "display_grid_index", "display_grid", "plane",
                    "cut", "boundary_repair", "precheck", "reasons", "expected_ids"])
        atomic_write_json(experiment / "campaign_ref.json", {
            "schema_version": 1, "experiment_id": experiment.name,
            "campaign_path": str(campaign_dir.relative_to(experiment)),
            "experiment_config_sha256": file_sha256(experiment / "experiment_config.json"),
            "grid_sha256": file_sha256(experiment / "grid_points.json"),
            "campaign_frozen_files": prepared["frozen_files"],
            "cutter": read_json(campaign_dir / "environment.json")["cutter"],
        })
    except (Exception, KeyboardInterrupt):
        print(f"事前準備を完了できなかった実験のパス {experiment}")
        raise
    return {"experiment_dir": str(experiment), "campaign_dir": str(campaign_dir),
            "candidates": candidates, **experiment_progress(experiment)}


def _checked_json(path, expected_hash):
    if not isinstance(expected_hash, str) or not path.is_file() or file_sha256(path) != expected_hash:
        raise ValueError(f"Missing or changed committed file: {path}")
    return read_json(path)


def _open_experiment(experiment_dir):
    experiment = Path(experiment_dir).expanduser().resolve()
    ref_path = experiment / "campaign_ref.json"
    if not ref_path.is_file():
        raise ValueError(f"Experiment preparation has no committed campaign reference: {experiment}")
    ref = read_json(ref_path)
    if ref.get("schema_version") != 1 or ref.get("experiment_id") != experiment.name:
        raise ValueError(f"Experiment reference is invalid: {experiment}")
    settings = _checked_json(experiment / "experiment_config.json", ref["experiment_config_sha256"])
    grid = _checked_json(experiment / "grid_points.json", ref["grid_sha256"])
    campaign_dir = (experiment / ref["campaign_path"]).resolve()
    if campaign_dir.parent != (experiment / "campaign") or not campaign_dir.name.startswith("campaign_"):
        raise ValueError("Campaign reference is outside this experiment")
    return experiment, campaign_dir, ref, settings, grid


def _campaign_manifest(campaign_dir, ref):
    manifest = read_json(campaign_dir / "campaign_manifest.json")
    expected = {"campaign_config.json", "input_manifest.json", "candidates.json", "environment.json"}
    frozen = ref.get("campaign_frozen_files", {})
    if set(frozen) != expected or manifest.get("frozen_files") != frozen:
        raise ValueError("Campaign freeze differs from the experiment reference")
    for name, digest in frozen.items():
        _checked_json(campaign_dir / name, digest)
    return manifest


def experiment_progress(experiment_dir):
    """Read existing campaign progress without scheduling work."""
    _, campaign_dir, ref, _, _ = _open_experiment(experiment_dir)
    manifest = _campaign_manifest(campaign_dir, ref)
    states = manifest["candidate_states"].values()
    return {"campaign_dir": str(campaign_dir), "scheduling": manifest["scheduling"],
            "budget": manifest["budget"], "budget_exceeded": manifest["budget_exceeded"],
            "accepted": sum(s["precheck"].get("status") == "accepted" for s in states),
            "rejected": sum(s["precheck"].get("status") != "accepted" for s in states),
            "selected_parts": sum(len(s["selected_parts"]) for s in states),
            "attempts": sum(len(s["attempts"]) for s in states),
            "scheduled_parts": sum(len(a["part_ids"]) for s in states for a in s["attempts"]),
            "events_path": str(campaign_dir / "events.jsonl")}


def _execute(experiment_dir, operation, retry_failed):
    _, campaign_dir, ref, _, _ = _open_experiment(experiment_dir)
    _campaign_manifest(campaign_dir, ref)
    cutter = ref["cutter"]
    if not cutter["path"] or not cutter["sha256"] or not Path(cutter["path"]).is_file():
        raise ValueError("Frozen cutter is unavailable; prepare a new experiment")
    if file_sha256(cutter["path"]) != cutter["sha256"]:
        raise ValueError("Frozen cutter binary changed; prepare a new experiment")
    return operation(campaign_dir, retry_failed=retry_failed)


def run_experiment(experiment_dir, *, retry_failed=False):
    return _execute(experiment_dir, campaign.run_campaign, retry_failed)


def resume_experiment(experiment_dir, *, retry_failed=False):
    return _execute(experiment_dir, campaign.resume_campaign, retry_failed)


def _part_reference(row, part, selection, expected, attempts):
    pid = part["part_id"]
    source = Path(part["source_dir"]) if part.get("source_dir") else None
    hashes = part["hashes"]
    artifact = selection.get("artifact_dir")
    selection_attempt = selection.get("attempt_id")
    source_part = source if not artifact else None
    source_attempt = selection_attempt
    design_key = selection.get("design_key")
    artifact_manifest_sha256 = None
    if artifact:
        checked = validate_artifact(artifact, layer="design", key=design_key, validate_npz=False)
        metadata = (checked["manifest"] or {}).get("metadata", {})
        if checked["valid"] and metadata.get("part_id") == pid and metadata.get("candidate_id") == row["candidate_id"]:
            artifact_manifest_sha256 = file_sha256(Path(artifact) / "artifact_manifest.json")
            if metadata.get("source_dir"):
                source_part = Path(metadata["source_dir"])
            source_attempt = metadata.get("attempt_id")
    source_run = row.get("source_run") or (str(source_part.parent) if source_part else None)
    paths = {"shape": ("final_surface", "final_surface.npz"),
             "input_target": ("input_target", "input_target.npz"),
             "design_target": ("design_target", "design_target.npz"),
             "input_info": ("input_info", "input_info.json"),
             "status": ("status", "status.json"), "pipeline_result": ("pipeline_result", "pipeline_result.json")}
    reference = {"candidate_id": row["candidate_id"], "part_id": pid,
                 "side": expected.get("side"), "component_index": expected.get("component_index"),
                 "artifact_dir": artifact, "design_key": design_key, "evaluation_key": part.get("evaluation_key"),
                 "artifact_manifest_sha256": artifact_manifest_sha256,
                 "attempt_id": source_attempt, "selection_attempt_id": selection_attempt,
                 "source_dir": str(source) if source else None, "source_run": source_run,
                 "source_part_dir": str(source_part) if source_part else None,
                 "geometry": part["geometry"], "final_stage_evidence": part.get("final_stage_evidence")}
    for field, (key, filename) in paths.items():
        reference[f"{field}_path"] = str(source / filename) if source and key in hashes else None
        reference[f"{field}_sha256"] = hashes.get(key)
    path = part.get("reference_target_path")
    digest = hashes.get("reference_target")
    if not path and ("reference_npz_path" in expected or "reference_npz_relative" in expected
                     or "reference_npz_sha256" in expected):
        relative = expected.get("reference_npz_relative")
        path = (str(Path(row["parts_manifest_path"]).parent / relative)
                if relative else expected.get("reference_npz_path"))
        digest = expected.get("reference_npz_sha256")
    elif not path and expected.get("solver_input_hash"):
        path = expected.get("npz_path") or expected.get("input_npz_path")
        digest = expected.get("npz_sha256")
    elif not path:
        path, digest = reference["input_target_path"], reference["input_target_sha256"]
    reference.update(reference_target_path=path, reference_target_sha256=digest)
    logs = []
    if source_part:
        logs.extend(str(source_part / name) for name in ("run.log", "worker.log") if (source_part / name).is_file())
    for attempt in attempts:
        if attempt.get("attempt_id") == selection_attempt and selection.get("reuse") == "computed":
            log = attempt.get("process", {}).get("log_path")
            if log:
                logs.append(log)
    reference["log_paths"] = logs
    return reference


def _failure_details(state):
    failures = copy.deepcopy(state.get("failures", {}))
    for pid, failure in failures.items():
        source = failure.get("source_dir")
        if not source:
            continue
        try:
            status = read_json(Path(source) / "status.json")
        except (OSError, ValueError):
            continue
        if isinstance(status, dict) and status.get("part_id") == pid:
            failure.update(part_execution=status.get("execution"),
                           part_stage=status.get("interrupted_stage") or status.get("stage"),
                           part_error=(status.get("exception") or {}).get("message"))
    return failures


def create_grid_report(experiment_dir, *, evaluation_overrides=None):
    """Evaluate the campaign's adopted geometry and commit a grid report."""
    from plane_cut_grid_search_export import freeze_fabrication

    experiment, campaign_dir, ref, settings, grid = _open_experiment(experiment_dir)
    with CampaignLock(campaign_dir):
        manifest = _campaign_manifest(campaign_dir, ref)
        catalog = read_json(campaign_dir / "candidates.json")
        states = {row["candidate_id"]: row for row in _row_candidates(campaign_dir, catalog, manifest)}
        report_dir = _new_directory(experiment / "reports", "report")
        # The existing comparison entry owns its directory and embeds its absolute paths.
        comparison_dir = report_dir / "comparison"
        previous_comparisons = [entry / "comparison" for entry in sorted(report_dir.parent.iterdir())
                                if (entry / "GRID_COMMITTED").is_file()]
        comparison = compare_campaign(campaign_dir, comparison_dir, evaluation_overrides=evaluation_overrides,
                                      include_candidate_views=False, evaluation_cache_roots=previous_comparisons)
        by_id = {r["candidate_id"]: r for r in comparison["candidates"]}
        rows = []
        grid_ids = {row["candidate_id"] for row in grid["candidates"]}
        for candidate in grid["candidates"]:
            cid = candidate["candidate_id"]
            row = {**candidate, **by_id[cid]}
            state = states[cid]
            selections = state.get("selected_parts", {})
            expected_manifest = read_json(row["parts_manifest_path"])
            expected_parts = expected_manifest.get("parts", [])
            expected = {p["part_id"]: p for p in expected_parts}
            attempts = state.get("attempts", [])
            row.update(
                cut_details=state.get("cut", {}), precheck_details=state.get("precheck", {}),
                failures=_failure_details(state), scheduling=state.get("scheduling"), attempts=attempts,
                parts_manifest_sha256=file_sha256(row["parts_manifest_path"]),
                part_references=[_part_reference(row, part, selections[part["part_id"]],
                                                 expected.get(part["part_id"], {}), attempts)
                                 for part in row["parts"] if part.get("source_dir") and part["part_id"] in selections],
                **freeze_fabrication(row, selections, expected_parts,
                                     settings["campaign_config"]["batch_config"]["fabrication"]),
            )
            rows.append(row)
        comparison_path = comparison_dir / "comparison.json"
        digest = file_sha256(comparison_path)
        report = {"schema_version": 1, "report_id": report_dir.name, "report_dir": str(report_dir),
                  "experiment_id": experiment.name, "experiment_dir": str(experiment),
                  "campaign_dir": str(campaign_dir), "comparison_path": str(comparison_path),
                  "comparison_sha256": digest, "grid_sha256": ref["grid_sha256"], "grid": grid,
                  "input_manifest": comparison["input_manifest"], "evaluation_spec": comparison["evaluation_spec"],
                  "groups": comparison["groups"], "rows": rows,
                  "reference_rows": [row for cid, row in by_id.items() if cid not in grid_ids],
                  "interpretation": comparison["interpretation"]}
        summary = report_dir / "grid_summary.csv"
        offset_key = "u" if grid["axes"]["offset"]["mode"] == "projection_fraction" else "d"
        _write_csv(summary, [{**r, **r["display_grid"],
                              "diagnostic_partial_normalized_rms": r["normalized_rms"] if not r["observed_eligible"] else None,
                              "normalized_rms": r["normalized_rms"] if r["observed_eligible"] else None} for r in rows],
                   ["candidate_id", "comparison_group", "phi_deg", "psi_deg", offset_key, "d_input", "d_over_L_input",
                    "K", "observed_eligible", "verified_eligible", "observed_rank", "verified_rank", "coverage_input",
                    "normalized_rms", "diagnostic_partial_normalized_rms", "cut", "boundary_repair",
                    "comparison_target_source", "precheck", "execution",
                    "optimization_quality", "final_equilibrium", "fabrication_complete", "fabrication_reasons",
                    "reasons", "result_path", "part_references"])
        atomic_write_json(report_dir / "grid_report.json", report)
        atomic_write_json(report_dir / "GRID_COMMITTED", {
            "schema_version": 1, "comparison_sha256": digest, "grid_sha256": ref["grid_sha256"],
            "grid_report_sha256": file_sha256(report_dir / "grid_report.json"),
            "grid_summary_sha256": file_sha256(summary),
        })
    return load_grid_report(experiment, report_dir)


def _relocate_report_paths(report, experiment, report_dir):
    """Resolve copied experiment references in memory after verifying the report."""
    recorded = report.get("experiment_dir")
    if not isinstance(recorded, str) or not Path(recorded).is_absolute():
        raise ValueError("The committed report is missing its original experiment path")
    original = Path(recorded)
    prefix = f"{original}/"

    def relocate(value):
        if isinstance(value, dict):
            return {key: relocate(item) for key, item in value.items()}
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, str) and (value == recorded or value.startswith(prefix)):
            relative = Path(value).relative_to(original)
            if ".." in relative.parts:
                raise ValueError(f"Committed path escapes the experiment: {value}")
            return str(experiment / relative)
        return value

    if original != experiment:
        for key in ("rows", "reference_rows", "campaign_dir", "comparison_path"):
            report[key] = relocate(report[key])
        manifest = report["input_manifest"]
        # The saved transform is part of the provenance of each shape.
        manifest["original_mesh"] = relocate(manifest["original_mesh"])
    report.update(experiment_dir=str(experiment), report_dir=str(report_dir))


def load_grid_report(experiment_dir, report_path, *, allow_relocation=False, original_mesh=None):
    """Read a committed report, optionally rebasing paths for read-only viewing."""
    experiment, _, ref, _, grid = _open_experiment(experiment_dir)
    path = Path(report_path).expanduser()
    path = (experiment / "reports" / path).resolve()
    report_dir = path.parent if path.name == "grid_report.json" else path
    if report_dir.parent != experiment / "reports":
        raise ValueError("Choose a grid report within this experiment's reports directory")
    marker_path = report_dir / "GRID_COMMITTED"
    if not marker_path.is_file():
        raise ValueError(f"Grid report is not committed: {report_dir}")
    marker = read_json(marker_path)
    report = _checked_json(report_dir / "grid_report.json", marker.get("grid_report_sha256"))
    _checked_json(report_dir / "comparison/comparison.json", marker.get("comparison_sha256"))
    base = read_json(report_dir / "comparison/COMMITTED")
    if (marker.get("schema_version") != 1 or report.get("schema_version") != 1 or
            report.get("experiment_id") != experiment.name or report.get("report_id") != report_dir.name or
            (not allow_relocation and (report.get("experiment_dir") != str(experiment) or
                                       report.get("report_dir") != str(report_dir))) or
            marker.get("grid_sha256") != ref["grid_sha256"] or report.get("grid_sha256") != ref["grid_sha256"] or
            report.get("grid") != grid or
            report.get("comparison_sha256") != marker.get("comparison_sha256") or
            base.get("comparison_sha256") != marker.get("comparison_sha256")):
        raise ValueError("Grid and comparison commit records disagree")
    if file_sha256(report_dir / "grid_summary.csv") != marker.get("grid_summary_sha256"):
        raise ValueError("Grid summary differs from the committed report")
    if allow_relocation:
        _relocate_report_paths(report, experiment, report_dir)
    if original_mesh is not None:
        # The viewer checks the supplied file against the original mesh hash.
        report["input_manifest"]["original_mesh"] = str(Path(original_mesh).expanduser().resolve())
    for row in report["rows"]:
        row["reference_diagnostics"] = []
        for part in row["part_references"]:
            for key in ("shape_path", "reference_target_path", "input_info_path"):
                if part.get(key) and not Path(part[key]).is_file():
                    row["reference_diagnostics"].append({"part_id": part["part_id"], "code": "missing_reference",
                                                         "field": key, "path": part[key]})
    return report


def export_candidate(experiment_dir, report_path, candidate_id):
    """Publish a ZIP only from the adopted fabrication files in a committed report."""
    from plane_cut_grid_search_export import export_fabrication_zip

    report = load_grid_report(experiment_dir, report_path)
    row = next((row for row in report["rows"] if row["candidate_id"] == candidate_id), None)
    if row is None:
        raise ValueError(f"Unknown grid candidate: {candidate_id}")
    experiment, _, _, settings, _ = _open_experiment(experiment_dir)
    metadata = {key: report[key] for key in ("experiment_id", "report_id", "comparison_sha256",
                                             "input_manifest", "evaluation_spec")}
    metadata.update(
        grid_points=[p for p in report["grid"]["grid_points"] if p["candidate_id"] == candidate_id],
        display_grid=row["display_grid"],
        offset_mode=report["grid"]["axes"]["offset"]["mode"],
        design_settings=row["group_signature"]["numerical_profile"],
        boundary_repair=row.get("boundary_repair"),
        comparison_target_source=row.get("comparison_target_source"),
        requested_fabrication_settings=settings["campaign_config"]["batch_config"]["fabrication"],
    )
    return export_fabrication_zip(row, output_root=experiment / "exports", metadata=metadata)

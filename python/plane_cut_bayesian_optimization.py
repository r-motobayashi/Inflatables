"""Notebook and PBS entry points for plane-cut BO and second-stage evaluation."""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
from threading import Event
import time
from uuid import uuid4

from plane_cut_bayesian_optimization_state import (
    REPOSITORY, StateError, atomic_json, ensure_inside, initialize_root, isolated_environment,
    publish_directory, read_json, sha256, sync_dir, utc_now, validate_output_root, writer_lock,
)


SOURCE_DIR = Path(__file__).resolve().parent
SCHEMA = 1
TRAINING_POLICY = "observed_only"
LEGACY_TRAINING_POLICY = "worst_observed_rms"
RUN_ID = re.compile(r"bo_[0-9a-f]{32}\Z")
COUNT_FIELDS = ("cutter_launches", "heavy_launches", "part_launches", "reuse_count", "launch_unknown")
DEFAULTS = {
    "schema_version": SCHEMA,
    "initial_sobol_attempts": 8, "max_attempts": 20, "min_valid_observations": 5,
    "u_bounds": [0.05, 0.95], "fixed_parameters": {}, "seed": 20261025, "evaluation_seed": 20261025,
    "target_part_count": 2, "num_restarts": 10, "raw_samples": 128,
    "max_sobol_fallback": 32, "prediction_resolution": 25,
    "prediction_slices": [0.25, 0.5, 0.75], "threads": 1,
    "batch_size": 1, "parallel_candidates": 1, "local_grid": None, "mh": None,
    "original_mesh": None, "campaign_template": None, "runtime_python": None,
    "evaluation_python": None, "cutter_executable": None, "output_root": None,
    "campaign_overrides": {}, "evaluation_overrides": {},
}
GRID_DEFAULTS = {"alpha": .20, "angle_radius_degrees": 15., "u_radius": .05, "max_attempts": 36,
                 "parallel_candidates": 1, "max_centers": 3, "min_points_per_region": 2,
                 "prediction_resolution": 11}
MH_DEFAULTS = {"top_start_points": 4, "max_attempts": 216, "parallel_candidates": 1}
REFINEMENT_SETTINGS = {"grid": "local_grid", "mh": "mh"}


def _merge(target, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def _integer(settings, key, minimum, maximum=None):
    value = settings.get(key)
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid integer setting {key}: {value!r}")


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _resolve_fixed_parameters(fixed, u_bounds):
    limits = {"phi_deg": (0, 360), "psi_deg": (0, 90), "u": u_bounds}
    if not isinstance(fixed, dict) or set(fixed) - set(limits):
        raise ValueError("fixed_parameters must be an object with optional phi_deg, psi_deg and u")
    for name, value in fixed.items():
        lo, hi = limits[name]
        if not _finite(value) or not lo <= value <= hi:
            raise ValueError(f"fixed_parameters.{name} must be in [{lo}, {hi}]")
    fixed = dict(fixed)
    if fixed.get("phi_deg") == 360:
        fixed["phi_deg"] = 0
    if fixed.get("psi_deg") == 90:
        fixed.setdefault("phi_deg", 0)
    return fixed


def _all_parameters_fixed(plan):
    return len(plan.get("fixed_parameters", {})) == 3


def _batch_size(plan):
    return min(plan.get("batch_size", 1), plan["max_attempts"])


def _ledger_limits(plan):
    stage = _refinement_stage(plan)
    if stage is None:
        return plan["max_attempts"], _batch_size(plan)
    # The entire second phase is planned before evaluation and shares one durable batch.
    budget = plan[REFINEMENT_SETTINGS[stage]]["max_attempts"]
    return plan["max_attempts"] + budget, max(2, _batch_size(plan), budget)


def _refinement_stage(plan):
    return next((stage for stage, key in REFINEMENT_SETTINGS.items() if plan.get(key) is not None), None)


def _resolve_local_grid(value, fixed):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - set(GRID_DEFAULTS):
        raise ValueError("local_grid must contain recognized grid settings")
    if fixed:
        raise ValueError("local_grid requires all three plane parameters to be free")
    grid = {**GRID_DEFAULTS, **value}
    for name in ("max_attempts", "parallel_candidates", "max_centers", "min_points_per_region"):
        _integer(grid, name, 1)
    _integer(grid, "prediction_resolution", 2, 64)
    for name, lo, hi in (("alpha", 0, 1), ("angle_radius_degrees", 0, 90), ("u_radius", 0, 1)):
        number = grid[name]
        if not _finite(number) or not lo <= number <= hi or (name != "alpha" and number == 0):
            raise ValueError(f"Invalid local_grid.{name}: {number!r}")
    return grid


def _resolve_mh(value, fixed):
    if not isinstance(value, dict) or set(value) - set(MH_DEFAULTS):
        raise ValueError("mh must contain recognized Metropolis–Hastings settings")
    if fixed:
        raise ValueError("mh requires all three plane parameters to be free")
    mh = {**MH_DEFAULTS, **value}
    for name in MH_DEFAULTS:
        _integer(mh, name, 1)
    return mh


def _file(value, base, *, executable=False, preserve_link=False, allow_missing=False):
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected an explicit file path, got {value!r}")
    absolute = Path(os.path.abspath(base / Path(value).expanduser()))
    path = absolute if preserve_link else absolute.resolve()
    if not path.exists() and allow_missing:
        return str(path)
    if not path.is_file() or (executable and not os.access(path, os.X_OK)):
        raise ValueError(f"Required file is unavailable: {path}")
    return str(path)


def load_settings(settings_path, *, allow_missing_runtime=False):
    """Resolve paths using the file that supplies them, without running native code."""
    settings_path = Path(settings_path).expanduser().resolve(strict=True)
    raw = read_json(settings_path)
    if not isinstance(raw, dict) or set(raw) - set(DEFAULTS):
        raise ValueError("Unrecognized BO settings keys")
    plan = {**copy.deepcopy(DEFAULTS), **raw}
    if type(plan["schema_version"]) is not int or plan["schema_version"] != SCHEMA:
        raise ValueError("schema_version must be 1")
    for name in ("target_part_count", "num_restarts", "raw_samples", "max_sobol_fallback", "threads",
                 "batch_size", "parallel_candidates"):
        _integer(plan, name, 1)
    _integer(plan, "prediction_resolution", 2)
    _integer(plan, "seed", 0, 2**32 - 1)
    _integer(plan, "evaluation_seed", 0)
    bounds = plan["u_bounds"]
    if (not isinstance(bounds, list) or len(bounds) != 2 or not all(map(_finite, bounds))
            or not 0 < bounds[0] < bounds[1] < 1):
        raise ValueError("u_bounds must have 0 < lo < hi < 1")
    plan["fixed_parameters"] = _resolve_fixed_parameters(plan["fixed_parameters"], bounds)
    plan["local_grid"] = _resolve_local_grid(plan["local_grid"], plan["fixed_parameters"])
    if plan["mh"] is None:
        del plan["mh"]
    else:
        if plan["local_grid"] is not None:
            raise ValueError("Select one second stage: local_grid or mh")
        plan["mh"] = _resolve_mh(plan["mh"], plan["fixed_parameters"])
    if _all_parameters_fixed(plan):
        _integer(plan, "max_attempts", 1)
        plan.update(max_attempts=1, initial_sobol_attempts=0, min_valid_observations=None)
    else:
        _integer(plan, "max_attempts", 2)
        _integer(plan, "initial_sobol_attempts", 1, plan["max_attempts"])
        _integer(plan, "min_valid_observations", 2, plan["max_attempts"])
    slices = plan["prediction_slices"]
    if (not isinstance(slices, list) or not slices or
            not all(_finite(value) and 0 <= value <= 1 for value in slices)
            or sorted(set(slices)) != slices):
        raise ValueError("prediction_slices must be sorted unique positions in [0, 1]")
    base = settings_path.parent
    for key in ("original_mesh", "campaign_template", "runtime_python", "evaluation_python", "cutter_executable"):
        interpreter = key.endswith("_python")
        plan[key] = _file(plan[key], base, executable=interpreter or key == "cutter_executable",
                          preserve_link=interpreter, allow_missing=key == "runtime_python" and allow_missing_runtime)
    output = plan["output_root"]
    if not isinstance(output, str) or not output:
        raise ValueError("output_root must identify a dedicated local BO directory")
    root = base / Path(output).expanduser()
    input_paths = [settings_path, *(plan[k] for k in (
        "original_mesh", "campaign_template", "runtime_python", "evaluation_python", "cutter_executable"))]
    validate_output_root(root, input_paths)
    template_path = Path(plan["campaign_template"])
    campaign = read_json(template_path)
    overrides = plan["campaign_overrides"]
    allowed = {"cutter", "constraints", "batch_overrides", "execution", "comparison", "reuse"}
    if not isinstance(campaign, dict) or set(campaign) - allowed - {
            "schema_version", "original_mesh", "batch_template", "python_executable",
            "output_root", "candidate_sources"}:
        raise ValueError("Expected an unresolved campaign template")
    if (not isinstance(overrides, dict) or set(overrides) - allowed
            or any(not isinstance(value, dict) for value in overrides.values())
            or any(key in campaign and not isinstance(campaign[key], dict) for key in allowed)):
        raise ValueError("Invalid campaign_overrides or campaign sections")
    _merge(campaign, overrides)
    campaign.update(original_mesh=plan["original_mesh"], python_executable=plan["evaluation_python"],
                    output_root=str(root), batch_template=_file(campaign.get("batch_template"), template_path.parent),
                    candidate_sources={"explicit": [], "grid": {"normals": [], "position_fractions": []},
                                       "include_uncut_baseline": False})
    validate_output_root(root, [*input_paths, campaign["batch_template"]])
    cutter = campaign.setdefault("cutter", {})
    cutter.setdefault("repair_boundary", True)
    cutter["executable"] = plan["cutter_executable"]
    constraints = campaign.setdefault("constraints", {})
    constraints.update(require_both_sides=True, require_cut_boundary=True, topology_policy="disk_required")
    if constraints.get("max_parts", 8) < plan["target_part_count"]:
        raise ValueError("target_part_count exceeds campaign constraints.max_parts")
    execution = campaign.setdefault("execution", {})
    execution.update(threads=plan["threads"], max_candidates=1, fail_fast=False)
    if execution.get("max_total_parts", 80) < plan["target_part_count"]:
        raise ValueError("target_part_count exceeds campaign execution.max_total_parts")
    campaign.setdefault("comparison", {})["separate_part_count_groups"] = True
    reuse = campaign.setdefault("reuse", {})
    if reuse.get("search_campaigns") or reuse.get("legacy_runs"):
        raise ValueError("BO requires empty reuse.search_campaigns and reuse.legacy_runs")
    reuse.update(search_campaigns=[], legacy_runs=[], retry_failed=False)
    evaluation = plan["evaluation_overrides"]
    if not isinstance(evaluation, dict) or set(evaluation) - {"sample_count"}:
        raise ValueError("Set evaluation_seed in BO settings; evaluation_overrides accepts sample_count")
    if "sample_count" in evaluation:
        _integer(evaluation, "sample_count", 1)
    evaluation["seed"] = plan["evaluation_seed"]
    _merge(campaign.setdefault("batch_overrides", {}), {
        "execution": {"isolate_parts": True},
        "pipeline": {"display": False, "verify_saved_state": False},
        "fabrication": {"enabled": True},
        "evaluation": {**evaluation, "evaluate_input_target": True},
    })
    campaign["batch_overrides"]["fail_fast"] = True
    plan.update(output_root=str(root), campaign_config=campaign, settings_path=str(settings_path))
    return plan


_METADATA_PROBE = """
import importlib.metadata as md
import json, pathlib, platform, sys, sysconfig
python = pathlib.Path(sys.argv[1])
venv = python.parent.parent
config = venv / 'pyvenv.cfg'
lib = venv / (sysconfig.get_config_var('platlibdir') or 'lib')
paths = [str(p) for p in sorted(lib.glob('python*/site-packages'))] if config.is_file() else []
if not config.is_file() or any(line.strip().lower() == 'include-system-site-packages = true'
                               for line in config.read_text().splitlines()):
    paths += list(dict.fromkeys(sysconfig.get_paths()[name] for name in ('purelib', 'platlib')))
if len(sys.argv) == 3:
    print(json.dumps(paths))
    sys.exit(0)
versions = {}
for d in md.distributions(path=paths):
    name = d.metadata['Name']
    if name:
        versions.setdefault(name.lower().replace('_', '-'), d.version)
print(json.dumps({'python': list(sys.version_info[:3]), 'platform': platform.platform(),
                  'packages': versions}, sort_keys=True))
"""

_CONFIG_PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
sys.path.extend(json.loads(sys.argv[2]))
from cut_configuration_batch import resolve_config
from cut_configuration_comparison import _evaluation_spec
config, overrides = json.load(sys.stdin)
config = resolve_config(config)
print(json.dumps({'campaign': config, 'evaluation': _evaluation_spec(config, overrides)}, allow_nan=False))
"""

_PROBE_ENV = {"PATH": os.defpath, "LC_ALL": "C", "GIT_OPTIONAL_LOCKS": "0",
              "PYTHONDONTWRITEBYTECODE": "1"}


def runtime_metadata(python):
    """Read distribution metadata with site hooks and bytecode disabled."""
    completed = subprocess.run([python, "-I", "-S", "-B", "-c", _METADATA_PROBE, python],
                               cwd=Path(python).parent,
                               env=_PROBE_ENV,
                               capture_output=True, text=True, check=True, timeout=20)
    return json.loads(completed.stdout)


def _dependency_errors(metadata, *, require_gp=True, require_grid=False, require_mh=False):
    errors = []
    if metadata["python"] < [3, 10]:
        errors.append("Python >= 3.10")
    for package in (("botorch", "torch", "gpytorch", "numpy") if require_gp else ("numpy",)):
        if package not in metadata["packages"]:
            errors.append(package)
    if require_grid and "scipy" not in metadata["packages"]:
        errors.append("scipy")
    if require_mh and "emcee" not in metadata["packages"]:
        errors.append("emcee")
    return errors


def _file_fingerprints(plan):
    paths = {
        "mesh": plan["original_mesh"], "campaign_template": plan["campaign_template"],
        "batch_template": plan["campaign_config"]["batch_template"], "runtime_python": plan["runtime_python"],
        "evaluation_python": plan["evaluation_python"], "cutter": plan["cutter_executable"],
    }
    sources = ("", "_state", "_backend", "_proposals")
    if plan.get("local_grid") is not None:
        sources += ("_grid",)
    if plan.get("mh") is not None:
        sources += ("_mh",)
    for suffix in sources:
        source = SOURCE_DIR / f"plane_cut_bayesian_optimization{suffix}.py"
        paths[f"source{suffix}"] = str(source)
    return {name: {"path": path, "real_path": str(Path(path).resolve()),
                   "sha256": sha256(path) if Path(path).is_file() else None}
            for name, path in paths.items()}


def preview(settings_path):
    plan = load_settings(settings_path, allow_missing_runtime=True)
    metadata = runtime_metadata(plan["runtime_python"]) if Path(plan["runtime_python"]).is_file() else None
    evaluation_python = plan["evaluation_python"]
    # Use the interpreter's site-package directories without executing any .pth
    # file. The existing resolver imports only NumPy and standard-library code.
    paths = subprocess.run(
        [evaluation_python, "-I", "-S", "-B", "-c", _METADATA_PROBE, evaluation_python, "paths"],
        cwd=SOURCE_DIR, env=_PROBE_ENV,
        capture_output=True, text=True, check=True, timeout=20,
    )
    resolved = subprocess.run(
        [evaluation_python, "-I", "-S", "-B", "-c", _CONFIG_PROBE, str(SOURCE_DIR), paths.stdout],
        input=json.dumps([plan["campaign_config"], plan["evaluation_overrides"]]),
        cwd=SOURCE_DIR, env=_PROBE_ENV, capture_output=True, text=True, timeout=20,
    )
    if resolved.returncode:
        raise StateError(f"Campaign preview failed: {resolved.stderr.strip()}")
    errors = (_dependency_errors(metadata, require_gp=not _all_parameters_fixed(plan),
                                 require_grid=plan["local_grid"] is not None, require_mh=plan.get("mh") is not None)
              if metadata else ["BO Python path does not exist"])
    return {"settings": plan, "runtime": metadata, "dependency_errors": errors,
            "files": _file_fingerprints(plan), "resolved": json.loads(resolved.stdout)}


def _run_path(run_dir):
    run = Path(run_dir).expanduser()
    if not run.is_absolute() or not RUN_ID.fullmatch(run.name):
        raise StateError(f"Select an absolute BO run directory: {run_dir}")
    root = validate_output_root(run.parent)
    ensure_inside(root, run)
    if not run.is_dir():
        raise StateError(f"BO run does not exist: {run}")
    return run


def _run_manifest(run):
    manifest_path = ensure_inside(run, run / "run_manifest.json")
    marker = read_json(ensure_inside(run, run / "RUN_COMMITTED"))
    if (not manifest_path.is_file() or marker.get("run_id") != run.name
            or marker.get("manifest_sha256") != sha256(manifest_path)):
        raise StateError(f"BO run manifest disagrees with its commit: {run}")
    manifest = read_json(manifest_path)
    if (manifest.get("schema_version") != SCHEMA or manifest.get("run_id") != run.name
            or manifest.get("settings", {}).get("output_root") != str(run.parent)):
        raise StateError(f"BO manifest identity differs: {run}")
    return manifest


def launch_run(settings_path, *, run_dir=None):
    """Reserve the dedicated root and launch one isolated Run or Resume."""
    plan = load_settings(settings_path, allow_missing_runtime=True)
    if not Path(plan["runtime_python"]).is_file():
        raise StateError(f"BO Python is unavailable: {plan['runtime_python']}. Select a separate BO Python.")
    metadata = runtime_metadata(plan["runtime_python"])
    if missing := _dependency_errors(metadata, require_gp=not _all_parameters_fixed(plan),
                                     require_grid=plan["local_grid"] is not None, require_mh=plan.get("mh") is not None):
        raise StateError("BO runtime requirements missing: " + ", ".join(missing) +
                         ". Select a BO Python with the required packages.")
    files = _file_fingerprints(plan)
    mode = "resume" if run_dir else "run"
    run = _run_path(run_dir) if run_dir else None
    if run and run.parent != Path(plan["output_root"]):
        raise StateError("Resume path does not belong to the configured BO root")
    if run:
        frozen = _run_manifest(run)
        if (frozen["settings"], frozen["files"], frozen["runtime"]) != (plan, files, metadata):
            raise StateError("BO settings, inputs, code or runtime changed. Resume stopped.")
    root = initialize_root(Path(plan["output_root"]))
    with writer_lock(root) as descriptor:
        if run is None:
            run = root / f"bo_{uuid4().hex}"
            run.mkdir(mode=0o700)
            sync_dir(root)
        runtime = ensure_inside(run, run / "runtime")
        launch_id = uuid4().hex
        work = ensure_inside(run, runtime / f"launch_{launch_id}")
        work.mkdir(parents=True)
        sync_dir(work.parent)
        environment = isolated_environment(work, plan["threads"])
        request = work / "launch.json"
        atomic_json(request, {"mode": mode, "launch_id": launch_id, "run": str(run), "settings": plan,
                              "files": files, "runtime": metadata, "host": socket.gethostname(),
                              "cwd": str(work), "environment": environment, "requested_at": utc_now()})
        log_path = work / "controller.log"
        with log_path.open("xb") as log:
            process = subprocess.Popen(
                [plan["runtime_python"], "-B", "-s", str(Path(__file__).resolve()), "_worker",
                 str(request), str(descriptor)],
                cwd=work, env=environment, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, pass_fds=(descriptor,), start_new_session=True,
            )
        print(f"BO {mode}: {run}\nLog: {log_path}")
    return {"run_dir": run, "process": process, "log_path": log_path}


def _attempt_path(run, step):
    return ensure_inside(run, run / "attempts" / f"trial_{step:04d}")


def _verify_artifacts(run, artifacts, *, strict):
    if not isinstance(artifacts, dict):
        raise StateError("Invalid committed artifact map")
    diagnostics = []
    for relative, digest in artifacts.items():
        key = Path(relative)
        if key.is_absolute() or ".." in key.parts:
            raise StateError(f"Invalid artifact path: {relative}")
        try:
            path = ensure_inside(run, run / key)
            if not path.is_file() or sha256(path) != digest:
                raise StateError(f"Artifact is missing or its hash differs: {path}")
        except (OSError, StateError) as exc:
            if strict:
                raise StateError(str(exc)) from exc
            diagnostics.append(str(exc))
    return diagnostics


def _read_trial(run, folder, number, cursor, *, strict_artifacts):
    proposal_path = ensure_inside(run, folder / "proposal.json")
    proposal = read_json(proposal_path)
    if (proposal.get("run_id") != run.name or proposal.get("trial_number") != number
            or proposal.get("sobol_cursor_before") != cursor or type(proposal.get("sobol_cursor_after")) is not int
            or proposal["sobol_cursor_after"] < cursor):
        raise StateError(f"Invalid proposal identity or Sobol cursor: {proposal_path}")
    commit_path = ensure_inside(run, folder / "RESULT_COMMITTED")
    result, digest, diagnostics = None, None, []
    if commit_path.exists():
        marker = read_json(commit_path)
        name = marker.get("result")
        if (marker.get("trial_number") != number or marker.get("proposal_sha256") != sha256(proposal_path)
                or not isinstance(name, str) or not re.fullmatch(r"result(?:_[0-9]+)?\.json", name)):
            raise StateError(f"Invalid trial commit: {commit_path}")
        result_path = ensure_inside(run, folder / name)
        if not result_path.is_file() or sha256(result_path) != marker.get("result_sha256"):
            raise StateError(f"Result disagrees with commit: {result_path}")
        diagnostics = _verify_artifacts(run, marker.get("artifacts"), strict=strict_artifacts)
        result, digest = read_json(result_path), sha256(commit_path)
        if result.get("trial_number") != number or result.get("run_id") != run.name:
            raise StateError(f"Result identity differs: {result_path}")
    return {"proposal": proposal, "result": result, "commit_sha256": digest, "artifact_diagnostics": diagnostics}


def _read_trials(run, budget, *, strict_artifacts, batch_size=1):
    attempts = ensure_inside(run, run / "attempts")
    if not attempts.is_dir():
        raise StateError(f"Trial ledger directory is missing: {attempts}")
    folders = sorted((path for path in attempts.iterdir() if not path.name.startswith(".")),
                     key=lambda path: int(path.name[6:]) if re.fullmatch(r"trial_\d+", path.name) else -1)
    if len(folders) > budget:
        raise StateError("The ledger exceeds the frozen trial budget")
    if batch_size > 1:
        return _read_batch_trials(run, folders, budget, batch_size, strict_artifacts=strict_artifacts)
    trials = []
    cursor = 0
    for number, folder in enumerate(folders, 1):
        if folder != _attempt_path(run, number) or not folder.is_dir() or (
                trials and trials[-1]["result"] is None):
            raise StateError(f"Trial ledger is not contiguous at {folder}")
        trial = _read_trial(run, folder, number, cursor, strict_artifacts=strict_artifacts)
        cursor = trial["proposal"]["sobol_cursor_after"]
        trials.append(trial)
    return trials


def _batch_path(run, number):
    return ensure_inside(run, run / "batches" / f"batch_{number:04d}.json")


def _read_batch_trials(run, folders, budget, batch_size, *, strict_artifacts):
    batches = ensure_inside(run, run / "batches")
    if not batches.is_dir():
        raise StateError(f"Batch ledger directory is missing: {batches}")
    records = sorted((path for path in batches.iterdir() if not path.name.startswith(".")),
                     key=lambda path: int(path.stem[6:]) if re.fullmatch(r"batch_\d+\.json", path.name) else -1)
    materialized = set(folders)
    trials, cursor = [], 0
    previous_pending = False
    for batch, path in enumerate(records, 1):
        if path != _batch_path(run, batch) or previous_pending:
            raise StateError(f"Batch ledger is not contiguous at {path}")
        data = read_json(path)
        proposals = data.get("proposals")
        if (data.get("run_id") != run.name or data.get("schema_version") != SCHEMA
                or not isinstance(proposals, list) or not 1 <= len(proposals) <= min(batch_size, budget - len(trials))):
            raise StateError(f"Invalid BO batch plan: {path}")
        size, digest = len(proposals), sha256(path)
        for position, proposal in enumerate(proposals, 1):
            number = len(trials) + 1
            if (not isinstance(proposal, dict) or proposal.get("run_id") != run.name
                    or proposal.get("trial_number") != number or proposal.get("batch_number") != batch
                    or proposal.get("batch_position") != position or proposal.get("batch_size") != size
                    or proposal.get("sobol_cursor_before") != cursor
                    or type(proposal.get("sobol_cursor_after")) is not int or proposal["sobol_cursor_after"] < cursor):
                raise StateError(f"Invalid proposal identity or Sobol cursor in batch plan: {path}")
            folder = _attempt_path(run, number)
            trial = {"proposal": proposal, "result": None, "commit_sha256": None, "artifact_diagnostics": []}
            if folder in materialized:
                materialized.remove(folder)
                trial = _read_trial(run, folder, number, cursor, strict_artifacts=strict_artifacts)
                if trial["proposal"] != proposal:
                    raise StateError(f"Trial proposal differs from the batch plan: {folder}")
            cursor = proposal["sobol_cursor_after"]
            trials.append({**trial, "batch_sha256": digest})
        previous_pending = any(t["result"] is None for t in trials[-size:])
    if materialized:
        raise StateError(f"Trial directories lack a batch plan: {sorted(materialized)}")
    return trials


def _scores(trials, *, use_raw=False):
    observations = []
    for trial in trials:
        proposal, result = trial["proposal"], trial["result"]
        if result is not None and result["normalized_rms"] is not None:
            plane = proposal["plane"]
            observations.append({"trial_number": proposal["trial_number"], "candidate_id": plane["candidate_id"],
                                 "unit": plane["raw_unit" if use_raw else "unit"],
                                 "normalized_rms": result["normalized_rms"]})
    return observations


def training_observations(trials, *, use_raw=False, impute_failures=True):
    """Derive GP targets from the committed ledger at the current trial prefix."""
    observed = _scores(trials, use_raw=use_raw)
    if not impute_failures:
        return [{**row, "imputed": False} for row in observed]
    if not observed:
        return []
    worst_rms = max(row["normalized_rms"] for row in observed)
    training = [{**row, "imputed": False} for row in observed]
    units = {tuple(row["unit"]) for row in observed}
    candidates = {row["candidate_id"] for row in observed if row["candidate_id"] is not None}
    for trial in trials:
        proposal, result = trial["proposal"], trial["result"]
        if (result is None or result["normalized_rms"] is not None
                or proposal.get("proposal_source") == "proposal_exhausted"):
            continue
        plane = proposal["plane"]
        unit = plane.get("raw_unit") if use_raw else plane.get("unit") or plane.get("raw_unit")
        candidate = plane.get("candidate_id")
        if not isinstance(unit, (list, tuple)) or len(unit) != 3 or not all(
                _finite(value) and 0 <= value <= 1 for value in unit):
            continue
        if tuple(unit) in units or candidate in candidates:
            continue
        training.append({"trial_number": proposal["trial_number"], "candidate_id": candidate,
                         "unit": unit, "normalized_rms": worst_rms, "imputed": True})
        units.add(tuple(unit))
        if candidate is not None:
            candidates.add(candidate)
    return sorted(training, key=lambda row: row["trial_number"])


def _training_rows(manifest, trials):
    plan = manifest["settings"]
    legacy = manifest.get("training_policy", LEGACY_TRAINING_POLICY) == LEGACY_TRAINING_POLICY
    return training_observations(trials, use_raw=bool(plan.get("fixed_parameters")),
                                 impute_failures=legacy and _refinement_stage(plan) is None)


def _ledger_summary(trials):
    committed = [trial for trial in trials if trial["result"] is not None]
    pending = next((trial["proposal"]["trial_number"] for trial in trials if trial["result"] is None), None)
    results = [trial["result"] for trial in committed]
    candidate_counts = {
        "cutter_candidate_count": sum(result["counts"]["cutter_launches"] > 0 for result in results),
        "heavy_candidate_count": sum(result["counts"]["heavy_launches"] > 0 for result in results),
    }
    return {
        "total_attempted": len(trials), "completed": len(results),
        "observed_count": len(_scores(trials)),
        "verified_count": sum(result["verified_eligible"] for result in results),
        **candidate_counts,
        **{key: sum(result["counts"][key] for result in results) for key in COUNT_FIELDS},
        "sobol_cursor": trials[-1]["proposal"]["sobol_cursor_after"] if trials else 0,
        "latest_commit": committed[-1]["commit_sha256"] if committed else None,
        "pending_trial": pending,
    }


def _batch_summary(trials):
    return {**_ledger_summary(trials),
            "pending_trials": [t["proposal"]["trial_number"] for t in trials if t["result"] is None],
            "trial_commits": {str(t["proposal"]["trial_number"]): t["commit_sha256"]
                              for t in trials if t["result"] is not None},
            "batch_plans": [t["batch_sha256"] for t in trials if t["proposal"]["batch_position"] == 1]}


def _checkpoint(run, trials, status, reason=None, *, batched=False, running=()):
    summary = {**_batch_summary(trials), "running_trials": sorted(running)} if batched else _ledger_summary(trials)
    if batched:
        for stage in REFINEMENT_SETTINGS:
            path = _refinement_plan_path(run, stage)
            if path.is_file():
                summary.update(stage=stage, **{f"{stage}_plan_sha256": sha256(path)})
                break
    data = {"schema_version": SCHEMA, "run_id": run.name, "status": status, "reason": reason,
            "updated_at": utc_now(), **summary}
    atomic_json(run / "checkpoint.json", data, replace=True)
    return data


def _check_checkpoint(run, saved, trials, *, batch_size=1):
    if saved.get("schema_version") != SCHEMA or saved.get("run_id") != run.name:
        raise StateError(f"Invalid checkpoint identity: {run}")
    if batch_size > 1:
        return _check_batch_checkpoint(run, saved, trials)
    expected = _ledger_summary(trials)
    prefix_size, done = saved.get("total_attempted"), saved.get("completed")
    if (type(prefix_size) is not int or type(done) is not int or not 0 <= done <= prefix_size <= len(trials)
            or len(trials) - prefix_size + expected["completed"] - done > 1
            or prefix_size - done > 1):
        raise StateError(f"Checkpoint disagrees with the durable ledger: {run}")
    prefix = [dict(trial) for trial in trials[:prefix_size]]
    if done < prefix_size:
        prefix[-1].update(result=None, commit_sha256=None)
    summary = _ledger_summary(prefix)
    if any(saved.get(key) != value for key, value in summary.items()):
        raise StateError(f"Checkpoint hashes or counters disagree with the durable ledger: {run}")
    return expected


def _check_batch_checkpoint(run, saved, trials):
    expected = _batch_summary(trials)
    committed = saved.get("trial_commits")
    count = saved.get("total_attempted")
    running = saved.get("running_trials")
    if (not isinstance(committed, dict) or type(count) is not int or not 0 <= count <= len(trials)
            or not isinstance(running, list) or any(type(number) is not int for number in running)
            or sorted(set(running)) != running or (running and saved.get("status") != "running")
            or any(expected["trial_commits"].get(number) != digest for number, digest in committed.items())):
        raise StateError(f"Invalid batched checkpoint: {run}")
    prefix = [dict(trial) for trial in trials[:count]]
    for trial in prefix:
        if str(trial["proposal"]["trial_number"]) not in committed:
            trial.update(result=None, commit_sha256=None)
    summary = _batch_summary(prefix)
    # Publication can be one batch plan or one result ahead of the checkpoint.
    # A batch plan always becomes durable before any of its evaluations launch.
    added = trials[count:]
    new_commits = len(expected["trial_commits"]) - len(committed)
    if (any(saved.get(key) != value for key, value in summary.items())
            or not set(running).issubset(summary["pending_trials"])
            or (prefix and prefix[-1]["proposal"]["batch_position"] != prefix[-1]["proposal"]["batch_size"])
            or new_commits > 1
            or (added and (summary["pending_trials"] or new_commits
                           or len(added) != added[0]["proposal"]["batch_size"]))):
        raise StateError(f"Checkpoint hashes or counters disagree with the durable batch ledger: {run}")
    return {**expected, "running_trials": [number for number in running if number in expected["pending_trials"]]}


def browse_run(run_dir, *, strict_artifacts=False):
    """Verify a snapshot of committed JSON and references using only the standard library."""
    run = _run_path(run_dir)
    manifest = _run_manifest(run)
    return _result_snapshot(run, manifest, strict_artifacts=strict_artifacts)


def _refinement_plan_path(run, stage):
    return ensure_inside(run, run / f"{stage}_plan.json")


def _read_refinement_plan(run, stage, limit):
    path = _refinement_plan_path(run, stage)
    if not path.exists():
        return None
    data = read_json(path)
    if (not isinstance(data, dict) or data.get("run_id") != run.name or data.get("schema_version") != SCHEMA
            or not isinstance(data.get("proposals"), list) or len(data["proposals"]) > limit
            or not isinstance(data.get("regions" if stage == "grid" else "start_trial_numbers"), list)):
        raise StateError(f"Invalid {stage} plan: {path}")
    return data, sha256(path)


def _best_trial(trials):
    best = min(_scores(trials), key=lambda row: (row["normalized_rms"], row["trial_number"]), default=None)
    return best["trial_number"] if best is not None else None


def _refinement_snapshot(run, plan, checkpoint, trials, draft, stage):
    split = plan["max_attempts"]
    bo, local = trials[:split], trials[split:]
    digest_key = f"{stage}_plan_sha256"
    if (any(t["proposal"].get("stage") != stage for t in local)
            or any(t["proposal"].get("stage", "bo") != "bo" for t in bo)):
        raise StateError(f"Invalid BO or {stage} trial sequence: {run}")
    if draft is None:
        if local or checkpoint.get(digest_key) or checkpoint["status"] == "finished":
            raise StateError(f"Missing {stage} plan: {run}")
        checkpoint["stage"] = "bo"
        return None
    data, digest = draft
    if (checkpoint.get(digest_key, digest) != digest or len(bo) != plan["max_attempts"]
            or any(t["result"] is None for t in bo)
            or (local and [t["proposal"] for t in local] != data["proposals"])
            or (checkpoint["status"] == "finished" and
                (len(local) != len(data["proposals"]) or any(t["result"] is None for t in local)))):
        raise StateError(f"{stage} plan disagrees with its checkpoint or proposals: {run}")
    checkpoint["stage"] = stage
    return {**{key: value for key, value in data.items() if key != "proposals"},
            "status": data.get("reason") or checkpoint["status"],
            "planned": len(data["proposals"]), "completed": sum(t["result"] is not None for t in local),
            "best_trial_number": _best_trial(trials), "bo_best_trial_number": _best_trial(bo),
            f"{stage}_best_trial_number": _best_trial(local)}


def _result_snapshot(run, manifest, *, strict_artifacts):
    plan = manifest["settings"]
    budget, batch_size = _ledger_limits(plan)
    stage = _refinement_stage(plan)
    checkpoint_path = ensure_inside(run, run / "checkpoint.json")
    # A writer can publish a new checkpoint between the reads. Retry that snapshot.
    for _ in range(3):
        saved = read_json(checkpoint_path)
        trials = _read_trials(run, budget, strict_artifacts=strict_artifacts, batch_size=batch_size)
        draft = _read_refinement_plan(run, stage, plan[REFINEMENT_SETTINGS[stage]]["max_attempts"]) if stage else None
        if saved == read_json(checkpoint_path):
            checkpoint = {**saved, **_check_checkpoint(run, saved, trials, batch_size=batch_size)}
            result = {"run_dir": run, "manifest": manifest, "checkpoint": checkpoint, "trials": trials, "grid": None}
            if stage:
                result[stage] = _refinement_snapshot(run, plan, checkpoint, trials, draft, stage)
            return result
    raise StateError("Checkpoint changed during Browse. Refresh the results.")


def _new_ledger(run, manifest):
    attempts = ensure_inside(run, run / "attempts")
    attempts.mkdir()
    batched = _ledger_limits(manifest["settings"])[1] > 1
    if batched:
        ensure_inside(run, run / "batches").mkdir()
    _checkpoint(run, [], "ready", batched=batched)
    manifest_path = run / "run_manifest.json"
    atomic_json(manifest_path, manifest)
    atomic_json(run / "RUN_COMMITTED", {"run_id": run.name, "manifest_sha256": sha256(manifest_path)})


def _write_proposal(run, proposal):
    path = _attempt_path(run, proposal["trial_number"])
    staging = Path(tempfile.mkdtemp(prefix=".proposal_", dir=path.parent))
    atomic_json(staging / "proposal.json", proposal)
    publish_directory(staging, path)


def _commit(run, folder, result):
    artifacts, parents = {}, set()
    for path in result.pop("artifacts", []):
        path = ensure_inside(run, Path(path))
        if not path.is_file():
            raise StateError(f"Cannot commit missing artifact: {path}")
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        artifacts[path.relative_to(run).as_posix()] = sha256(path)
        parents.update(parent for parent in path.parents if parent.is_relative_to(run))
    for parent in sorted(parents, key=lambda path: -len(path.parts)):
        sync_dir(parent)
    version = 1
    path = folder / "result.json"
    while path.exists() or path.is_symlink():
        version += 1
        path = folder / f"result_{version:04d}.json"
    atomic_json(path, result)
    atomic_json(folder / "RESULT_COMMITTED", {
        "trial_number": result["trial_number"], "proposal_sha256": sha256(folder / "proposal.json"),
        "result": path.name, "result_sha256": sha256(path), "artifacts": artifacts,
    })


def adopt_observation(row, proposal, conditions, target_part_count):
    """Trust the existing comparison scalar only when its full group agrees."""
    if not isinstance(row, dict):
        return None, "missing_comparison_row"
    if row.get("candidate_id") != proposal["plane"].get("candidate_id"):
        return None, "candidate_mismatch"
    for key in ("comparison_group", "group_signature", "evaluation_spec"):
        if key not in conditions or row.get(key) != conditions[key]:
            return None, f"{key}_mismatch"
    if row.get("K") != target_part_count:
        return None, "part_count_mismatch"
    value = row.get("normalized_rms")
    if row.get("observed_eligible") is not True:
        return None, "observed_ineligible"
    if not _finite(value) or value < 0:
        return None, "invalid_normalized_rms"
    return float(value), None


def _sanitize_floats(value, diagnostics, field="result"):
    if isinstance(value, dict):
        return {key: _sanitize_floats(item, diagnostics, f"{field}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_floats(item, diagnostics, f"{field}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, float) and not math.isfinite(value):
        diagnostics.append(field)
        return None
    return value


def _evaluate(trial_dir, proposal, backend, manifest, *, resumed=False):
    plan, conditions = manifest["settings"], manifest["inspection"]["comparison_conditions"]
    plane = proposal["plane"]
    geometry_status = ("proposal_exhausted" if proposal.get("proposal_source") == "proposal_exhausted"
                       else plane["geometry_status"])
    begin = time.monotonic()
    if geometry_status == "ready":
        evaluated = backend.evaluate(trial_dir, proposal)
    else:
        evaluated = {"geometry_status": geometry_status, "evaluation_status": "not_run",
                     "reason": plane.get("geometry_reason") or proposal.get("proposal_reason")}
    row = evaluated.get("row")
    rms, diagnostic = adopt_observation(row, proposal, conditions, plan["target_part_count"])
    counts = {**dict.fromkeys(COUNT_FIELDS, 0), **evaluated.get("counts", {})}
    if any(type(counts[key]) is not int or counts[key] < 0 for key in COUNT_FIELDS):
        raise StateError("Invalid backend launch counters")
    elapsed = time.monotonic() - begin
    proposal_seconds = proposal.get("proposal_seconds")
    result = {**evaluated, "trial_number": proposal["trial_number"], "run_id": proposal["run_id"],
            "committed_at": utc_now(), "row": row, "normalized_rms": rms, "observed_eligible": rms is not None,
            "verified_eligible": rms is not None and row.get("verified_eligible") is True,
            "score_reason": diagnostic, "counts": counts, "status": "finished", "resumed": resumed,
            "timings": {**evaluated.get("timings", {}), "evaluation_session_seconds": elapsed,
                        "wall_seconds": (proposal_seconds + elapsed if not resumed and proposal_seconds is not None else None),
                        "proposal_seconds": proposal_seconds,
                        "gp_fit_seconds": proposal.get("fit_elapsed_seconds")}}
    nonfinite_fields = []
    result = _sanitize_floats(result, nonfinite_fields)
    if nonfinite_fields:
        result["nonfinite_fields"] = nonfinite_fields
    return result


def _stamp_proposal(run, proposal, number, seconds):
    proposal.update(run_id=run.name, trial_number=number, step=number, created_at=utc_now(),
                    candidate=proposal["plane"].get("candidate"), proposal_seconds=seconds)


def _run_sequential(run, manifest, backend, proposer, trials, transition):
    plan = manifest["settings"]
    while len(trials) < plan["max_attempts"] or (trials and trials[-1]["result"] is None):
        resumed = bool(trials and trials[-1]["result"] is None)
        if resumed:
            proposal = trials[-1]["proposal"]
        else:
            step = len(trials) + 1
            cursor = trials[-1]["proposal"]["sobol_cursor_after"] if trials else 0
            begin = time.monotonic()
            proposal = proposer([trial["proposal"] for trial in trials], _training_rows(manifest, trials),
                                trial_number=step, sobol_cursor=cursor)
            _stamp_proposal(run, proposal, step, time.monotonic() - begin)
            _write_proposal(run, proposal)
            trials.append({"proposal": proposal, "result": None, "commit_sha256": None})
            _checkpoint(run, trials, "running")
            transition("proposed", proposal)
        folder = _attempt_path(run, proposal["trial_number"])
        print(f"Trial {proposal['trial_number']}/{plan['max_attempts']}: {proposal.get('proposal_source')}", flush=True)
        result = _evaluate(folder, proposal, backend, manifest, resumed=resumed)
        transition("evaluated", proposal)
        _commit(run, folder, result)
        transition("committed", proposal)
        trials[-1].update(result=result, commit_sha256=sha256(folder / "RESULT_COMMITTED"))
        _checkpoint(run, trials, "running")


def _stamp_batch(run, trials, proposals, elapsed, stage):
    step = len(trials) + 1
    batch = trials[-1]["proposal"]["batch_number"] + 1 if trials else 1
    cursor = trials[-1]["proposal"]["sobol_cursor_after"] if trials else 0
    size = len(proposals)
    for position, proposal in enumerate(proposals, 1):
        if stage in REFINEMENT_SETTINGS:
            proposal.update(sobol_cursor_before=cursor, sobol_cursor_after=cursor)
        if (proposal.get("sobol_cursor_before") != cursor or type(proposal.get("sobol_cursor_after")) is not int
                or proposal["sobol_cursor_after"] < cursor):
            raise StateError(f"Invalid Sobol cursor in proposed batch {batch}")
        cursor = proposal["sobol_cursor_after"]
        _stamp_proposal(run, proposal, step + position - 1, elapsed if position == 1 else None)
        proposal.update(batch_number=batch, batch_position=position, batch_size=size, stage=stage)


def _publish_batch(run, trials, proposals):
    batch = proposals[0]["batch_number"]
    path = _batch_path(run, batch)
    atomic_json(path, {"schema_version": SCHEMA, "run_id": run.name, "proposals": proposals})
    digest = sha256(path)
    trials.extend({"proposal": proposal, "result": None, "commit_sha256": None, "batch_sha256": digest}
                  for proposal in proposals)
    _checkpoint(run, trials, "running", batched=True)
    return [proposal["trial_number"] for proposal in proposals]


def _propose_batch(run, manifest, trials, proposer):
    plan = manifest["settings"]
    step = len(trials) + 1
    cursor = trials[-1]["proposal"]["sobol_cursor_after"] if trials else 0
    size = min(_batch_size(plan), plan["max_attempts"] - len(trials))
    sobol_remaining = plan.get("initial_sobol_attempts", 0) - len(trials)
    if sobol_remaining > 0:
        size = min(size, sobol_remaining)
    begin = time.monotonic()
    proposals = proposer([t["proposal"] for t in trials], _training_rows(manifest, trials),
                         trial_number=step, sobol_cursor=cursor, batch_size=size)
    if len(proposals) != size:
        raise StateError(f"Expected {size} proposals starting at trial {step}")
    _stamp_batch(run, trials, proposals, time.monotonic() - begin, "bo")
    return _publish_batch(run, trials, proposals)


def _evaluate_batch(run, manifest, backend, trials, pending, transition, stop_event, *, resumed):
    plan = manifest["settings"]
    waiting = deque(pending)
    active = {}
    stage = trials[pending[0] - 1]["proposal"].get("stage", "bo")
    phase = plan[REFINEMENT_SETTINGS[stage]] if stage in REFINEMENT_SETTINGS else plan
    workers = min(phase.get("parallel_candidates", 1), len(waiting))
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bo-candidate")

    def record(number, result, *, report_transition=True):
        trial = trials[number - 1]
        proposal = trial["proposal"]
        folder = _attempt_path(run, number)
        if report_transition:
            transition("evaluated", proposal)
        _commit(run, folder, result)
        if report_transition:
            transition("committed", proposal)
        trial.update(result=result, commit_sha256=sha256(folder / "RESULT_COMMITTED"))
        running = [n for n in active.values() if trials[n - 1]["result"] is None]
        _checkpoint(run, trials, "running", batched=True, running=running)

    try:
        while waiting or active:
            if stop_event.is_set():
                raise KeyboardInterrupt
            while waiting and len(active) < workers:
                number = waiting.popleft()
                proposal = trials[number - 1]["proposal"]
                folder = _attempt_path(run, number)
                if not folder.exists():
                    _write_proposal(run, proposal)
                print(f"{stage.upper()} batch {proposal['batch_number']}, trial {number}: "
                      f"{proposal.get('proposal_source')}", flush=True)
                future = executor.submit(_evaluate, folder, proposal, backend, manifest, resumed=resumed)
                active[future] = number
            _checkpoint(run, trials, "running", batched=True, running=active.values())
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=active.__getitem__):
                record(active[future], future.result())
                del active[future]
    except BaseException as exc:
        stop_event.set()
        executor.shutdown(wait=True, cancel_futures=True)
        if isinstance(exc, (KeyboardInterrupt, Exception)):
            # A signal can arrive after publishing a result but before its checkpoint.
            trials[:] = browse_run(run, strict_artifacts=True)["trials"]
            _checkpoint(run, trials, "running", batched=True)
            completed = [(number, future) for future, number in active.items()
                         if not future.cancelled() and future.exception() is None and trials[number - 1]["result"] is None]
            active.clear()
            for number, future in sorted(completed):
                record(number, future.result(), report_transition=False)
        raise
    else:
        executor.shutdown(wait=True)


def _run_batches(run, manifest, backend, proposer, trials, transition, stop_event):
    plan = manifest["settings"]
    pending = [t["proposal"]["trial_number"] for t in trials[:plan["max_attempts"]] if t["result"] is None]
    while pending or len(trials) < plan["max_attempts"]:
        if stop_event.is_set():
            raise KeyboardInterrupt
        resumed = bool(pending)
        if not resumed:
            pending = _propose_batch(run, manifest, trials, proposer)
            for number in pending:
                transition("proposed", trials[number - 1]["proposal"])
        _evaluate_batch(run, manifest, backend, trials, pending, transition, stop_event, resumed=resumed)
        pending = []


def _run_refinement(run, manifest, backend, planner, trials, transition, stop_event, stage):
    plan = manifest["settings"][REFINEMENT_SETTINGS[stage]]
    saved = _read_refinement_plan(run, stage, plan["max_attempts"])
    if saved is None:
        if stop_event.is_set():
            raise KeyboardInterrupt
        begin = time.monotonic()
        draft = planner(_training_rows(manifest, trials), [t["proposal"] for t in trials])
        proposals = draft["proposals"]
        if len(proposals) > plan["max_attempts"]:
            raise StateError(f"{stage} plan exceeds the configured evaluation budget")
        _stamp_batch(run, trials, proposals, time.monotonic() - begin, stage)
        draft = {**draft, "schema_version": SCHEMA, "run_id": run.name}
        atomic_json(_refinement_plan_path(run, stage), draft)
        _checkpoint(run, trials, "running", batched=True)
    else:
        draft = saved[0]
    if draft["proposals"] and len(trials) == manifest["settings"]["max_attempts"]:
        pending = _publish_batch(run, trials, draft["proposals"])
        for number in pending:
            transition("proposed", trials[number - 1]["proposal"])
    else:
        pending = [t["proposal"]["trial_number"] for t in trials if t["result"] is None]
    if pending:
        _evaluate_batch(run, manifest, backend, trials, pending, transition, stop_event, resumed=saved is not None)


def run_trials(run, manifest, backend, proposer, *, batch_proposer=None, grid_planner=None, mh_planner=None, stop_event=None,
               on_transition=None):
    """Drive the frozen sequential or batch plan. Caller owns the writer lock."""
    plan = manifest["settings"]
    batched = _ledger_limits(plan)[1] > 1
    stage = _refinement_stage(plan)
    trials = browse_run(run, strict_artifacts=True)["trials"]
    _checkpoint(run, trials, "running", batched=batched)
    transition = on_transition or (lambda *_: None)
    try:
        if batched:
            stop_event = stop_event if stop_event is not None else Event()
            _run_batches(run, manifest, backend, batch_proposer, trials, transition, stop_event)
            if stage:
                planner = grid_planner if stage == "grid" else mh_planner
                _run_refinement(run, manifest, backend, planner, trials, transition, stop_event, stage)
        else:
            _run_sequential(run, manifest, backend, proposer, trials, transition)
    except KeyboardInterrupt:
        latest = browse_run(run, strict_artifacts=True)["trials"]
        _checkpoint(run, latest, "interrupted", "operator_interrupt", batched=batched)
        raise
    except Exception as exc:
        latest = browse_run(run, strict_artifacts=True)["trials"]
        _checkpoint(run, latest, "blocked", str(exc), batched=batched)
        raise
    count = len(_scores(trials))
    fixed_plane = _all_parameters_fixed(plan)
    reason = "fixed_parameters_evaluated" if fixed_plane else "budget_exhausted"
    if stage:
        reason = f"bo_{stage}_completed" if count else "no_valid_rms"
        if stage == "mh":
            draft, _ = _read_refinement_plan(run, stage, plan["mh"]["max_attempts"])
            reason = draft["reason"] or reason
    checkpoint = _checkpoint(run, trials, "finished", reason, batched=batched)
    if stage:
        label = "local grid" if stage == "grid" else "MH"
        print(f"BO and {label} finished. Observed {count} of {len(trials)} trials. "
              f"Best trial: {_best_trial(trials)}", flush=True)
    elif fixed_plane:
        print(f"Fixed-parameter evaluation finished. Observed {count} of {len(trials)} trials.", flush=True)
    else:
        print(f"Budget exhausted. Observed {count} of {len(trials)} trials "
              f"(GP minimum {plan['min_valid_observations']}).", flush=True)
    return checkpoint


def _worker(request_path, lock_descriptor):
    request = read_json(request_path)
    run = _run_path(request["run"])
    lock = run.parent / ".writer.lock"
    if not os.path.samestat(os.fstat(lock_descriptor), lock.stat(follow_symlinks=False)):
        raise StateError("Worker is missing its writer lock")
    try:
        fcntl.flock(lock_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise StateError("The writer lock belongs to another process") from exc
    ensure_inside(run, Path(request_path))
    if Path.cwd() != Path(request["cwd"]) or any(os.environ.get(k) != v for k, v in request["environment"].items()):
        raise StateError("Worker is outside its frozen runtime")
    request_file = Path(request_path)
    atomic_json(request_file.parent / "controller_identity.json", {
        "launch_id": request["launch_id"], "host": socket.gethostname(), "pid": os.getpid(),
        "process_group": os.getpgrp(), "started_at": utc_now(), "request_sha256": sha256(request_file),
    })
    plan = request["settings"]
    if (request["files"] != _file_fingerprints(plan) or request["runtime"] != runtime_metadata(plan["runtime_python"])):
        raise StateError("File or runtime fingerprint changed between launch and startup")

    # Import only in the dedicated BO process, before starting any cutter or solver.
    if not _all_parameters_fixed(plan):
        import torch
        from botorch.acquisition.analytic import LogExpectedImprovement
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.optim import optimize_acqf
        from gpytorch.mlls import ExactMarginalLogLikelihood

        if not all((LogExpectedImprovement, fit_gpytorch_mll, SingleTaskGP, optimize_acqf,
                    ExactMarginalLogLikelihood)):
            raise StateError("Required BoTorch/GPyTorch API is unavailable")
        torch.set_num_threads(plan["threads"])
        torch.set_num_interop_threads(1)
    from functools import partial
    from plane_cut_bayesian_optimization_backend import CampaignBackend
    from plane_cut_bayesian_optimization_proposals import PlaneGeometry, fit_final_bo, propose, propose_batch

    stop_event = Event() if _ledger_limits(plan)[1] > 1 else None
    backend = CampaignBackend(plan, Path(request["cwd"]) / "evaluation", stop_event=stop_event)
    inspection = dict(backend.inspect())
    mesh = inspection.pop("mesh")
    geometry = PlaneGeometry(mesh["vertices"], mesh["faces"], inspection["input_manifest"], plan["u_bounds"],
                             catalog_candidate=backend.identify)
    if request["mode"] == "run":
        manifest = {"schema_version": SCHEMA, "run_id": run.name, "settings": plan, "inspection": inspection,
                    "files": request["files"], "runtime": request["runtime"], "created_at": utc_now(),
                    "training_policy": TRAINING_POLICY}
        _new_ledger(run, manifest)
    else:
        manifest = _run_manifest(run)
        if any(manifest[key] != request[key] for key in ("settings", "files", "runtime")) or manifest["inspection"] != inspection:
            raise StateError("Evaluation environment or frozen numerical conditions changed. Resume stopped.")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)

    def grid_planner(observations, prior_proposals):
        from plane_cut_bayesian_optimization_grid import plan_grid

        gp, fit = fit_final_bo(plan, observations, through_trial=len(prior_proposals))
        return {**plan_grid(geometry, plan, observations, prior_proposals, gp), "final_fit": fit}

    mh_planner = None
    if plan.get("mh") is not None:
        from emcee.moves import MHMove
        from plane_cut_bayesian_optimization_mh import plan_mh_stage

        if not callable(MHMove):
            raise StateError("Required emcee MHMove API is unavailable")
        mh_planner = partial(plan_mh_stage, geometry, plan, stop_event=stop_event)

    try:
        run_trials(run, manifest, backend, partial(propose, plan, geometry),
                   batch_proposer=partial(propose_batch, plan, geometry), grid_planner=grid_planner,
                   mh_planner=mh_planner, stop_event=stop_event)
    except KeyboardInterrupt:
        saved = browse_run(run, strict_artifacts=True)
        checkpoint = saved["checkpoint"]
        if checkpoint["status"] == "interrupted":
            for trial in saved["trials"]:
                if trial["result"] is None:
                    proposal = trial["proposal"]
                    backend.certify_interruption(_attempt_path(run, proposal["trial_number"]), proposal)
            atomic_json(run / "PAUSE_QUIESCENT", {"run_id": run.name, "host": socket.gethostname(),
                        "checkpoint_sha256": sha256(run / "checkpoint.json"), "created_at": utc_now()}, replace=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preview", "_worker"))
    parser.add_argument("path")
    parser.add_argument("lock_descriptor", type=int, nargs="?")
    args = parser.parse_args()
    if args.action == "preview":
        print(json.dumps(preview(args.path), ensure_ascii=False, indent=2))
    else:
        _worker(args.path, args.lock_descriptor)

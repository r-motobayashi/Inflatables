"""Notebook entry points and sequential controller for plane-cut BO."""

from __future__ import annotations

import argparse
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
import time
from uuid import uuid4

from plane_cut_bayesian_optimization_state import (
    REPOSITORY, StateError, atomic_json, ensure_inside, initialize_root, isolated_environment,
    publish_directory, read_json, sha256, sync_dir, utc_now, validate_output_root, writer_lock,
)


SOURCE_DIR = Path(__file__).resolve().parent
SCHEMA = 1
TRAINING_POLICY = "worst_observed_rms"
RUN_ID = re.compile(r"bo_[0-9a-f]{32}\Z")
COUNT_FIELDS = ("cutter_launches", "heavy_launches", "part_launches", "reuse_count", "launch_unknown")
DEFAULTS = {
    "schema_version": SCHEMA,
    "initial_sobol_attempts": 8, "max_attempts": 20, "min_valid_observations": 5,
    "u_bounds": [0.05, 0.95], "seed": 20261025, "evaluation_seed": 20261025,
    "target_part_count": 2, "num_restarts": 10, "raw_samples": 128,
    "max_sobol_fallback": 32, "prediction_resolution": 25,
    "prediction_slices": [0.25, 0.5, 0.75], "threads": 1,
    "original_mesh": None, "campaign_template": None, "runtime_python": None,
    "evaluation_python": None, "cutter_executable": None, "output_root": None,
    "campaign_overrides": {}, "evaluation_overrides": {},
}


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
    _integer(plan, "max_attempts", 2)
    _integer(plan, "initial_sobol_attempts", 1, plan["max_attempts"])
    _integer(plan, "min_valid_observations", 2, plan["max_attempts"])
    for name in ("target_part_count", "num_restarts", "raw_samples", "max_sobol_fallback", "threads"):
        _integer(plan, name, 1)
    _integer(plan, "prediction_resolution", 2)
    _integer(plan, "seed", 0, 2**32 - 1)
    _integer(plan, "evaluation_seed", 0)
    bounds = plan["u_bounds"]
    if (not isinstance(bounds, list) or len(bounds) != 2 or not all(map(_finite, bounds))
            or not 0 < bounds[0] < bounds[1] < 1):
        raise ValueError("u_bounds must have 0 < lo < hi < 1")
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


def _dependency_errors(metadata):
    errors = []
    if metadata["python"] < [3, 10]:
        errors.append("Python >= 3.10")
    for package in ("botorch", "torch", "gpytorch", "numpy"):
        if package not in metadata["packages"]:
            errors.append(package)
    return errors


def _file_fingerprints(plan):
    paths = {
        "mesh": plan["original_mesh"], "campaign_template": plan["campaign_template"],
        "batch_template": plan["campaign_config"]["batch_template"], "runtime_python": plan["runtime_python"],
        "evaluation_python": plan["evaluation_python"], "cutter": plan["cutter_executable"],
    }
    for suffix in ("", "_state", "_backend", "_proposals"):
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
    return {"settings": plan, "runtime": metadata,
            "dependency_errors": _dependency_errors(metadata) if metadata else ["BO Python path does not exist"],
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
    if missing := _dependency_errors(metadata):
        raise StateError("BO runtime requirements missing: " + ", ".join(missing) +
                         ". Select a separate BO Python with BoTorch, Torch, GPyTorch and NumPy.")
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


def _read_trials(run, budget, *, strict_artifacts):
    attempts = ensure_inside(run, run / "attempts")
    if not attempts.is_dir():
        raise StateError(f"Trial ledger directory is missing: {attempts}")
    folders = sorted((path for path in attempts.iterdir() if not path.name.startswith(".")),
                     key=lambda path: int(path.name[6:]) if re.fullmatch(r"trial_\d+", path.name) else -1)
    if len(folders) > budget:
        raise StateError("The ledger exceeds the frozen trial budget")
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


def _scores(trials):
    observations = []
    for trial in trials:
        proposal, result = trial["proposal"], trial["result"]
        if result is not None and result["normalized_rms"] is not None:
            plane = proposal["plane"]
            observations.append({"trial_number": proposal["trial_number"], "candidate_id": plane["candidate_id"],
                                 "unit": plane["unit"], "normalized_rms": result["normalized_rms"]})
    return observations


def training_observations(trials):
    """Derive GP targets from the committed ledger at the current trial prefix."""
    observed = _scores(trials)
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
        unit, candidate = plane.get("unit") or plane.get("raw_unit"), plane.get("candidate_id")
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


def _ledger_summary(trials):
    results = [trial["result"] for trial in trials if trial["result"] is not None]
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
        "latest_commit": trials[len(results) - 1]["commit_sha256"] if results else None,
        "pending_trial": trials[-1]["proposal"]["trial_number"] if len(results) < len(trials) else None,
    }


def _checkpoint(run, trials, status, reason=None):
    data = {"schema_version": SCHEMA, "run_id": run.name, "status": status, "reason": reason,
            "updated_at": utc_now(), **_ledger_summary(trials)}
    atomic_json(run / "checkpoint.json", data, replace=True)
    return data


def _check_checkpoint(run, saved, trials):
    if saved.get("schema_version") != SCHEMA or saved.get("run_id") != run.name:
        raise StateError(f"Invalid checkpoint identity: {run}")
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


def browse_run(run_dir, *, strict_artifacts=False):
    """Verify a snapshot of committed JSON and references using only the standard library."""
    run = _run_path(run_dir)
    manifest = _run_manifest(run)
    checkpoint_path = ensure_inside(run, run / "checkpoint.json")
    # A writer can publish a new checkpoint between the reads. Retry that snapshot.
    for _ in range(3):
        saved = read_json(checkpoint_path)
        trials = _read_trials(run, manifest["settings"]["max_attempts"], strict_artifacts=strict_artifacts)
        if saved == read_json(checkpoint_path):
            checkpoint = {**saved, **_check_checkpoint(run, saved, trials)}
            return {"run_dir": run, "manifest": manifest, "checkpoint": checkpoint, "trials": trials}
    raise StateError("Checkpoint changed during Browse. Refresh the results.")


def _new_ledger(run, manifest):
    attempts = ensure_inside(run, run / "attempts")
    attempts.mkdir()
    _checkpoint(run, [], "ready")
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


def run_trials(run, manifest, backend, proposer, *, on_transition=None):
    """Drive one new or pending trial at a time. Caller owns the writer lock."""
    plan = manifest["settings"]
    saved = browse_run(run, strict_artifacts=True)
    trials = saved["trials"]
    _checkpoint(run, trials, "running")
    transition = on_transition or (lambda *_: None)
    try:
        while len(trials) < plan["max_attempts"] or (trials and trials[-1]["result"] is None):
            resumed = bool(trials and trials[-1]["result"] is None)
            if resumed:
                proposal = trials[-1]["proposal"]
            else:
                step = len(trials) + 1
                cursor = trials[-1]["proposal"]["sobol_cursor_after"] if trials else 0
                begin = time.monotonic()
                proposal = proposer([trial["proposal"] for trial in trials], training_observations(trials),
                                    trial_number=step, sobol_cursor=cursor)
                proposal.update(run_id=run.name, trial_number=step, step=step, created_at=utc_now(),
                                candidate=proposal["plane"].get("candidate"), proposal_seconds=time.monotonic() - begin)
                _write_proposal(run, proposal)
                trials.append({"proposal": proposal, "result": None, "commit_sha256": None})
                _checkpoint(run, trials, "running")
                transition("proposed", proposal)
            folder = _attempt_path(run, proposal["trial_number"])
            print(f"Trial {proposal['trial_number']}/{plan['max_attempts']}: {proposal.get('proposal_source')}",
                  flush=True)
            result = _evaluate(folder, proposal, backend, manifest, resumed=resumed)
            transition("evaluated", proposal)
            _commit(run, folder, result)
            transition("committed", proposal)
            trials[-1].update(result=result, commit_sha256=sha256(folder / "RESULT_COMMITTED"))
            _checkpoint(run, trials, "running")
    except KeyboardInterrupt:
        latest = browse_run(run, strict_artifacts=True)["trials"]
        _checkpoint(run, latest, "interrupted", "operator_interrupt")
        raise
    except Exception as exc:
        latest = browse_run(run, strict_artifacts=True)["trials"]
        _checkpoint(run, latest, "blocked", str(exc))
        raise
    count = len(_scores(trials))
    checkpoint = _checkpoint(run, trials, "finished", "budget_exhausted")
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
    from plane_cut_bayesian_optimization_proposals import PlaneGeometry, propose

    backend = CampaignBackend(plan, Path(request["cwd"]) / "evaluation")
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
    run_trials(run, manifest, backend, partial(propose, plan, geometry))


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

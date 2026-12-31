"""Run the shared plane-cut BO controller in a Miyabi-C PBS job."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback


REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "python"))
from plane_cut_bayesian_optimization import _all_parameters_fixed, _run_manifest, _run_path, launch_run, preview
from plane_cut_bayesian_optimization_state import (
    StateError, atomic_json, ensure_inside, isolated_environment, publish_directory, read_json, sha256, sync_dir,
    utc_now, writer_lock,
)


SETTINGS_PATHS = ("original_mesh", "campaign_template", "runtime_python", "evaluation_python",
                  "cutter_executable", "output_root")
GRID_PARALLEL_SETTING = "local_grid.parallel_candidates"
MH_PARALLEL_SETTING = "mh.parallel_candidates"
NATIVE_CHECK = """
from inverse_design_batch_pipeline import _native_modules
_native_modules()
from fabrication import writeFabricationData
if not callable(writeFabricationData):
    raise RuntimeError('The fabrication library has no SVG writer')
"""
BO_CHECK = """
import torch
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

value = torch.tensor([1., 2.], device='cpu', dtype=torch.float64).sum().item()
if value != 3.0:
    raise RuntimeError('Unexpected result from a basic Torch CPU operation')
"""
BO_BATCH_CHECK = """
from botorch.acquisition.logei import qLogExpectedImprovement
from botorch.sampling.normal import SobolQMCNormalSampler
"""
BO_MH_CHECK = """
import numpy as np
from emcee import EnsembleSampler
from emcee.moves import MHMove
move = MHMove(lambda coords, rng: (rng.uniform(size=coords.shape), np.zeros(len(coords))))
sampler = EnsembleSampler(1, 3, lambda coords: np.zeros(len(coords)), moves=move, vectorize=True)
next(sampler.sample([[0.5, 0.5, 0.5]], iterations=1, store=False, skip_initial_state_check=True))
"""


def _absolute(path, base=REPOSITORY):
    return Path(os.path.abspath(base / Path(path).expanduser()))


def _directory(parent, path, *, exist_ok=False):
    path = ensure_inside(parent, path)
    path.mkdir(mode=0o700, exist_ok=exist_ok)
    sync_dir(path.parent)
    return path


def _prepare_settings(source, expected_sha256, overrides, job_dir):
    source = _absolute(source).resolve(strict=True)
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256.lower():
        raise StateError(f"Transferred settings SHA-256 differs: expected {expected_sha256}, got {digest}")
    raw = json.loads(data)
    if not isinstance(raw, dict):
        raise StateError("The transferred BO settings must contain a JSON object")
    effective = dict(raw)
    for key in SETTINGS_PATHS:
        value, base = (overrides[key], REPOSITORY) if overrides.get(key) else (raw.get(key), source.parent)
        if not isinstance(value, str) or not value:
            raise StateError(f"The transferred settings must identify {key}")
        effective[key] = str(_absolute(value, base))
    for key, label in ((GRID_PARALLEL_SETTING, "grid"), (MH_PARALLEL_SETTING, "MH")):
        workers = overrides.get(key)
        if workers is not None:
            phase = key.split(".")[0]
            options = raw.get(phase)
            if not isinstance(options, dict):
                raise StateError(f"A PBS {label} concurrency override requires a {phase} settings object")
            effective[phase] = {**options, "parallel_candidates": workers}
    settings = job_dir / "effective_settings.json"
    atomic_json(settings, effective)
    atomic_json(job_dir / "settings_receipt.json", {
        "source_settings": str(source), "source_settings_sha256": digest,
        "effective_settings": str(settings), "effective_settings_sha256": sha256(settings),
        "overrides": {key: value for key, value in overrides.items() if value is not None},
        "job_id": os.environ.get("PBS_JOBID"), "created_at": utc_now(),
    })
    return settings


def _resume_settings(run):
    expected = _run_manifest(run)["settings"]["settings_path"]
    settings = ensure_inside(REPOSITORY / "results-miyabi/bo-jobs", Path(expected))
    if settings.name != "effective_settings.json":
        raise StateError("Resume requires the original job's effective settings")
    receipt_path = ensure_inside(settings.parent, settings.parent / "settings_receipt.json")
    receipt = read_json(receipt_path)
    if receipt.get("effective_settings") != str(settings) or sha256(settings) != receipt.get("effective_settings_sha256"):
        raise StateError(f"Miyabi BO effective settings changed: {settings}")
    return settings


def _check_allocation(plan, walltime):
    # The PBS node file repeats hosts for MPI slots. BO needs only one unique host.
    nodefile = os.environ.get("PBS_NODEFILE")
    if nodefile and len(set(Path(nodefile).read_text().split())) != 1:
        raise StateError("BO expects one allocated PBS node")
    limits = {"debug-c": 30 * 60, "short-c": 8 * 3600, "regular-c": 48 * 3600,
              "small-c": 48 * 3600, "medium-c": 48 * 3600, "large-c": 24 * 3600}
    queue = os.environ.get("PBS_QUEUE")
    if queue in limits and walltime > limits[queue]:
        raise StateError(f"Declared walltime exceeds {queue}'s limit ({limits[queue]} seconds)")
    usable_cpus = len(os.sched_getaffinity(0))
    allocated = os.environ.get("PBS_NCPUS")
    if allocated and allocated.isdecimal() and int(allocated) > 0:
        usable_cpus = min(usable_cpus, int(allocated))
    batch_size = plan.get("batch_size", 1)
    bo_workers = min(plan.get("parallel_candidates", 1), batch_size, plan.get("max_attempts", batch_size))
    phase, workers = "BO", bo_workers
    for key, name in (("local_grid", "Local grid"), ("mh", "MH")):
        options = plan.get(key)
        if options is not None:
            phase_workers = min(options["parallel_candidates"], options["max_attempts"])
            if phase_workers > workers:
                phase, workers = name, phase_workers
    threads = plan["threads"]
    if workers * threads > usable_cpus:
        raise StateError(f"{phase} needs {workers} candidate workers × {threads} threads, "
                         f"exceeding the PBS CPU allocation ({usable_cpus})")


def _check_shared_locking(path):
    # Reject explicit Lustre client-local lock modes on a shared BO filesystem.
    # Normal Linux mount flags can appear in either the VFS or superblock fields.
    matching = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        before, after = line.split(" - ", 1)
        fields = before.split()
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4]))
        if path.is_relative_to(mount):
            matching.append((len(mount.parts), fields[5], after.split()[2]))
    if matching:
        _, vfs, superblock = max(matching)
        if {"localflock", "noflock"} & set(f"{vfs},{superblock}".split(",")):
            raise StateError(f"BO output filesystem cannot coordinate writers across PBS nodes: {path}")


def _check_result_storage(path):
    # Exercise the same operations as the controller and checkpoint writers.
    # Keep the probe on the actual result filesystem, even for an overridden output root.
    location = path if path.is_dir() else path.parent
    try:
        with tempfile.TemporaryDirectory(prefix=".bo-storage-check_", dir=location) as work:
            probe = Path(work)
            staging = probe / "staging"
            staging.mkdir()
            with writer_lock(probe):
                record = staging / "probe.json"
                atomic_json(record, {"status": "created"})
                atomic_json(record, {"status": "replaced"}, replace=True)
                published = probe / "published"
                publish_directory(staging, published)
                if read_json(published / record.name) != {"status": "replaced"}:
                    raise StateError(f"BO storage probe could not read its published checkpoint: {path}")
    except OSError as error:
        raise StateError(f"BO output filesystem cannot publish run state at {path}: {error}") from error


def _check_native(plan, job_dir):
    runtime = ensure_inside(job_dir, job_dir / "native_probe")
    env = isolated_environment(runtime, plan["threads"], native=True)
    native = subprocess.run([plan["evaluation_python"], "-B", "-s", "-c", NATIVE_CHECK],
                            env=env, cwd=runtime, capture_output=True, text=True, timeout=120)
    if native.returncode:
        raise StateError(f"Miyabi native/ABI or fabrication import failed:\n{native.stdout}{native.stderr}")
    cutter = subprocess.run([plan["cutter_executable"], "--help"], env=env, cwd=runtime,
                            capture_output=True, text=True, timeout=20)
    cutter_config = plan["campaign_config"]["cutter"]
    if cutter.returncode or (cutter_config.get("repair_boundary") and cutter_config.get("repair_method") == "qem-flip"
                            and "qem-flip" not in cutter.stdout + cutter.stderr):
        raise StateError(f"The built cutter does not support the requested repair method:\n{cutter.stdout}{cutter.stderr}")


def _check_bo_runtime(plan, job_dir):
    runtime = ensure_inside(job_dir, job_dir / "bo_probe")
    env = isolated_environment(runtime, plan["threads"])
    all_fixed = _all_parameters_fixed(plan)
    code = "import numpy" if all_fixed else BO_CHECK
    if plan.get("batch_size", 1) > 1 and not all_fixed:
        code += BO_BATCH_CHECK
    if plan.get("mh") is not None:
        code += BO_MH_CHECK
    result = subprocess.run([plan["runtime_python"], "-B", "-s", "-c", code], env=env, cwd=runtime,
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise StateError(f"Miyabi BO runtime imports or CPU tensor check failed:\n{result.stdout}{result.stderr}")


def _wait_controller(process, deadline, state, *, stop_request=None):
    stop_sent = False
    while process.poll() is None:
        if state["signal"] is not None:
            reason = signal.Signals(state["signal"]).name
        elif stop_request is not None and stop_request.is_file():
            reason = "stop_file"
        elif time.monotonic() >= deadline:
            reason = "walltime_reserve"
        else:
            reason = None
        if not stop_sent and reason is not None:
            print(f"requesting_controller_stop={reason}", flush=True)
            # The controller coordinates already-started stage workers and records durable state.
            try:
                process.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
            stop_sent = True
        try:
            return process.wait(timeout=1), stop_sent
        except subprocess.TimeoutExpired:
            pass
    return process.returncode, stop_sent


def _collect_result(run, returncode, stop_sent):
    if not (run / "RUN_COMMITTED").is_file():
        if stop_sent:
            print("Run manifest was not committed before the controller stopped. Submit a new run.", flush=True)
        return returncode or 2
    with writer_lock(run.parent):
        checkpoint = read_json(ensure_inside(run, run / "checkpoint.json"))
        status = checkpoint.get("status")
        print(json.dumps({"run_dir": str(run), "checkpoint": checkpoint}, ensure_ascii=False), flush=True)
        certificate = ensure_inside(run, run / "PAUSE_QUIESCENT")
        can_archive = status == "finished"
        if status == "interrupted" and certificate.is_file():
            proof = read_json(certificate)
            can_archive = (proof.get("run_id") == run.name
                           and proof.get("checkpoint_sha256") == sha256(run / "checkpoint.json"))
        if can_archive:
            from plane_cut_bayesian_optimization_archive import bundle_original_mesh

            bundle_original_mesh(run)
            print(f"portable_run={run}", flush=True)
        elif status == "interrupted":
            print("Interrupted run has no matching quiescence record. Check the stopped owner before moving results.", flush=True)
    if returncode:
        return 130 if stop_sent and status == "interrupted" else (returncode if returncode > 0 else 128 - returncode)
    if status != "finished":
        return 130 if stop_sent and status == "interrupted" else 2
    return 0


def run_job(args, job_dir):
    deadline = time.monotonic() + args.walltime_seconds - args.stop_reserve_seconds
    state = {"signal": None}
    stop_request = ensure_inside(job_dir, job_dir / "STOP_REQUESTED")

    def stop(signum, _frame):
        state["signal"] = signum

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        run = _run_path(_absolute(args.run)) if args.run else None
        settings = _resume_settings(run) if run else _prepare_settings(args.settings, args.settings_sha256, {
            "runtime_python": args.bo_python, "evaluation_python": args.evaluation_python,
            "cutter_executable": args.cutter, "output_root": args.output_root,
            GRID_PARALLEL_SETTING: args.grid_parallel_candidates, MH_PARALLEL_SETTING: args.mh_parallel_candidates,
        }, job_dir)
        effective = preview(settings)
        plan = effective["settings"]
        print(f"effective_settings={settings}", flush=True)
        print(json.dumps(effective, ensure_ascii=False, indent=2), flush=True)
        if effective["dependency_errors"]:
            raise StateError("BO environment requirements: " + ", ".join(effective["dependency_errors"]))
        _check_allocation(plan, args.walltime_seconds)
        output = Path(plan["output_root"])
        _check_shared_locking(output)
        _check_result_storage(output)
        _check_bo_runtime(plan, job_dir)
        _check_native(plan, job_dir)
        if args.check_only:
            print("check_only=passed", flush=True)
            return 0
        if state["signal"] is not None or stop_request.is_file() or time.monotonic() >= deadline:
            print("Stop requested before controller startup.", flush=True)
            return 130
        launched = launch_run(settings, run_dir=run)
        run = launched["run_dir"]
        print(f"run_dir={run}\ncontroller_log={launched['log_path']}", flush=True)
        try:
            atomic_json(job_dir / "controller.json", {"job_id": os.environ["PBS_JOBID"], "host": socket.gethostname(),
                        "run_dir": str(run), "controller_log": str(launched["log_path"]),
                        "settings": str(settings), "pid": launched["process"].pid, "started_at": utc_now()})
        except Exception:
            state["signal"] = signal.SIGTERM
            _wait_controller(launched["process"], deadline, state)
            raise
        code, stopped = _wait_controller(launched["process"], deadline, state, stop_request=stop_request)
        print(f"controller_exit={code}", flush=True)
        return _collect_result(run, code, stopped)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--settings", help="BO JSON transferred from the Mac")
    source.add_argument("--run", help="Explicit Miyabi BO run to resume")
    parser.add_argument("--settings-sha256")
    parser.add_argument("--bo-python")
    parser.add_argument("--evaluation-python")
    parser.add_argument("--cutter")
    parser.add_argument("--output-root")
    parser.add_argument("--grid-parallel-candidates", type=int, help="Override local grid concurrency for a new run")
    parser.add_argument("--mh-parallel-candidates", type=int, help="Override MH evaluation concurrency for a new run")
    parser.add_argument("--check-only", action="store_true", help="Check the inputs, native imports and allocation without creating a BO run")
    parser.add_argument("--walltime-seconds", type=int, required=True)
    parser.add_argument("--stop-reserve-seconds", type=int, required=True)
    args = parser.parse_args()
    if args.settings and not re.fullmatch(r"[0-9a-fA-F]{64}", args.settings_sha256 or ""):
        parser.error("--settings requires the SHA-256 of the transferred Mac file")
    if args.grid_parallel_candidates is not None and args.grid_parallel_candidates < 1:
        parser.error("--grid-parallel-candidates requires a positive integer")
    if args.mh_parallel_candidates is not None and args.mh_parallel_candidates < 1:
        parser.error("--mh-parallel-candidates requires a positive integer")
    if args.run and (any((args.settings_sha256, args.bo_python, args.evaluation_python, args.cutter, args.output_root))
                     or args.grid_parallel_candidates is not None or args.mh_parallel_candidates is not None):
        parser.error("Resume uses the frozen settings without overrides")
    if not 0 < args.stop_reserve_seconds < args.walltime_seconds <= 48 * 3600:
        parser.error("Need 0 < stop reserve < declared walltime <= 48 hours")
    job_id = os.environ.get("PBS_JOBID", "")
    if (not re.fullmatch(r"\d+(?:\.[A-Za-z0-9][A-Za-z0-9._-]*)?", job_id)
            or os.environ.get("PBS_ENVIRONMENT") != "PBS_BATCH" or sys.platform != "linux"
            or Path.cwd().resolve() != REPOSITORY):
        parser.error("Submit this one-node job from the Miyabi-C checkout via bo.pbs")
    logs = _directory(REPOSITORY, REPOSITORY / "results-miyabi", exist_ok=True)
    logs = _directory(REPOSITORY, logs / "bo-jobs", exist_ok=True)
    job_dir = _directory(logs, logs / job_id)
    print(f"job_log={job_dir / 'job.log'}", flush=True)
    with (job_dir / "job.log").open("x", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        print(f"job={job_id} host={socket.gethostname()} started={utc_now()}")
        code = 1
        try:
            code = run_job(args, job_dir)
        except Exception:
            traceback.print_exc()
        finally:
            print(f"finished={utc_now()} exit_code={code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

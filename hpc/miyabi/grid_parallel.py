"""Run the existing grid candidate workers concurrently on one node.

Keep the prepared campaign and its fingerprinted modules intact. The parent is
the sole writer of campaign state and the artifact index. Each worker owns one
existing-format attempt directory, so the regular report and resume can read it.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import cut_configuration_batch as batch
from cut_configuration_cache import (
    ENVIRONMENT_ALLOWLIST, CampaignLock, _group_members, _stop_group,
    atomic_write_json, find_artifacts, read_json, validate_artifact,
)
from plane_cut_grid_search import _execute, experiment_progress

CHECKPOINT_CANDIDATES = 32


@dataclass
class CandidateJob:
    state: dict
    expected: dict
    attempt: dict
    started: float
    process: subprocess.Popen
    details: dict


def worker_environment(config):
    env = os.environ.copy()
    for name in ("MESHFEM_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = str(config["execution"]["threads"])
    env["PYTHONPATH"] = os.pathsep.join((str(batch.REPOSITORY / "python"),
        str(batch.REPOSITORY / "3rdparty/MeshFEM/python"), env.get("PYTHONPATH", "")))
    return env


def stop_worker(process):
    cleanup = _stop_group(process)
    if not cleanup["group_stopped"]:
        raise RuntimeError(f"Could not confirm that candidate process group {process.pid} stopped")
    return cleanup


def completed_process(job, *, interrupted=False, timed_out=False):
    process = job.process
    if interrupted or timed_out:
        cleanup = stop_worker(process)
    else:
        # A failed worker can leave children even after its own exit.
        members = _group_members(process.pid)
        cleanup = ({"group_stopped": True, "terminated_pids": []} if members == []
                   else stop_worker(process))
    rc = process.returncode
    execution = "returned"
    if interrupted:
        execution = "interrupted"
    elif timed_out:
        execution = "timeout"
    elif rc is not None and rc < 0:
        execution = "native_crash"
    elapsed = time.monotonic() - job.started
    result = {**job.details, "returncode": rc, "signal": -rc if rc is not None and rc < 0 else None,
              "finished_at": batch._now(), "elapsed_seconds": elapsed, "seconds": elapsed,
              "execution": execution, "interrupted": interrupted, "timed_out": timed_out,
              "cleanup": cleanup}
    # Persist the cleanup evidence before adopting outputs. An interrupted adoption
    # can then be recovered by a coordinator on a different compute node.
    atomic_write_json(Path(job.attempt["attempt_dir"]) / "parallel_process.json", result)
    return result


def saved_compute_seconds(source):
    status = read_json(source / "status.json") if (source / "status.json").is_file() else {}
    try:
        return (datetime.fromisoformat(status["finished_at"])
                - datetime.fromisoformat(status["started_at"])).total_seconds()
    except (KeyError, TypeError, ValueError):
        return None


class ParallelCampaign:
    def __init__(self, directory, *, retry_failed):
        self.directory, self.config, self.original, self.environment, self.manifest = batch._load_campaign(directory)
        if self.manifest.get("budget_exceeded"):
            raise ValueError("Prepared part budget exceeded")
        self.retry_failed = retry_failed
        self.host = socket.gethostname()
        self.env = worker_environment(self.config)
        self.candidate_timeout = self.config["execution"]["candidate_timeout_seconds"]
        self.pending_updates = 0
        if self.manifest["scheduling"] == "running":
            # A hard exit can leave the aggregate checkpoint behind these durable records.
            frozen = ("candidate_id", "candidate_dir", "candidate_sha256", "parts_manifest_sha256",
                      "parts_manifest_path", "expected_part_ids", "cut", "cut_key", "precheck",
                      "boundary_repair", "profile_key", "environment_key", "comparison_signature")
            for cid, saved in self.manifest["candidate_states"].items():
                state = read_json(batch._candidate_dir(self.directory, cid) / "candidate_result.json")
                if any(state[key] != saved[key] for key in frozen):
                    raise ValueError(f"Candidate progress disagrees with frozen preparation: {cid}")
                self.manifest["candidate_states"][cid] = state

    def save(self, state):
        self.pending_updates += 1
        checkpoint = self.pending_updates == CHECKPOINT_CANDIDATES
        batch._save_state(self.directory, self.manifest, state, checkpoint=checkpoint)
        if checkpoint:
            self.pending_updates = 0

    def adopt(self, state, part, source, **kwargs):
        return batch._adopt_source(self.directory, state, part, source,
                                   self.config, self.original, self.environment, **kwargs)

    def recover_attempts(self, state, expected):
        unchecked = []
        for attempt in state["attempts"]:
            if attempt["scheduling"] not in ("running", "interrupted"):
                continue
            if attempt.get("process", {}).get("cleanup", {}).get("group_stopped") is True:
                continue
            process_path = Path(attempt["attempt_dir"]) / "parallel_process.json"
            if process_path.is_file():
                process = read_json(process_path)
                if (process.get("worker_host") == attempt.get("worker_host")
                        and process.get("cleanup", {}).get("group_stopped") is True):
                    attempt["process"] = process
                    continue
            if attempt.get("worker_host") not in (None, self.host):
                raise RuntimeError(f"Check that the previous worker on {attempt['worker_host']} ended: "
                                   f"{attempt['attempt_dir']}")
            unchecked.append(attempt)
        batch._ensure_previous_workers_dead({"attempts": unchecked})
        for attempt in state["attempts"]:
            if attempt["scheduling"] != "running":
                continue
            for pid, source in batch._worker_sources(attempt["attempt_dir"]).items():
                if pid in expected and pid not in state["selected_parts"]:
                    selected, _ = self.adopt(state, expected[pid], source, attempt_id=attempt["attempt_id"],
                                              elapsed=saved_compute_seconds(source), reuse="computed")
                    if selected:
                        state["selected_parts"][pid] = selected
                        state["failures"].pop(pid, None)
            attempt["scheduling"] = "interrupted"

    def reuse_results(self, state, expected):
        config = self.config
        for pid, entry in expected.items():
            key = batch._part_key(state, entry, config, self.original, self.environment)
            current = state["selected_parts"].get(pid)
            if current:
                check = validate_artifact(current["artifact_dir"], layer="design", key=key)
                if check["valid"] and batch._inspect(current["source_dir"], entry, config)["valid"]:
                    continue
                state.setdefault("selection_history", []).append({"part_id": pid, "previous": current,
                    "reason": "artifact invalidated; source left unchanged", "at": batch._now()})
                del state["selected_parts"][pid]
                state["failures"].pop(pid, None)
            if not config["reuse"]["enabled"]:
                continue
            diagnostics = []
            hits = find_artifacts([self.directory, *config["reuse"]["search_campaigns"]],
                                  layer="design", key=key, diagnostics=diagnostics)
            state.setdefault("cache_diagnostics", []).extend(diagnostics)
            for hit in hits:
                metadata = hit["manifest"]["metadata"]
                quality = metadata.get("quality", {}).get("optimization_quality")
                if not config["reuse"]["allow_unknown_or_nonconverged_geometry"] and quality != "converged":
                    continue
                selected, _ = self.adopt(state, entry, hit["directory"], attempt_id=metadata.get("attempt_id"),
                                          reuse="reused", cached_artifact=hit["directory"])
                if selected:
                    state["selected_parts"][pid] = selected
                    state["failures"].pop(pid, None)
                    break
        state["reused_part_count"] = len(state["selected_parts"])

    def launch(self, cid, stopping):
        state = self.manifest["candidate_states"][cid]
        if state["precheck"].get("status") != "accepted":
            if state["scheduling"] != "finished":
                state["scheduling"] = "finished"
                self.save(state)
            return None

        started = time.monotonic()
        preparation = read_json(state["parts_manifest_path"])
        expected = {p["part_id"]: p for p in preparation["parts"]}
        self.recover_attempts(state, expected)
        self.reuse_results(state, expected)
        state["lookup_validation_seconds"] = time.monotonic() - started
        remaining = [pid for pid in state["expected_part_ids"] if pid not in state["selected_parts"]
            and (self.retry_failed or pid not in state["failures"] or state["failures"][pid].get("retryable_without_flag"))]
        if not remaining or stopping():
            state["scheduling"] = "interrupted" if remaining else "finished"
            self.save(state)
            return None

        parent = batch._candidate_dir(self.directory, cid) / "design_attempts"
        index = len(state["attempts"])
        while (parent / f"attempt_{index:03d}").exists():
            index += 1  # Leave any attempt directory from an interrupted write intact.
        attempt_dir = parent / f"attempt_{index:03d}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        attempt = {"schema_version": 1, "attempt_id": attempt_dir.name, "attempt_dir": str(attempt_dir),
                   "part_ids": remaining, "scheduling": "running", "started_at": batch._now(),
                   "worker_host": self.host}
        config = copy.deepcopy(self.config["batch_config"])
        config.update(parts=[], original_mesh=self.config["original_mesh"],
                      metadata_path=preparation.get("solver_cut_metadata_path") or preparation.get("cut_metadata_path"),
                      output_root=str(attempt_dir / "batch_results"))
        request = attempt_dir / "worker_request.json"
        atomic_write_json(attempt_dir / "resolved_batch_config.json", config)
        atomic_write_json(request, {"schema_version": 1, "attempt_dir": str(attempt_dir),
            "parts_manifest_path": state["parts_manifest_path"], "remaining_ids": remaining, "batch_config": config})
        state["attempts"].append(attempt)
        state["scheduling"] = "running"
        self.save(state)

        log = str(attempt_dir / "worker.log")
        argv = [self.config["python_executable"], "-X", "faulthandler", str(Path(batch.__file__).resolve()),
                "_candidate-worker", str(request)]
        batch._event(self.directory, "candidate_started", candidate_id=cid,
                     attempt_id=attempt_dir.name, part_ids=remaining)
        details = {"schema_version": 1, "argv": argv, "cwd": str(batch.REPOSITORY), "started_at": batch._now(),
                   "worker_host": self.host,
                   "log_path": log, "stdout_path": log, "stderr_path": log, "combined_output": True,
                   "timeout_seconds": self.candidate_timeout,
                   "environment": {name: self.env.get(name) for name in ENVIRONMENT_ALLOWLIST}}
        with open(log, "x", encoding="utf-8") as stream:
            process = subprocess.Popen(argv, cwd=batch.REPOSITORY, env=self.env, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        details.update(pid=process.pid, process_group=process.pid)
        return CandidateJob(state, expected, attempt, time.monotonic(), process, details)

    def finish(self, job, process):
        state, attempt = job.state, job.attempt
        scheduling = "interrupted" if process["interrupted"] else "finished"
        attempt.update(process=process, scheduling=scheduling, finished_at=batch._now())
        state["execution"] = {"status": process["execution"], **process}
        sources = batch._worker_sources(attempt["attempt_dir"])
        for pid in attempt["part_ids"]:
            source = sources.get(pid)
            selected, inspection = None, {"valid": False, "reasons": ["No saved numerical artifact"]}
            if source:
                selected, inspection = self.adopt(state, job.expected[pid], source, attempt_id=attempt["attempt_id"],
                                                  elapsed=saved_compute_seconds(source), reuse="computed")
            if selected:
                state["selected_parts"][pid] = selected
                state["failures"].pop(pid, None)
            else:
                state["failures"][pid] = {"stage": "design", "attempt_id": attempt["attempt_id"],
                    "process": process, "inspection": inspection, "source_dir": str(source) if source else None,
                    "retryable_without_flag": process["interrupted"], "at": batch._now()}
        seconds = [part.get("original_compute_seconds") for part in state["selected_parts"].values()]
        state["original_compute_seconds"] = sum(seconds) if seconds and None not in seconds else None
        state["wall_seconds"] = (state.get("wall_seconds") or 0) + process["elapsed_seconds"] + state["lookup_validation_seconds"]
        state["scheduling"] = scheduling
        self.save(state)
        batch._event(self.directory, "candidate_finished", candidate_id=state["candidate_id"],
                     attempt_id=attempt["attempt_id"], execution=process["execution"],
                     selected_ids=list(state["selected_parts"]),
                     missing_ids=[pid for pid in state["expected_part_ids"] if pid not in state["selected_parts"]])

    def run(self, workers, stopping):
        pending = iter(self.manifest["candidate_ids"])
        active = []
        scheduling_done = False
        self.manifest["scheduling"] = "running"
        atomic_write_json(self.directory / "campaign_manifest.json", self.manifest)
        try:
            while active or not scheduling_done:
                for job in active[:]:
                    running = job.process.poll() is None
                    interrupted = running and stopping()
                    timed_out = (running and not interrupted and self.candidate_timeout is not None
                                 and time.monotonic() - job.started >= self.candidate_timeout)
                    if running and not (interrupted or timed_out):
                        continue
                    process = completed_process(job, interrupted=interrupted, timed_out=timed_out)
                    active.remove(job)
                    self.finish(job, process)
                    if self.config["execution"]["fail_fast"] and job.state["failures"]:
                        scheduling_done = True

                while not scheduling_done and not stopping() and len(active) < workers:
                    cid = next(pending, None)
                    if cid is None:
                        scheduling_done = True
                        break
                    job = self.launch(cid, stopping)
                    if job is not None:
                        active.append(job)
                if active:
                    time.sleep(0.1)
                elif stopping():
                    break
        finally:
            # On an unexpected coordinator error, try every worker even if one cleanup fails.
            for job in active:
                try:
                    completed_process(job, interrupted=job.process.poll() is None)
                except Exception as error:
                    print(f"Cleanup failed for {job.attempt['attempt_dir']}: {error}", file=sys.stderr, flush=True)
        self.manifest["scheduling"] = "interrupted" if stopping() else "finished"
        atomic_write_json(self.directory / "campaign_manifest.json", self.manifest)
        return self.manifest["scheduling"] == "finished"


def run_parallel_experiment(experiment, *, workers, stopping):
    def run(directory, *, retry_failed):
        with CampaignLock(directory, recover_stale=True):
            return ParallelCampaign(directory, retry_failed=retry_failed).run(workers, stopping)

    return _execute(experiment, run, retry_failed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", help="Prepared grid experiment directory")
    parser.add_argument("--workers", type=int, default=16, help="Maximum concurrently running candidates")
    parser.add_argument("--stop-after", type=int, help="Stop after this many seconds, preserving completed work")
    args = parser.parse_args()
    if args.workers < 1 or (args.stop_after is not None and args.stop_after < 1):
        parser.error("--workers and --stop-after must be positive")

    stop_requested = False
    deadline = time.monotonic() + args.stop_after if args.stop_after is not None else None

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    def stopping():
        return stop_requested or (deadline is not None and time.monotonic() >= deadline)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    print(f"Maximum concurrent candidates: {args.workers}", flush=True)
    finished = run_parallel_experiment(args.experiment, workers=args.workers, stopping=stopping)
    print(json.dumps(experiment_progress(args.experiment), ensure_ascii=False, indent=2))
    if not finished:
        print("Grid computation paused. Re-submit the same job after this job ends.", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

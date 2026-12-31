"""One-candidate adapter for the saved campaign and comparison APIs.

Only the isolated evaluation interpreter imports the numerical stack. The
controller tracks durable requests, stage receipts and existing API evidence.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback

from plane_cut_bayesian_optimization_state import (
    StateError, atomic_json, ensure_inside, isolated_environment, read_json, sha256, sync_dir,
)


REPOSITORY = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve()
FROZEN_FILES = {"campaign_config.json", "input_manifest.json", "environment.json", "candidates.json"}
STAGE_NAME = re.compile(r"(prepare|design|compare)_[0-9]{4}")
CANDIDATE_NAME = re.compile(r"cut_[0-9a-f]{20}(?:[0-9a-f]{44})?")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _mkdir(path):
    path.mkdir(exist_ok=False)
    sync_dir(path.parent)
    return path


def _child(root, path):
    path = Path(path)
    if not path.is_absolute() or path == root:
        raise StateError(f"Expected a direct, absolute BO-owned path: {path}")
    return ensure_inside(root, path)


def _checked(root, path, digest=None):
    path = _child(root, path)
    if not path.is_file() or (digest is not None and sha256(path) != digest):
        raise StateError(f"Missing or changed BO evaluation evidence: {path}")
    return path


def _tree(root, directory):
    """Refuse links before passing control to APIs that resolve file paths."""
    directory = _child(root, directory)
    if not directory.is_dir():
        raise StateError(f"Missing BO output directory: {directory}")
    for entry in directory.rglob("*"):
        _child(root, entry)
        if not entry.is_dir() and not entry.is_file():
            raise StateError(f"Unexpected BO output entry: {entry}")


def _candidate_config(plan, output, explicit=None):
    raw = copy.deepcopy(plan["campaign_config"])
    for key in ("original_mesh", "batch_template", "python_executable"):
        if not Path(raw[key]).is_absolute():
            raise StateError(f"Campaign {key} must be absolute")
    if not Path(raw["cutter"]["executable"]).is_absolute():
        raise StateError("Campaign cutter path must be absolute")
    if raw.get("reuse", {}).get("search_campaigns") or raw.get("reuse", {}).get("legacy_runs"):
        raise StateError("BO evaluation requires an empty external campaign and legacy search list")
    raw.update(output_root=str(output), candidate_sources={"explicit": [] if explicit is None else [explicit]})
    raw.setdefault("execution", {}).update(max_candidates=1, fail_fast=False)
    raw.setdefault("constraints", {}).update(topology_policy="disk_required", require_both_sides=True,
                                               require_cut_boundary=True)
    raw.setdefault("comparison", {}).update(separate_part_count_groups=True)
    raw.setdefault("reuse", {}).update(search_campaigns=[], legacy_runs=[], retry_failed=False)
    batch = raw.setdefault("batch_overrides", {})
    batch.setdefault("execution", {}).update(isolate_parts=True)
    batch.setdefault("pipeline", {}).update(display=False, verify_saved_state=False)
    batch.setdefault("evaluation", {}).update(evaluate_input_target=True, **plan["evaluation_overrides"])
    batch.setdefault("fabrication", {}).update(enabled=True)
    return raw


def _campaign_state(trial, campaign, request):
    """Read only the exact BO-owned campaign recorded by this preparation."""
    campaign = _child(trial, campaign)
    manifest_path = _checked(trial, campaign / "campaign_manifest.json")
    manifest = read_json(manifest_path)
    cid = request["candidate"]["candidate_id"]
    if (manifest.get("campaign_dir") != str(campaign) or manifest.get("candidate_ids") != [cid]
            or set(manifest.get("candidate_states", {})) != {cid}
            or set(manifest.get("frozen_files", {})) != FROZEN_FILES or not manifest.get("prepared_at")):
        raise StateError(f"Invalid or incompletely frozen BO campaign: {campaign}")
    artifacts = [manifest_path]
    for name, digest in manifest["frozen_files"].items():
        artifacts.append(_checked(trial, campaign / name, digest))
    catalog = read_json(campaign / "candidates.json")["candidates"]
    if catalog != [request["candidate"]]:
        raise StateError(f"BO candidate changed between proposal and preparation: {campaign}")
    config = read_json(campaign / "campaign_config.json")
    base = request["inspection"]["resolved_campaign_config"]
    sources = {**base["candidate_sources"], "explicit": [request["explicit"]]}
    if (config["output_root"] != str(campaign.parent) or config["candidate_sources"] != sources
            or {k: v for k, v in config.items() if k not in ("output_root", "candidate_sources")}
            != {k: v for k, v in base.items() if k not in ("output_root", "candidate_sources")}):
        raise StateError(f"Prepared campaign configuration differs from the frozen BO run: {campaign}")
    original = read_json(campaign / "input_manifest.json")
    env = read_json(campaign / "environment.json")
    inspected = request["inspection"]
    if (original != inspected["input_manifest"] or env["fingerprint"] != inspected["environment"]["fingerprint"]
            or env["cutter"] != inspected["environment"]["cutter"]):
        raise StateError(f"Prepared input, cutter or evaluation environment changed: {campaign}")
    state = manifest["candidate_states"][cid]
    directory = campaign / "candidates" / cid
    parts_path = directory / "preparation/parts_manifest.json"
    if state.get("candidate_dir") != str(directory) or state.get("parts_manifest_path") != str(parts_path):
        raise StateError(f"Campaign ownership or prepared path mismatch: {campaign}")
    artifacts.extend([_checked(trial, directory / "candidate.json", state["candidate_sha256"]),
                      _checked(trial, parts_path, state["parts_manifest_sha256"]),
                      _checked(trial, directory / "candidate_result.json")])
    if read_json(directory / "candidate.json") != request["candidate"]:
        raise StateError(f"Frozen candidate file differs from proposal: {directory}")
    if (manifest.get("scheduling") in ("prepared", "budget_rejected", "finished")
            and read_json(directory / "candidate_result.json") != state):
        raise StateError(f"Candidate state disagrees with its complete campaign record: {directory}")
    return config, manifest, state, read_json(parts_path), artifacts


def _prepared_status(manifest, state, parts, k):
    expected = state.get("expected_part_ids", [])
    if state.get("cut", {}).get("status") != "valid":
        return "cut_invalid", state.get("precheck", {}).get("reasons", [])
    if state.get("precheck", {}).get("status") != "accepted":
        reasons = state.get("precheck", {}).get("reasons", [])
        if len(expected) != k and any(r.get("code") == "max_parts_exceeded" for r in reasons):
            return "out_of_scope_part_count", reasons
        return "precheck_rejected", reasons
    entries = parts.get("parts", [])
    if (not expected or parts.get("expected_ids") != expected or len(set(expected)) != len(expected)
            or [p.get("part_id") for p in entries] != expected or parts.get("coverage", {}).get("verified") is not True
            or any(p.get("precheck", {}).get("status") != "accepted" for p in entries)):
        return "precheck_rejected", ["expected_parts_or_coverage_not_verified"]
    if len(expected) != k:
        return "out_of_scope_part_count", [{"expected": k, "actual": len(expected)}]
    if manifest.get("budget_exceeded"):
        return "precheck_rejected", ["prepared_part_budget_exceeded"]
    return "accepted", []


def _process_table():
    result = subprocess.run(["ps", "-axww", "-o", "pid=,pgid=,stat=,command="],
                            text=True, capture_output=True, timeout=10, check=True)
    return [(int(pid), int(group), state, command) for pid, group, state, command in
            (line.split(maxsplit=3) for line in result.stdout.splitlines() if line.strip())]


def _process_token(pid):
    result = subprocess.run(["ps", "-p", str(pid), "-o", "lstart="],
                            text=True, capture_output=True, timeout=10)
    if result.returncode != 0 or not result.stdout.strip():
        raise StateError(f"Could not verify process start identity: {pid}")
    return result.stdout.strip()


@contextmanager
def _stage_guard(directory):
    guard = _checked(directory, directory / "worker.lock")
    with guard.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise StateError(f"Evaluation stage worker still owns {directory}") from error
        yield


def _receipt(directory, request):
    path = _child(directory, directory / "receipt.json")
    if not path.exists():
        return None
    receipt = read_json(path)
    if receipt.get("request_sha256") != sha256(directory / "request.json") or receipt.get("stage") != request["stage"]:
        raise StateError(f"Evaluation stage receipt does not match its request: {directory}")
    return receipt


def _prove_stopped(trial, directory, request, *, certify=False):
    """Fence delayed worker startup and exclude detached known descendants."""
    with _stage_guard(directory):
        fence = _child(directory, directory / "FENCED.json")
        certificate = _child(directory, directory / "QUIESCENT.json")
        owner_path = _child(directory, directory / "worker_identity.json")
        owner = read_json(owner_path) if owner_path.exists() else None
        request_sha = sha256(directory / "request.json")
        host = owner.get("hostname") if owner else request.get("requested_on_host")
        receipt = _receipt(directory, request)
        evidence = {"directory": str(directory), "host": host, "request_sha256": request_sha,
                    "worker_identity_sha256": sha256(owner_path) if owner else None,
                    "receipt_sha256": sha256(directory / "receipt.json") if receipt else None}
        if certificate.is_file():
            document = read_json(certificate)
            if (not host or not fence.is_file() or document.get("evidence") != evidence
                    or document.get("fence_sha256") != sha256(fence)):
                raise StateError(f"Evaluation stage quiescence certificate changed: {directory}")
            return
        if host not in (None, socket.gethostname()) or (certify and not host):
            raise StateError(f"Evaluation stage belongs to another or unknown host without a quiescence certificate: {directory}")
        if not fence.exists():
            atomic_json(fence, {"at": _now(), "reason": "resume_checked"})
        owned_groups = set()
        if owner:
            if (owner.get("hostname") != socket.gethostname() or owner.get("directory") != str(directory)
                    or owner.get("request_sha256") != request_sha
                    or not owner.get("start_token") or owner.get("pid") != owner.get("process_group")
                    or type(owner.get("pid")) is not int or owner["pid"] <= 0):
                raise StateError(f"Evaluation stage owner cannot be established: {directory}")
            owned_groups.add(owner["process_group"])
        paths = [directory]
        if request.get("campaign"):
            paths.append(_child(trial, request["campaign"]))
        if request.get("report"):
            paths.append(_child(trial, request["report"]))
        try:
            live = [(pid, cmd) for pid, pgid, status, cmd in _process_table()
                    if not status.startswith("Z") and (pgid in owned_groups or any(str(p) in cmd for p in paths))]
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise StateError(f"Cannot establish that stage descendants stopped: {directory}") from error
        if live:
            raise StateError(f"Evaluation stage or descendant may still be active: {directory}, PIDs {[pid for pid, _ in live]}")
        if receipt is None and not (directory / "INTERRUPTED.json").exists():
            atomic_json(directory / "INTERRUPTED.json", {"at": _now(), "worker": owner})
        if certify:
            atomic_json(certificate, {"evidence": evidence, "fence_sha256": sha256(fence), "at": _now()})


def _recover_campaign(trial, request_base, preparations):
    complete = []
    for directory, request, receipt in preparations:
        if request is None:
            continue
        parent = _child(trial, directory / "campaigns")
        if parent.is_dir():
            for campaign in sorted(parent.iterdir()):
                _child(trial, campaign)
                if not campaign.is_dir() or not campaign.name.startswith("campaign_"):
                    raise StateError(f"Unexpected existing campaign preparation output: {campaign}")
                path = _child(trial, campaign / "campaign_manifest.json")
                if path.exists() and "frozen_files" in read_json(path):
                    _tree(trial, campaign)
                    _campaign_state(trial, campaign, request_base)
                    complete.append(campaign)
        if receipt and receipt.get("status") == "returned" and Path(receipt["value"]["campaign"]) not in complete:
            raise StateError(f"A recorded campaign is missing or no longer complete: {directory}")
        if not any(p.parent == parent for p in complete) and not (directory / "PREPARATION_INCOMPLETE.json").exists():
            atomic_json(directory / "PREPARATION_INCOMPLETE.json", {"at": _now(), "parent": str(parent)})
    if len(complete) > 1:
        raise StateError(f"Multiple complete preparations match the trial: {trial}")
    return complete[0] if complete else None


def _validate_recovery_lock(campaign, lock_path, histories):
    lock = read_json(lock_path)
    if not lock.get("token") or lock.get("hostname") != socket.gethostname():
        raise StateError(f"Campaign lock owner is unknown: {lock_path}")
    for directory, request, _ in histories:
        if not request or request.get("campaign") != str(campaign):
            continue
        path = _child(directory, directory / "worker_identity.json")
        if not path.is_file():
            continue
        owner = read_json(path)
        if (owner.get("pid") == lock.get("pid") and owner.get("hostname") == lock.get("hostname")
                and owner.get("start_token") and owner["start_token"] == lock.get("process_start_token")):
            try:
                os.kill(lock["pid"], 0)
            except ProcessLookupError:
                return
            except PermissionError:
                pass
            raise StateError(f"Campaign lock owner PID is still present: {lock_path}")
    raise StateError(f"Cannot tie the campaign lock to a stopped BO-owned design worker: {lock_path}")


def _comparison_row(trial, campaign, report_dir, request):
    path = _checked(trial, report_dir / "COMMITTED")
    marker = read_json(path)
    report_path = _checked(trial, report_dir / "comparison.json", marker["comparison_sha256"])
    report = read_json(report_path)
    inspection = request["inspection"]
    conditions = inspection["comparison_conditions"]
    rows = report["candidates"]
    if (report.get("campaign_dir") != str(campaign) or report.get("report_dir") != str(report_dir)
            or report.get("input_manifest") != inspection["input_manifest"]
            or report.get("evaluation_spec") != conditions["evaluation_spec"]
            or marker.get("evaluation_spec") != conditions["evaluation_spec"] or len(rows) != 1
            or rows[0].get("candidate_id") != request["candidate"]["candidate_id"]
            or rows[0].get("group_signature") != conditions["group_signature"]
            or rows[0].get("comparison_group") != conditions["comparison_group"]
            or rows[0].get("K") != conditions["target_part_count"]):
        raise StateError(f"Comparison candidate or frozen conditions mismatch: {report_dir}")
    row = rows[0]
    artifacts = [path, report_path]
    for part in row.get("parts", []):
        if part.get("evaluation_artifact"):
            evaluation = _child(report_dir, part["evaluation_artifact"])
            commit = _checked(trial, evaluation / "COMMITTED")
            marker = read_json(commit)
            manifest = _checked(trial, evaluation / "evaluation_manifest.json", marker["manifest_sha256"])
            evidence = read_json(manifest)
            if (marker.get("evaluation_key") != part.get("evaluation_key")
                    or evidence.get("key") != part.get("evaluation_key") or evidence.get("part_id") != part["part_id"]
                    or evidence.get("spec") != conditions["evaluation_spec"]):
                raise StateError(f"Part evaluation evidence does not match the report: {evaluation}")
            metrics = _checked(trial, evaluation / "part_metrics.json", evidence["metrics_file_sha256"])
            artifacts.extend((commit, manifest, metrics))
    return row, artifacts


def _launch_counts(trial, state, history):
    counts = {k: 0 for k in ("cutter_launches", "heavy_launches", "part_launches", "reuse_count", "launch_unknown")}
    timing = {"cut_seconds": None, "candidate_seconds": None, "fabrication_seconds": None,
              "cache_validation_seconds": state.get("lookup_validation_seconds"),
              "original_compute_seconds": state.get("original_compute_seconds")}
    cut_seconds, candidate_seconds, fabrication_seconds = [], [], []
    for directory, request, _ in history["prepare"]:
        if request is None:
            continue
        root = _child(trial, directory / "campaigns")
        for attempt in sorted(root.glob("campaign_*/candidates/*/cuts/attempt_000")):
            _child(trial, attempt)
            part_manifest = attempt.parents[1] / "preparation/parts_manifest.json"
            parts = read_json(_checked(trial, part_manifest)) if part_manifest.is_file() else {}
            for field, request_name, output in (("cut", "cutter_request.json", "cut"),
                                                 ("boundary_repair", "repair_cutter_request.json", "repaired_cut")):
                if not _child(trial, attempt / request_name).is_file():
                    continue
                process = parts.get(field, {}).get("process", {})
                if process.get("pid"):
                    counts["cutter_launches"] += 1
                    cut_seconds.append(process.get("elapsed_seconds"))
                elif _child(trial, attempt / output / "cut_metadata.json").is_file():
                    counts["cutter_launches"] += 1
                    cut_seconds.append(None)
                elif not process.get("exception_type"):
                    counts["launch_unknown"] += 1
                    cut_seconds.append(None)
    design_attempts = {Path(a["attempt_dir"]): a for a in state.get("attempts", [])}
    design_dir = _child(trial, Path(state["candidate_dir"]) / "design_attempts")
    for attempt_dir in sorted(design_dir.glob("attempt_*")):
        _child(trial, attempt_dir)
        attempt = design_attempts.get(attempt_dir, {})
        process = attempt.get("process", {})
        identity = _child(trial, attempt_dir / "worker_identity.json")
        if process.get("pid") or identity.is_file():
            counts["heavy_launches"] += 1
            candidate_seconds.append(process.get("elapsed_seconds"))
        elif (attempt_dir / "worker_request.json").is_file() and not process.get("exception_type"):
            counts["launch_unknown"] += 1
            candidate_seconds.append(None)
        for status_path in sorted(attempt_dir.glob("batch_results/run_*/*/status.json")):
            status = read_json(_checked(trial, status_path))
            proc = status.get("execution", {})
            if (proc.get("returncode") is not None or proc.get("timed_out") or status.get("stage") != "worker_start"
                    or _child(trial, status_path.parent / "input_info.json").is_file()):
                counts["part_launches"] += 1
            elif (status_path.parent / "worker.log").is_file() and not proc.get("traceback"):
                counts["launch_unknown"] += 1
            stages = status.get("stages", [])
            start = next((s.get("at") for s in stages if s.get("stage") == "fabrication"), None)
            end = next((s.get("at") for s in stages if s.get("stage") == "pipeline_finished"), None)
            if start:
                fabrication_seconds.append((datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
                                           if end else None)
    for key, elapsed in (("cut_seconds", cut_seconds), ("candidate_seconds", candidate_seconds),
                         ("fabrication_seconds", fabrication_seconds)):
        if elapsed and all(value is not None for value in elapsed):
            timing[key] = sum(elapsed)
    counts["reuse_count"] = state.get("reused_part_count", 0)
    return counts, timing


def _outcome(trial, campaign, state, parts, artifacts, history, geometry_status, reasons, *, report=None, row=None):
    counts, timing = _launch_counts(trial, state, history)
    timing.update(preparation_seconds=parts.get("preparation_seconds"),
                  comparison_seconds=row.get("comparison_evaluation_seconds") if row else None)
    if not counts["heavy_launches"] and not state.get("attempts"):
        timing["cache_validation_seconds"] = None
    stages = []
    for stage, entries in history.items():
        for directory, request, receipt in entries:
            stage_status = "not_issued" if not request else receipt.get("status") if receipt else "interrupted"
            adopted = ((stage == "prepare" and campaign.is_relative_to(directory)) or
                       (stage == "compare" and request and request.get("report") == str(report)))
            if stage_status == "interrupted" and adopted:
                stage_status = "recovered"
            interrupted = directory / "INTERRUPTED.json"
            elapsed = receipt.get("elapsed_seconds") if receipt else (
                read_json(_checked(trial, interrupted)).get("elapsed_seconds") if interrupted.is_file() else None)
            stages.append({"stage": stage, "directory": str(directory), "status": stage_status,
                           "requested_at": request.get("requested_at") if request else None,
                           "finished_at": receipt.get("finished_at") if receipt else None,
                           "elapsed_seconds": elapsed,
                           "reason": receipt.get("error") if receipt else None,
                           "existing_report": request.get("existing_report") if request else None})
            if request:
                artifacts.append(_checked(trial, directory / "request.json"))
            if receipt:
                artifacts.append(_checked(trial, directory / "receipt.json"))
            for name in ("worker_identity.json", "worker.log", "FENCED.json", "QUIESCENT.json", "INTERRUPTED.json",
                         "PREPARATION_INCOMPLETE.json"):
                path = _child(trial, directory / name)
                if path.is_file():
                    artifacts.append(path)
    durations = [stage["elapsed_seconds"] for stage in stages if stage["requested_at"]]
    timing["wall_seconds"] = sum(durations) if durations and all(d is not None for d in durations) else None
    _tree(trial, campaign)
    prepared = Path(state["parts_manifest_path"]).parent
    for entry in parts.get("parts", []):
        for name, digest in (("npz_path", "npz_sha256"), ("input_info_path", "input_info_sha256"),
                             ("reference_npz_path", "reference_npz_sha256")):
            if entry.get(name):
                artifacts.append(_checked(prepared, entry[name], entry[digest]))
    evidence = [(state.get("cut", {}).get("artifact_dir"), "cut", state.get("cut_key"))]
    evidence.extend((x["artifact_dir"], "design", x["design_key"]) for x in state.get("selected_parts", {}).values())
    for artifact, layer, key in evidence:
        if not artifact:
            continue
        directory = _child(campaign, artifact)
        marker = _child(trial, directory / "COMMITTED.json")
        if (not marker.is_file() and layer == "cut" and
                (state.get("cut", {}).get("status") != "valid" or not parts.get("coverage", {}).get("verified"))):
            continue
        marker_data = read_json(_checked(trial, marker))
        manifest = _checked(trial, directory / "artifact_manifest.json", marker_data["manifest_sha256"])
        document = read_json(manifest)
        if marker_data.get("layer") != layer or marker_data.get("key") != key or document.get("key") != key:
            raise StateError(f"Unexpected cut or design artifact provenance: {directory}")
        artifacts.extend((marker, manifest))
        artifacts.extend(_checked(directory, directory / relative, record["sha256"])
                         for relative, record in document["files"].items())
    durable_views = []
    if row:
        for part in row["part_references"]:
            for name in ("shape", "input_target", "design_target", "reference_target", "input_info", "status", "pipeline_result"):
                if part.get(f"{name}_path") and part.get(f"{name}_sha256"):
                    durable_views.append(_checked(trial, part[f"{name}_path"], part[f"{name}_sha256"]))
            durable_views.extend(_checked(trial, path) for path in part.get("log_paths", []))
        for part in row["fabrication_parts"]:
            for svg in part["files"]:
                durable_views.append(_checked(trial, svg["source_file"], svg["sha256"]))
            if part.get("source_part_dir") and part.get("source_run"):
                for name, digest in part.get("source_hashes", {}).items():
                    parent = part["source_run"] if name == "config.json" else part["source_part_dir"]
                    durable_views.append(_checked(trial, Path(parent) / name, digest))
    execution = state.get("execution", {}).get("status", "not_run") if geometry_status == "accepted" else "not_run"
    if execution == "returned" and state.get("failures"):
        failures = (row or {}).get("failures", {}).values()
        if any(f.get("part_execution", {}).get("timed_out") for f in failures if f.get("part_execution")):
            execution = "timeout"
        elif any(f.get("part_execution", {}).get("signal") for f in failures if f.get("part_execution")):
            execution = "native_crash"
        else:
            execution = "incomplete" if state.get("selected_parts") else "inverse_design_failure"
    return {"row": row, "geometry_status": geometry_status, "evaluation_status": execution,
            "reason": reasons, "counts": counts, "timings": timing,
            "references": {"campaign_dir": str(campaign), "report_dir": str(report) if report else None,
                           "parts_manifest": state["parts_manifest_path"], "attempts": state.get("attempts", []),
                           "parts": state.get("selected_parts", {}), "stages": stages},
            "artifacts": sorted({str(p) for p in artifacts + durable_views})}


class CampaignBackend:
    """Run one campaign per accepted proposal with separate evaluation Python."""

    def __init__(self, plan, runtime_dir, *, stop_event=None):
        self.plan = plan
        self.runtime = Path(runtime_dir)
        self.python = plan["campaign_config"]["python_executable"]
        self.threads = plan["campaign_config"].get("execution", {}).get("threads", 1)
        self.stop_event = stop_event
        self.inspection = None

    def _check_interrupted(self):
        if self.stop_event is not None and self.stop_event.is_set():
            raise KeyboardInterrupt

    def _wait_worker(self, process):
        try:
            if self.stop_event is None:
                process.wait()
                return
            while process.poll() is None:
                self._check_interrupted()
                try:
                    process.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    continue
        except KeyboardInterrupt:
            # The campaign owns nested process groups. Let it stop its own
            # children and persist the recoverable state before certifying.
            if process.poll() is None:
                try:
                    process.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
                if self.stop_event is not None:
                    process.wait()
                else:
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
            raise

    def _invoke(self, directory, request):
        self._check_interrupted()
        request_path = directory / "request.json"
        guard = directory / "worker.lock"
        atomic_json(guard, {"schema_version": 1})
        runtime = self.runtime
        if self.stop_event is not None and "trial_number" in request:
            runtime = runtime / f"trial_{request['trial_number']:04d}"
        env = isolated_environment(runtime, self.threads, native=True)
        env.update(PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0", MPLBACKEND="Agg",
                   MESHFEM_NUM_THREADS=str(self.threads), GIT_CONFIG_COUNT="2", GIT_CONFIG_KEY_0="core.fsmonitor",
                   GIT_CONFIG_VALUE_0="false", GIT_CONFIG_KEY_1="core.untrackedCache", GIT_CONFIG_VALUE_1="false")
        command = [self.python, "-B", "-X", "faulthandler", str(SOURCE), str(request_path)]
        request = {**request, "plan": self.plan, "directory": str(directory), "requested_at": _now(),
                   "requested_on_host": socket.gethostname(),
                   "worker": {"argv": command, "cwd": str(directory), "environment": env}}
        atomic_json(request_path, request)
        with (directory / "worker.log").open("x", encoding="utf-8") as log:
            self._check_interrupted()
            proc = subprocess.Popen(command, env=env, cwd=directory, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self._wait_worker(proc)
        receipt = _receipt(directory, request)
        if receipt is None or receipt.get("status") != "returned" or proc.returncode != 0:
            detail = receipt.get("error") if receipt else f"worker exit code {proc.returncode}"
            raise StateError(f"BO {request['stage']} could not finish: {detail}. See {directory / 'worker.log'}")
        return receipt["value"]

    def _light_request(self, stage, **fields):
        # Inspection and canonicalization have no campaign authority. Each
        # request is isolated from the trial and all prior existing results.
        isolated_environment(self.runtime, self.threads, native=True)
        work = Path(tempfile.mkdtemp(prefix=f"{stage}_", dir=self.runtime))
        value = self._invoke(work, {"stage": stage, **fields})
        # Keep the worker log and receipt when inspection fails or is interrupted.
        shutil.rmtree(work)
        return value

    def inspect(self):
        value = self._light_request("inspect")
        self.inspection = {k: v for k, v in value.items() if k != "mesh"}
        return value

    def identify(self, explicit):
        if self.inspection is None:
            raise StateError("Inspect the existing evaluation environment before proposing a cut")
        return self._light_request("identify", explicit=explicit, input_manifest=self.inspection["input_manifest"])

    def _history(self, trial, request_base, executions, *, certify=False):
        history = {name: [] for name in ("prepare", "design", "compare")}
        for directory in sorted(executions.iterdir()):
            _child(trial, directory)
            if not directory.is_dir() or STAGE_NAME.fullmatch(directory.name) is None:
                raise StateError(f"Unrecognized BO stage directory: {directory}")
            stage, number = directory.name.split("_")
            if int(number) != len(history[stage]) + 1:
                raise StateError(f"Missing or out-of-order BO stage request: {directory}")
            if not (directory / "request.json").exists():
                # A crash after the exclusive mkdir can leave an unissued directory.
                if any(p.name != "worker.lock" and not p.name.startswith((".worker.lock.", ".request.json."))
                       for p in directory.iterdir()):
                    raise StateError(f"BO stage files exist without an issued request: {directory}")
                history[stage].append((directory, None, None))
                continue
            request = read_json(_checked(trial, directory / "request.json"))
            if (request.get("stage") != stage or request.get("plan") != self.plan
                    or any(request.get(k) != v for k, v in request_base.items())):
                raise StateError(f"BO evaluation request differs from its proposal or run: {directory}")
            _prove_stopped(trial, directory, request, certify=certify)
            history[stage].append((directory, request, _receipt(directory, request)))
        return history

    def _new_stage(self, executions, history, request):
        self._check_interrupted()
        name = request["stage"]
        directory = _mkdir(executions / f"{name}_{len(history[name])+1:04d}")
        report = None
        if name == "compare":
            report = Path(request["existing_report"]) if request.get("existing_report") else (
                executions.parent / "comparisons" / f"report_{len(history[name])+1:04d}")
            _child(executions.parent, report)
            if report.exists() and not request.get("existing_report"):
                raise StateError(f"Comparison destination already exists: {report}")
            request = {**request, "report": str(report)}
        value = self._invoke(directory, request)
        persisted = read_json(directory / "request.json")
        history[name].append((directory, persisted, _receipt(directory, persisted)))
        return value

    def _request_base(self, trial, proposal):
        explicit = proposal["plane"]["explicit"]
        candidate = proposal.get("candidate") or proposal["plane"]["candidate"]
        if self.inspection is None or not CANDIDATE_NAME.fullmatch(candidate["candidate_id"]):
            raise StateError("Missing frozen inspection or invalid catalog candidate")
        return {"trial": str(trial), "trial_number": proposal["trial_number"], "run_id": proposal["run_id"],
                "candidate": candidate, "explicit": explicit,
                "inspection": {k: v for k, v in self.inspection.items() if k != "environment"} |
                {"environment": {k: self.inspection["environment"][k] for k in ("fingerprint", "cutter")}}}

    def certify_interruption(self, trial_dir, proposal):
        """Seal a partially evaluated trial while the controller holds its writer lock."""
        trial = Path(trial_dir)
        executions = _child(trial, trial / "executions")
        if executions.is_dir():
            request = self._request_base(trial, proposal)
            history = self._history(trial, request, executions, certify=True)
            for _, design, _ in history["design"]:
                if design and _child(trial, Path(design["campaign"]) / "campaign.lock").exists():
                    raise StateError(f"Campaign lock survived the cooperative stop: {design['campaign']}")

    def evaluate(self, trial_dir, proposal):
        self._check_interrupted()
        trial = Path(trial_dir)
        request = self._request_base(trial, proposal)
        executions = _child(trial, trial / "executions")
        if not executions.exists():
            _mkdir(executions)
        history = self._history(trial, request, executions)
        recovered = _recover_campaign(trial, request, history["prepare"])
        campaign = recovered or Path(self._new_stage(executions, history, {**request, "stage": "prepare"})["campaign"])
        config, manifest, state, parts, artifacts = _campaign_state(trial, campaign, request)
        geometry_status, reasons = _prepared_status(manifest, state, parts, self.plan["target_part_count"])
        if geometry_status != "accepted":
            return _outcome(trial, campaign, state, parts, artifacts, history, geometry_status, reasons)

        if manifest["scheduling"] != "finished":
            lock_path = _child(trial, campaign / "campaign.lock")
            if lock_path.exists():
                _validate_recovery_lock(campaign, lock_path, history["design"])
            self._new_stage(executions, history, {**request, "stage": "design", "campaign": str(campaign),
                                                  "recover_lock_sha256": sha256(lock_path) if lock_path.exists() else None})
            config, manifest, state, parts, artifacts = _campaign_state(trial, campaign, request)
            if manifest["scheduling"] != "finished" or state["scheduling"] != "finished":
                raise StateError(f"Expected finished design campaign: {campaign}")

        if config.get("batch_config", {}).get("fail_fast"):
            missing = sorted(set(state["expected_part_ids"]) - state["selected_parts"].keys())
            if missing:
                return _outcome(trial, campaign, state, parts, artifacts, history, geometry_status,
                                [f"Missing eligible design result for part {part_id}" for part_id in missing])

        reports = {Path(r["report"]) for _, r, _ in history["compare"] if r and r.get("campaign") == str(campaign)
                   and (_child(trial, Path(r["report"]) / "COMMITTED")).is_file()}
        if len(reports) > 1:
            raise StateError(f"Multiple committed comparisons for one BO trial: {trial}")
        completed = [receipt["value"] for _, raw, receipt in history["compare"] if raw and receipt
                     and receipt.get("status") == "returned" and raw.get("campaign") == str(campaign)]
        if len(completed) > 1 or (completed and Path(completed[0]["report"]) not in reports):
            raise StateError(f"Comparison stage receipt cannot be reconciled: {trial}")
        if completed:
            adopted = completed[0]
        else:
            adopted = self._new_stage(executions, history, {**request, "stage": "compare", "campaign": str(campaign),
                                      "existing_report": str(next(iter(reports))) if reports else None})
        report = Path(adopted["report"])
        row, report_artifacts = _comparison_row(trial, campaign, report, request)
        if any(adopted["row"].get(key) != value for key, value in row.items()):
            raise StateError(f"Frozen viewer/fabrication row differs from the committed comparison: {report}")
        row = adopted["row"]
        return _outcome(trial, campaign, state, parts, artifacts + report_artifacts, history,
                        geometry_status, row["reasons"], report=report, row=row)


def _inspect_environment(plan, config):
    from cut_configuration_batch import _comparison_signature
    from cut_configuration_cache import collect_environment
    from cut_configuration_candidates import describe_input, cutter_identity
    from cut_configuration_comparison import _evaluation_spec, _transform_key, _key, QUALITY_POLICY

    original = describe_input(config)
    cutter_identity(config)
    environment = collect_environment(config, repository_root=REPOSITORY)
    environment.pop("collected_at", None)
    # The neighboring Grid experiment can publish results during inspection.
    # Frozen source and binary digests capture executable inputs independently.
    environment["repository"].pop("dirty_status", None)
    from importlib.machinery import EXTENSION_SUFFIXES
    native_modules = {"python": ("inflation", "inflatables_parametrization", "mesh_utilities", "wall_generation"),
                      "3rdparty/MeshFEM/python": ("field_sampler", "mesh", "py_newton_optimizer")}
    absent = [name for directory, names in native_modules.items() for name in names
              if not any((REPOSITORY / directory / (name + suffix)).is_file() for suffix in EXTENSION_SUFFIXES)]
    if absent:
        raise StateError(f"Evaluation Python ABI {sys.implementation.cache_tag} is missing compatible native files for: "
                         f"{', '.join(absent)}. Select the existing evaluation interpreter.")
    adapter_sources = {name: sha256(REPOSITORY / name) for name in (
        "python/plane_cut_grid_search.py", "python/plane_cut_grid_search_export.py", "python/MeshFEM/__init__.py",
        "3rdparty/MeshFEM/python/parallelism.py")}
    k = plan["target_part_count"]
    if k > min(config["execution"]["max_total_parts"], config["constraints"]["max_parts"]):
        raise StateError("BO part count exceeds the campaign geometry or execution budget")
    spec = _evaluation_spec(config, plan["evaluation_overrides"])
    signature = {"original_mesh": original["mesh_sha256"], "transform": _transform_key(original["common_transform"]),
                 "numerical_profile": _comparison_signature(config, original, environment, k),
                 "evaluation": spec, "topology_policy": config["constraints"]["topology_policy"],
                 "quality_policy": QUALITY_POLICY, "K": k}
    conditions = {"comparison_group": _key(signature), "group_signature": signature,
                  "evaluation_spec": spec, "mesh_sha256": original["mesh_sha256"],
                  "common_transform": original["common_transform"], "target_part_count": k,
                  "cutter": {**config["cutter"], **environment["cutter"], "epsilon": original["epsilon"]},
                  "constraints": config["constraints"], "execution": config["execution"],
                  "batch_evaluation": config["batch_config"]["evaluation"], "reuse": config["reuse"],
                  "comparison": config["comparison"], "evaluation_runtime": environment["python"],
                  "environment_fingerprint": environment["fingerprint"], "adapter_sources": adapter_sources}
    return {"input_manifest": original, "environment": environment,
            "comparison_conditions": conditions, "resolved_campaign_config": config}


def _enrich_row(row, state, parts, config):
    # Existing grid view contract is intentionally contained in this adapter.
    from plane_cut_grid_search import _failure_details, _part_reference
    from plane_cut_grid_search_export import freeze_fabrication

    selections = state.get("selected_parts", {})
    entries = parts.get("parts", [])
    expected = {p["part_id"]: p for p in entries}
    attempts = state.get("attempts", [])
    return {**row, "cut_details": state.get("cut", {}), "precheck_details": state.get("precheck", {}),
            "failures": _failure_details(state), "scheduling": state.get("scheduling"), "attempts": attempts,
            "parts_manifest_sha256": sha256(Path(row["parts_manifest_path"])),
            "part_references": [_part_reference(row, part, selections[part["part_id"]],
                                expected.get(part["part_id"], {}), attempts)
                                for part in row["parts"] if part.get("source_dir") and part["part_id"] in selections],
            **freeze_fabrication(row, selections, entries, config["batch_config"]["fabrication"])}


def _validate_owned_selection_paths(campaign, state, parts):
    for name in ("cut_metadata_path", "solver_cut_metadata_path"):
        if parts.get(name):
            _checked(campaign, parts[name])
    for part in parts.get("parts", []):
        for name, relative in (("npz_path", "npz_relative"), ("reference_npz_path", "reference_npz_relative"),
                               ("input_info_path", "input_info_relative")):
            if part.get(name):
                _checked(campaign, part[name])
            if part.get(relative):
                base = Path(state["parts_manifest_path"]).parent
                path = Path(part[relative])
                if path.is_absolute() or _checked(base, base / path) != Path(part[name]):
                    raise StateError(f"Prepared part uses an inconsistent relative path: {path}")
    for selection in state.get("selected_parts", {}).values():
        for name in ("source_dir", "artifact_dir", "original_source_dir"):
            if selection.get(name):
                _child(campaign, selection[name])
        if selection.get("artifact_dir"):
            manifest = _checked(campaign, Path(selection["artifact_dir"]) / "artifact_manifest.json")
            if source := read_json(manifest).get("metadata", {}).get("source_dir"):
                _child(campaign, source)
    for attempt in state.get("attempts", []):
        _child(campaign, attempt["attempt_dir"])
        if log := attempt.get("process", {}).get("log_path"):
            _child(campaign, log)
    for failure in state.get("failures", {}).values():
        if source := failure.get("source_dir"):
            _child(campaign, source)
    if state.get("cut", {}).get("artifact_dir"):
        _child(campaign, state["cut"]["artifact_dir"])


def _worker(request, directory):
    from cut_configuration_batch import prepare_campaign, resolve_config, run_campaign
    from cut_configuration_candidates import build_candidate_catalog
    from inverse_design_batch_inputs import read_msh22

    stage = request["stage"]
    plan = request["plan"]
    if stage in ("inspect", "identify"):
        raw = _candidate_config(plan, plan["campaign_config"]["output_root"], request.get("explicit"))
        config = resolve_config(raw, base_dir=REPOSITORY)
        if stage == "identify":
            original = request["input_manifest"]
            if sha256(config["original_mesh"]) != original["mesh_sha256"]:
                raise StateError("Original input changed before candidate identification")
            return build_candidate_catalog(config, original)["candidates"][0]
        inspected = _inspect_environment(plan, config)
        mesh = read_msh22(config["original_mesh"])
        if sha256(config["original_mesh"]) != inspected["input_manifest"]["mesh_sha256"]:
            raise StateError("Original input changed during BO inspection")
        return {**inspected, "mesh": {"vertices": mesh.vertices.tolist(), "faces": mesh.faces.tolist()}}

    trial = Path(request["trial"])
    if (_child(trial, directory).parent != trial / "executions" or STAGE_NAME.fullmatch(directory.name) is None
            or trial.name != f"trial_{request['trial_number']:04d}" or trial.parent.parent.name != request["run_id"]):
        raise StateError(f"Invalid evaluation stage location: {directory}")
    if stage == "prepare":
        parent = _child(trial, directory / "campaigns")
        if parent.exists():
            raise StateError(f"Preparation directory must be new: {parent}")
        raw = _candidate_config(plan, parent, request["explicit"])
        config = resolve_config(raw, base_dir=REPOSITORY)
        inspected = _inspect_environment(plan, config)
        expected = request["inspection"]
        if (inspected["input_manifest"] != expected["input_manifest"]
                or inspected["comparison_conditions"] != expected["comparison_conditions"]):
            raise StateError("Input or evaluation conditions changed before preparation")
        if build_candidate_catalog(config, inspected["input_manifest"])["candidates"] != [request["candidate"]]:
            raise StateError("Existing catalog did not reproduce the frozen proposal")
        prepared = prepare_campaign(config)
        campaign = _child(parent, prepared["campaign_dir"])
        _campaign_state(trial, campaign, request)
        return {"campaign": str(campaign)}

    campaign = _child(trial, request["campaign"])
    _tree(trial, campaign)
    config, manifest, state, parts, _ = _campaign_state(trial, campaign, request)
    _validate_owned_selection_paths(campaign, state, parts)
    status, _ = _prepared_status(manifest, state, parts, plan["target_part_count"])
    if status != "accepted":
        raise StateError(f"Attempted evaluation without BO precheck acceptance: {status}")
    if stage == "design":
        lock = _child(campaign, campaign / "campaign.lock")
        digest = request.get("recover_lock_sha256")
        if (digest and (not lock.is_file() or sha256(lock) != digest)) or (not digest and lock.exists()):
            raise StateError("Campaign lock changed after the BO owner check")
        run_campaign(campaign, retry_failed=False, recover_stale_lock=bool(digest))
        _campaign_state(trial, campaign, request)
        return {"campaign": str(campaign)}
    if stage != "compare" or manifest.get("scheduling") != "finished" or state.get("scheduling") != "finished":
        raise StateError("Comparison requires a finished BO design stage")
    from cut_configuration_comparison import compare_campaign

    report = _child(trial / "comparisons", request["report"])
    if request.get("existing_report"):
        if request["existing_report"] != str(report):
            raise StateError("Comparison recovery report path differs from the issued request")
    else:
        if report.exists():
            raise StateError(f"Comparison output must be new: {report}")
        current = _inspect_environment(plan, config)["comparison_conditions"]
        if current != request["inspection"]["comparison_conditions"]:
            raise StateError("Evaluation conditions changed before comparison")
        compare_campaign(campaign, report, evaluation_overrides=plan["evaluation_overrides"],
                         include_candidate_views=False, evaluation_cache_roots=())
    _tree(trial, report)
    row, _ = _comparison_row(trial, campaign, report, request)
    return {"report": str(report), "row": _enrich_row(row, state, parts, config)}


def _worker_entry(request_path):
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    directory = request_path.parent
    start = time.monotonic()
    with _stage_guard(directory):
        if _child(directory, directory / "FENCED.json").exists():
            raise StateError(f"Stage request has been fenced after an interruption: {directory}")
        request = read_json(_checked(directory, request_path))
        if (request["directory"] != str(directory) or Path.cwd() != directory
                or request.get("requested_on_host") != socket.gethostname()
                or request_path.name != "request.json" or os.environ.get("PYTHONDONTWRITEBYTECODE") != "1"
                or os.environ.get("GIT_OPTIONAL_LOCKS") != "0"):
            raise StateError("BO evaluation worker did not inherit its isolated request environment")
        if any(os.environ.get(key) != value for key, value in request["worker"]["environment"].items()):
            raise StateError("BO evaluation worker environment differs from its recorded environment")
        digest = sha256(request_path)
        atomic_json(directory / "worker_identity.json", {"hostname": socket.gethostname(),
                    "pid": os.getpid(), "process_group": os.getpgrp(), "start_token": _process_token(os.getpid()),
                    "directory": str(directory), "request_sha256": digest, "at": _now()})
        record = {"stage": request["stage"], "request_sha256": digest}
        try:
            record.update(status="returned", value=_worker(request, directory))
        except KeyboardInterrupt:
            atomic_json(directory / "INTERRUPTED.json", {"at": _now(), "elapsed_seconds": time.monotonic() - start})
            raise
        except Exception as error:
            record.update(status="failed", error=f"{type(error).__name__}: {error}")
            traceback.print_exc()
        atomic_json(directory / "receipt.json", {**record, "elapsed_seconds": time.monotonic() - start,
                    "finished_at": _now()})
        return 0 if record["status"] == "returned" else 1


if __name__ == "__main__":
    raise SystemExit(_worker_entry(Path(sys.argv[1])))

"""Breadth-first recursive plane-cut search with durable ordered commits."""

from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
from threading import Event
import time
from uuid import uuid4

import plane_cut_bayesian_optimization as bo
from plane_cut_bayesian_optimization_state import (
    REPOSITORY, StateError, atomic_json, ensure_inside, initialize_root, isolated_environment,
    read_json, sha256, sync_dir, utc_now, validate_output_root, writer_lock,
)
from recursive_plane_cut_metrics import rms
from recursive_plane_cut_single_search import node_seed, plan_for_job, ticket_total

SOURCE = Path(__file__).resolve().parent
DEFAULTS = {
    "rms_threshold": .015, "min_global_improvement": 0., "max_parts": 8, "max_depth": 4,
    "max_total_candidate_attempts": 300, "max_total_inverse_design_launches": None,
    "max_wall_time_seconds": None, "max_parallel_part_searches": 1, "max_parallel_grid_candidates": 1,
    "max_parallel_mh_candidates": 1, "seed": 42,
    "allow_partial_search_adoption": False,
}
ROOT_MARKER = ".recursive_plane_cut_root.json"


def _path(directory, value):
    if not isinstance(value, str) or not value:
        raise ValueError("Expected a nonempty path")
    return Path(os.path.abspath(directory / Path(value).expanduser()))


def configuration(path):
    path = Path(path).expanduser().resolve(strict=True)
    raw = read_json(path)
    path_keys = ("target_mesh", "single_cut_config", "output_root")
    if not isinstance(raw, dict) or set(raw) - {*DEFAULTS, *path_keys} or any(k not in raw for k in path_keys):
        raise ValueError("Configuration requires target_mesh, single_cut_config and output_root")
    config = {**DEFAULTS, **raw, **{key: str(_path(path.parent, raw[key])) for key in path_keys}}
    for key in ("max_parts", "max_depth", "max_total_candidate_attempts", "max_parallel_part_searches",
                "max_parallel_grid_candidates", "max_parallel_mh_candidates", "seed",
                "max_total_inverse_design_launches"):
        value = config[key]
        if value is None and key == "max_total_inverse_design_launches":
            continue
        minimum = 0 if key in ("max_depth", "seed", "max_total_inverse_design_launches") else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key in ("rms_threshold", "min_global_improvement", "max_wall_time_seconds"):
        value = config[key]
        if key == "max_wall_time_seconds" and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (
                key == "max_wall_time_seconds" and value == 0):
            raise ValueError(f"Invalid {key}")
    if type(config["allow_partial_search_adoption"]) is not bool:
        raise ValueError("allow_partial_search_adoption must be boolean")
    if config["seed"] >= 2**32:
        raise ValueError("seed must fit in 32 bits")
    root = validate_output_root(Path(config["output_root"]), (config["target_mesh"], config["single_cut_config"], path))
    if root.exists() and read_json(root / ROOT_MARKER) != {"schema_version": 1, "root": str(root)}:
        raise StateError("Select a dedicated recursive search output root")
    return config


def _resolve_bo(config, temporary):
    settings_path = Path(config["single_cut_config"])
    settings = read_json(settings_path)
    for key in ("campaign_template", "runtime_python", "evaluation_python", "cutter_executable"):
        settings[key] = str(_path(settings_path.parent, settings[key]))
    settings.update(original_mesh=config["target_mesh"], output_root=str(temporary / "probe_output"))
    staged = temporary / "settings.json"
    atomic_json(staged, settings)
    plan = bo.load_settings(staged)
    stage = bo._refinement_stage(plan)
    if not stage or plan["target_part_count"] != 2:
        raise ValueError("The referenced settings must enable local_grid or mh and target_part_count=2")
    phase = plan[bo.REFINEMENT_SETTINGS[stage]]
    phase["parallel_candidates"] = min(phase["parallel_candidates"], config[f"max_parallel_{stage}_candidates"])
    if stage == "grid":
        plan.update(batch_size=1, parallel_candidates=1)
    plan["settings_path"] = str(settings_path)
    plan["output_root"] = config["output_root"]
    plan["campaign_config"]["output_root"] = config["output_root"]
    return plan


def _provenance(config, plan):
    fingerprints = bo._file_fingerprints(plan)
    for file in [Path(config["single_cut_config"]), *SOURCE.glob("recursive_plane_cut_*.py")]:
        fingerprints[str(file)] = {"sha256": sha256(file)}
    metadata = bo.runtime_metadata(plan["runtime_python"])
    if errors := bo._dependency_errors(metadata, require_grid=plan.get("local_grid") is not None,
                                       require_mh=plan.get("mh") is not None):
        raise StateError(f"BO runtime requirements missing: {', '.join(errors)}")
    return {"files": fingerprints, "bo_runtime": metadata}


def _cpu_limit():
    if hasattr(os, "sched_getaffinity"):
        cores = len(os.sched_getaffinity(0))
    else:
        cores = os.cpu_count() or 1
    if os.environ.get("PBS_NODEFILE"):
        lines = Path(os.environ["PBS_NODEFILE"]).read_text().splitlines()
        if lines and len(set(lines)) > 1:
            raise StateError("The recursive job uses a single compute node")
        # Some PBS installations list only MPI slots in PBS_NODEFILE.
    if os.environ.get("NCPUS"):
        cores = min(cores, int(os.environ["NCPUS"]))
    return cores


def _check_resources(config, plan):
    stage = bo._refinement_stage(plan)
    phase = plan[bo.REFINEMENT_SETTINGS[stage]]
    bo_workers = min(plan["batch_size"], plan["parallel_candidates"], plan["max_attempts"])
    final_workers = min(phase["parallel_candidates"], phase["max_attempts"])
    required = config["max_parallel_part_searches"] * max(bo_workers, final_workers) * plan["threads"]
    if required > _cpu_limit():
        raise ValueError(f"Node workers × peak candidate workers × native threads requires {required} CPUs")


def _inspect(plan, directory):
    env = isolated_environment(directory, plan["threads"], native=True)
    result = subprocess.run([plan["evaluation_python"], "-B", str(SOURCE / "recursive_plane_cut_geometry.py"), "inspect"],
                            input=json.dumps(plan), text=True, capture_output=True, env=env, cwd=directory, timeout=180)
    if result.returncode:
        raise StateError(f"Evaluation preflight failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def preflight(path):
    config = configuration(path)
    with tempfile.TemporaryDirectory(prefix="recursive_cut_preflight_") as work:
        directory = Path(work).resolve()
        plan = _resolve_bo(config, directory)
        _check_resources(config, plan)
        provenance = _provenance(config, plan)
        context = _inspect(plan, directory / "evaluation")
    return {"config": config, "single_cut": plan, "provenance": provenance, "root": context}


def _mesh_record(path):
    return {"path": str(path), "sha256": sha256(path)}


def _node(node_id, parent, depth, geometry, plane_path, seed, *, status="pending"):
    return {"id": node_id, "parent": parent, "depth": depth, "children": [], "status": status,
            "plane_path": plane_path, **geometry, "seed": node_seed(seed, node_id),
            "moments": None, "observed": False, "verified": False, "fabrication": None,
            "artifacts": None, "adopted_candidate": None}


def _initial_state(run, manifest):
    geometry = _mesh_record(run / "original_target.msh")
    root = _node("r", None, 0, {"design": geometry, "reference": geometry, "topology": manifest["root"]["topology"]},
                 [], manifest["config"]["seed"])
    return {"schema_version": 1, "generation": 0, "status": "ready", "nodes": {"r": root}, "leaves": [],
            "initialized": False, "depth": None, "history": [], "wave": [], "jobs": {},
            "wall_seconds": 0., "updated_at": utc_now()}


def _score(state, manifest, *, omit=None, children=()):
    original = manifest["root"]["input_manifest"]
    return rms([*(state["nodes"][i]["moments"] for i in state["leaves"] if i != omit), *children],
               original["L_design"], expected_area=original["A_design"])


def _part_error(node, manifest):
    value = node["moments"]
    return rms([value], manifest["root"]["input_manifest"]["L_design"], expected_area=value[0]) if value else None


def _atomic_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                              for key, value in row.items()} for row in rows)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def summary(state, manifest):
    leaves = [state["nodes"][i] for i in state["leaves"]]
    unmatched = [n["id"] for n in leaves if _part_error(n, manifest) > manifest["config"]["rms_threshold"]]
    costs = _costs(state)
    reservations = [state["jobs"][i]["reservation"] for i in state["wave"]]
    return {"status": state["status"], "generation": state["generation"], "parts": len(leaves),
            "global_rms": _score(state, manifest), "observed": bool(leaves) and all(n["observed"] for n in leaves),
            "verified": bool(leaves) and all(n["verified"] for n in leaves), "threshold_met": bool(leaves) and not unmatched,
            "threshold_unmet_ids": unmatched, "fabrication_complete": bool(leaves) and all(
                n["fabrication"] and n["fabrication"]["complete"] for n in leaves),
            "leaf_stop_counts": dict(Counter(n["status"] for n in leaves)), "error": state.get("error"),
            "active_attempt_reservations": sum(item["attempts"] for item in reservations),
            "failed_attempt_fraction": costs["failed_attempts"] / costs["attempts"] if costs["attempts"] else None,
            "wall_seconds": state["wall_seconds"], **costs}


def _save(run, manifest, state, *, reports=True):
    state["generation"] += 1
    state["updated_at"] = utc_now()
    atomic_json(run / "checkpoint.json", state, replace=True)
    if reports:
        # The checkpoint is authoritative. Reports can be regenerated after
        # an interruption between the following independent publications.
        atomic_json(run / "tree.json", {key: state[key] for key in ("generation", "nodes", "leaves")}, replace=True)
        atomic_json(run / "search_summary.json", summary(state, manifest), replace=True)
        _atomic_csv(run / "history.csv", state["history"])
        _atomic_csv(run / "leaf_summary.csv", [
            {"id": n["id"], "depth": n["depth"], "rms": _part_error(n, manifest), "area": n["moments"][0],
             "topology": n["topology"], "threshold_met": _part_error(n, manifest) <= manifest["config"]["rms_threshold"],
             "observed": n["observed"], "verified": n["verified"], "status": n["status"],
             "fabrication": n["fabrication"]["complete"] if n["fabrication"] else False}
            for n in (state["nodes"][i] for i in state["leaves"])
        ])


def _costs(state):
    recorded = [job.get("usage", {}) for job in state["jobs"].values()]
    return {key: sum(item.get(key, 0) for item in recorded) for key in
            ("attempts", "failed_attempts", "reserved_part_launches_used", "worker_seconds", *bo.COUNT_FIELDS)}


def _allocation(state, manifest, *, baseline):
    config, plan = manifest["config"], manifest["single_cut"]
    spent = _costs(state)
    active = [state["jobs"][i]["reservation"] for i in state["wave"]]
    attempts = config["max_total_candidate_attempts"] - spent["attempts"] - sum(j["attempts"] for j in active)
    full = 1 if baseline else bo._ledger_limits(plan)[0]
    slots = min(full, attempts)
    limits = config["max_total_inverse_design_launches"]
    parts = 1 if baseline else 2
    if limits is not None:
        limits -= spent["reserved_part_launches_used"] + sum(j["launches"] for j in active)
        slots = min(slots, limits // parts)
    if slots <= 0 or (slots < full and not config["allow_partial_search_adoption"]):
        return None
    return {"attempts": slots, "launches": None if limits is None else slots * parts, "truncated": slots < full}


def _job_request(run, manifest, state, node_id, reservation, *, baseline):
    node = state["nodes"][node_id]
    name = "baseline" if baseline else node_id
    job = run / "nodes" / node_id / ("baseline_design" if baseline else "search")
    snapshot = state["depth"]
    rest = [entry["moments"] for i, entry in snapshot["parts"].items() if i != node_id]
    plan = plan_for_job(manifest["single_cut"], node, manifest["root"], reservation, rest, job, baseline=baseline)
    request = {"plan": plan, "design": node["design"], "reference": node["reference"],
               "bo_run": str(job / f"bo_{uuid4().hex}"), "reservation": reservation,
               "environment_fingerprint": manifest["root"]["environment"]["fingerprint"],
               "evaluation_spec": manifest["root"]["comparison_conditions"]["evaluation_spec"]}
    job.mkdir(parents=True, exist_ok=True)
    request_file = job / "request.json"
    if request_file.exists():
        previous = read_json(request_file)
        # A crash before saving the wave leaves a durable, unissued request.
        request["bo_run"] = previous["bo_run"]
        if previous != request:
            raise StateError(f"Unissued request changed for {node_id}")
    else:
        atomic_json(request_file, request)
    if not (job / "snapshot.json").exists():
        atomic_json(job / "snapshot.json", snapshot)
    state["jobs"][name] = {"node_id": node_id, "request": str(request_file.relative_to(run)),
                           "bo_run": str(Path(request["bo_run"]).relative_to(run)), "reservation": reservation}
    state["wave"].append(name)


def _freeze_depth(state, depth):
    state["depth"] = {"depth": depth, "parts": {i: {"moments": state["nodes"][i]["moments"]} for i in state["leaves"]}}


def _marker(job):
    path = job / "session.json"
    return read_json(path) if path.is_file() else None


def execute_wave(run, manifest, state, stop, lock_descriptor):
    active = {}
    try:
        for name in state["wave"]:
            job = state["jobs"][name]
            request_file = ensure_inside(run, run / job["request"])
            directory = request_file.parent
            marker = _marker(directory)
            if marker and marker["status"] != "interrupted":
                continue
            runtime = directory / "runtime" / f"session_{uuid4().hex}"
            if (directory / "runtime").exists() and not marker:
                issued = list((directory / "runtime").glob("*/ISSUED.json"))
                if issued and read_json(max(issued, key=lambda path: path.stat().st_mtime_ns))["host"] != socket.gethostname():
                    raise StateError(f"Cannot certify stopped node worker on another host: {directory}")
            env = isolated_environment(runtime, manifest["single_cut"]["threads"])
            atomic_json(runtime / "ISSUED.json", {"host": socket.gethostname(), "at": utc_now()})
            if marker:
                (directory / "session.json").rename(runtime / "previous_session.json")
            with (runtime / "controller.log").open("xb") as log:
                command = [manifest["single_cut"]["runtime_python"], "-B", str(SOURCE / "recursive_plane_cut_single_search.py"), str(request_file)]
                process = subprocess.Popen(command, env=env, cwd=runtime, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                           pass_fds=(lock_descriptor,))
            atomic_json(runtime / "PROCESS.json", {"pid": process.pid, "host": socket.gethostname()})
            active[name] = (process, runtime)
        signaled = set()
        while any(process.poll() is None for process, _ in active.values()):
            if stop():
                ready = {name: worker for name, worker in active.items()
                         if name not in signaled and (worker[1] / "SIGNALS_READY").is_file()}
                _signal_workers(ready)
                signaled.update(ready)
            time.sleep(.15)
        for process, runtime in active.values():
            if process.returncode:
                raise StateError(f"Node search exited with status {process.returncode}. See {runtime / 'controller.log'}")
    finally:
        _signal_workers(active)
        for process, _ in active.values():
            process.wait()


def _signal_workers(active):
    for process, _ in active.values():
        if process.poll() is None:
            try:
                process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass


def _read_outcome(run, job):
    from plane_cut_bayesian_optimization_archive import _read_manifest

    directory = (run / job["request"]).parent
    marker = _marker(directory)
    if not marker:
        raise StateError(f"Node search yielded no session record: {directory}")
    search = run / job["bo_run"]
    trials = []
    if (search / "RUN_COMMITTED").exists():
        trials = bo._result_snapshot(search, _read_manifest(search)[0], strict_artifacts=True)["trials"]
    count = {key: 0 for key in bo.COUNT_FIELDS}
    candidates, failed = [], 0
    for trial in trials:
        result, proposal = trial["result"], trial["proposal"]
        if not result:
            count["launch_unknown"] += 1
            continue
        for key in count:
            count[key] += result["counts"][key]
        if result["observed_eligible"]:
            candidates.append({"number": proposal["trial_number"], "plane": proposal["plane"],
                               "row": result["row"], "prepared": read_json(result["references"]["parts_manifest"])})
        else:
            failed += 1
    seconds = marker["seconds"] + sum(read_json(path)["seconds"] for path in directory.glob("runtime/*/previous_session.json"))
    usage = {"attempts": len(trials), "failed_attempts": failed, "reserved_part_launches_used": ticket_total(directory),
             "worker_seconds": seconds, **count}
    return marker["status"], candidates, usage


def _populate(node, candidate, part, manifest):
    row = candidate["row"]
    pid = part["part_id"]
    node.update(moments=part["moments"], observed=True, verified=row["verified_eligible"],
                artifacts=next(x for x in row["part_references"] if x["part_id"] == pid),
                reference_evaluation=part["metrics"], optimization_quality=part["quality"]["optimization_quality"])
    frozen = next((x for x in row["fabrication_parts"] if x["part_id"] == pid), None)
    reasons = [r for r in row["fabrication_reasons"] if r.get("part_id") in (None, pid)]
    node["fabrication"] = {"complete": bool(frozen and not reasons and frozen.get("files")),
                           "part": frozen, "reasons": reasons, "settings": row["requested_fabrication"]}
    node["rms"] = _part_error(node, manifest)


def commit_result(state, manifest, node_id, candidates, *, baseline=False, incomplete=False):
    """Score every observation against the latest partition in stable trial order."""
    node = state["nodes"][node_id]
    before = _score(state, manifest)
    leaves = state["leaves"].copy()
    config = manifest["config"]
    scored = []
    for candidate in candidates:
        if incomplete and not config["allow_partial_search_adoption"]:
            break
        children = [part["moments"] for part in candidate["row"]["parts"]]
        value = _score(state, manifest, omit=node_id, children=children)
        scored.append((value, candidate["number"], candidate))
    snapshot_ranks = {n: rank for rank, (_, n) in enumerate(sorted(
        (candidate["row"]["normalized_rms"], candidate["number"]) for candidate in candidates), 1)}
    ranked = sorted((value, number, candidate) for value, number, candidate in scored if value is not None)
    post_ranks = {number: rank for rank, (_, number, _) in enumerate(ranked, 1)}
    chosen = None
    if not ranked:
        status = "budget_exhausted" if incomplete else ("baseline_failed" if baseline else
                 "no_feasible_initial_cut" if before is None else "no_feasible_candidate")
    else:
        after, _, best = ranked[0]
        if baseline:
            _populate(node, best, best["row"]["parts"][0], manifest)
            state["leaves"] = [node_id]
            status = "baseline_evaluated"
            chosen = best
        elif len(leaves) + 1 > config["max_parts"]:
            status = "part_limit"
        elif before is not None and before - after <= config["min_global_improvement"]:
            status = "no_improving_candidate"
        else:
            chosen = best
            status = "initial_feasibility_cut" if before is None else "split_accepted"
            plane = best["plane"]["candidate"]["plane"]
            plane = {key: plane[key] for key in ("point", "normal")}
            part_by_id = {p["part_id"]: p for p in best["row"]["parts"]}
            for entry in sorted(best["prepared"]["parts"], key=lambda p: p["side"]):
                side, pid = entry["side"], entry["part_id"]
                child_id = f"{node_id}.{side[0]}"
                geometry = best["prepared"]["recursive_children"][side]
                child = _node(child_id, node_id, node["depth"] + 1, geometry,
                              [*node["plane_path"], {"node_id": node_id, "side": side, "plane": plane}],
                              config["seed"])
                _populate(child, best, part_by_id[pid], manifest)
                state["nodes"][child_id] = child
                node["children"].append(child_id)
            state["leaves"] = sorted([*(i for i in leaves if i != node_id), *node["children"]])
            node.update(adopted_candidate=best["row"]["candidate_id"], cut_plane=plane, adopted_trial=best["number"])
    node["status"] = "pending" if status == "baseline_evaluated" else status
    after = _score(state, manifest)
    state["history"].append({"node_id": node_id, "depth": node["depth"], "reason": status,
                             "leaves_before": leaves, "leaves_after": state["leaves"].copy(),
                             "N": len(state["leaves"]), "before": before, "after": after,
                             "improvement": before - after if before is not None and after is not None else None,
                             "chosen_trial": chosen["number"] if chosen else None, "at": utc_now(), **_costs(state)})
    node.setdefault("decisions", []).append({
        "reason": status, "chosen_trial": chosen["number"] if chosen else None,
        "ranking": [{"trial": n, "global_at_commit": value, "snapshot_rank": snapshot_ranks[n],
                     "commit_rank": post_ranks.get(n), "adopted": bool(chosen and chosen["number"] == n)}
                    for value, n, _ in sorted(scored, key=lambda record: record[1])],
    })
    if baseline or before is None:
        state["initialized"] = True
    return status


def coordinate(run, manifest, state, *, execute=execute_wave, lock_descriptor=None, job_seconds=None,
               stop_event=None, stop_file=None):
    config = manifest["config"]
    started = time.monotonic()
    elapsed_before = state["wall_seconds"]
    if state.get("running_since") is not None:
        # After an unclean exit, conservatively charge from the last durable
        # running checkpoint through recovery.
        elapsed_before += max(0., time.time() - state["running_since"])
    event = stop_event or Event()

    def should_stop():
        return (event.is_set() or (stop_file is not None and stop_file.exists())
                or (job_seconds is not None and time.monotonic() - started >= job_seconds) or over_wall())

    def over_wall():
        limit = config["max_wall_time_seconds"]
        return limit is not None and elapsed_before + time.monotonic() - started >= limit

    def save(*, reports=True):
        state["wall_seconds"] = elapsed_before + time.monotonic() - started
        state["running_since"] = time.time() if state["status"] == "running" else None
        _save(run, manifest, state, reports=reports)

    state["status"] = "running"
    state.pop("error", None)
    save()
    try:
        while True:
            if should_stop() and not over_wall():
                state["status"] = "interrupted"
                break
            if not state["wave"]:
                if over_wall():
                    state["status"] = "budget_exhausted"
                    break
                if not state["initialized"]:
                    root = state["nodes"]["r"]
                    baseline = manifest["root"]["disk"]
                    if not baseline and (config["max_parts"] < 2 or config["max_depth"] < 1):
                        reason = "part_limit" if config["max_parts"] < 2 else "depth_limit"
                        root["status"] = state["status"] = reason
                        break
                    _freeze_depth(state, 0)
                    if (reservation := _allocation(state, manifest, baseline=baseline)) is None:
                        root["status"] = state["status"] = "budget_exhausted"
                        break
                    _job_request(run, manifest, state, "r", reservation, baseline=baseline)
                else:
                    if not state["leaves"]:
                        state["status"] = state["nodes"]["r"]["status"]
                        break
                    pending = sorted((state["nodes"][i] for i in state["leaves"]
                                      if state["nodes"][i]["status"] == "pending"), key=lambda n: (n["depth"], n["id"]))
                    if not pending:
                        state["status"] = ("budget_exhausted" if any(state["nodes"][i]["status"] == "budget_exhausted"
                                                                  for i in state["leaves"]) else "finished")
                        break
                    depth = pending[0]["depth"]
                    if not state["depth"] or state["depth"]["depth"] != depth or state["depth"].get("baseline"):
                        _freeze_depth(state, depth)
                    for node in (n for n in pending if n["depth"] == depth):
                        if _part_error(node, manifest) <= config["rms_threshold"]:
                            node["status"] = "threshold_met"
                        elif depth >= config["max_depth"]:
                            node["status"] = "depth_limit"
                        elif len(state["leaves"]) >= config["max_parts"]:
                            node["status"] = "part_limit"
                        elif len(state["wave"]) < config["max_parallel_part_searches"]:
                            reservation = _allocation(state, manifest, baseline=False)
                            if reservation:
                                _job_request(run, manifest, state, node["id"], reservation, baseline=False)
                            elif not state["wave"]:
                                node["status"] = "budget_exhausted"
                    if not state["wave"]:
                        save()
                        continue
                save()
            if not over_wall():
                execute(run, manifest, state, should_stop, lock_descriptor)
            if should_stop() and not over_wall():
                state["status"] = "interrupted"
                break
            for name in state["wave"].copy():
                job = state["jobs"][name]
                if not _marker((run / job["request"]).parent):
                    status, candidates, usage = "interrupted", [], {}
                else:
                    status, candidates, usage = _read_outcome(run, job)
                job.update(status=status, usage=usage)
                incomplete = status != "finished" or job["reservation"]["truncated"]
                if name == "baseline":
                    state["depth"]["baseline"] = True
                job["decision"] = commit_result(state, manifest, job["node_id"], candidates,
                                                baseline=name == "baseline", incomplete=incomplete)
                state["wave"].remove(name)
                save()
    except BaseException as exc:
        state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "error", error=str(exc))
        save()
        raise
    if state["status"] == "budget_exhausted":
        for node in state["nodes"].values():
            if node["status"] == "pending":
                node["status"] = ("threshold_met" if node["moments"] and _part_error(node, manifest) <= config["rms_threshold"]
                                  else "budget_exhausted")
    save()
    return summary(state, manifest)


def _read_manifest(run):
    marker = read_json(run / "RUN_COMMITTED")
    if sha256(run / "run_manifest.json") != marker.get("sha256"):
        raise StateError("Recursive run manifest failed its integrity check")
    return read_json(run / "run_manifest.json")


def _run_options(run, manifest, state, descriptor, job_seconds, stop_file):
    event = Event()
    # Notebook kernels can call the same coordinator on their main thread.
    previous = {sig: signal.signal(sig, lambda *_: event.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        return coordinate(run, manifest, state, lock_descriptor=descriptor, job_seconds=job_seconds,
                          stop_event=event, stop_file=stop_file)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run_search(path, *, job_seconds=None, stop_file=None):
    started = time.monotonic()
    manifest = preflight(path)
    root = Path(manifest["config"]["output_root"])
    if not root.exists():
        initialize_root(root)
        atomic_json(root / ROOT_MARKER, {"schema_version": 1, "root": str(root)})
    run = root / f"recursive_{uuid4().hex}"
    run.mkdir(mode=0o700)
    sync_dir(root)
    manifest.update(schema_version=1, run_id=run.name, recorded_run_dir=str(run), created_at=utc_now(),
                    seed_rule="uint32_be(first 4 bytes of SHA256(seed:node_id))",
                    tie_break="full precision score, then durable trial number")
    shutil.copyfile(manifest["config"]["target_mesh"], run / "original_target.msh")
    if sha256(run / "original_target.msh") != manifest["root"]["input_manifest"]["mesh_sha256"]:
        raise StateError("Original mesh changed during run setup")
    (run / "nodes").mkdir()
    settings = Path(manifest["config"]["single_cut_config"])
    shutil.copyfile(settings, run / "single_cut_settings.json")
    if sha256(run / "single_cut_settings.json") != manifest["provenance"]["files"][str(settings)]["sha256"]:
        raise StateError("BO settings changed during run setup")
    atomic_json(run / "resolved_config.json", manifest["config"])
    atomic_json(run / "root_context.json", manifest["root"])
    for key in ("campaign_template", "batch_template"):
        file = Path(manifest["provenance"]["files"][key]["path"])
        if sha256(file) != manifest["provenance"]["files"][key]["sha256"]:
            raise StateError(f"{key} changed before the run was created")
        shutil.copyfile(file, run / f"{key}.json")
    with writer_lock(run) as descriptor:
        atomic_json(run / "run_manifest.json", manifest)
        state = _initial_state(run, manifest)
        _save(run, manifest, state)
        atomic_json(run / "RUN_COMMITTED", {"sha256": sha256(run / "run_manifest.json")})
        print(f"Recursive run: {run}", flush=True)
        remaining = max(.001, job_seconds - (time.monotonic() - started)) if job_seconds is not None else None
        _run_options(run, manifest, state, descriptor, remaining, stop_file)
    return run


def resume_search(run, *, job_seconds=None, stop_file=None):
    started = time.monotonic()
    run = Path(run).expanduser().absolute()
    ensure_inside(run.parent, run)
    manifest = _read_manifest(run)
    if manifest["recorded_run_dir"] != str(run):
        raise StateError("Resume on the original work directory. Copied runs can be browsed.")
    with writer_lock(run) as descriptor:
        state = read_json(run / "checkpoint.json")
        if state["status"] not in {"error", "interrupted", "running", "ready"}:
            _save(run, manifest, state)
            return run
        plan = manifest["single_cut"]
        _check_resources(manifest["config"], plan)
        if _provenance(manifest["config"], plan) != manifest["provenance"]:
            raise StateError("The input, settings, binaries, source or BO runtime changed")
        if sha256(run / "original_target.msh") != manifest["root"]["input_manifest"]["mesh_sha256"]:
            raise StateError("The bundled original mesh changed")
        with tempfile.TemporaryDirectory(prefix="resume_preflight_", dir=run) as temporary:
            current = _inspect(plan, Path(temporary))
        if (current["environment"]["fingerprint"] != manifest["root"]["environment"]["fingerprint"]
                or current["comparison_conditions"] != manifest["root"]["comparison_conditions"]):
            raise StateError("Evaluation conditions changed")
        remaining = max(.001, job_seconds - (time.monotonic() - started)) if job_seconds is not None else None
        _run_options(run, manifest, state, descriptor, remaining, stop_file)
    return run

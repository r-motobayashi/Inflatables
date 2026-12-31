"""Reuse the existing BO ledger, campaigns and refinement planners in a node process."""

from functools import partial
import hashlib
import math
from pathlib import Path
import re
import signal
import sys
from threading import Event, Lock
import time
from unittest.mock import patch

import plane_cut_bayesian_optimization as bo
import plane_cut_bayesian_optimization_backend as native
from plane_cut_bayesian_optimization_state import StateError, atomic_json, ensure_inside, read_json, sha256, utc_now
from recursive_plane_cut_metrics import moments, rms

_BASELINE = {"label": "uncut_baseline", "point": [0, 0, 0], "normal": [1, 0, 0]}
_ORIGINAL_PRECHECK = native._prepared_status


class LaunchBudgetReached(Exception):
    pass


def node_seed(seed, node_id):
    return int.from_bytes(hashlib.sha256(f"{seed}:{node_id}".encode()).digest()[:4], "big")


def ticket_total(job):
    return sum(read_json(path)["maximum_part_launches"] for path in job.glob("launches/*.json"))


def baseline_prepared_status(manifest, state, parts, count):
    if count == 1 and state["cut"]["status"] == "baseline":
        state = {**state, "cut": {**state["cut"], "status": "valid"}}
    return _ORIGINAL_PRECHECK(manifest, state, parts, count)


class RecursiveBackend(native.CampaignBackend):
    def __init__(self, plan, runtime, job, *, stop_event):
        super().__init__(plan, runtime, stop_event=stop_event)
        self.job = job
        self.launch_lock = Lock()

    def _new_stage(self, executions, history, request):
        if request["stage"] == "design":
            campaign = Path(request["campaign"])
            _, _, state, _, _ = native._campaign_state(executions.parent, campaign, request)
            # Prior interrupted results may still be adopted by run_campaign.
            # Reserve the upper bound before that process can launch any solver.
            count = len(set(state["expected_part_ids"]) - state["selected_parts"].keys())
            with self.launch_lock:
                self._check_interrupted()
                used = ticket_total(self.job)
                limit = self.plan["recursive"]["launch_limit"]
                if limit is not None and used + count > limit:
                    raise LaunchBudgetReached("Reserved inverse-design launch budget exhausted")
                tickets = self.job / "launches"
                tickets.mkdir(exist_ok=True)
                atomic_json(tickets / f"{len(list(tickets.glob('*.json'))):06d}.json",
                            {"maximum_part_launches": count, "trial": request["trial_number"],
                             "campaign": str(campaign), "at": utc_now()})
        return super()._new_stage(executions, history, request)

    def evaluate(self, trial_dir, proposal):
        outcome = super().evaluate(trial_dir, proposal)
        recursive = self.plan["recursive"]
        prepared = read_json(outcome["references"]["parts_manifest"])
        for record in (prepared.get("recursive_coverage", {}).get("metadata"), *(
                entry[key] for entry in prepared.get("recursive_children", {}).values()
                for key in ("design", "reference"))):
            if record:
                outcome["artifacts"].append(str(native._checked(Path(trial_dir), record["path"], record["sha256"])))
        ref_process = prepared.get("recursive_reference_process", {})
        if ref_process.get("pid"):
            outcome["counts"]["cutter_launches"] += 1
            outcome["timings"]["recursive_reference_cut_seconds"] = ref_process.get("elapsed_seconds")
        if ref_process.get("log_path"):
            outcome["artifacts"].append(ref_process["log_path"])
        row = outcome["row"]
        if not row or row.get("observed_eligible") is not True:
            return outcome
        try:
            for p in row["parts"]:
                p["moments"] = moments(p["metrics"])
            score = rms([*recursive["rest"], *(p["moments"] for p in row["parts"])],
                        recursive["diagonal"], expected_area=recursive["root_area"])
            if score is None:
                raise ValueError("Candidate does not cover the frozen root partition")
        except (KeyError, TypeError, ValueError) as exc:
            row.update(normalized_rms=None, observed_eligible=False, verified_eligible=False)
            row["reasons"].append(str(exc))
        else:
            row.update(local_normalized_rms=row["normalized_rms"], normalized_rms=score)
        return outcome


def _baseline_proposal(backend, _prior, _observations, **kwargs):
    backend._check_interrupted()
    candidate = backend.identify(_BASELINE)
    return {"proposal_source": "uncut_baseline", "sobol_cursor_before": 0, "sobol_cursor_after": 0,
            "plane": {"geometry_status": "ready", "explicit": _BASELINE, "candidate": candidate,
                      "candidate_id": candidate["candidate_id"], "unit": [0, 0, .5], "raw_unit": [0, 0, .5]}}


def _configure_torch(plan):
    import torch
    from botorch.acquisition.analytic import LogExpectedImprovement

    torch.set_num_threads(plan["threads"])
    torch.set_num_interop_threads(1)


def node_worker(request_path):
    from plane_cut_bayesian_optimization_proposals import PlaneGeometry, fit_final_bo, propose, propose_batch

    job = request_path.parent
    request = read_json(request_path)
    plan, run = request["plan"], Path(request["bo_run"])
    ensure_inside(job, run)
    stop_event = Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop_event.set())
    atomic_json(Path.cwd() / "SIGNALS_READY", {"at": utc_now()})
    launch_time = time.monotonic()
    baseline = plan["recursive"]["baseline"]

    def scoped_run_path(value):
        path = Path(value)
        if path != run or not bo.RUN_ID.fullmatch(path.name) or not path.is_dir():
            raise StateError("BO path differs from the recursive node request")
        return ensure_inside(job, path)

    worker = RecursiveBackend(plan, Path.cwd() / "evaluation", job, stop_event=stop_event)
    # These module bindings are confined to the dedicated node interpreter.
    with patch.object(bo, "_run_path", scoped_run_path), patch.object(
        native, "SOURCE", Path(__file__).with_name("recursive_plane_cut_geometry.py")
    ), patch.object(native, "CANDIDATE_NAME", re.compile(r"(?:uncut_|cut_)[0-9a-f]{20}(?:[0-9a-f]{44})?")), patch.object(
        native, "_prepared_status", baseline_prepared_status
    ):
        status = "finished"
        try:
            if not baseline:
                _configure_torch(plan)
            for field in ("design", "reference"):
                mesh_record = request[field]
                if sha256(mesh_record["path"]) != mesh_record["sha256"]:
                    raise StateError(f"Inherited {field} mesh changed")
            inspection = dict(worker.inspect())
            mesh = inspection.pop("mesh")
            if inspection["input_manifest"]["mesh_sha256"] != request["design"]["sha256"]:
                raise StateError("Inspected design mesh differs from the frozen request")
            if (inspection["environment"]["fingerprint"] != request["environment_fingerprint"]
                    or inspection["comparison_conditions"]["evaluation_spec"] != request["evaluation_spec"]):
                raise StateError("Node environment or evaluation conditions differ from the recursive run")
            manifest_file = run / "RUN_COMMITTED"
            if manifest_file.exists():
                manifest = bo._run_manifest(run)
                if manifest["settings"] != plan or manifest["inspection"] != inspection:
                    raise StateError("Node input, campaign or runtime conditions changed")
                previously_finished = bo.browse_run(run, strict_artifacts=True)["checkpoint"]["status"] == "finished"
            else:
                if run.exists() and any(run.iterdir()):
                    # Only ledger initialization files can exist before the run marker.
                    allowed = {"attempts", "batches", "checkpoint.json", "run_manifest.json"}
                    if any(x.name not in allowed or (x.is_dir() and any(x.iterdir())) for x in run.iterdir()):
                        raise StateError("Uncommitted node ledger contains unexpected work")
                    for x in run.iterdir():
                        x.rmdir() if x.is_dir() else x.unlink()
                run.mkdir(exist_ok=True)
                manifest = {"schema_version": bo.SCHEMA, "run_id": run.name, "settings": plan,
                            "inspection": inspection, "created_at": utc_now(), "training_policy": bo.TRAINING_POLICY}
                bo._new_ledger(run, manifest)
                previously_finished = False
            if not previously_finished:
                if baseline:
                    bo.run_trials(run, manifest, worker, partial(_baseline_proposal, worker))
                else:
                    geometry = PlaneGeometry(mesh["vertices"], mesh["faces"], inspection["input_manifest"],
                                             plan["u_bounds"], catalog_candidate=worker.identify)

                    def grid_planner(observations, proposals):
                        from plane_cut_bayesian_optimization_grid import plan_grid
                        gp, fit = fit_final_bo(plan, observations, through_trial=len(proposals))
                        return {**plan_grid(geometry, plan, observations, proposals, gp), "final_fit": fit}

                    def propose_one(*args, **kwargs):
                        worker._check_interrupted()
                        return propose(plan, geometry, *args, **kwargs)

                    mh_planner = None
                    if plan.get("mh") is not None:
                        from plane_cut_bayesian_optimization_mh import plan_mh_stage
                        mh_planner = partial(plan_mh_stage, geometry, plan, stop_event=stop_event)

                    bo.run_trials(run, manifest, worker, propose_one,
                                  batch_proposer=partial(propose_batch, plan, geometry),
                                  grid_planner=grid_planner, mh_planner=mh_planner, stop_event=stop_event)
        except LaunchBudgetReached:
            status = "budget_exhausted"
        except KeyboardInterrupt:
            status = "interrupted"
            if (run / "RUN_COMMITTED").exists():
                for trial in bo.browse_run(run, strict_artifacts=True)["trials"]:
                    proposal = trial["proposal"]
                    if trial["result"] is None and proposal["plane"]["geometry_status"] == "ready":
                        worker.certify_interruption(bo._attempt_path(run, proposal["trial_number"]), proposal)
        atomic_json(job / "session.json", {"status": status, "at": utc_now(),
                                          "seconds": time.monotonic() - launch_time}, replace=True)
        return status


def plan_for_job(settings, node, context, reservation, rest, job, *, baseline):
    from copy import deepcopy

    plan = deepcopy(settings)
    slots = reservation["attempts"]
    design = node["design"]
    campaign = plan["campaign_config"]
    transform = context["input_manifest"]["common_transform"]
    coordinates = {key: transform[key] for key in ("scale", "translation", "input_unit", "distance_unit")}
    campaign["batch_overrides"]["coordinates"] = {"mode": "explicit", **coordinates}
    plan.update(original_mesh=design["path"], output_root=str(job), seed=node["seed"],
                target_part_count=1 if baseline else 2)
    if baseline or plan.get("mh") is None:
        plan.update(batch_size=1, parallel_candidates=1)
    campaign.update(original_mesh=design["path"], output_root=str(job))
    campaign["reuse"].update(search_campaigns=[], legacy_runs=[])
    if baseline:
        plan.pop("mh", None)
        plan.update(max_attempts=1, initial_sobol_attempts=0, min_valid_observations=None, local_grid=None,
                    fixed_parameters={"phi_deg": 0, "psi_deg": 0, "u": .5})
    else:
        bo_slots = min(slots, plan["max_attempts"])
        phase_key = bo.REFINEMENT_SETTINGS[bo._refinement_stage(plan)]
        phase = plan[phase_key]
        local_slots = min(slots - bo_slots, phase["max_attempts"])
        plan.update(max_attempts=bo_slots, initial_sobol_attempts=min(plan["initial_sobol_attempts"], bo_slots))
        plan[phase_key] = {**phase, "max_attempts": local_slots} if local_slots else None
    plan["recursive"] = {
        "baseline": baseline, "rest": rest, "plane_path": node["plane_path"], "reference": node["reference"],
        "reference_area": node["moments"][0] if node["moments"] else context["input_manifest"]["A_design"],
        "root_area": context["input_manifest"]["A_design"], "diagonal": context["input_manifest"]["L_design"],
        "epsilon": context["input_manifest"]["epsilon"], "launch_limit": reservation["launches"],
    }
    if not math.isfinite(plan["recursive"]["reference_area"]):
        raise StateError("Node reference area is nonfinite")
    return plan


if __name__ == "__main__":
    node_worker(Path(sys.argv[1]))

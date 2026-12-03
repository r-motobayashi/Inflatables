"""Prepare, design and report in one Miyabi job using the shared grid pipeline."""

import argparse
from collections import Counter
import json
import signal
import time

from grid_parallel import CHECKPOINT_CANDIDATES, run_parallel_experiment
from plane_cut_grid_search import create_grid_report, experiment_progress, prepare_experiment


def check_design_dependencies():
    from inverse_design_batch_pipeline import _native_modules

    _native_modules()
    # Fabrication is a separate stage that the import check above does not cover.
    from fabrication import writeFabricationData

    if not callable(writeFabricationData):
        raise RuntimeError("The fabrication SVG writer is unavailable")


def print_progress(stage, progress):
    print(json.dumps({"stage": stage, **progress}, ensure_ascii=False, indent=2), flush=True)


def run_job(args):
    design_deadline = time.monotonic() + args.walltime_seconds - args.report_reserve_seconds
    if args.experiment:
        experiment = args.experiment
        progress = experiment_progress(experiment)
    else:
        check_design_dependencies()
        print(f"Starting cut and boundary repair with {args.settings}", flush=True)
        progress = prepare_experiment(args.settings, checkpoint_candidates=CHECKPOINT_CANDIDATES)
        experiment = progress["experiment_dir"]
        reasons = Counter(reason["code"] for row in progress.pop("candidates") for reason in row["reasons"])
        print_progress("prepare", {**progress, "precheck_reasons": dict(reasons)})

    if progress["budget_exceeded"] or progress["scheduling"] == "budget_rejected":
        raise SystemExit(f"The prepared campaign exceeds its part budget: {experiment}")
    if progress["accepted"] == 0:
        raise SystemExit(f"No candidates passed preparation. See candidates.csv and cutter logs: {experiment}")

    if progress["scheduling"] != "finished":
        if args.experiment:
            check_design_dependencies()
        interrupted = False

        def request_stop(_signum, _frame):
            nonlocal interrupted
            interrupted = True

        def stopping():
            return interrupted or time.monotonic() >= design_deadline

        print(f"Designing {experiment} with up to {args.workers} concurrent candidates", flush=True)
        previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            finished = not stopping() and run_parallel_experiment(experiment, workers=args.workers, stopping=stopping)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        progress = experiment_progress(experiment)
        print_progress("design", progress)
        if not finished or interrupted:
            print(f"Design paused. After this job ends, re-submit with MIYABI_EXPERIMENT={experiment}", flush=True)
            return 130

    print(f"Creating a comparison report for {experiment}", flush=True)
    report = create_grid_report(experiment)
    rows = report["rows"]
    fabrication_parts = sum(bool(part["files"]) for row in rows for part in row["fabrication_parts"])
    print_progress("report", {
        "experiment_dir": experiment, "report_dir": report["report_dir"],
        "accepted": progress["accepted"], "scheduled_parts": progress["scheduled_parts"],
        "selected_parts": progress["selected_parts"],
        "observed_ranked": sum(row["observed_rank"] is not None for row in rows),
        "verified_ranked": sum(row["verified_rank"] is not None for row in rows),
        "fabrication_complete_candidates": sum(row["fabrication_complete"] for row in rows),
        "parts_with_svg": fabrication_parts,
    })
    if progress["selected_parts"] == 0 or fabrication_parts == 0:
        print("The diagnostic report was saved. No design parts or no fabrication SVGs were adopted.", flush=True)
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--settings", help="Grid settings for a fresh experiment")
    source.add_argument("--experiment", help="Prepared experiment to continue or report")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--walltime-seconds", type=int, default=48 * 3600)
    parser.add_argument("--report-reserve-seconds", type=int, default=2 * 3600)
    args = parser.parse_args()
    if args.workers < 1 or not 0 < args.report_reserve_seconds < args.walltime_seconds:
        parser.error("Workers must be positive and the report reserve must be between zero and walltime")
    return run_job(args)


if __name__ == "__main__":
    raise SystemExit(main())

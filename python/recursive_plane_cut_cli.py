"""Headless entry points for the recursive plane-cut coordinator."""

import argparse
import json
from pathlib import Path
import time

import plane_cut_bayesian_optimization as bo
from recursive_plane_cut_optimization import preflight, resume_search, run_search
from recursive_plane_cut_visualization import browse, export_svg


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("preflight", "run", "resume", "summary", "export-svg"):
        command = commands.add_parser(action)
        command.add_argument("--config" if action in {"preflight", "run"} else "--run-dir", required=True)
        if action in {"run", "resume"}:
            command.add_argument("--job-seconds", type=float)
            command.add_argument("--stop-file", type=Path)
        if action == "export-svg":
            command.add_argument("--leaf", action="append", dest="leaves")
    args = parser.parse_args(argv)
    if args.command == "preflight":
        result = preflight(args.config)
        context = result["root"]
        plan = result["single_cut"]
        stage = bo._refinement_stage(plan)
        phase = plan[bo.REFINEMENT_SETTINGS[stage]]
        output = {"topology": context["topology"], "disk": context["disk"],
                  "root_diagonal": context["input_manifest"]["L_design"],
                  "transform": context["input_manifest"]["common_transform"],
                  "configuration": result["config"], "evaluation": context["comparison_conditions"]["evaluation_spec"],
                  "bo_attempts": plan["max_attempts"], "bo_batch_size": plan["batch_size"],
                  "bo_parallel_candidates": plan["parallel_candidates"],
                  "refinement": stage, f"{stage}_attempts": phase["max_attempts"],
                  f"{stage}_parallel_candidates": phase["parallel_candidates"]}
    elif args.command in {"run", "resume"}:
        from math import isfinite
        if args.job_seconds is not None and (not isfinite(args.job_seconds) or args.job_seconds <= 0):
            parser.error("--job-seconds must be finite and positive")
        # Include CLI startup in the session limit. The underlying preflight is
        # read-only and checked separately against its subprocess timeout.
        options = {"job_seconds": max(.001, args.job_seconds - (time.monotonic() - started))
                   if args.job_seconds is not None else None,
                   "stop_file": args.stop_file.absolute() if args.stop_file else None}
        run = run_search(args.config, **options) if args.command == "run" else resume_search(args.run_dir, **options)
        output = {"run_dir": str(run), **browse(run)["summary"]}
    elif args.command == "summary":
        output = browse(args.run_dir)["summary"]
    else:
        output = {"path": str(export_svg(browse(args.run_dir), leaf_ids=args.leaves))}
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

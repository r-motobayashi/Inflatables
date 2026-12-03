"""Run the existing plane-cut grid stages without a notebook."""

import argparse
import json
import signal

from plane_cut_grid_search import (
    create_grid_report,
    experiment_progress,
    plan_experiment,
    prepare_experiment,
    resume_experiment,
    run_experiment,
)


def request_stop(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare", "run", "resume", "status", "report"))
    parser.add_argument("path", help="Settings JSON for plan/prepare, experiment directory otherwise")
    parser.add_argument("--stop-after", type=int, help="Interrupt run/resume after this many seconds")
    args = parser.parse_args()
    if args.stop_after is not None and (args.stop_after <= 0 or args.action not in ("run", "resume")):
        parser.error("--stop-after requires a positive number of seconds and a run/resume action")

    if args.action == "plan":
        plan = plan_experiment(args.path)
        result = {"settings_path": plan["settings_path"], "experiment_root": plan["experiment_root"],
                  "original_mesh": plan["config"]["original_mesh"],
                  "repair_method": plan["config"]["cutter"]["repair_method"], "budget": plan["budget"]}
    elif args.action == "prepare":
        result = prepare_experiment(args.path)
        result.pop("candidates")  # Per-candidate details are saved in candidates.csv.
    elif args.action == "report":
        result = create_grid_report(args.path)
        print(f"Report: {result['report_dir']}")
        return
    elif args.action == "status":
        result = experiment_progress(args.path)
    else:
        operation = run_experiment if args.action == "run" else resume_experiment
        if args.stop_after is not None:
            signal.signal(signal.SIGALRM, request_stop)
            signal.alarm(args.stop_after)
        try:
            operation(args.path)
        except KeyboardInterrupt:
            print("Grid computation interrupted. Check the job has ended, then use grid-resume.")
            raise SystemExit(130)
        finally:
            signal.alarm(0)
        result = experiment_progress(args.path)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Opt-in smoke check using the real grid, cutter, solver, and fabrication writer."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import signal
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from cut_configuration_batch import prepare_campaign, run_campaign, select_part_artifact
from cut_configuration_cache import atomic_write_json, file_sha256, read_json
from plane_cut_grid_search import (
    create_grid_report, experiment_progress, export_candidate, load_grid_report,
    plan_experiment, prepare_experiment, resume_experiment, run_experiment,
)


def write_fixture(path):
    n = 9
    xy = np.linspace(-40, 40, n)
    vertices = [(x, y, .0018 * (x*x + .7*y*y)) for y in xy for x in xy]
    faces = []
    for j in range(n-1):
        for i in range(n-1):
            a = j*n + i + 1
            faces.extend([(a, a+1, a+n+1), (a, a+n+1, a+n)])
    with path.open("x") as stream:
        stream.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(vertices)}\n")
        for i, (x, y, z) in enumerate(vertices, 1):
            stream.write(f"{i} {x:.17g} {y:.17g} {z:.17g}\n")
        stream.write(f"$EndNodes\n$Elements\n{len(faces)}\n")
        for i, (a, b, c) in enumerate(faces, 1):
            stream.write(f"{i} 2 0 {a} {b} {c}\n")
        stream.write("$EndElements\n")


def setup(output):
    output.mkdir(parents=True, exist_ok=False)
    mesh = output / "curved_patch.msh"
    write_fixture(mesh)
    settings = output / "grid_settings.json"
    atomic_write_json(settings, {
        "schema_version": 1, "original_mesh": mesh.name, "experiment_root": "./experiments",
        "campaign_template": str(ROOT / "python/Demos/cut_configuration_config.example.json"),
        "grid": {"phi_deg": [0, 360], "psi_deg": [0],
                 "offset": {"mode": "input_length", "values": [-7, 6, 50]}},
        "campaign_overrides": {
            "python_executable": sys.executable,
            "batch_overrides": {
                "coordinates": {"mode": "input", "input_unit": "test_unit", "distance_unit": "test_unit"},
                "pipeline": {"loop_subdivisions": 0, "local_global_iterations": 100, "rparam_niter": 30,
                             "upsample_subdivisions": 1, "stripe_frequency": .08, "min_contour_length": 5,
                             "tri_area": 30, "inflation_niter": 100, "design_max_iterations": 2},
                "evaluation": {"sample_count": 100, "seed": 20261025, "save_plot": False},
            },
            "execution": {"threads": 1, "candidate_timeout_seconds": 240},
            "reuse": {"search_campaigns": [], "legacy_runs": []},
        },
    })
    return settings, mesh


def check_zip(path, candidate_id):
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        assert "cut_parameters.json" in archive.namelist()
        manifest = json.loads(archive.read("cut_parameters.json"))
        assert manifest["candidate_id"] == candidate_id
        svg_entries = set(archive.namelist()) - {"cut_parameters.json"}
        assert svg_entries == {file["path"] for file in manifest["files"]}
        for file in manifest["files"]:
            assert hashlib.sha256(archive.read(file["path"])).hexdigest() == file["sha256"]
            assert file_sha256(file["source_file"]) == file["sha256"]
        side_counts = Counter(name.split("/", 1)[0] for name in svg_entries)
        assert set(side_counts) == {"positive", "negative"} and min(side_counts.values()) >= 3
        return dict(side_counts)


def check_partial_resume(settings, computed, output, details):
    partial = prepare_experiment(settings)
    experiment = Path(partial["experiment_dir"])
    adopted = [(cid, pid, entry["artifact_dir"])
               for cid, state in computed["candidate_states"].items()
               for pid, entry in state["selected_parts"].items()][:3]
    assert len(adopted) == 3
    for cid, pid, artifact in adopted:
        select_part_artifact(partial["campaign_dir"], cid, pid, artifact,
                             reason="Native grid check: resume with one uncomputed part")
    resume_experiment(experiment)
    progress = experiment_progress(experiment)
    assert (progress["selected_parts"], progress["scheduled_parts"]) == (4, 1), progress
    report = create_grid_report(experiment)
    mixed = next(row for row in report["rows"] if len({p["source_run"] for p in row["part_references"]}) == 2)
    exported = export_candidate(experiment, report["report_dir"], mixed["candidate_id"])
    assert exported["path"], exported
    details["partial_resume"] = {
        "experiment_dir": str(experiment), "report_dir": report["report_dir"],
        "preserved_native_parts": 3, "new_native_part_count": progress["scheduled_parts"],
        "mixed_candidate_id": mixed["candidate_id"], "mixed_zip": exported["path"],
        "svg_counts_by_side": check_zip(exported["path"], mixed["candidate_id"]),
    }
    atomic_write_json(output / "verification.json", details)
    print(json.dumps(details["partial_resume"], indent=2), flush=True)


def check_geometry_cache(settings, output):
    # Simulate a real older geometry cache by computing it through the normal
    # campaign with fabrication disabled. The source runs need no edits.
    raw = plan_experiment(settings)["unresolved_campaign_config"]
    raw["batch_overrides"]["fabrication"]["enabled"] = False
    raw["output_root"] = str(output / "geometry_only")
    source = prepare_campaign(raw)
    source_result = run_campaign(source["campaign_dir"])
    source_svgs = list(Path(source["campaign_dir"]).rglob("*.svg"))
    assert not source_svgs
    source_summaries = {path: file_sha256(path) for path in Path(source["campaign_dir"]).rglob("summary.json")}
    assert source_summaries
    assert sum(len(s["selected_parts"]) for s in source_result["candidate_states"].values()) == 4

    cached_settings = read_json(settings)
    cached_settings["campaign_overrides"]["reuse"]["search_campaigns"] = [source["campaign_dir"]]
    cached_path = settings.with_name("grid_settings_geometry_cache.json")
    atomic_write_json(cached_path, cached_settings)
    cached = prepare_experiment(cached_path)
    experiment = cached["experiment_dir"]
    run_experiment(experiment)
    progress = experiment_progress(experiment)
    assert (progress["selected_parts"], progress["scheduled_parts"]) == (4, 0), progress
    report = create_grid_report(experiment)
    ranked = [row for row in report["rows"] if row["observed_eligible"]]
    assert len(ranked) == 2
    for row in ranked:
        result = export_candidate(experiment, report["report_dir"], row["candidate_id"])
        assert result["path"] is None and not result["fabrication_complete"], result
        assert {reason["code"] for reason in result["fabrication_reasons"]} == {"disabled"}, result
    assert all(file_sha256(path) == digest for path, digest in source_summaries.items())
    return {"experiment_dir": experiment, "report_dir": report["report_dir"],
            "adopted_geometry_parts": progress["selected_parts"], "new_native_part_count": progress["scheduled_parts"],
            "ranked_candidates_with_no_svg": len(ranked)}


def check_worker_failures(settings, output):
    # The selected interpreter delegates to the real Python for environment
    # probing and normal work. It injects a signal and timeout into the first
    # two actual candidate worker subprocesses only once each.
    launcher = output / "worker_fault_python"
    launcher.write_text(f"""#!{sys.executable}
import os
from pathlib import Path
import signal
import sys
import time

if "_candidate-worker" in sys.argv:
    name = Path(sys.argv[-1]).parents[2].name
    attempt = Path(sys.argv[-1]).parent.name
    seen = Path(__file__).with_name("fault_sequence")
    faults = seen.read_text().splitlines() if seen.is_file() else []
    if attempt == "attempt_000" and len(faults) < 2:
        seen.write_text("\\n".join([*faults, name]) + "\\n")
        if not faults:
            print("Injecting candidate worker SIGTERM", flush=True)
            os.kill(os.getpid(), signal.SIGTERM)
        print("Injecting candidate worker timeout", flush=True)
        time.sleep(120)
os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])
""")
    launcher.chmod(0o700)
    faults = read_json(settings)
    faults["grid"]["offset"]["values"].insert(2, 13)
    faults["campaign_overrides"]["execution"]["candidate_timeout_seconds"] = 25
    faults["campaign_overrides"]["python_executable"] = str(launcher)
    fault_settings = settings.with_name("grid_settings_worker_failures.json")
    atomic_write_json(fault_settings, faults)
    prepared = prepare_experiment(fault_settings)
    experiment = prepared["experiment_dir"]
    result = run_experiment(experiment)
    states = [state for state in result["candidate_states"].values() if state["attempts"]]
    assert len(states) == 3
    initial = [state["attempts"][0]["process"] for state in states]
    signalled, = [process for process in initial if process["signal"] == signal.SIGTERM and not process["timed_out"]]
    timed_out, = [process for process in initial if process["timed_out"]]
    assert signalled["cleanup"]["group_stopped"] and timed_out["cleanup"]["group_stopped"]
    assert "SIGTERM" in Path(signalled["log_path"]).read_text()
    assert "timeout" in Path(timed_out["log_path"]).read_text()
    assert sum(len(state["selected_parts"]) for state in states) == 2
    assert sum(len(state["failures"]) for state in states) == 4
    first_report = create_grid_report(experiment)
    assert sum(row["observed_eligible"] for row in first_report["rows"]) == 1
    before = experiment_progress(experiment)
    resume_experiment(experiment)
    assert experiment_progress(experiment)["attempts"] == before["attempts"]
    resume_experiment(experiment, retry_failed=True)
    after = experiment_progress(experiment)
    assert (after["attempts"] - before["attempts"], after["scheduled_parts"] - before["scheduled_parts"]) == (2, 4)
    assert after["selected_parts"] == 6
    second_report = create_grid_report(experiment)
    assert sum(row["observed_eligible"] for row in second_report["rows"]) == 3
    assert load_grid_report(experiment, first_report["report_dir"])["rows"] == first_report["rows"]
    return {"experiment_dir": experiment, "failure_report": first_report["report_dir"],
            "resumed_report": second_report["report_dir"], "signal": signalled["signal"],
            "signal_log": signalled["log_path"], "timeout_log": timed_out["log_path"],
            "new_attempt_count": after["attempts"] - before["attempts"],
            "new_native_part_count": after["scheduled_parts"] - before["scheduled_parts"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--partial-resume", action="store_true")
    parser.add_argument("--geometry-cache", action="store_true")
    parser.add_argument("--worker-failures", action="store_true")
    args = parser.parse_args()
    output = args.output_root.resolve()
    settings, mesh = setup(output)
    original_hash = file_sha256(mesh)
    plan = plan_experiment(settings)
    assert (plan["grid"]["raw_point_count"], plan["grid"]["unique_candidate_count"]) == (6, 3)
    assert not plan["cut_executed"] and not plan["solver_executed"]
    assert plan["config"]["batch_config"]["fabrication"]["enabled"]
    prepared = prepare_experiment(settings)
    experiment = Path(prepared["experiment_dir"])
    print(f"Experiment: {experiment}", flush=True)
    assert (prepared["accepted"], prepared["rejected"]) == (2, 1), prepared["candidates"]
    computed = run_experiment(experiment)
    before = experiment_progress(experiment)
    assert (before["selected_parts"], before["scheduled_parts"]) == (4, 4), before
    resume_experiment(experiment)
    after = experiment_progress(experiment)
    assert before["scheduled_parts"] == after["scheduled_parts"], after
    report = create_grid_report(experiment)
    print(f"Report: {report['report_dir']}", flush=True)
    reopened = load_grid_report(experiment, report["report_dir"])
    assert reopened["rows"] == report["rows"]
    outside = next(row for row in report["rows"] if row["display_grid"]["d"] == 50)
    assert not outside["observed_eligible"] and not outside["fabrication_complete"], outside
    incomplete = export_candidate(experiment, report["report_dir"], outside["candidate_id"])
    assert incomplete["path"] is None and incomplete["fabrication_reasons"], incomplete
    complete = [row for row in report["rows"] if row["fabrication_complete"]]
    if not complete:
        print(json.dumps([row["fabrication_reasons"] for row in report["rows"]], indent=2), flush=True)
        raise AssertionError("No candidate has a complete fabrication inventory")
    selected = complete[0]
    exported = export_candidate(experiment, report["report_dir"], selected["candidate_id"])
    assert exported["path"], exported
    counts = check_zip(exported["path"], selected["candidate_id"])
    details = {
        "experiment_dir": str(experiment), "report_dir": report["report_dir"],
        "zip": exported["path"], "candidate_id": selected["candidate_id"], "svg_counts_by_side": counts,
        "native_part_count": before["scheduled_parts"],
        "resume_new_part_count": after["scheduled_parts"] - before["scheduled_parts"],
        "rows": [{key: row[key] for key in ("candidate_id", "K", "observed_rank", "verified_rank",
                                           "normalized_rms", "optimization_quality", "fabrication_complete")}
                 for row in report["rows"]],
    }
    atomic_write_json(output / "verification.json", details)
    print(json.dumps(details, indent=2), flush=True)
    if args.partial_resume:
        check_partial_resume(settings, computed, output, details)
    if args.geometry_cache:
        details["geometry_cache"] = check_geometry_cache(settings, output)
        atomic_write_json(output / "verification.json", details)
        print(json.dumps(details["geometry_cache"], indent=2), flush=True)
    if args.worker_failures:
        details["worker_failures"] = check_worker_failures(settings, output)
        atomic_write_json(output / "verification.json", details)
        print(json.dumps(details["worker_failures"], indent=2), flush=True)
    assert file_sha256(mesh) == original_hash


if __name__ == "__main__":
    main()

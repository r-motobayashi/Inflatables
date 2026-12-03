"""Opt-in native check of repaired preparation on the three sphere cuts that flipped."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from cut_configuration_cache import atomic_write_json, file_sha256, read_json
from plane_cut_grid_search import prepare_experiment

FORMER_FAILURES = {-45.0: "negative", 0.0: "negative", 45.0: "positive"}
UV_ITERATIONS_PER_PASS = 100
UV_WORKER = """
import sys
from pathlib import Path
from cut_configuration_cache import atomic_write_json, read_json
from cut_configuration_candidates import load_prepared_parts
from inverse_design_batch_pipeline import run_pipeline

manifest, part_id, config_path, output, iteration_cap = sys.argv[1:]
config = read_json(config_path)["batch_config"]
config["pipeline"]["rparam_niter"] = int(iteration_cap)
part = next(part for part in load_prepared_parts(manifest) if part.id == part_id)

class ReachedValidatedUV(Exception):
    pass

passes = []
def check(stage, **data):
    if stage == "regularized_parameterization_result":
        passes.append(data["solver"])
    if stage == "parameterization_diagnostics":
        atomic_write_json(Path(output) / "uv_smoke.json", {
            "status": "passed", "part_id": part_id,
            "rparam_niter": config["pipeline"]["rparam_niter"],
            "parameterization_uv": data["diagnostics"]["parameterization_uv"],
            "regularized_parameterization": passes,
        })
        raise ReachedValidatedUV

try:
    run_pipeline(part, config, output, update_stage=check)
except ReachedValidatedUV:
    pass
"""


def _surface_stats(path):
    with np.load(path, allow_pickle=False) as mesh:
        triangles = mesh["vertices"][mesh["faces"]]
    edges = triangles[:, [1, 2, 0]] - triangles
    double_area = np.linalg.norm(np.cross(edges[:, 0], -edges[:, 2]), axis=1)
    dot = -np.einsum("ijk,ijk->ij", edges, edges[:, [2, 0, 1]])
    smallest_angle = np.degrees(np.arctan2(double_area[:, None], dot)).min(axis=1)
    return {
        "area": math.fsum(double_area * 0.5),
        "minimum_angle_deg": float(smallest_angle.min()),
        "faces_below_0_01_deg": int(np.count_nonzero(smallest_angle < 0.01)),
        "triangles": len(triangles),
    }


def _verify_candidate(state, original_area):
    path = Path(state["parts_manifest_path"])
    manifest = read_json(path)
    assert manifest["boundary_repair"]["status"] == "applied", path
    assert manifest["coverage"]["verified"] is True, path
    assert manifest["comparison_target_source"] == "unrepaired_reference_cut", path
    assert read_json(manifest["cut_metadata_path"])["schema_version"] == 1, path
    assert read_json(manifest["solver_cut_metadata_path"])["schema_version"] == 2, path
    assert len(manifest["parts"]) == 2, path
    assert {part["side"] for part in manifest["parts"]} == {"positive", "negative"}, path

    stats = []
    for part in manifest["parts"]:
        reference_path = Path(part["reference_npz_path"])
        solver_path = Path(part["npz_path"])
        assert file_sha256(reference_path) == part["reference_npz_sha256"], path
        assert file_sha256(solver_path) == part["npz_sha256"], path
        reference, solver = _surface_stats(reference_path), _surface_stats(solver_path)
        assert math.isclose(reference["area"], part["area_design"], rel_tol=1e-10), path
        assert math.isclose(solver["area"], part["solver_area_design"], rel_tol=1e-10), path
        assert reference["faces_below_0_01_deg"] > 0 and solver["faces_below_0_01_deg"] == 0, path
        assert reference["minimum_angle_deg"] < solver["minimum_angle_deg"], path
        stats.append({"part_id": part["part_id"], "side": part["side"], "raw": reference, "repaired": solver})
    assert math.isclose(math.fsum(row["raw"]["area"] for row in stats), original_area, rel_tol=1e-10), path
    return {"parts_manifest": str(path), "parts": stats}


def _uv_smoke(campaign, verified, output, timeout):
    manifest_path = verified["parts_manifest"]
    side = FORMER_FAILURES[verified["psi_deg"]]
    part_id = next(part["part_id"] for part in verified["parts"] if part["side"] == side)
    run = output / verified["candidate_id"]
    run.mkdir()
    log_path = run / "uv_smoke.log"
    env = os.environ.copy()
    python_paths = (ROOT / "python", ROOT / "3rdparty/MeshFEM/python")
    env["PYTHONPATH"] = os.pathsep.join([*(str(path) for path in python_paths), env.get("PYTHONPATH", "")])
    for key in ("MESHFEM_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    with log_path.open("x") as log:
        try:
            subprocess.run(
                [sys.executable, "-c", UV_WORKER, manifest_path, part_id,
                 str(campaign / "campaign_config.json"), str(run), str(UV_ITERATIONS_PER_PASS)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=True,
            )
        except subprocess.CalledProcessError as error:
            return {"status": "failed", "returncode": error.returncode, "log_path": str(log_path)}
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "timeout_seconds": timeout, "log_path": str(log_path)}
    return {**read_json(run / "uv_smoke.json"), "log_path": str(log_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--uv-smoke", action="store_true",
                        help=f"Also check the former failures through UV validation at {UV_ITERATIONS_PER_PASS} Newton iterations per pass.")
    parser.add_argument("--uv-timeout", type=float, default=120, help="Per-part UV smoke timeout in seconds.")
    args = parser.parse_args()
    if not math.isfinite(args.uv_timeout) or args.uv_timeout <= 0:
        parser.error("--uv-timeout must be finite and positive")
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    settings = output / "grid_settings.json"
    atomic_write_json(settings, {
        "schema_version": 1,
        "original_mesh": str(ROOT / "examples/full_sphere.msh"),
        "experiment_root": "./experiments",
        "campaign_template": str(ROOT / "python/Demos/cut_configuration_config.example.json"),
        "grid": {"phi_deg": [90], "psi_deg": [-45, 0, 45], "offset": {"mode": "bbox_fraction", "values": [0]}},
        "campaign_overrides": {"execution": {"threads": 1}},
    })
    experiment = prepare_experiment(settings)
    campaign = Path(experiment["campaign_dir"])
    states = read_json(campaign / "campaign_manifest.json")["candidate_states"]
    original_area = read_json(campaign / "input_manifest.json")["A_design"]
    assert experiment["accepted"] == 3 and experiment["budget"]["actual_total_parts"] == 6, experiment
    details = {"experiment_dir": experiment["experiment_dir"], "candidates": []}
    for candidate in experiment["candidates"]:
        cid = candidate["candidate_id"]
        verified = _verify_candidate(states[cid], original_area)
        details["candidates"].append({
            **verified, "candidate_id": cid, "psi_deg": candidate["display_grid"]["psi_deg"],
        })
    verification_path = output / "verification.json"
    atomic_write_json(verification_path, details)
    print(verification_path, flush=True)
    if args.uv_smoke:
        for candidate in details["candidates"]:
            smoke = _uv_smoke(campaign, candidate, output, args.uv_timeout)
            candidate["reduced_iteration_uv_smoke"] = smoke
            atomic_write_json(verification_path, details)
            print(f"UV smoke ψ={candidate['psi_deg']}°: {smoke['status']}", flush=True)
        return int(any(row["reduced_iteration_uv_smoke"]["status"] != "passed" for row in details["candidates"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

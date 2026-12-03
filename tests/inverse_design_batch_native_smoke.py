"""Opt-in small native integration run; default budgets are deliberately reduced.

Run with the built Python 3.10 interpreter and PYTHONPATH=python:3rdparty/MeshFEM/python.
This script is not included in unittest discovery. Auxiliary failures are reported
separately and do not masquerade as numerical/evaluation failures.
"""
import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import inverse_design_batch as batch
from inverse_design_batch_inputs import Part


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    config = batch.default_config()
    config["output_root"] = args.output_root
    config["coordinates"].update(input_unit="test_unit", distance_unit="test_unit")
    config["pipeline"].update(loop_subdivisions=0, local_global_iterations=100,
        rparam_niter=30, upsample_subdivisions=1, stripe_frequency=.08,
        min_contour_length=5, tri_area=30, inflation_niter=100, design_max_iterations=2)
    config["evaluation"].update(sample_count=200, save_plot=True)
    np.random.seed(123)
    ctypes.CDLL(None).srand(123)
    parts = []
    for k, offset in enumerate([0, 90]):
        n = 7
        coordinates = np.linspace(-30, 30, n)
        vertices = np.array([[x + offset, y, .003 * (x*x + y*y)]
                             for y in coordinates for x in coordinates])
        faces = []
        for j in range(n - 1):
            for i in range(n - 1):
                a = j*n + i
                faces.extend([[a, a+1, a+n+1], [a, a+n+1, a+n]])
        parts.append(Part(f"smoke_{k}", vertices, np.array(faces),
                          {"synthetic": True, "description": "translated quadratic patch",
                           "common_transform": {"scale": 1, "translation": [0, 0, 0]}}, {}))
    summary = batch.run_batch(config, parts=parts)
    for result, part in zip(summary["results"], parts):
        assert result["completed"], result.get("exception")
        assert result["evaluation_valid"], result.get("metrics")
        assert result["convergence"]["final_equilibrium"]["success"], result["convergence"]
        for key in ("design_target_path", "final_surface_path", "optimizer_path"):
            assert Path(result[key]).is_file(), key
        with np.load(result["final_surface_path"]) as surface:
            assert abs(surface["vertices"][:, 0].mean() - part.vertices[:, 0].mean()) < 15
        assert Path(result["output_dir"], "metrics.json").is_file()
        assert Path(result["output_dir"], "shape_error.png").is_file()
        print(json.dumps({"part_id": result["part_id"], "completed": result["completed"],
                          "rms": result["metrics"]["forward"]["rms"],
                          "fabrication": result["fabrication"]["status"],
                          "reload": result["diagnostics"]["saved_state_verification"]}, indent=2))
    assert summary["aggregate"]["groups"][0]["target_area_coverage"] == 1
    print("SUMMARY", str(Path(summary["run_dir"]) / "summary.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

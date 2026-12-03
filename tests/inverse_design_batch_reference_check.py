"""Opt-in native regression against code extracted from InverseDesign.ipynb.

Run from the repository root, for example::

    PYTHONPATH=python:3rdparty/MeshFEM/python .venv/bin/python \
        tests/inverse_design_batch_reference_check.py

This is deliberately outside unittest discovery. It executes real native
optimization twice on one small synthetic patch, using reduced iteration
budgets. The two runs use separate processes and the same NumPy/C random seeds.
Workers set MESHFEM_NUM_THREADS, OMP_NUM_THREADS, and OPENBLAS_NUM_THREADS to 1
for repeatability. Add --repeat-batch to independently check that repeatability.
It reports measured differences; a mismatch does not count as regression success.
Notebook code is read only. The generated adapted source and exact substitutions
are retained next to the report so that the reference calculation is auditable.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import traceback

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[1]
NOTEBOOK = REPOSITORY / "python" / "Demos" / "InverseDesign.ipynb"
sys.path.insert(0, str(REPOSITORY / "python"))
sys.path.insert(0, str(REPOSITORY / "3rdparty" / "MeshFEM" / "python"))


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    runtime = ctypes.CDLL(None)
    for name in ("srand", "srandom"):
        function = getattr(runtime, name, None)
        if function is not None:
            function.argtypes = [ctypes.c_uint]
            function(ctypes.c_uint(seed))


def _patch():
    """The same connected, gently curved 7 x 7 patch as the native smoke test."""
    n = 7
    coordinates = np.linspace(-30., 30., n)
    vertices = np.array([[x, y, .003 * (x * x + y * y)] for y in coordinates for x in coordinates])
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces.extend([[a, a + 1, a + n + 1], [a, a + n + 1, a + n]])
    return vertices, np.asarray(faces, dtype=np.int64)


def _config(path=None):
    import inverse_design_batch as batch
    if path:
        config = batch.load_config(path)
    else:
        config = batch.default_config()
        config["coordinates"].update(input_unit="test_unit", distance_unit="test_unit")
        config["pipeline"].update(
            loop_subdivisions=0, local_global_iterations=100, rparam_niter=30,
            upsample_subdivisions=1, stripe_frequency=.08, min_contour_length=5.,
            tri_area=30., inflation_niter=100, design_max_iterations=2,
        )
        config["evaluation"].update(sample_count=200, save_plot=False)
    # Optional external configuration supplies numerical settings, not geometry.
    config["coordinates"] = {"mode": "input", "input_unit": "test_unit", "distance_unit": "test_unit"}
    config["parts"], config["metadata_path"], config["original_mesh"] = [], None, None
    config["pipeline"].update(display=False, verify_saved_state=False)
    config["fabrication"]["enabled"] = False
    config["evaluation"]["save_plot"] = False
    if config["pipeline"]["design_passes"] != 2:
        raise ValueError("The unchanged reference notebook contains exactly two design passes")
    if config["pipeline"]["local_global_iterations"] < 1:
        raise ValueError("Reference cell 4 requires at least one local-global iteration")
    return config


def _energies(obj):
    return {name: float(obj.energy(kind)) for name, kind in obj.EnergyType.__members__.items()}


def _adapted_cells(notebook, settings):
    """Change configuration literals and remove display/normalization only."""
    cells = json.loads(notebook.read_text())["cells"]
    selected = [2, 3, 4, 5, 6, 7, 8, 12, 15, 20, 21, 22, 24, 25, 27,
                28, 31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 42]
    if settings["diagnostic_channel_triangulation"]:
        selected.insert(selected.index(20), 18)
    adaptations = []

    def replace(code, cell, old, new, reason):
        if code.count(old) != 1:
            raise ValueError(f"Reference cell {cell} no longer contains exactly one {old!r}")
        adaptations.append({"cell": cell, "old": old, "new": new, "reason": reason})
        return code.replace(old, new)

    result = []
    for index in selected:
        code = "".join(cells[index]["source"])
        replacements = []
        if index == 2:
            replacements = [
                ("import sys; sys.path.append('..')", "# Import paths supplied by the regression worker.", "stable imports"),
                ("import visualization, wall_width_formulas as wwf", "import wall_width_formulas as wwf", "omit display-only imports"),
                ("stripefrequency = 0.15", "stripefrequency = SETTINGS['stripe_frequency']", "same configured stripe frequency"),
                ("target_surf = mesh.Mesh('../../examples/positive.msh')", "target_surf = mesh.Mesh(INPUT_VERTICES.copy(), INPUT_FACES.copy())", "same explicit common-coordinate patch"),
                ("target_surf.setVertices(utils.prototypeScaleNormalization(target_surf.vertices(), placeAtopFloor=True, objectScale=objectScale))", "# No per-part normalization: both calculations receive the same common coordinates.", "same common transform, identity"),
                ("target_surf = mesh_utilities.subdivide_loop(target_surf, 1)", "if SETTINGS['loop_subdivisions']:\n    target_surf = mesh_utilities.subdivide_loop(target_surf, int(SETTINGS['loop_subdivisions']))", "same configured Loop subdivisions"),
            ]
        elif index == 4:
            replacements = [
                ("lg.alphaMin = 1.4", "lg.alphaMin = SETTINGS['local_global_alpha_min']", "same configured LG stretch bound"),
                ("lg.alphaMax = np.pi / 2", "lg.alphaMax = SETTINGS['local_global_alpha_max']", "same configured LG stretch bound"),
                ("range(1000)", "range(int(SETTINGS['local_global_iterations']) - 1)", "retain the additional final iteration: same total budget"),
            ]
        elif index == 6:
            replacements = [("opts.niter = 2000", "opts.niter = int(SETTINGS['rparam_niter'])", "same reduced Newton budget")]
        elif index == 7:
            original = ((100., 10., 500.), (10., 1., 250.), (1., .1, 125.), (.1, .01, 62.5), (.1, .01, 31.25))
            for stage, weights in enumerate(original):
                old = "optimize_rparam(rparam, " + ", ".join(str(value) for value in weights) + ")"
                replacements.append((old, f"optimize_rparam(rparam, *SETTINGS['rparam_schedule'][{stage}])", "same five-stage regularization schedule"))
        elif index == 12:
            replacements = [("nsubdiv=1", "nsubdiv=int(SETTINGS['upsample_subdivisions'])", "same stripe-field upsampling")]
        elif index == 15:
            replacements = [("targetEdgeSpacing=4.0", "targetEdgeSpacing=SETTINGS['target_edge_spacing']", "same contour spacing"),
                            ("minContourLen=10", "minContourLen=SETTINGS['min_contour_length']", "same minimum contour length")]
        elif index == 18:
            replacements = [("triArea=8.0", "triArea=SETTINGS['tri_area']", "same optional diagnostic triangulation"),
                            ("visualization.plot_2d_mesh(m, pointList=np.where(np.array(fuseMarkers) == 1)[0], width=20, height=18)", "# Display omitted.", "headless execution")]
        elif index == 21:
            replacements = [("triArea=8", "triArea=SETTINGS['tri_area']", "same sheet meshing area")]
        elif index == 25:
            replacements = [("niter = 2000", "niter = int(SETTINGS['inflation_niter'])", "same reduced inflation budget"),
                            ("iterations_per_output = 10", "iterations_per_output = int(SETTINGS['inflation_iterations_per_output'])", "same Newton chunk size")]
        elif index in (28, 33):
            replacements = [("isheet.pressure = 0.025", "isheet.pressure = SETTINGS['pressure']", "same pressure"),
                            ("    viewer.update()", "    # Viewer update omitted.", "headless execution"),
                            ("    time.sleep(0.05) # Allow some mesh synchronization time for pythreejs", "    # Display synchronization omitted.", "headless execution")]
        elif index == 32:
            replacements = [("targetAttractedSheet.fittingWeight = 1e-5", "targetAttractedSheet.fittingWeight = SETTINGS['attraction_weight']", "same attraction weight")]
        elif index == 35:
            replacements = [("sheet_opt.rso.compressionPenaltyWeight = 1e-6", "sheet_opt.rso.compressionPenaltyWeight = SETTINGS['compression_penalty_weight']", "same compression penalty"),
                            ("fcs.interiorWeight = 0.05", "fcs.interiorWeight = SETTINGS['interior_weight']", "same interior weight")]
        elif index in (37, 39):
            replacements = [("sheet_opt.setSolver(sheet_optimizer.Solver.SCIPY)", "sheet_opt.setSolver(sheet_optimizer.Solver.SCIPY, maxIters=int(SETTINGS['design_max_iterations']))", "same reduced SciPy budget")]
        elif index == 38:
            replacements = [("fcs.interiorWeight = 0.05", "fcs.interiorWeight = SETTINGS['interior_weight']", "retain identical interior weights in both passes")]
        elif index == 42:
            replacements = [("targetAttractedSheet.fittingWeight = 1e-8", "targetAttractedSheet.fittingWeight = SETTINGS['final_attraction_weight']", "same final attraction weight; original notebook object alias preserved"),
                            ("viewer.update()", "# Viewer update omitted.", "headless execution")]
        for old, new, reason in replacements:
            code = replace(code, index, old, new, reason)
        result.append((index, code))
    return result, adaptations


def _independent_surface(sheet):
    # Intentionally use the native getter rather than the batch extraction helper.
    nv = sheet.mesh().numVertices()
    top = np.asarray([sheet.getDeformedVtxPosition(i, 0) for i in range(nv)])
    bottom = np.asarray([sheet.getDeformedVtxPosition(i, 1) for i in range(nv)])
    return (top + bottom) / 2, np.asarray(sheet.mesh().triangles(), dtype=np.int64)


def _worker(kind, directory, seed):
    directory = Path(directory)
    config = json.loads((directory.parent / "config.json").read_text())
    vertices, faces = _patch()
    import MeshFEM  # Establish the existing native dependency paths first.
    import inverse_design_batch as batch
    _seed(seed)
    if kind == "batch":
        from inverse_design_batch_inputs import Part
        result = batch.run_one_part(Part("reference_patch", vertices, faces, {"synthetic": True}, {}),
                                    config, directory / "part")
        _write(directory / "status.json", result)
        if not result["completed"]:
            raise RuntimeError("Batch numerical pipeline failed; see batch/status.json and part/run.log")
        diagnostics = result["diagnostics"]
        measurements = {name: diagnostics[name] for name in (
            "local_global_final_energy", "parameterization_energies", "design_energies", "final_tube_volume")}
        with np.load(result["final_surface_path"]) as saved:
            final_vertices, final_faces = saved["vertices"].copy(), saved["faces"].copy()
        with np.load(directory / "part" / "parameterization.npz") as saved:
            uv = saved["uv"].copy()
    else:
        settings = config["pipeline"]
        cells, adaptations = _adapted_cells(NOTEBOOK, settings)
        _write(directory / "adaptations.json", adaptations)
        (directory / "adapted_notebook_cells.py").write_text("\n\n".join(
            f"# Original notebook cell {index}\n{code}" for index, code in cells))
        namespace = {"SETTINGS": settings, "INPUT_VERTICES": vertices, "INPUT_FACES": faces}
        measurements = {}
        for index, code in cells:
            print(f"Executing original notebook cell {index}", flush=True)
            exec(compile(code, f"{NOTEBOOK}:cell_{index}", "exec"), namespace)
            if index == 4:
                measurements["local_global_final_energy"] = float(namespace["lg"].energy())
            elif index == 8:
                measurements["parameterization_energies"] = _energies(namespace["rparam"])
                uv = namespace["rparam"].uv().copy()
            elif index == 41:
                measurements["design_energies"] = _energies(namespace["sheet_opt"].rso)
        optimizer_sheet = namespace["sheet_opt"].rso.sheet()
        final_vertices, final_faces = _independent_surface(optimizer_sheet)
        measurements["final_tube_volume"] = float(optimizer_sheet.volume())
        measurements["notebook_cell_44_isheet_volume"] = float(namespace["isheet"].volume())
        measurements["notebook_cell_42_fitting_weight"] = float(namespace["targetAttractedSheet"].fittingWeight)
        measurements["optimizer_owned_fitting_weight"] = float(namespace["sheet_opt"].rso.targetAttractedInflation().fittingWeight)
        measurements["reference_cell_indices"] = [index for index, _ in cells]
    np.savez_compressed(directory / "geometry.npz", vertices=final_vertices, faces=final_faces, uv=uv)
    _write(directory / "measurements.json", measurements)


def _difference(reference, actual, atol, rtol):
    reference, actual = np.asarray(reference, dtype=float), np.asarray(actual, dtype=float)
    if reference.shape != actual.shape:
        return {"passed": False, "reason": "shape mismatch", "reference_shape": list(reference.shape),
                "batch_shape": list(actual.shape)}
    finite = bool(np.isfinite(reference).all() and np.isfinite(actual).all())
    if not finite:
        return {"passed": False, "reason": "non-finite measurements"}
    delta = np.abs(reference - actual)
    maximum = float(delta.max()) if delta.size else 0.
    scale = float(np.abs(reference).max()) if reference.size else 0.
    return {"passed": bool(np.allclose(reference, actual, atol=atol, rtol=rtol)),
            "max_absolute_difference": maximum,
            "max_reference_magnitude": scale,
            "relative_to_max_reference": maximum / scale if scale else None,
            "absolute_tolerance": atol, "relative_tolerance": rtol}


def _compare(directory, args):
    measurements = {kind: json.loads((directory / kind / "measurements.json").read_text())
                    for kind in ("batch", "notebook")}
    batch, reference = measurements["batch"], measurements["notebook"]
    checks = {"local_global_final_energy": _difference(reference["local_global_final_energy"], batch["local_global_final_energy"], args.energy_atol, args.rtol),
              "final_tube_volume": _difference(reference["final_tube_volume"], batch["final_tube_volume"], args.volume_atol, args.rtol)}
    for stage in ("parameterization_energies", "design_energies"):
        names = sorted(set(reference[stage]) | set(batch[stage]))
        for name in names:
            key = f"{stage}.{name}"
            if name not in reference[stage] or name not in batch[stage]:
                checks[key] = {"passed": False, "reason": "energy term missing"}
            else:
                checks[key] = _difference(reference[stage][name], batch[stage][name], args.energy_atol, args.rtol)
    with np.load(directory / "batch" / "geometry.npz") as b, np.load(directory / "notebook" / "geometry.npz") as r:
        checks["parameterization_uv"] = _difference(r["uv"], b["uv"], args.position_atol, args.rtol)
        connectivity = bool(np.array_equal(r["faces"], b["faces"]))
        checks["triangle_connectivity"] = {"passed": connectivity,
                                           "reference_faces": len(r["faces"]), "batch_faces": len(b["faces"])}
        checks["final_midpoint_positions"] = (_difference(r["vertices"], b["vertices"], args.position_atol, args.rtol)
                                               if connectivity else {"passed": False, "reason": "indexed vertex comparison unavailable: connectivity differs"})
        from inverse_design_batch_metrics import evaluate_shape_error
        shape_metrics = evaluate_shape_error(b["vertices"], b["faces"], r["vertices"], r["faces"],
                                              sample_count=10000, seed=args.seed,
                                              unit="test_unit", surface_kind="mid_surface")
    return {"passed": all(check["passed"] for check in checks.values()), "checks": checks,
            "measurements": measurements, "geometric_surface_comparison": shape_metrics,
            "interpretation": "A numerical mismatch is reported as a mismatch, including nondeterminism or the original notebook's cell-42 object alias behavior. Reduced budgets do not establish convergence or validate production settings."}


def _repeatability(directory, args):
    first = json.loads((directory / "batch" / "measurements.json").read_text())
    second = json.loads((directory / "batch_repeat" / "measurements.json").read_text())
    checks = {"final_tube_volume": _difference(first["final_tube_volume"], second["final_tube_volume"], args.volume_atol, args.rtol)}
    for stage in ("parameterization_energies", "design_energies"):
        checks[stage + ".Full"] = _difference(first[stage]["Full"], second[stage]["Full"], args.energy_atol, args.rtol)
    with np.load(directory / "batch" / "geometry.npz") as a, np.load(directory / "batch_repeat" / "geometry.npz") as b:
        checks["parameterization_uv"] = _difference(a["uv"], b["uv"], args.position_atol, args.rtol)
        same_connectivity = bool(np.array_equal(a["faces"], b["faces"]))
        checks["triangle_connectivity"] = {"passed": same_connectivity}
    return {"passed": all(check["passed"] for check in checks.values()), "checks": checks,
            "interpretation": "Two executions of the same batch implementation with the same seeds and settings. Differences here demonstrate numerical run-to-run variation independently of the notebook port."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="/tmp/inflatables-batch-reference")
    parser.add_argument("--config", help="optional batch numerical settings; geometry remains the synthetic identity-transform patch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--position-atol", type=float, default=1e-7)
    parser.add_argument("--energy-atol", type=float, default=1e-7)
    parser.add_argument("--volume-atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-7)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--repeat-batch", action="store_true", help="also rerun the batch worker with the same seeds to measure native repeatability")
    parser.add_argument("--worker", choices=("batch", "notebook"), help=argparse.SUPPRESS)
    parser.add_argument("--directory", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.seed < 0 or args.seed > 2 ** 32 - 1:
        parser.error("seed must fit an unsigned 32-bit integer")
    if args.worker:
        try:
            _worker(args.worker, args.directory, args.seed)
        except Exception:
            _write(Path(args.directory) / "error.json", {"traceback": traceback.format_exc()})
            raise
        return 0
    for name in ("position_atol", "energy_atol", "volume_atol", "rtol", "timeout"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"{name} must be finite and nonnegative")
    root = Path(args.output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="run_", dir=root))
    _write(directory / "config.json", _config(args.config))
    original_hash = hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()
    env = os.environ.copy()
    env.update(MPLBACKEND="Agg", MESHFEM_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join([str(REPOSITORY / "python"), str(REPOSITORY / "3rdparty" / "MeshFEM" / "python"), env.get("PYTHONPATH", "")])
    workers = {}
    kinds = ("batch", "notebook", "batch_repeat") if args.repeat_batch else ("batch", "notebook")
    for kind in kinds:
        target = directory / kind
        target.mkdir()
        print(f"Running {kind} reference worker: {target}", flush=True)
        worker_kind = "batch" if kind == "batch_repeat" else kind
        command = [sys.executable, "-X", "faulthandler", str(Path(__file__).resolve()), "--worker", worker_kind,
                   "--directory", str(target), "--seed", str(args.seed)]
        try:
            with (target / "worker.log").open("x") as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                         cwd=REPOSITORY, timeout=args.timeout, check=False)
            workers[kind] = {"returncode": process.returncode, "log": str(target / "worker.log")}
        except subprocess.TimeoutExpired:
            workers[kind] = {"returncode": None, "reason": "timeout", "log": str(target / "worker.log")}
    if all(worker["returncode"] == 0 for worker in workers.values()):
        report = _compare(directory, args)
        if args.repeat_batch:
            report["native_repeatability"] = _repeatability(directory, args)
            report["passed"] = report["passed"] and report["native_repeatability"]["passed"]
    else:
        report = {"passed": False, "reason": "One or more native workers failed; no regression success claimed"}
    report.update({"workers": workers, "seed": args.seed, "run_directory": str(directory),
                   "reference_notebook": str(NOTEBOOK), "notebook_sha256": original_hash,
                   "original_notebook_unchanged": hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest() == original_hash,
                   "coordinates": "identical synthetic patch, identity common transform, test_unit",
                   "worker_thread_environment": {name: env[name] for name in (
                       "MESHFEM_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
                   "disabled": ["viewers", "display synchronization sleeps", "fabrication", "optimizer reload"],
                   "random_sources_seeded": ["numpy.random", "random", "libc.srand", "libc.srandom"]})
    report["passed"] = bool(report["passed"] and report["original_notebook_unchanged"])
    _write(directory / "report.json", report)
    (root / "latest_report_path.txt").write_text(str(directory / "report.json") + "\n")
    print(json.dumps({"passed": report["passed"], "report": str(directory / "report.json")}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Per-part numerical pipeline adapted from ``Demos/InverseDesign.ipynb``.

Importing this module requires only NumPy. Native Inflatables/MeshFEM modules and
viewer dependencies are imported when a part actually runs. Input coordinates
must already contain the batch's common coordinate transform: this module never
normalizes an individual part.
"""

from __future__ import annotations

import copy
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np


DEFAULT_PIPELINE_CONFIG = {
    "loop_subdivisions": 1,
    "local_global_iterations": 1001,
    "local_global_alpha_min": 1.4,
    "local_global_alpha_max": math.pi / 2,
    "rparam_niter": 2000,
    "rparam_schedule": [
        [100.0, 10.0, 500.0],
        [10.0, 1.0, 250.0],
        [1.0, 0.1, 125.0],
        [0.1, 0.01, 62.5],
        [0.1, 0.01, 31.25],
    ],
    "upsample_subdivisions": 1,
    "stripe_frequency": 0.15,
    "target_edge_spacing": 4.0,
    "min_contour_length": 10.0,
    "tri_area": 8.0,
    "pressure": 0.025,
    "inflation_niter": 2000,
    "inflation_iterations_per_output": 10,
    "attraction_weight": 1e-5,
    "final_attraction_weight": 1e-8,
    "design_max_iterations": 1000,
    "design_passes": 2,
    "interior_weight": 0.05,
    "compression_penalty_weight": 1e-6,
    "display": False,
    "verify_saved_state": True,
    "reload_timeout_seconds": 300,
    # Cell 18 is overwritten by cell 21. Retain it as an optional diagnostic.
    "diagnostic_channel_triangulation": False,
}

DEFAULT_FABRICATION_CONFIG = {
    "enabled": True,
    "scale_factor": 1.15,
    "num_tabs": 80,
    "inlet_offset": 0.742,
    "tab_offset": 0.60 / 80,
    "channel_margin": 8.0 / 1.15,
    "tab_margin": 2.0 / 1.15,
    "tab_width": 5.0,
    "tab_height": 8.0,
    "fuse_seam_width": 0.3,
    "inlet_scale": 1.5,
    "overlap": 0.0,
    "smart_outer_channel": False,
    "line_color": "#ff0000",
    "tab_air_channel": False,
}


def _finite(value, name):
    result = np.asarray(value)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite numerical values in {name}")
    return result


def _range(value, name):
    values = _finite(value, name)
    return {
        "minimum": float(np.min(values)) if values.size else None,
        "maximum": float(np.max(values)) if values.size else None,
        "count": int(values.size),
        "finite": True,
    }


def _energies(obj):
    result = {
        name: float(obj.energy(kind))
        for name, kind in obj.EnergyType.__members__.items()
    }
    _finite(list(result.values()), "objective energies")
    return result


def _gradients(obj):
    result = {
        name: float(np.linalg.norm(_finite(obj.gradient(kind), f"{name} gradient")))
        for name, kind in obj.EnergyType.__members__.items()
    }
    _finite(list(result.values()), "gradient norms")
    return result


def _newton_report(report):
    """Only use attributes exposed by MeshFEM's ConvergenceReport binding."""
    out = {"success": bool(report.success), "iterations": int(report.numIters())}
    for name in ("energy", "gradientNorm", "freeGradientNorm", "stepLength"):
        values = _finite(getattr(report, name), f"Newton report {name}")
        out[name] = values.tolist()
    return out


def _uv_signed_areas(faces, uv):
    corners = uv[faces]
    e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    signed_double_area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    tolerance = np.finfo(float).eps * max(float(np.ptp(uv, axis=0).max()) ** 2, 1e-30) * 32
    return signed_double_area, tolerance


def _uv_diagnostics(vertices, faces, uv):
    uv = _finite(uv, "UV coordinates")
    if uv.shape != (len(vertices), 2):
        raise ValueError(f"Expected {len(vertices)} x 2 UV coordinates, got {uv.shape}")
    signed_double_area, tolerance = _uv_signed_areas(faces, uv)
    positive = int(np.count_nonzero(signed_double_area > tolerance))
    negative = int(np.count_nonzero(signed_double_area < -tolerance))
    degenerate = int(len(faces) - positive - negative)
    result = {
        "finite": True,
        "positive_triangles": positive,
        "negative_triangles": negative,
        "degenerate_triangles": degenerate,
        "mixed_orientation": bool(positive and negative),
        "signed_double_area": _range(signed_double_area, "UV triangle areas"),
        "global_overlap_check": "not_performed",
        "self_intersection_check": "not_performed",
    }
    if degenerate or (positive and negative):
        raise ValueError(f"Invalid UV parameterization (degenerate or inverted triangles): {result}")
    return result


def _area(vertices, faces):
    tri = vertices[faces]
    return float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)


def extract_final_surface(sheet):
    """Build the midpoint surface using the sheet's actual variable mapping.

    InflatableSheet.hh::varIdx maps a mesh vertex and sheet side to reduced
    equilibrium variables; fused vertices deliberately map to the same values.
    Both sheets share ``sheet.mesh().triangles()``. No array-halving assumption
    is used, and the native position getter cross-checks the mapping.
    """
    mesh = sheet.mesh()
    nv = mesh.numVertices()
    variables = _finite(sheet.getVars(), "final sheet equilibrium variables")
    positions = []
    offsets = []
    for side in (0, 1):
        index = np.array(
            [[sheet.varIdx(side, vertex, component) for component in range(3)] for vertex in range(nv)],
            dtype=np.int64,
        )
        if np.any(index < 0) or np.any(index >= len(variables)):
            raise ValueError("InflatableSheet variable map contains out-of-range indices")
        points = _finite(variables[index], f"sheet side {side} positions")
        native = np.asarray([sheet.getDeformedVtxPosition(v, side) for v in range(nv)])
        if not np.allclose(points, native, rtol=1e-12, atol=1e-12):
            raise ValueError("Sheet varIdx mapping and getDeformedVtxPosition disagree")
        positions.append(points)
        offsets.append(index)
    fused = np.array([sheet.isWallVtx(v) for v in range(nv)], dtype=bool)
    if not np.array_equal(offsets[0][fused], offsets[1][fused]):
        raise ValueError("Fused sheet vertices do not share equilibrium variable indices")
    faces = np.asarray(mesh.triangles(), dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or np.any(faces < 0) or np.any(faces >= nv):
        raise ValueError("Invalid shared triangle connectivity for the two sheet sides")
    upper, lower = positions
    return {
        "vertices": (upper + lower) / 2,
        "faces": faces,
        "upper_vertices": upper,
        "lower_vertices": lower,
        "fused_vertices": fused,
    }


def _native_modules():
    # MeshFEM installs the dependency paths before the other imports, matching
    # the original notebook. ImportError includes the actual missing dependency.
    names = (
        "MeshFEM", "mesh", "mesh_utilities", "inflatables_parametrization",
        "wall_generation", "wall_width_formulas", "py_newton_optimizer",
        "field_sampler", "sheet_meshing", "inflation", "boundaries",
        "sheet_optimizer", "opt_config", "utils",
    )
    return {name: importlib.import_module(name) for name in names}


def _inflate_in_chunks(inflation, target, fixed_vars, opts, settings, viewer, update_stage, stage):
    reports = []
    # Keep the original schedule: at most floor(2000 / 10) calls, ending when
    # the returned iteration count is less than the chunk budget. That stopping
    # condition is recorded separately from the solver's success flag.
    chunks = int(settings["inflation_niter"] / settings["inflation_iterations_per_output"])
    for step in range(chunks):
        report = inflation.inflation_newton(target, fixed_vars, opts)
        diagnostic = _newton_report(report)
        reports.append(diagnostic)
        update_stage(stage, chunk=step + 1, solver=diagnostic)
        _finite(target.getVars(), f"{stage} state")
        _finite(target.energy(), f"{stage} energy")
        if report.numIters() < opts.niter:
            break
        if viewer is not None:
            viewer.update()
    return {
        "reports": reports,
        "success": reports[-1]["success"] if reports else None,
        "stopped_before_chunk_budget": bool(reports and reports[-1]["iterations"] < opts.niter),
    }


def export_fabrication(sheet_opt, uv, config, output_dir):
    """Export cell 48's fabrication data to this part's own fresh directory."""
    settings = copy.deepcopy(DEFAULT_FABRICATION_CONFIG)
    settings.update(copy.deepcopy(config.get("fabrication", {})))
    if not settings["enabled"]:
        return {"status": "disabled", "settings": settings}
    import fabrication
    import mesh

    destination = Path(output_dir) / "fabrication"
    destination.mkdir(exist_ok=False)
    sheet = sheet_opt.rso.sheet()
    fitter = sheet_opt.rso.targetAttractedInflation().targetSurfaceFitter()
    target_surface = mesh.Mesh(fitter.targetSurfaceV, fitter.targetSurfaceF)
    wall_vertices = [sheet.isWallVtx(i) for i in range(sheet.mesh().numVertices())]
    fabrication.writeFabricationData(
        str(destination), sheet_opt.rso.originalMesh().copy(), sheet_opt.rso.mesh().copy(),
        wall_vertices, target_surface, uv,
        scale=float(settings["scale_factor"]), numTabs=int(settings["num_tabs"]),
        inletOffset=float(settings["inlet_offset"]), tabOffset=float(settings["tab_offset"]),
        channelMargin=float(settings["channel_margin"]), tabMargin=float(settings["tab_margin"]),
        tabWidth=float(settings["tab_width"]), tabHeight=float(settings["tab_height"]),
        fuseSeamWidth=float(settings["fuse_seam_width"]), inletScale=float(settings["inlet_scale"]),
        overlap=float(settings["overlap"]), smartOuterChannel=bool(settings["smart_outer_channel"]),
        filePrefix="design", lineColor=str(settings["line_color"]),
        tabAirChannel=bool(settings["tab_air_channel"]),
    )
    return {
        "status": "completed", "path": str(destination), "settings": settings,
        "files": [str(p.relative_to(destination)) for p in sorted(destination.rglob("*")) if p.is_file()],
        "scale_applies_to": "fabrication_only",
    }


def load_final_optimizer(output_dir):
    """Load through the existing API and restore the exact exported equilibrium.

    ReducedSheetOptimizer.deserialize re-equilibrates its committed design.
    The saved post-re-equilibration TAS variables therefore accompany the pickle
    explicitly. The restored object is suitable for inspecting the saved result;
    call ``rso.forceEquilibriumUpdate()`` before resuming optimization so its
    factorization/adjoint caches are recomputed for this restored equilibrium.
    """
    import sheet_optimizer

    directory = Path(output_dir)
    result = sheet_optimizer.load(str(directory / "sheet_opt.pkl.gz"))
    with np.load(directory / "final_surface.npz", allow_pickle=False) as saved:
        if "target_attracted_variables" not in saved:
            raise ValueError("Saved result has no exact final target-attracted state")
        result.rso.targetAttractedInflation().setVars(saved["target_attracted_variables"])
        surface = extract_final_surface(result.rso.sheet())
        if not np.allclose(surface["vertices"], saved["vertices"], rtol=1e-12, atol=1e-12):
            raise ValueError("Restored final equilibrium does not match the exported midpoint surface")
    return result


def _verify_native_reload_directory(output_dir, expected_volume, expected_fitting_weight):
    """Child-process implementation; native deserialization may terminate it."""
    import sheet_optimizer

    directory = Path(output_dir)
    reloaded = sheet_optimizer.load(str(directory / "sheet_opt.pkl.gz"))
    reloaded_surface = extract_final_surface(reloaded.rso.sheet())
    with np.load(directory / "final_surface.npz", allow_pickle=False) as saved:
        if not np.array_equal(saved["faces"], reloaded_surface["faces"]):
            raise ValueError("Reloaded optimizer triangle connectivity differs")
        position_delta = float(max(
            np.max(np.linalg.norm(saved["upper_vertices"] - reloaded_surface["upper_vertices"], axis=1)),
            np.max(np.linalg.norm(saved["lower_vertices"] - reloaded_surface["lower_vertices"], axis=1)),
        ))
        volume_delta = float(_finite(reloaded.rso.sheet().volume(), "reloaded tube volume")) - expected_volume
        if reloaded.rso.targetAttractedInflation().fittingWeight != expected_fitting_weight:
            raise ValueError("Reloaded optimizer attraction weight differs")
        reloaded.rso.targetAttractedInflation().setVars(saved["target_attracted_variables"])
        restored = extract_final_surface(reloaded.rso.sheet())
        if not np.allclose(saved["upper_vertices"], restored["upper_vertices"], rtol=1e-11, atol=1e-11) or not np.allclose(saved["lower_vertices"], restored["lower_vertices"], rtol=1e-11, atol=1e-11):
            raise ValueError("Snapshot restoration after native reload changed the saved final geometry")
    return {
        "status": "completed", "native_loader": "sheet_optimizer.load",
        "native_reload_max_position_change": position_delta,
        "native_reload_volume_change": volume_delta,
        "native_reload_re_equilibrates": True,
        "exact_equilibrium_snapshot": "final_surface.npz: target_attracted_variables",
        "exact_snapshot_restoration": "completed",
    }


def _isolated_saved_state_verification(output_dir, volume, fitting_weight, timeout):
    """Contain crashes in existing native pickle loading to a subprocess."""
    directory = Path(output_dir)
    report_path = directory / "reload_verification.json"
    log_path = directory / "reload.log"
    # Native modules were loaded through Python paths configured by MeshFEM.
    # Reproduce those exact import paths in the child, without a shell.
    child_code = """
import json, pathlib, sys, traceback
sys.path[:] = json.loads(sys.argv[1])
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except (ImportError, ValueError, OSError):
    pass
from inverse_design_batch_pipeline import _verify_native_reload_directory
try:
    report = _verify_native_reload_directory(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
except Exception as error:
    report = {'status': 'failed', 'exception_type': type(error).__name__,
              'message': str(error), 'traceback': traceback.format_exc()}
pathlib.Path(sys.argv[5]).write_text(json.dumps(report, allow_nan=False, indent=2))
"""
    command = [
        sys.executable, "-X", "faulthandler", "-c", child_code,
        json.dumps([str(Path(path or os.getcwd()).resolve()) for path in sys.path]),
        str(directory), repr(volume), repr(fitting_weight), str(report_path),
    ]
    try:
        with log_path.open("x") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=float(timeout), check=False)
        if process.returncode != 0:
            report = {
                "status": "failed", "returncode": process.returncode,
                "message": "Existing native optimizer loader terminated in an isolated process",
                "signal": -process.returncode if process.returncode < 0 else None,
            }
        elif report_path.is_file():
            report = json.loads(report_path.read_text())
        else:
            report = {"status": "failed", "message": "Native reload worker produced no verification report"}
    except subprocess.TimeoutExpired:
        report = {"status": "failed", "message": "Native optimizer reload timed out", "timeout_seconds": float(timeout)}
    except Exception as error:
        report = {
            "status": "failed", "exception_type": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc(),
        }
    report.update({
        "isolation": "subprocess", "log_path": str(log_path),
        "exact_equilibrium_snapshot": "final_surface.npz: target_attracted_variables",
    })
    report_path.write_text(json.dumps(report, allow_nan=False, indent=2))
    return report


def run_pipeline(part, config, output_dir, update_stage=lambda stage, **data: None):
    """Run the notebook's numerical stages with new state for this one part.

    ``part.vertices`` has the shared batch transform already applied. All return
    values are JSON-compatible. Geometry and optimization state are saved before
    fabrication, whose failure is returned independently so geometric evaluation
    can still proceed. Other errors propagate to the per-part batch handler.
    """
    settings = copy.deepcopy(DEFAULT_PIPELINE_CONFIG)
    settings.update(copy.deepcopy(config.get("pipeline", {})))
    for name in ("local_global_iterations", "loop_subdivisions", "upsample_subdivisions"):
        if int(settings[name]) != settings[name] or settings[name] < 0:
            raise ValueError(f"pipeline.{name} must be a nonnegative integer")
    for name in ("rparam_niter", "inflation_niter", "inflation_iterations_per_output", "design_max_iterations", "design_passes"):
        if int(settings[name]) != settings[name] or settings[name] <= 0:
            raise ValueError(f"pipeline.{name} must be a positive integer")
    if settings["inflation_niter"] < settings["inflation_iterations_per_output"]:
        raise ValueError("inflation_niter must be at least inflation_iterations_per_output")
    for name in ("stripe_frequency", "target_edge_spacing", "tri_area", "pressure"):
        if not np.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f"pipeline.{name} must be finite and positive")
    if len(settings["rparam_schedule"]) != 5 or any(len(weights) != 3 for weights in settings["rparam_schedule"]):
        raise ValueError("rparam_schedule must contain the five three-weight stages")
    _finite(settings["rparam_schedule"], "regularization schedule")

    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("design_target.npz", "final_surface.npz", "sheet_opt.pkl.gz", "parameterization.npz"):
        if (destination / name).exists():
            raise FileExistsError(f"Refusing to overwrite pipeline output: {destination / name}")
    update_stage("dependencies", settings=settings)
    modules = _native_modules()
    mesh = modules["mesh"]
    parametrization = modules["inflatables_parametrization"]
    wwf = modules["wall_width_formulas"]
    py_newton_optimizer = modules["py_newton_optimizer"]
    inflation = modules["inflation"]
    wall_generation = modules["wall_generation"]
    sheet_optimizer = modules["sheet_optimizer"]

    update_stage("design_target")
    target_surf = mesh.Mesh(np.asarray(part.vertices).copy(), np.asarray(part.faces).copy())
    if settings["loop_subdivisions"]:
        target_surf = modules["mesh_utilities"].subdivide_loop(target_surf, int(settings["loop_subdivisions"]))
    target_vertices = _finite(target_surf.vertices(), "subdivided design target")
    target_faces = np.asarray(target_surf.triangles(), dtype=np.int64)
    target_path = destination / "design_target.npz"
    np.savez_compressed(target_path, vertices=target_vertices, faces=target_faces)
    target_area = _area(target_vertices, target_faces)
    if not np.isfinite(target_area) or target_area <= 0:
        raise ValueError("Design target surface area must be finite and positive")

    # Cell 3's regularized bounds differ deliberately from cell 4's LG bounds.
    alpha_min = float(wwf.stretchFactorForCanonicalWallWidth(wwf.canonicalWallWidthForGeometry(2, 10)))
    alpha_max = float(wwf.stretchFactorForCanonicalWallWidth(wwf.canonicalWallWidthForGeometry(1, 10)))
    diagnostics = {
        "settings": settings,
        "regularized_stretch_bounds": [alpha_min, alpha_max],
        "target_area": target_area,
        "target_vertices": int(len(target_vertices)),
        "target_triangles": int(len(target_faces)),
        "normalization": "none; input already contains the shared batch transform",
    }
    update_stage("local_global")
    reference_orientation = None
    flip_recorded = False
    provenance = part.input_info.get("provenance", {})
    source_faces = provenance.get("source_face_index", [])
    has_source_faces = (not settings["loop_subdivisions"]
                        and provenance.get("verification", {}).get("source_geometry")
                        and len(source_faces) == len(target_faces)
                        and np.array_equal(target_faces, part.faces))

    def record_first_flip(uv, iteration):
        nonlocal reference_orientation, flip_recorded
        uv = np.asarray(uv)
        if uv.shape != (len(target_vertices), 2) or not np.isfinite(uv).all():
            return
        signed_areas, tolerance = _uv_signed_areas(target_faces, uv)
        if reference_orientation is None:
            positive = np.count_nonzero(signed_areas > tolerance)
            negative = np.count_nonzero(signed_areas < -tolerance)
            if positive + negative == 0:
                return
            reference_orientation = 1 if positive >= negative else -1
        flipped = np.flatnonzero(reference_orientation * signed_areas < -tolerance)
        if not flipped.size:
            return
        face_index = int(flipped[0])
        vertex_indices = target_faces[face_index]
        record = {
            "phase": "lscm_initial" if iteration == 0 else "local_global",
            "iteration": iteration,
            "design_target_face_index": face_index,
            "design_target_vertex_indices": vertex_indices.tolist(),
            "design_target_centroid_xyz": target_vertices[vertex_indices].mean(axis=0).tolist(),
            "triangle_uv": uv[vertex_indices].tolist(),
            "signed_double_area_uv": float(signed_areas[face_index]),
            "reference_orientation": reference_orientation,
            "flipped_face_count": int(flipped.size),
        }
        if has_source_faces:
            record["original_mesh_face_index"] = int(source_faces[face_index])
        update_stage("local_global", first_uv_flip=record)
        flip_recorded = True

    initial_uv = parametrization.lscm(target_surf)
    record_first_flip(initial_uv, iteration=0)
    lg = parametrization.LocalGlobalParametrizer(target_surf, initial_uv)
    lg.alphaMin = float(settings["local_global_alpha_min"])
    lg.alphaMax = float(settings["local_global_alpha_max"])
    diagnostics["local_global_initial_energy"] = float(_finite(lg.energy(), "local-global initial energy"))
    for iteration in range(int(settings["local_global_iterations"])):
        lg.runIteration()
        if not flip_recorded:
            record_first_flip(lg.uv(), iteration=iteration + 1)
        if (iteration + 1) % 100 == 0:
            update_stage("local_global", iteration=iteration + 1, energy=float(_finite(lg.energy(), "local-global energy")))
    diagnostics["local_global_final_energy"] = float(_finite(lg.energy(), "local-global final energy"))
    diagnostics["local_global_uv"] = _uv_diagnostics(target_vertices, target_faces, lg.uv())

    rparam = parametrization.RegularizedParametrizerSVD(target_surf, lg.uv())
    rparam.alphaMin, rparam.alphaMax = alpha_min, alpha_max
    rparam_reports = []
    for stage, (alpha_weight, phi_weight, bend_weight) in enumerate(settings["rparam_schedule"]):
        update_stage("regularized_parameterization", pass_index=stage + 1)
        rparam.alphaRegW = float(alpha_weight)
        rparam.phiRegW = float(phi_weight)
        rparam.bendRegW = float(bend_weight)
        opts = py_newton_optimizer.NewtonOptimizerOptions()
        opts.niter = int(settings["rparam_niter"])
        opts.hessianProjectionController = py_newton_optimizer.HessianProjectionAdaptive()
        report = parametrization.regularized_parametrization_newton(rparam, rparam.rigidMotionPinVars, opts)
        report_data = _newton_report(report)
        rparam_reports.append(report_data)
        update_stage(
            "regularized_parameterization_result", pass_index=stage + 1,
            weights=[alpha_weight, phi_weight, bend_weight], solver=report_data,
        )
    uv = _finite(rparam.uv(), "regularized UV").copy()
    diagnostics["parameterization_uv"] = _uv_diagnostics(target_vertices, target_faces, uv)
    diagnostics["parameterization_energies"] = _energies(rparam)
    diagnostics["parameterization_gradient_norms"] = _gradients(rparam)
    np.savez_compressed(destination / "parameterization.npz", uv=uv, vertices=target_vertices, faces=target_faces)
    update_stage("parameterization_diagnostics", diagnostics=copy.deepcopy(diagnostics), solver_reports=copy.deepcopy(rparam_reports))

    update_stage("stripe_field")
    upsampled_mesh, upsampled_angles, upsampled_stretches = rparam.upsampledVertexLeftStretchAnglesAndMagnitudes(int(settings["upsample_subdivisions"]))
    upsampled_stretches = np.clip(_finite(upsampled_stretches, "upsampled stretches"), alpha_min, alpha_max)
    sdf_vertices, sdf_tris, sdf = wall_generation.evaluate_stripe_field(
        upsampled_mesh.vertices(), upsampled_mesh.triangles(),
        _finite(upsampled_angles, "upsampled angles"),
        wwf.canonicalWallWidthForStretchFactor(upsampled_stretches),
        frequency=float(settings["stripe_frequency"]),
    )
    _finite(sdf, "stripe signed distance field")
    update_stage("contours")
    pts, edges = wall_generation.extract_contours(
        sdf_vertices, sdf_tris, sdf, targetEdgeSpacing=float(settings["target_edge_spacing"]),
        minContourLen=float(settings["min_contour_length"]),
    )
    if len(pts) < 3 or len(edges) < 3:
        raise ValueError("Stripe contour generation yielded fewer than three points/edges; check part scale and contour settings")
    diagnostics["contour_points"], diagnostics["contour_edges"] = int(len(pts)), int(len(edges))
    if settings["diagnostic_channel_triangulation"]:
        diagnostic_mesh, _, _ = wall_generation.triangulate_channel_walls(pts[:, :2], edges, triArea=float(settings["tri_area"]))
        diagnostics["diagnostic_channel_triangulation_triangles"] = int(diagnostic_mesh.numTris())

    update_stage("sheet_meshing")
    m, iwv, iwbv = modules["sheet_meshing"].newMeshingAlgorithm(
        sdf_vertices, sdf_tris, sdf, pts, edges, triArea=float(settings["tri_area"]),
    )
    isheet = inflation.InflatableSheet(m, iwv)
    isheet.setRelaxedStiffnessEpsilon(1e-6)
    diagnostics["sheet_vertices"], diagnostics["sheet_triangles"] = int(m.numVertices()), int(m.numTris())
    diagnostics["wall_vertices"] = int(np.count_nonzero(iwv))
    if not m.numTris() or all(isheet.isWallTri(i) for i in range(m.numTris())):
        raise ValueError("Generated sheet has no air-channel triangles; check part scale and stripe/meshing settings")
    param_sampler = modules["field_sampler"].FieldSampler(np.pad(uv, [(0, 0), (0, 1)]), target_faces)
    lifted_sheet_positions = _finite(param_sampler.sample(m.vertices(), target_vertices), "lifted sheet positions")
    isheet.setUninflatedDeformation(lifted_sheet_positions.transpose(), prepareRigidMotionPinConstraints=False)
    viewer = None
    if settings["display"]:
        from tri_mesh_viewer import TriMeshViewer
        viewer = TriMeshViewer(isheet, width=768, height=640, wireframe=True)
        viewer.showWireframe()
        viewer.show()

    opts = py_newton_optimizer.NewtonOptimizerOptions()
    opts.useIdentityMetric, opts.beta, opts.gradTol = True, 1e-4, 1e-7
    opts.niter = int(settings["inflation_iterations_per_output"])
    fixed_vars = modules["boundaries"].getBoundaryVars(isheet)
    diagnostics["fixed_boundary_condition"] = "boundaries.getBoundaryVars: sheet 0, all mesh boundary vertices, xyz; fused boundary shares variables with sheet 1"
    diagnostics["fixed_equilibrium_variable_count"] = len(fixed_vars)
    if not fixed_vars:
        raise ValueError("Generated sheet has no boundary variables for the original notebook's boundary conditions")
    isheet.pressure = float(settings["pressure"])
    update_stage("unattracted_inflation")
    unattracted_report = _inflate_in_chunks(inflation, isheet, fixed_vars, opts, settings, viewer, update_stage, "unattracted_inflation")
    diagnostics["unattracted_strain"] = _range(modules["utils"].getStrains(isheet), "unattracted principal Biot strains")

    isheet.setUninflatedDeformation(lifted_sheet_positions.transpose(), prepareRigidMotionPinConstraints=False)
    target_attracted_sheet = inflation.TargetAttractedInflation(isheet, target_surf)
    target_attracted_sheet.targetSurfaceFitter().holdClosestPointsFixed = True
    target_attracted_sheet.fittingWeight = float(settings["attraction_weight"])
    isheet.pressure = float(settings["pressure"])
    update_stage("attracted_inflation")
    attracted_report = _inflate_in_chunks(inflation, target_attracted_sheet, fixed_vars, opts, settings, viewer, update_stage, "attracted_inflation")

    update_stage("design_optimizer_initialization")
    orig_design_mesh = isheet.mesh().copy()
    sheet_opt = sheet_optimizer.PySheetOptimizer(
        target_attracted_sheet, fixed_vars, renderMode=sheet_optimizer.RenderMode.NONE,
        detActivationThreshold=0.9, detActivationThresholdTubeTri=0.5,
        originalDesignMesh=orig_design_mesh,
        fusingCurveSmoothnessConfig=modules["opt_config"].FusingCurveSmoothnessParams(0.0, 0.0, 1.0, 1.0),
    )
    sheet_opt.rso.compressionPenaltyWeight = float(settings["compression_penalty_weight"])
    design_reports = []
    for stage in range(int(settings["design_passes"])):
        update_stage("design_optimization", pass_index=stage + 1)
        sheet_opt.rso.fusingCurveSmoothness().interiorWeight = float(settings["interior_weight"])
        sheet_opt.setSolver(sheet_optimizer.Solver.SCIPY, maxIters=int(settings["design_max_iterations"]))
        result, report = sheet_opt.optimize()
        design_reports.append({
            "status": "unknown", "message": str(getattr(result, "message", result)),
            "reason": "PySheetOptimizer.optimize returns a termination message, not the SciPy success/status fields",
            "recorded_iterations": int(len(report.energies) - 1),
        })
        update_stage("design_optimization_result", pass_index=stage + 1, solver=copy.deepcopy(design_reports[-1]))
        _finite(sheet_opt.rso.getVars(), "optimized design variables")
        _finite(sheet_opt.rso.energy(), "optimized design energy")
    diagnostics["design_energies"] = _energies(sheet_opt.rso)
    diagnostics["design_gradient_norms"] = _gradients(sheet_opt.rso)

    # RSO can own a copied target-attracted sheet. Re-equilibrate the actual
    # optimizer-owned object, rather than relying on the notebook's old alias.
    update_stage("final_reequilibration")
    final_target = sheet_opt.rso.targetAttractedInflation()
    final_target.fittingWeight = float(settings["final_attraction_weight"])
    final_report = inflation.inflation_newton(final_target, sheet_opt.rso.fixedEquilibriumVars(), sheet_opt.opts)
    final_report_data = _newton_report(final_report)
    update_stage("final_reequilibration_result", solver=final_report_data)
    final_sheet = sheet_opt.rso.sheet()
    final_surface = extract_final_surface(final_sheet)
    final_path = destination / "final_surface.npz"
    np.savez_compressed(
        final_path, **final_surface,
        target_attracted_variables=_finite(final_target.getVars(), "final target-attracted variables"),
        sheet_variables=_finite(final_sheet.getVars(), "final sheet variables"),
    )
    volume = float(_finite(final_sheet.volume(), "final tube volume"))
    diagnostics["final_tube_volume"] = volume
    diagnostics["final_volume_unit"] = f"{config.get('coordinates', {}).get('distance_unit', 'unspecified')}^3"
    if config.get("coordinates", {}).get("distance_unit") == "mm":
        diagnostics["final_tube_volume_ml"] = volume / 1000
    diagnostics["required_liquid_volume"] = {
        "status": "unavailable", "reason": "Thermodynamic conversion requires explicit material, temperature and physical unit assumptions; not inferred from geometry",
    }
    diagnostics["final_strain"] = _range(modules["utils"].getStrains(final_sheet), "final principal Biot strains")
    diagnostics["final_inflation_energies"] = _energies(final_target)
    diagnostics["final_inflation_gradient_norms"] = _gradients(final_target)
    diagnostics["fitter"] = {
        "sample_set": "fused wall vertices, not midpoint-surface area samples",
        "raw_energy": float(_finite(final_target.targetSurfaceFitter().energy(), "raw fitting energy")),
        "definition": "0.5 sum_i undeformed_vertex_area_i * ||wall_position_i - closest_point_i||^2; boundary wall vertices project to target boundary; TargetAttractedInflation applies fittingWeight and nondimensionalization.fittingEnergyScale",
        "hold_closest_points_fixed": bool(final_target.targetSurfaceFitter().holdClosestPointsFixed),
        "distance_metric": False,
    }
    update_stage("final_diagnostics", diagnostics=copy.deepcopy(diagnostics))
    if viewer is not None:
        viewer.update()

    update_stage("save_optimizer")
    optimizer_path = destination / "sheet_opt.pkl.gz"
    sheet_opt.save(str(optimizer_path))
    verification = {"status": "not_requested"}
    if settings["verify_saved_state"]:
        update_stage("reload_optimizer")
        verification = _isolated_saved_state_verification(
            destination, volume, float(final_target.fittingWeight), settings["reload_timeout_seconds"],
        )
    diagnostics["saved_state_verification"] = verification
    update_stage("reload_optimizer_result", verification=verification)
    convergence = {
        "status": "unknown",
        "regularized_parameterization": rparam_reports,
        "unattracted_inflation": unattracted_report,
        "attracted_inflation": attracted_report,
        "design_optimization": design_reports,
        "final_equilibrium": final_report_data,
        "reason": "Individual Newton success flags are available; design optimization exposes only a message through the existing Python wrapper",
    }
    result = {
        "design_target_path": str(target_path),
        "final_surface_path": str(final_path),
        "optimizer_path": str(optimizer_path),
        "target_area": target_area,
        "surface_kind": "mid_surface",
        "surface_construction": "arithmetic midpoint of corresponding sheet 0/1 vertices via InflatableSheet.varIdx, shared sheet.mesh triangles; verified against getDeformedVtxPosition and fused variable indices",
        "final_fitting_weight": float(final_target.fittingWeight),
        "boundary_conditions": diagnostics["fixed_boundary_condition"],
        "diagnostics": diagnostics,
        "convergence": convergence,
        "fabrication": {"status": "not_run"},
    }
    # Persist completion evidence before fabrication can enter native code.
    from inverse_design_batch import write_json
    write_json(destination / "pipeline_result.json", result)
    update_stage("fabrication")
    try:
        fabrication = export_fabrication(sheet_opt, uv, config, destination)
    except Exception as error:
        fabrication = {
            "status": "failed", "exception_type": type(error).__name__,
            "message": str(error), "traceback": traceback.format_exc(),
            "path": str(destination / "fabrication"),
        }
    result["fabrication"] = fabrication
    write_json(destination / "pipeline_result.json", result)
    update_stage("pipeline_finished", fabrication=fabrication)
    return result

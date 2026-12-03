"""Sequential inverse design with explicit inputs and independently saved results.

The native solver is imported only when a valid part is run. Input inspection and
distance evaluation can therefore run with NumPy alone. See Demos/InverseDesignBatch.md.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone

import numpy as np

from inverse_design_batch_inputs import Part, load_parts, validate_part
from inverse_design_batch_metrics import aggregate_results, evaluate_shape_error


def default_config():
    """Return a fresh configuration; coordinates are never normalized per part."""
    from inverse_design_batch_pipeline import DEFAULT_PIPELINE_CONFIG, DEFAULT_FABRICATION_CONFIG
    return {
        "parts": [], "metadata_path": None, "original_mesh": None,
        "coordinates": {"mode": "input", "input_unit": "unspecified",
                        "distance_unit": "unspecified"},
        "output_root": "batch_results", "fail_fast": False,
        "execution": {"isolate_parts": True, "part_timeout_seconds": None},
        "pipeline": copy.deepcopy(DEFAULT_PIPELINE_CONFIG),
        "fabrication": copy.deepcopy(DEFAULT_FABRICATION_CONFIG),
        "evaluation": {"sample_count": 10000, "seed": 0,
                       "evaluate_input_target": True, "save_plot": True},
    }


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def load_config(path):
    """Resolve paths relative to the JSON file, independent of notebook cwd."""
    path = Path(path).expanduser().resolve()
    with path.open() as stream:
        config = json.load(stream)
    config["_base_dir"] = str(path.parent)
    return resolve_config(config)


def resolve_config(config):
    resolved = _merge(default_config(), config)
    supplied_coordinates = config.get("coordinates", {})
    if (resolved["coordinates"]["mode"] == "input" and "input_unit" in supplied_coordinates
            and "distance_unit" not in supplied_coordinates):
        resolved["coordinates"]["distance_unit"] = supplied_coordinates["input_unit"]
    resolved["_base_dir"] = str(Path(resolved.get("_base_dir", ".")).expanduser().resolve())
    for key in ("output_root", "metadata_path", "original_mesh"):
        if resolved.get(key):
            p = Path(resolved[key]).expanduser()
            resolved[key] = str((Path(resolved["_base_dir"]) / p).resolve())
    for part in resolved.get("parts", []):
        for key in ("path", "metadata_path"):
            if part.get(key):
                part[key] = str((Path(resolved["_base_dir"]) / Path(part[key]).expanduser()).resolve())
    ev = resolved["evaluation"]
    if isinstance(ev["sample_count"], bool) or not isinstance(ev["sample_count"], int) or ev["sample_count"] <= 0:
        raise ValueError("evaluation.sample_count must be a positive integer")
    if isinstance(ev["seed"], bool) or not isinstance(ev["seed"], int) or ev["seed"] < 0:
        raise ValueError("evaluation.seed must be a nonnegative integer")
    timeout = resolved["execution"]["part_timeout_seconds"]
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                                or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("execution.part_timeout_seconds must be null or finite and positive")
    return resolved


def json_safe(value):
    """Strict JSON: unknown/nonfinite numerical values are null, never NaN."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    """Atomically replace one report inside the exclusively created run directory."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".report-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(json_safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def _area(vertices, faces):
    if len(faces) == 0:
        return None
    tri = np.asarray(vertices)[np.asarray(faces)]
    area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)
    return area if np.isfinite(area) and area > 0 else None


def _now():
    return datetime.now(timezone.utc).isoformat()


@contextlib.contextmanager
def _capture_output(log, capture_native=True):
    """Capture Python and native fd output for the sequential headless runner."""
    saved = []
    flush_native = lambda: None
    try:
        if capture_native:
            import ctypes
            flush_native = lambda: ctypes.CDLL(None).fflush(None)
            for stream in (sys.stdout, sys.stderr):
                stream.flush()
            flush_native()
            try:
                for fd in (1, 2):
                    saved.append((fd, os.dup(fd)))
                    os.dup2(log.fileno(), fd)
            except OSError:
                for fd, original in saved:
                    os.dup2(original, fd)
                    os.close(original)
                saved = []
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            yield
    finally:
        log.flush()
        flush_native()
        for fd, original in saved:
            os.dup2(original, fd)
            os.close(original)


def _save_plot(part_dir, surface, target, unit):
    # Agg works in a headless kernel. Failure to render never discards metrics.
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "inflatables-batch-matplotlib"))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from inverse_design_batch_metrics import triangle_surface_closest_points
    vertices, faces = surface
    closest = triangle_surface_closest_points(vertices, *target)
    # Public closest-point API returns (closest_points, distances, face_indices).
    distances = closest[1]
    fig = Figure(figsize=(9, 4))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(121, projection="3d")
    colors = distances[faces].mean(axis=1)
    view = ax.plot_trisurf(*vertices.T, triangles=faces, cmap="magma", linewidth=0.05)
    view.set_array(colors)
    fig.colorbar(view, ax=ax, shrink=0.65, label=f"vertex distance ({unit})")
    ax.set_title("Final middle surface")
    ax.set_box_aspect(np.maximum(np.ptp(vertices, axis=0), 1e-12))
    ax = fig.add_subplot(122)
    ax.hist(distances, bins=40)
    ax.set(xlabel=f"Vertex distance ({unit})", ylabel="Vertex count",
           title="Display diagnostic (metrics use area samples)")
    fig.tight_layout()
    fig.savefig(part_dir / "shape_error.png", dpi=140)


def _evaluate_saved(part, config, part_dir, result):
    final_path = Path(result.get("final_surface_path", part_dir / "final_surface.npz"))
    design_path = Path(result.get("design_target_path", part_dir / "design_target.npz"))
    if not design_path.is_file():
        return
    with np.load(design_path, allow_pickle=False) as f:
        target = (f["vertices"].copy(), f["faces"].copy())
    result["target_area"] = _area(*target)
    if not final_path.is_file():
        return
    with np.load(final_path, allow_pickle=False) as f:
        surface = (f["vertices"].copy(), f["faces"].copy())
    ev = config["evaluation"]
    kw = {"sample_count": ev["sample_count"], "seed": ev["seed"],
          "unit": result["unit"], "surface_kind": result["surface_kind"]}
    metrics = evaluate_shape_error(*surface, *target, **kw)
    metrics["target_kind"] = "S_design"
    metrics["evaluation_context"] = {
        "fitting_weight": config["pipeline"]["final_attraction_weight"],
        "hold_closest_points_fixed_in_solver": True,
        "evaluation_recomputes_closest_points": True,
        "boundary_conditions": "boundaries.getBoundaryVars: sheet 0, all boundary vertices, xyz",
        "alignment": "none; shared input transform only",
        "middle_surface_construction": "corresponding sheet vertices via varIdx; sheet mesh triangles",
    }
    result["metrics"] = metrics
    result["evaluation_valid"] = bool(metrics.get("valid"))
    write_json(part_dir / "metrics.json", metrics)
    if ev["evaluate_input_target"]:
        input_metrics = evaluate_shape_error(*surface, part.vertices, part.faces, **kw)
        input_metrics["target_kind"] = "S_input_in_common_coordinates"
        write_json(part_dir / "metrics_input_target.json", input_metrics)
    if ev["save_plot"]:
        try:
            _save_plot(part_dir, surface, target, result["unit"])
            result["plot"] = {"status": "completed", "path": str(part_dir / "shape_error.png")}
        except Exception:
            result["plot"] = {"status": "failed", "traceback": traceback.format_exc()}


def _run_one_part_in_process(part, config, output_dir, *, pipeline_runner=None, prepared=False):
    """Create a new part directory; preserve diagnostics even after an exception.

    pipeline_runner is an injectable callable for orchestration tests, not an
    alternative solver. A real run always uses the existing native pipeline.
    """
    config = resolve_config(config)
    part_dir = Path(output_dir).resolve()
    if not prepared:
        part_dir.mkdir(parents=True, exist_ok=False)
    result = {"part_id": part.id, "output_dir": str(part_dir), "completed": False,
              "status": "running", "stage": "input_validation", "started_at": _now(),
              "convergence": {"status": "unknown"}, "evaluation_valid": False,
              "fabrication": {"status": "not_run"}, "metrics": None,
              "target_area": None,
              "input_target_area": _area(part.vertices, part.faces),
              "unit": config["coordinates"]["distance_unit"], "surface_kind": "mid_surface",
              "stages": []}
    write_json(part_dir / "input_info.json", {**part.input_info, "part_id": part.id,
                                              "validation": part.validation})
    np.savez_compressed(part_dir / "input_target.npz", vertices=part.vertices, faces=part.faces)

    def update_stage(stage, **data):
        result["stage"] = stage
        result["stages"].append({"stage": stage, "at": _now(), **data})
        if "first_uv_flip" in data:
            result.setdefault("first_uv_flip", data["first_uv_flip"])
        write_json(part_dir / "status.json", result)
        print(f"[{_now()}] {stage}", flush=True)

    with (part_dir / "run.log").open("w", buffering=1) as log:
        with _capture_output(log, capture_native=not config["pipeline"]["display"]):
            try:
                validation = validate_part(part, config)
                if not validation.get("valid", False):
                    raise ValueError(f"Input validation failed: {validation}")
                if pipeline_runner is None:
                    from inverse_design_batch_pipeline import run_pipeline
                    pipeline_runner = run_pipeline
                pipeline_result = pipeline_runner(part, copy.deepcopy(config), part_dir, update_stage)
                result.update(pipeline_result)
                # Completion records that the numerical pipeline returned without an
                # exception; convergence/evaluation/fabrication remain separate.
                result["completed"] = True
                result["status"] = "completed"
                update_stage("shape_evaluation")
                _evaluate_saved(part, config, part_dir, result)
                update_stage("finished")
            except Exception as exc:
                result.update(status="failed", exception={"type": type(exc).__name__,
                              "message": str(exc), "traceback": traceback.format_exc()})
                print(result["exception"]["traceback"], flush=True)
                # State/geometry saved before a later-stage failure remains useful.
                try:
                    _evaluate_saved(part, config, part_dir, result)
                except Exception:
                    result["evaluation_exception"] = traceback.format_exc()
    result["finished_at"] = _now()
    write_json(part_dir / "status.json", result)
    return json_safe(result)


def _load_worker_part(request):
    directory = Path(request["output_dir"])
    with np.load(directory / "worker_input.npz", allow_pickle=False) as saved:
        return Part(request["part_id"], saved["vertices"].copy(), saved["faces"].copy(),
                    request["input_info"], request["validation"])


def _recover_worker_result(part, config, directory, result):
    """Evaluate checkpoint arrays without native optimizer deserialization."""
    result["evaluation_valid"] = False
    result["metrics"] = None
    result.pop("plot", None)
    checkpoint = directory / "pipeline_result.json"
    if checkpoint.is_file():
        result.update(json.loads(checkpoint.read_text()))
        result["completed"] = True
    else:
        # Older runs have stage snapshots but no numerical checkpoint manifest.
        for stage in result.get("stages", []):
            if stage.get("stage") == "final_diagnostics":
                result["diagnostics"] = stage["diagnostics"]
            if stage.get("stage") == "reload_optimizer_result":
                result.setdefault("diagnostics", {})["saved_state_verification"] = stage["verification"]
            if stage.get("stage") == "final_reequilibration_result":
                result["convergence"] = {"status": "unknown", "final_equilibrium": stage["solver"]}
    for key, name in (("final_surface_path", "final_surface.npz"),
                      ("design_target_path", "design_target.npz"), ("optimizer_path", "sheet_opt.pkl.gz")):
        if (directory / name).is_file():
            result[key] = str(directory / name)
    try:
        _evaluate_saved(part, config, directory, result)
        result["evaluation_recovered_from_arrays"] = bool(result.get("evaluation_valid"))
    except Exception:
        result["evaluation_exception"] = traceback.format_exc()
    result["finished_at"] = _now()
    write_json(directory / "status.json", result)
    return result


def _worker_entry(request_path, recover=False):
    # Launched with a fresh interpreter, never fork the threaded native kernel.
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, ValueError, OSError):
        pass
    request = json.loads(Path(request_path).read_text())
    part = _load_worker_part(request)
    config = request["config"]
    directory = Path(request["output_dir"])
    if recover:
        result = json.loads((directory / "status.json").read_text())
        _recover_worker_result(part, config, directory, result)
    else:
        _run_one_part_in_process(part, config, directory, prepared=True)


def _launch_worker(directory, config, recover=False):
    command = [sys.executable, "-X", "faulthandler", str(Path(__file__).resolve()),
               "--recover-request" if recover else "--worker-request", str(directory / "worker_request.json")]
    env = os.environ.copy()
    paths = [str(Path(__file__).resolve().parent),
             str(Path(__file__).resolve().parents[1] / "3rdparty" / "MeshFEM" / "python")]
    paths.extend(str(Path(p or os.getcwd()).resolve()) for p in sys.path)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    env.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "inflatables-batch-matplotlib"))
    logfile = directory / ("evaluation_recovery.log" if recover else "worker.log")
    try:
        with logfile.open("x") as log:
            process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     timeout=config["execution"]["part_timeout_seconds"], check=False)
        return {"returncode": process.returncode, "signal": -process.returncode if process.returncode < 0 else None,
                "log_path": str(logfile), "isolation": "subprocess"}
    except subprocess.TimeoutExpired:
        return {"returncode": None, "timed_out": True, "log_path": str(logfile), "isolation": "subprocess"}
    except Exception:
        return {"returncode": None, "traceback": traceback.format_exc(),
                "log_path": str(logfile), "isolation": "subprocess"}


def _prepare_worker(part, config, directory):
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "worker_input.npz", vertices=part.vertices, faces=part.faces)
    write_json(directory / "worker_request.json", {"part_id": part.id, "config": config,
               "output_dir": str(directory), "input_info": part.input_info, "validation": part.validation})
    result = {"part_id": part.id, "output_dir": str(directory), "status": "running", "completed": False,
              "stage": "worker_start", "started_at": _now(), "stages": [], "metrics": None,
              "evaluation_valid": False, "convergence": {"status": "unknown"},
              "fabrication": {"status": "not_run"}, "target_area": None,
              "input_target_area": _area(part.vertices, part.faces), "surface_kind": "mid_surface",
              "unit": config["coordinates"]["distance_unit"]}
    write_json(directory / "status.json", result)
    return result


def run_one_part(part, config, output_dir, *, pipeline_runner=None):
    """Run native processing in a fresh process so a crash cannot kill Jupyter.

    Explicit injected test runners execute in-process. Interactive viewers
    require execution.isolate_parts=false; the default headless mode is isolated.
    """
    config = resolve_config(config)
    if pipeline_runner is not None or not config["execution"]["isolate_parts"]:
        return _run_one_part_in_process(part, config, output_dir, pipeline_runner=pipeline_runner)
    if config["pipeline"]["display"]:
        raise ValueError("Interactive display requires execution.isolate_parts=false; use saved preview for isolated runs")
    directory = Path(output_dir).resolve()
    result = _prepare_worker(part, config, directory)
    process = _launch_worker(directory, config)
    result = json.loads((directory / "status.json").read_text())
    result["execution"] = process
    if process["returncode"] != 0 or result.get("status") == "running":
        interrupted_stage = result.get("stage")
        result.update(status="failed", interrupted_stage=interrupted_stage,
                      exception={"type": "NativeProcessError", "message":
                        f"Part worker terminated at {interrupted_stage}: {process}",
                        "traceback": "See worker.log (faulthandler) and run.log"})
        write_json(directory / "status.json", result)
        if (directory / "final_surface.npz").is_file():
            recovery = _launch_worker(directory, config, recover=True)
            result = json.loads((directory / "status.json").read_text())
            result["evaluation_recovery_process"] = recovery
        # Recovery may merge the numerical checkpoint; never erase crash status.
        result["status"] = "failed"
        if interrupted_stage == "fabrication":
            result["fabrication"] = {"status": "failed", "message": "Native worker terminated during fabrication",
                                     "process": process}
    result["finished_at"] = _now()
    write_json(directory / "status.json", result)
    return result


def recover_saved_part(source_dir, output_root=None):
    """Copy and evaluate saved final geometry in a new run, leaving source intact."""
    source = Path(source_dir).expanduser().resolve()
    for name in ("final_surface.npz", "design_target.npz", "input_target.npz", "status.json"):
        if not (source / name).is_file():
            raise ValueError(f"Recovery requires saved {source / name}")
    config = resolve_config(json.loads((source.parent / "config.json").read_text()))
    old = json.loads((source / "status.json").read_text())
    info = json.loads((source / "input_info.json").read_text())
    info["recovered_from"] = str(source)
    with np.load(source / "input_target.npz", allow_pickle=False) as saved:
        part = Part(old["part_id"], saved["vertices"].copy(), saved["faces"].copy(), info, info.get("validation", {}))
    root = Path(output_root or config["output_root"]).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="recovery_", dir=root))
    write_json(run_dir / "config.json", config)
    directory = run_dir / "part_000"
    _prepare_worker(part, config, directory)
    for name in ("final_surface.npz", "design_target.npz", "input_target.npz", "parameterization.npz",
                 "sheet_opt.pkl.gz", "pipeline_result.json"):
        if (source / name).is_file():
            shutil.copy2(source / name, directory / name)
    write_json(directory / "input_info.json", info)
    old.update(output_dir=str(directory), recovered_from=str(source))
    write_json(directory / "status.json", old)
    process = _launch_worker(directory, config, recover=True)
    result = json.loads((directory / "status.json").read_text())
    result["evaluation_recovery_process"] = process
    if old.get("status") == "running":
        result["status"] = "interrupted"
        if old.get("stage") == "fabrication":
            result["fabrication"] = {"status": "failed", "message": "Source run stopped during fabrication; numerical arrays recovered"}
    write_json(directory / "status.json", result)
    return _write_summary(run_dir, config, [part], [result])


def _write_summary(run_dir, config, parts, results):
    # Include pending parts in coverage, never silently report a partial run as full.
    by_id = {r["part_id"]: r for r in results}
    all_results = [by_id.get(p.id, {"part_id": p.id, "status": "pending", "metrics": None,
                    "unit": config["coordinates"]["distance_unit"], "surface_kind": "mid_surface",
                    "target_area": None, "input_target_area": _area(p.vertices, p.faces)}) for p in parts]
    summary = {"schema_version": 1, "run_dir": str(run_dir), "updated_at": _now(),
               "part_count": len(parts), "finished_part_count": len(results),
               "results": all_results, "aggregate": aggregate_results(all_results)}
    write_json(run_dir / "summary.json", summary)
    fields = ["part_id", "status", "completed", "stage", "convergence", "evaluation_valid",
              "fabrication", "saved_state_verification", "unit", "forward_rms", "forward_p95", "forward_sample_max",
              "reverse_rms", "target_area", "output_dir", "error"]
    csv_path = run_dir / "summary.csv"
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=run_dir, prefix=".summary-", delete=False) as stream:
        tmp_path = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in all_results:
            m = result.get("metrics") or {}
            row = {key: result.get(key) for key in fields}
            row.update(convergence=result.get("convergence", {}).get("status", "unknown"),
                       fabrication=result.get("fabrication", {}).get("status", "not_run"),
                       saved_state_verification=result.get("diagnostics", {}).get("saved_state_verification", {}).get("status", "not_run"),
                       error=result.get("exception", {}).get("message"))
            for name in ("rms", "p95", "sample_max"):
                row["forward_" + name] = (m.get("forward") or {}).get(name)
            row["reverse_rms"] = (m.get("reverse") or {}).get("rms")
            writer.writerow(json_safe(row))
    os.replace(tmp_path, csv_path)
    return summary


def run_batch(config, *, parts=None, pipeline_runner=None):
    """Run parts sequentially in a fresh directory; default continues on failure."""
    config = resolve_config(config)
    parts = load_parts(config) if parts is None else list(parts)
    if not parts:
        raise ValueError("No nonempty parts selected")
    if len({p.id for p in parts}) != len(parts):
        raise ValueError("Part IDs must be unique")
    output_root = Path(config["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_"), dir=output_root))
    write_json(run_dir / "config.json", config)
    results = []
    from cut_configuration_saved_runs import snapshot_batch_inputs
    snapshot_batch_inputs(run_dir, config, parts, capture_environment=pipeline_runner is None)
    summary = _write_summary(run_dir, config, parts, results)
    for index, part in enumerate(parts):
        print(f"[{index + 1}/{len(parts)}] {part.id}: {run_dir / f'part_{index:03d}'}", flush=True)
        result = run_one_part(part, config, run_dir / f"part_{index:03d}", pipeline_runner=pipeline_runner)
        results.append(result)
        summary = _write_summary(run_dir, config, parts, results)
        if config["fail_fast"] and result["status"] == "failed":
            break
    return summary


def preview_result(result, *, interactive=False):
    """Build a MeshFEM viewer or a static Matplotlib figure from saved geometry."""
    with np.load(result["final_surface_path"], allow_pickle=False) as f:
        vertices, faces = f["vertices"], f["faces"]
    if interactive:
        from tri_mesh_viewer import RawMesh, TriMeshViewer
        from inverse_design_batch_visualization_viewer import _normals

        mesh = RawMesh(vertices, faces, normals=_normals(vertices, faces))
        return TriMeshViewer(mesh, width=800, height=600)

    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    ax.plot_trisurf(*vertices.T, triangles=faces, linewidth=0.1)
    ax.set_title(result["part_id"])
    ax.set_box_aspect(np.maximum(np.ptp(vertices, axis=0), 1e-12))
    return fig


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) == 2 and arguments[0] in ("--worker-request", "--recover-request"):
        _worker_entry(arguments[1], recover=arguments[0] == "--recover-request")
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="JSON configuration")
    parser.add_argument("--validate-only", action="store_true", help="inspect inputs without importing the native solver")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    parts = load_parts(config)
    if args.validate_only:
        print(json.dumps(json_safe([{"part_id": p.id, "validation": p.validation,
                                    "input_info": p.input_info} for p in parts]), ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if parts and all(p.validation["valid"] for p in parts) else 1
    summary = run_batch(config, parts=parts)
    print(f"Results: {summary['run_dir']}")
    return 0 if all(r.get("completed") and r.get("evaluation_valid") and r.get("fabrication", {}).get("status") != "failed"
                    and r.get("diagnostics", {}).get("saved_state_verification", {}).get("status") != "failed"
                    for r in summary["results"]) else 1


if __name__ == "__main__":
    sys.exit(main())

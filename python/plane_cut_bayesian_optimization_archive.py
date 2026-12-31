"""Read a copied BO run in place, without executing its recorded environment."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

from plane_cut_bayesian_optimization import RUN_ID, SCHEMA, _result_snapshot, _run_manifest, _run_path
from plane_cut_bayesian_optimization_state import StateError, ensure_inside, publish_directory, read_json, sha256


_BUNDLED_MESH = Path("portable_input/original.msh")


def _check_mesh(path, expected):
    if not path.is_file() or sha256(path) != expected:
        raise StateError(f"Original mesh is missing or differs from the run's SHA-256: {path}")
    return path


def bundle_original_mesh(run_dir):
    """Copy the frozen input beside the run, preserving all committed records."""
    run = _run_path(run_dir)
    info = _run_manifest(run)["inspection"]["input_manifest"]
    expected = info["mesh_sha256"]
    destination = ensure_inside(run, run / _BUNDLED_MESH)
    if destination.parent.exists():
        return _check_mesh(destination, expected)
    source = Path(info["original_mesh"])
    with tempfile.TemporaryDirectory(prefix=".portable_", dir=run) as temporary:
        staging = Path(temporary) / destination.parent.name
        staging.mkdir()
        with source.open("rb") as stream, (staging / destination.name).open("xb") as output:
            shutil.copyfileobj(stream, output)
            output.flush()
            os.fsync(output.fileno())
        _check_mesh(staging / destination.name, expected)
        publish_directory(staging, destination.parent)
    return destination


def _read_manifest(run):
    path = ensure_inside(run, run / "run_manifest.json")
    marker = read_json(ensure_inside(run, run / "RUN_COMMITTED"))
    if (marker.get("run_id") != run.name or not path.is_file()
            or marker.get("manifest_sha256") != sha256(path)):
        raise StateError(f"BO archive manifest disagrees with its commit: {run}")
    manifest = read_json(path)
    if manifest.get("schema_version") != SCHEMA or manifest.get("run_id") != run.name:
        raise StateError(f"BO archive manifest identifies a different run: {run}")
    root = Path(manifest["settings"]["output_root"])
    if not root.is_absolute() or ".." in root.parts:
        raise StateError("The BO archive is missing its recorded absolute output root.")
    return manifest, root / run.name


def _rebase(value, recorded, destination, source_mesh, local_mesh):
    if isinstance(value, dict):
        return {key: _rebase(item, recorded, destination, source_mesh, local_mesh)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_rebase(item, recorded, destination, source_mesh, local_mesh) for item in value]
    if isinstance(value, str):
        if value == source_mesh:
            return str(local_mesh)
        if value == str(recorded):
            return str(destination)
        if value.startswith(f"{recorded}/"):
            relative = Path(value).relative_to(recorded)
            return str(ensure_inside(destination, destination / relative))
    return value


def open_archive(run_dir, *, original_mesh=None):
    """Verify and rebase copied results in memory. The bo_ directory stays unchanged."""
    run = Path(run_dir).expanduser().absolute()
    if not RUN_ID.fullmatch(run.name) or not run.is_dir():
        raise StateError(f"Select the copied bo_ run directory: {run}")
    ensure_inside(run.parent, run)
    manifest, recorded = _read_manifest(run)
    info = manifest["inspection"]["input_manifest"]
    source_mesh = info["original_mesh"]
    local_mesh = ensure_inside(run, run / _BUNDLED_MESH)
    if original_mesh is not None:
        local_mesh = _check_mesh(Path(original_mesh).expanduser().resolve(), info["mesh_sha256"])
    elif local_mesh.exists():
        _check_mesh(local_mesh, info["mesh_sha256"])

    saved = _result_snapshot(run, manifest, strict_artifacts=False)
    info["original_mesh"] = str(local_mesh)
    return {**saved, "recorded_run_dir": recorded,
            **{key: _rebase(saved[key], recorded, run, source_mesh, local_mesh)
               for key in ("trials", "grid", "mh") if key in saved}}

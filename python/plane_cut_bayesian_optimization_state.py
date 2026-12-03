"""Filesystem and process isolation primitives for plane-cut BO."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile


REPOSITORY = Path(__file__).resolve().parents[1]
ROOT_MARKER = ".plane_cut_bo_root.json"


class StateError(RuntimeError):
    """State or provenance needs attention before evaluation can continue."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream, parse_constant=_invalid_constant)
    except (OSError, ValueError) as exc:
        raise StateError(f"Cannot read JSON {path}: {exc}") from exc


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def sha256(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_directory(staging, destination):
    if destination.exists() or destination.is_symlink():
        raise StateError(f"Directory already exists: {destination}")
    sync_dir(staging)
    staging.rename(destination)
    sync_dir(destination.parent)


def atomic_json(path, data, *, replace=False):
    path = Path(path)
    if path.is_symlink():
        raise StateError(f"Refusing to write through a symbolic link: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            # Publication fails if the immutable name has already been taken.
            os.link(temporary, path)
        sync_dir(path.parent)
    finally:
        if os.path.lexists(temporary):
            os.unlink(temporary)


def _absolute(path):
    path = Path(path).expanduser()
    if not path.is_absolute() or ".." in path.parts:
        raise StateError(f"Expected an absolute path without '..': {path}")
    for ancestor in [*reversed(path.parents), path]:
        if ancestor.is_symlink():
            raise StateError(f"Symbolic link in BO output path: {ancestor}")
    return path


def ensure_inside(root, path):
    root, path = _absolute(root), _absolute(path)
    if path == root or not path.is_relative_to(root):
        raise StateError(f"Path escapes BO output directory: {path}")
    return path


def validate_output_root(path, inputs=()):
    root = _absolute(path)
    if not root.parent.is_dir():
        raise StateError(f"BO output root needs an existing parent: {root.parent}")
    # Repository output belongs in a fresh directory next to experiments, or
    # directly under experiments. Source, demos, build and live result trees are protected.
    if root == REPOSITORY or REPOSITORY.is_relative_to(root):
        raise StateError(f"BO output root contains the repository: {root}")
    if root.is_relative_to(REPOSITORY):
        relative = root.relative_to(REPOSITORY)
        if (relative.parts[0].startswith(".") or
                (len(relative.parts) > 1 and
                 (relative.parts[0] != "experiments" or len(relative.parts) != 2))):
            raise StateError(f"Choose a dedicated output root under the repository or experiments: {root}")
    for ancestor in root.parents:
        if any((ancestor / name).exists() for name in (
                ROOT_MARKER, "run_manifest.json", "campaign_manifest.json", "experiment_manifest.json",
                "experiment_config.json", "grid_manifest.json", "COMMITTED")):
            raise StateError(f"BO output overlaps an existing run or artifact: {ancestor}")
    for item in inputs:
        item = Path(item).resolve()
        if item == root or item.is_relative_to(root):
            raise StateError(f"BO output contains an input: {item}")
    if root.exists():
        marker = ensure_inside(root, root / ROOT_MARKER)
        if not root.is_dir() or not marker.is_file():
            raise StateError(f"Existing directory has no BO root marker: {root}")
        if read_json(marker) != {"schema_version": 1, "root": str(root)}:
            raise StateError(f"BO root marker differs: {marker}")
    return root


def initialize_root(root):
    root = validate_output_root(root)
    if root.exists():
        return root
    try:
        root.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise StateError(f"BO output root was created concurrently: {root}") from exc
    atomic_json(root / ROOT_MARKER, {"schema_version": 1, "root": str(root)})
    sync_dir(root.parent)
    return root


@contextmanager
def writer_lock(root):
    """Kernel-owned exclusive lock. Child can inherit the open description."""
    lock_path = ensure_inside(root, root / ".writer.lock")
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise StateError(f"A BO writer is active in {root}") from exc
        sync_dir(root)
        yield descriptor
    finally:
        # Closing only this copy preserves the lock in an inheriting worker.
        os.close(descriptor)


def isolated_environment(runtime_dir, threads=1, *, native=False):
    directory = _absolute(runtime_dir)
    directory.mkdir(parents=True, exist_ok=True)
    env = {"PATH": os.defpath, "LC_ALL": "C", "GIT_OPTIONAL_LOCKS": "0",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "PYTHONHASHSEED": "0",
           "MPLBACKEND": "Agg", "JUPYTER_PLATFORM_DIRS": "1", "WANDB_MODE": "disabled"}
    private_dirs = {
        "HOME": "home", "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config",
        "XDG_DATA_HOME": "data", "XDG_STATE_HOME": "state", "MPLCONFIGDIR": "matplotlib",
        "TMPDIR": "tmp", "TEMP": "tmp", "TMP": "tmp", "TORCH_HOME": "torch",
        "TORCH_EXTENSIONS_DIR": "torch_extensions", "NUMBA_CACHE_DIR": "numba",
        "IPYTHONDIR": "ipython", "JUPYTER_CONFIG_DIR": "jupyter_config",
        "JUPYTER_DATA_DIR": "jupyter_data", "JUPYTER_RUNTIME_DIR": "jupyter_runtime",
    }
    for key, relative in private_dirs.items():
        target = ensure_inside(directory, directory / relative)
        target.mkdir(mode=0o700, exist_ok=True)
        env[key] = str(target)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "MESHFEM_NUM_THREADS"):
        env[key] = str(threads)
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    if native:
        env["PYTHONPATH"] = os.pathsep.join(str(REPOSITORY / name) for name in
                                           ("python", "3rdparty/MeshFEM/python"))
    return env

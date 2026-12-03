"""Content fingerprints, immutable artifacts, locks and isolated subprocesses.

This module imports no solver, mesh binding, plotting package or widget. Cache
sources are explicit campaign indexes; neither filenames nor timestamps prove a
cache hit. Every committed artifact is read and validated before reuse.
"""
from __future__ import annotations

from contextlib import nullcontext
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from zipfile import BadZipFile

import numpy as np

SCHEMA_VERSION = 1
FINGERPRINT_VERSION = "cut_configuration_content_v1"
ENVIRONMENT_ALLOWLIST = ("MESHFEM_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                         "PYTHONPATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "LD_LIBRARY_PATH")
_NONNUMERICAL_TOPLEVEL = {"parts", "metadata_path", "original_mesh", "output_root", "_base_dir",
                         "evaluation", "fabrication"}
_NONNUMERICAL_PIPELINE = {"display", "verify_saved_state", "reload_timeout_seconds"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_safe(value, reasons=None, path="$"):
    """Convert arrays/paths and replace nonfinite report values with JSON null."""
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist(), reasons, path)
    if isinstance(value, np.generic):
        return json_safe(value.item(), reasons, path)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v, reasons, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v, reasons, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, float) and not math.isfinite(value):
        if reasons is not None:
            reasons.append({"path": path, "reason": "nonfinite numeric value replaced by null"})
        return None
    return value


def canonical_json(value):
    """Stable CPython JSON serialization, UTF-8, sorted keys and finite values."""
    reasons = []
    safe = json_safe(value, reasons)
    if reasons:
        raise ValueError("Nonfinite numbers cannot form a computation fingerprint")
    return json.dumps(safe, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def fingerprint(value, *, domain=None):
    payload = {"version": FINGERPRINT_VERSION, "domain": domain, "value": value}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(*arrays):
    """Hash array shape, dtype incl byte order, and exact C-order contents."""
    digest = hashlib.sha256(FINGERPRINT_VERSION.encode("ascii"))
    for value in arrays:
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ValueError("Object arrays are not valid geometry fingerprints")
        contiguous = np.ascontiguousarray(array)
        digest.update(canonical_json({"shape": list(array.shape), "dtype": array.dtype.str}).encode())
        digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def read_json(path):
    def invalid(token):
        raise ValueError(f"Nonstandard JSON number: {token}")
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream, parse_constant=invalid)


def atomic_write_json(path, value):
    """Atomically update mutable campaign progress, never an artifact marker."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".update-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(json_safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _exclusive_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(json_safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def numerical_profile(batch_config):
    """Resolved numerical conditions only; sampling/fabrication are separate layers.

    Unknown settings are retained. Only the documented path/output/evaluation/
    fabrication fields and proven post-processing pipeline flags are excluded.
    """
    result = {key: copy.deepcopy(value) for key, value in batch_config.items()
              if key not in _NONNUMERICAL_TOPLEVEL}
    if isinstance(result.get("pipeline"), dict):
        result["pipeline"] = {key: value for key, value in result["pipeline"].items()
                              if key not in _NONNUMERICAL_PIPELINE}
    return result


def _environment_identity(environment):
    return environment.get("identity", environment.get("fingerprint", environment)) if isinstance(environment, dict) else environment


def _provenance_identity(value):
    # Explicitly omit storage locations, retaining IDs/origins/content hashes.
    omitted = {"metadata_path", "path", "source_dir", "output_dir", "directory", "_base_dir"}
    if isinstance(value, dict):
        return {k: _provenance_identity(v) for k, v in value.items() if k not in omitted}
    if isinstance(value, (list, tuple)):
        return [_provenance_identity(v) for v in value]
    return value


def cut_fingerprint(input_manifest, candidate, cutter_info):
    return fingerprint({"mesh_sha256": input_manifest.get("mesh_sha256"),
                        "geometry_hash": input_manifest.get("geometry_hash"),
                        "canonical_plane": candidate.get("canonical_plane"),
                        "kind": candidate.get("kind", "plane"), "epsilon": candidate.get("epsilon"),
                        "cutter_sha256": cutter_info.get("sha256"),
                        "source_hashes": cutter_info.get("source_hashes", {}),
                        "metadata_schema_version": 1}, domain="cut")


def design_fingerprint(candidate_id, part_id, geometry_hash, provenance, transform,
                       batch_config, environment, quality_policy=None):
    return fingerprint({"candidate_id": candidate_id, "part_id": part_id,
                        "input_geometry_hash": geometry_hash, "provenance": _provenance_identity(provenance),
                        "common_transform": _provenance_identity(transform), "numerical_profile": numerical_profile(batch_config),
                        "environment": _environment_identity(environment), "quality_policy": quality_policy},
                       domain="design_part")


def evaluation_fingerprint(shape_hash, target_hash, evaluation_spec, unit, backend="auto"):
    root = Path(__file__).resolve().parents[1]
    code = root / "python/inverse_design_batch_metrics.py"
    native_geometry = {p.name: file_sha256(p) for p in (root / "3rdparty/MeshFEM/python").glob("field_sampler*.so")}
    return fingerprint({"shape_hash": shape_hash, "target_hash": target_hash,
                        "evaluation_spec": evaluation_spec, "unit": unit, "backend": backend,
                        "evaluation_code_sha256": file_sha256(code) if code.is_file() else None,
                        "native_geometry": native_geometry, "numpy_version": np.__version__}, domain="evaluation")


def comparison_fingerprint(payload):
    return fingerprint(payload, domain="comparison")


def _command_output(argv, cwd=None, timeout=10):
    try:
        result = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"returncode": None, "reason": str(error)}


def collect_environment(config, repository_root=None):
    """Record selected-interpreter metadata and relevant source/native content.

    Version probing uses importlib.metadata, never imports an optimization module.
    Native dependency identities are read from library headers where available;
    a source checkout's revision is never asserted to identify its binary build.
    """
    root = Path(repository_root or Path(__file__).resolve().parents[1]).resolve()
    selected_python = Path(config.get("python_executable", sys.executable)).expanduser().absolute()
    if not selected_python.is_file() or not os.access(selected_python, os.X_OK):
        raise ValueError(f"Computation Python is not executable: {selected_python}")
    packages = ("numpy", "scipy", "shapely", "matplotlib", "ipywidgets", "pythreejs", "jupyterlab")
    probe_code = """
import importlib.metadata as m, json, platform, sys
names=json.loads(sys.argv[1]); versions={}
for name in names:
    try: versions[name]=m.version(name)
    except m.PackageNotFoundError: versions[name]=None
print(json.dumps({'version':sys.version,'version_info':list(sys.version_info[:3]),
                 'implementation':platform.python_implementation(),'prefix':sys.prefix,
                 'platform':platform.platform(),'machine':platform.machine(),'packages':versions},allow_nan=False))
"""
    probe = _command_output([str(selected_python), "-c", probe_code, json.dumps(packages)], cwd=root, timeout=20)
    if probe.get("returncode") != 0:
        raise ValueError(f"Cannot inspect selected Python environment: {probe}")
    try:
        python_info = json.loads(probe["stdout"])
    except ValueError as error:
        raise ValueError("Selected Python did not return valid environment metadata") from error
    source_files = set()
    for pattern in ("*.hh", "*.cc", "python/inverse_design_batch*.py", "python/cut_configuration*.py",
                    "python/sheet_optimizer.py", "python/opt_config.py", "python/boundaries.py", "python/utils.py",
                    "python/wall_width_formulas.py", "python/sheet_meshing.py", "python/fabrication.py",
                    "python_bindings/*.cc", "mesh_plane_cut/src/*.cc", "mesh_plane_cut/include/**/*.hh",
                    "3rdparty/MeshFEM/src/lib/MeshFEM/*Newton*.hh",
                    "3rdparty/MeshFEM/src/lib/MeshFEM/*Newton*.cc",
                    "3rdparty/MeshFEM/src/python_bindings/newton_optimizer.cc"):
        source_files.update(p for p in root.glob(pattern) if p.is_file())
    source_hashes = {p.relative_to(root).as_posix(): file_sha256(p) for p in sorted(source_files)}
    native_files = set()
    for directory in (root / "python", root / "3rdparty/MeshFEM/python"):
        if directory.is_dir():
            for suffix in ("*.so", "*.dylib", "*.dll", "*.pyd"):
                native_files.update(p for p in directory.glob(suffix) if p.is_file())
    native_libraries = [{"path": str(p), "relative_path": p.relative_to(root).as_posix(),
                         "sha256": file_sha256(p), "bytes": p.stat().st_size,
                         "source_build_match": "not_verified"} for p in sorted(native_files)]
    linked_dependencies = {}
    if platform.system() == "Darwin":
        for library in native_libraries:
            if Path(library["path"]).name.split(".")[0] not in ("inflation", "mesh", "inflatables_parametrization", "py_newton_optimizer"):
                continue
            output = _command_output(["otool", "-L", library["path"]], timeout=10)
            for line in output.get("stdout", "").splitlines()[1:]:
                item = line.strip()
                location = item.split(" (", 1)[0]
                entry = {"load_command": item, "sha256": None}
                if location.startswith("/") and Path(location).is_file():
                    entry["sha256"] = file_sha256(location)
                linked_dependencies[location] = entry
    threads = config.get("execution", {}).get("threads")
    thread_settings = {name: (str(threads) if threads is not None and name in
                               ("MESHFEM_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
                               else os.environ.get(name)) for name in ENVIRONMENT_ALLOWLIST}
    identity = {"source_hashes": source_hashes,
                "native_libraries": {i["relative_path"]: i["sha256"] for i in native_libraries},
                "python": {"version": python_info["version"], "implementation": python_info["implementation"],
                           "executable_sha256": file_sha256(selected_python)},
                "packages": python_info["packages"], "platform": python_info["platform"],
                "machine": python_info["machine"], "thread_settings": thread_settings,
                "linked_dependencies": linked_dependencies}
    repository = {"root": str(root), "revision": _command_output(["git", "rev-parse", "HEAD"], cwd=root),
                  "dirty_status": _command_output(["git", "status", "--porcelain=v1", "--untracked-files=normal"], cwd=root),
                  "submodules": _command_output(["git", "submodule", "status", "--recursive"], cwd=root)}
    cutter = config.get("cutter", {}).get("executable")
    cutter_info = {"path": str(cutter) if cutter else None,
                   "sha256": file_sha256(cutter) if cutter and Path(cutter).is_file() else None,
                   "source_build_match": "not_verified"}
    return {"schema_version": SCHEMA_VERSION, "collected_at": utc_now(), "repository": repository,
            "python_executable": str(selected_python), "python": python_info,
            "source_hashes": source_hashes, "native_libraries": native_libraries,
            "linked_dependencies": linked_dependencies, "dependency_versions": python_info["packages"],
            "thread_settings": thread_settings, "cutter": cutter_info,
            "rng_control": {"evaluation": "explicit sampling seed", "design": "not controlled by evaluation.seed; no inherited-worker seeding is claimed"},
            "identity": identity, "fingerprint": fingerprint(identity, domain="environment")}


def _payload_path(directory, relative):
    relative = Path(relative)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError(f"Artifact paths must be relative descendants: {relative}")
    path = directory / relative
    if directory.resolve() not in path.resolve().parents:
        raise ValueError(f"Artifact path escapes its directory: {relative}")
    return path


def _validate_npz(path):
    with np.load(path, allow_pickle=False) as saved:
        for name in saved.files:
            value = saved[name]
            if value.dtype.hasobject:
                raise ValueError(f"Object array {name} is not allowed")
            if value.dtype.kind in "fciu" and not np.isfinite(value).all():
                raise ValueError(f"Nonfinite array {name}")
        if "vertices" in saved.files or "faces" in saved.files:
            if "vertices" not in saved.files or "faces" not in saved.files:
                raise ValueError("Both vertices and faces are required")
            vertices, faces = saved["vertices"], saved["faces"]
            if vertices.ndim != 2 or vertices.shape[1:] != (3,) or len(vertices) < 3:
                raise ValueError("Invalid vertex shape")
            if faces.ndim != 2 or faces.shape[1:] != (3,) or not len(faces) or faces.dtype.kind not in "iu":
                raise ValueError("Invalid integer triangle connectivity")
            if np.any(faces < 0) or np.any(faces >= len(vertices)):
                raise ValueError("Triangle index out of bounds")
            tri = vertices[faces]
            with np.errstate(over="ignore", invalid="ignore"):
                areas2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            if not np.isfinite(areas2).all() or np.any(areas2 <= 0):
                raise ValueError("Degenerate or unrepresentable triangle area")
            for key in ("upper_vertices", "lower_vertices"):
                if key in saved.files and saved[key].shape != vertices.shape:
                    raise ValueError(f"{key} shape differs from midpoint")
            if "upper_vertices" in saved.files and "lower_vertices" in saved.files:
                extent = max(float(np.ptp(vertices, axis=0).max()), 1.)
                if not np.allclose(vertices, (saved["upper_vertices"] + saved["lower_vertices"])/2,
                                   rtol=1e-10, atol=extent*1e-10):
                    raise ValueError("Paired membrane midpoint mismatch")


def commit_artifact(directory, *, layer, key, paths, metadata=None):
    """Commit immutable payloads; write COMMITTED.json only after validation."""
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise ValueError("Artifact directory must already exist")
    if not isinstance(layer, str) or not layer or not isinstance(key, str) or not key:
        raise ValueError("Artifact layer and key must be nonempty strings")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("Artifact metadata must be an object")
    if (directory / "COMMITTED.json").exists() or (directory / "artifact_manifest.json").exists():
        raise FileExistsError("Artifact was committed or its previous commit was interrupted; use a new directory")
    files = {}
    for relative in paths:
        path = _payload_path(directory, relative)
        if not path.is_file():
            raise ValueError(f"Missing artifact payload: {path}")
        if path.suffix == ".json":
            read_json(path)
        if path.suffix == ".npz":
            _validate_npz(path)
        files[Path(relative).as_posix()] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    if not files:
        raise ValueError("An artifact must contain at least one explicit payload")
    manifest = {"schema_version": SCHEMA_VERSION, "layer": layer, "key": key,
                "files": files, "metadata": json_safe(metadata or {}), "created_at": utc_now()}
    _exclusive_json(directory / "artifact_manifest.json", manifest)
    marker = {"schema_version": SCHEMA_VERSION, "layer": layer, "key": key,
              "manifest_sha256": file_sha256(directory / "artifact_manifest.json"), "committed_at": utc_now()}
    _exclusive_json(directory / "COMMITTED.json", marker)
    return manifest


def validate_artifact(directory, *, layer=None, key=None, validate_npz=True):
    directory = Path(directory).resolve()
    reasons, manifest = [], None
    try:
        marker = read_json(directory / "COMMITTED.json")
        manifest = read_json(directory / "artifact_manifest.json")
        if not isinstance(marker, dict) or not isinstance(manifest, dict):
            raise ValueError("Commit marker and manifest must be JSON objects")
        if marker.get("schema_version") != 1 or manifest.get("schema_version") != 1:
            raise ValueError("Unsupported artifact schema")
        if not isinstance(manifest.get("metadata", {}), dict):
            raise ValueError("Artifact metadata must be an object")
        if marker.get("manifest_sha256") != file_sha256(directory / "artifact_manifest.json"):
            raise ValueError("Artifact manifest hash mismatch")
        for name in ("layer", "key"):
            if marker.get(name) != manifest.get(name):
                raise ValueError(f"Commit marker {name} mismatch")
        if layer is not None and manifest.get("layer") != layer:
            raise ValueError("Artifact layer mismatch")
        if key is not None and manifest.get("key") != key:
            raise ValueError("Artifact dependency fingerprint mismatch")
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError("Artifact payload list is empty or invalid")
        for relative, expected in files.items():
            if not isinstance(expected, dict):
                raise ValueError(f"Invalid payload metadata: {relative}")
            path = _payload_path(directory, relative)
            if not path.is_file() or file_sha256(path) != expected.get("sha256"):
                raise ValueError(f"Payload missing or hash mismatch: {relative}")
            if path.stat().st_size != expected.get("bytes"):
                raise ValueError(f"Payload byte count mismatch: {relative}")
            if path.suffix == ".json":
                read_json(path)
            elif path.suffix == ".npz" and validate_npz:
                _validate_npz(path)
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as error:
        reasons.append(str(error))
    return {"valid": not reasons, "reasons": reasons, "directory": str(directory), "manifest": manifest}


def register_artifact(campaign_dir, artifact_directory, *, layer, key):
    campaign, artifact = Path(campaign_dir).resolve(), Path(artifact_directory).resolve()
    validation = validate_artifact(artifact, layer=layer, key=key)
    if not validation["valid"]:
        raise ValueError(f"Cannot register invalid artifact: {validation['reasons']}")
    try:
        relative = artifact.relative_to(campaign).as_posix()
    except ValueError as error:
        raise ValueError("Only artifacts within this campaign may be registered") from error
    path = campaign / "artifact_index.json"
    index = read_json(path) if path.is_file() else {"schema_version": 1, "artifacts": []}
    if not isinstance(index, dict) or index.get("schema_version") != 1 or not isinstance(index.get("artifacts"), list):
        raise ValueError("Invalid campaign artifact index")
    entry = {"layer": layer, "key": key, "path": relative,
             "manifest_sha256": file_sha256(artifact / "artifact_manifest.json")}
    if entry not in index["artifacts"]:
        index["artifacts"].append(entry)
        atomic_write_json(path, index)
    return entry


def find_artifacts(campaign_dirs, *, layer, key, diagnostics=None):
    """Look only at explicitly supplied campaign indexes; failed hits are kept out."""
    found = []
    for value in campaign_dirs:
        campaign = Path(value).expanduser().resolve()
        path = campaign / "artifact_index.json"
        if not path.is_file():
            continue
        try:
            index = read_json(path)
            if not isinstance(index, dict) or index.get("schema_version") != 1 or not isinstance(index.get("artifacts"), list):
                raise ValueError("Invalid artifact index")
            for entry in index["artifacts"]:
                if not isinstance(entry, dict):
                    raise ValueError("Invalid artifact index entry")
                if entry.get("layer") != layer or entry.get("key") != key:
                    continue
                directory = _payload_path(campaign, entry["path"])
                validation = validate_artifact(directory, layer=layer, key=key)
                if not validation["valid"]:
                    if diagnostics is not None:
                        diagnostics.append({"campaign": str(campaign), "path": str(directory), "reasons": validation["reasons"]})
                    continue
                if entry.get("manifest_sha256") != file_sha256(directory / "artifact_manifest.json"):
                    if diagnostics is not None:
                        diagnostics.append({"campaign": str(campaign), "path": str(directory), "reasons": ["Index manifest hash mismatch"]})
                    continue
                manifest = validation["manifest"]
                metadata = manifest.get("metadata") or {}
                if metadata.get("legacy_unverified") or metadata.get("verification") == "legacy_unverified":
                    continue
                found.append({"directory": str(directory), "source_campaign": str(campaign),
                              "layer": layer, "key": key, "manifest": manifest, "validation": validation})
        except (OSError, ValueError, TypeError, KeyError) as error:
            if diagnostics is not None:
                diagnostics.append({"campaign": str(campaign), "reasons": [str(error)]})
    return found


class CampaignLockError(RuntimeError):
    pass


def process_is_alive(pid):
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _process_start_token(pid):
    result = _command_output(["ps", "-p", str(pid), "-o", "lstart="], timeout=5)
    return result.get("stdout") or None


def release_stale_lock(campaign_dir):
    """Release only a same-host lock whose owner is provably no longer alive."""
    path = Path(campaign_dir) / "campaign.lock"
    lock = read_json(path)
    if not isinstance(lock, dict) or lock.get("hostname") != socket.gethostname():
        raise CampaignLockError("Lock owner host is unknown; explicit manual review is required")
    pid = lock.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        raise CampaignLockError("Invalid lock owner; never remove a lock based on age")
    if process_is_alive(pid):
        recorded = lock.get("process_start_token")
        current = _process_start_token(pid)
        if not recorded or not current or recorded == current:
            raise CampaignLockError(f"Campaign is still locked by live process {pid}")
    # Check it has not been replaced since reading its owner.
    current = read_json(path)
    if current != lock:
        raise CampaignLockError("Campaign lock changed while checking its owner")
    path.unlink()
    return lock


class CampaignLock:
    def __init__(self, campaign_dir, *, recover_stale=False):
        self.directory = Path(campaign_dir).resolve()
        self.path = self.directory / "campaign.lock"
        self.recover_stale = recover_stale
        self.owner = None

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        owner = {"schema_version": 1, "pid": os.getpid(), "hostname": socket.gethostname(),
                 "process_start_token": _process_start_token(os.getpid()), "token": uuid.uuid4().hex,
                 "created_at": utc_now()}
        try:
            _exclusive_json(self.path, owner)
        except FileExistsError:
            if not self.recover_stale:
                raise CampaignLockError(f"Campaign lock exists: {self.path}; verify its owner before resume")
            release_stale_lock(self.directory)
            _exclusive_json(self.path, owner)
        self.owner = owner
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if read_json(self.path).get("token") == self.owner["token"]:
                self.path.unlink()
        except FileNotFoundError:
            pass
        return False


class ProcessInterrupted(KeyboardInterrupt):
    def __init__(self, result):
        super().__init__("Isolated process interrupted; its process group was stopped")
        self.result = result


def _group_members(group):
    result = _command_output(["ps", "-axo", "pid=,pgid=,stat="], timeout=5)
    if result.get("returncode") != 0:
        return None
    members = []
    for line in result.get("stdout", "").splitlines():
        fields = line.split()
        if len(fields) >= 3:
            try:
                if int(fields[1]) == group and not fields[2].startswith("Z"):
                    members.append(int(fields[0]))
            except ValueError:
                pass
    return members


def _stop_group(process, grace=0.5):
    group = process.pid
    before = _group_members(group)
    try:
        os.killpg(group, signal.SIGTERM)
    except ProcessLookupError:
        return {"terminated_pids": before or [], "group_stopped": True}
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        members = _group_members(group)
        if members == []:
            break
        time.sleep(.02)
    else:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=2)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        members = _group_members(group)
        if members == []:
            return {"terminated_pids": before or [], "group_stopped": True}
        time.sleep(.02)
    return {"terminated_pids": before or [], "group_stopped": _group_members(group) == [],
            "remaining_pids": _group_members(group)}


def run_process(argv, *, cwd=None, env=None, log_path, timeout=None, stderr_path=None):
    """Run a fresh session, recording distinct signals/timeouts and cleaning its tree.

    Existing Batch part/reload workers inherit this process group. A timeout or
    keyboard interrupt therefore stops those children as well. Descendants that
    deliberately escape the session are not created by this adapter and are not
    promised to be discoverable by the operating system's process-group API.
    """
    if not isinstance(argv, (list, tuple)) or not argv or any(not isinstance(a, (str, Path)) for a in argv):
        raise ValueError("argv must be a nonempty sequence of strings or paths")
    if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be None or finite and positive")
    log_path = Path(log_path).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path = Path(stderr_path).resolve() if stderr_path is not None else None
    started = time.monotonic()
    result = {"schema_version": 1, "argv": [str(a) for a in argv],
              "cwd": str(Path(cwd).resolve()) if cwd is not None else str(Path.cwd()),
              "started_at": utc_now(), "returncode": None, "signal": None, "timed_out": False,
              "interrupted": False, "pid": None, "process_group": None,
              "log_path": str(log_path), "stdout_path": str(log_path),
              "stderr_path": str(stderr_path or log_path), "combined_output": stderr_path is None,
              "timeout_seconds": timeout, "environment": {k: (env or os.environ).get(k) for k in ENVIRONMENT_ALLOWLIST}}
    process = None
    interrupted = False
    try:
        with log_path.open("x", encoding="utf-8") as stdout:
            with stderr_path.open("x", encoding="utf-8") if stderr_path else nullcontext(subprocess.STDOUT) as stderr:
                process = subprocess.Popen([str(a) for a in argv], cwd=cwd, env=env,
                                           stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                           start_new_session=True, shell=False)
                result.update(pid=process.pid, process_group=process.pid)
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    result["timed_out"] = True
                    result["cleanup"] = _stop_group(process)
                except KeyboardInterrupt:
                    result["interrupted"] = interrupted = True
                    result["cleanup"] = _stop_group(process)
                result["returncode"] = process.returncode
                result["signal"] = -process.returncode if process.returncode is not None and process.returncode < 0 else None
                if "cleanup" not in result:
                    members = _group_members(process.pid)
                    if members:
                        result["cleanup"] = _stop_group(process)
                    else:
                        result["cleanup"] = {"group_stopped": members == [], "terminated_pids": []}
    except OSError as error:
        result["exception_type"] = type(error).__name__
        result["reason"] = str(error)
        if process is not None and process.poll() is None:
            result["cleanup"] = _stop_group(process)
    finally:
        result["finished_at"] = utc_now()
        result["elapsed_seconds"] = result["seconds"] = time.monotonic() - started
    result["execution"] = ("interrupted" if result["interrupted"] else "timeout" if result["timed_out"] else
                            "exception" if result.get("exception_type") else "native_crash" if result["signal"] else "returned")
    if interrupted:
        raise ProcessInterrupted(result)
    return result

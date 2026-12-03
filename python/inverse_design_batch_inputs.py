"""Dependency-light input preparation for :mod:`inverse_design_batch`.

Only NumPy and the standard library are required. ``vertices`` and ``faces`` in
``Part`` describe the common-coordinate input target, before subdivision. MSH
node/element IDs, JSON local indices, and the new component indices are separate
namespaces, recorded explicitly in ``input_info``.
"""

from dataclasses import dataclass, field
from pathlib import Path
import copy
import hashlib
import json
import math
import struct
import traceback

import numpy as np


class InputError(ValueError):
    """An input file, metadata record, or coordinate configuration is invalid."""


@dataclass
class Part:
    id: str
    vertices: np.ndarray
    faces: np.ndarray
    input_info: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)


@dataclass
class MSHMesh:
    vertices: np.ndarray
    faces: np.ndarray
    node_ids: np.ndarray
    element_ids: np.ndarray


def _path(value, base):
    p = Path(value).expanduser()
    return (p if p.is_absolute() else Path(base) / p).resolve()


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_msh22(path):
    """Read ASCII/binary MSH 2.2 triangles, preserving file IDs and row order.

    Additional sections and nontriangle elements are rejected. Arbitrary positive
    IDs are supported; cutter metadata still requires its documented 1..N IDs.
    """
    path = Path(path)
    with path.open("rb") as stream:
        file_size = path.stat().st_size
        line_number = 0

        def fail(message):
            raise InputError(f"{path}:{line_number}: {message}")

        def row():
            nonlocal line_number
            while True:
                raw = stream.readline()
                line_number += 1
                if not raw:
                    fail("unexpected end of MSH file")
                try:
                    text = raw.decode("utf-8").strip()
                except UnicodeDecodeError:
                    fail("invalid MSH text section")
                if text:
                    return text

        def expect(token):
            text = row()
            if text != token:
                fail(f"expected {token}, got {text!r}")

        def count():
            try:
                value = int(row())
            except ValueError:
                fail("invalid count")
            if value <= 0 or value > file_size - stream.tell():
                fail("mesh counts must be positive and fit the remaining file")
            return value

        def exact(size):
            if size < 0 or size > file_size - stream.tell():
                fail("truncated binary MSH data")
            data = stream.read(size)
            if len(data) != size:
                fail("truncated binary MSH data")
            return data

        def newline():
            char = stream.read(1)
            if char == b"\r":
                char = stream.read(1)
            if char != b"\n":
                fail("expected newline after binary MSH data")

        expect("$MeshFormat")
        header = row().split()
        if header not in (["2.2", "0", "8"], ["2.2", "1", "8"]):
            fail("only MSH 2.2 ASCII/binary with 8-byte coordinates is supported")
        binary = header[1] == "1"
        endian = "<"
        if binary:
            marker = exact(4)
            if marker == struct.pack(">i", 1):
                endian = ">"
            elif marker != struct.pack("<i", 1):
                fail("invalid binary MSH byte-order marker")
            newline()
        expect("$EndMeshFormat")
        expect("$Nodes")
        nv = count()
        vertices, node_ids, node_rows = [], [], {}
        for _ in range(nv):
            try:
                if binary:
                    values = struct.unpack(endian + "i3d", exact(28))
                    node, xyz = values[0], values[1:]
                else:
                    tokens = row().split()
                    if len(tokens) != 4:
                        raise ValueError("expected ID and three coordinates")
                    node, xyz = int(tokens[0]), [float(x) for x in tokens[1:]]
                if node <= 0 or node in node_rows:
                    raise ValueError("node IDs must be positive and unique")
                if not np.isfinite(xyz).all():
                    raise ValueError("nonfinite coordinates")
            except ValueError as exc:
                fail(str(exc))
            node_rows[node] = len(vertices)
            node_ids.append(node)
            vertices.append(xyz)
        if binary:
            newline()
        expect("$EndNodes")
        expect("$Elements")
        nf = count()
        faces, element_ids, seen = [], [], set()
        block_remaining = 0
        for i in range(nf):
            try:
                if binary:
                    if block_remaining == 0:
                        kind, block_remaining, ntags = struct.unpack(endian + "3i", exact(12))
                        if kind != 2 or not 0 < block_remaining <= nf - i or ntags < 0:
                            raise ValueError("invalid binary triangle element block")
                    eid = struct.unpack(endian + "i", exact(4))[0]
                    exact(4 * ntags)
                    references = struct.unpack(endian + "3i", exact(12))
                    block_remaining -= 1
                else:
                    values = [int(x) for x in row().split()]
                    if len(values) < 3:
                        raise ValueError("incomplete element")
                    eid, kind, ntags = values[:3]
                    if kind != 2 or ntags < 0 or len(values) != 6 + ntags:
                        raise ValueError("only type-2 triangles with valid tags are supported")
                    references = values[3 + ntags:]
                if eid <= 0 or eid in seen:
                    raise ValueError("element IDs must be positive and unique")
                face = [node_rows[x] for x in references]
            except (ValueError, KeyError) as exc:
                fail(f"invalid triangle: {exc}")
            seen.add(eid)
            element_ids.append(eid)
            faces.append(face)
        if binary:
            newline()
        expect("$EndElements")
        if stream.read().strip():
            fail("extra sections or trailing data are unsupported")
    return MSHMesh(np.asarray(vertices, dtype=float), np.asarray(faces, dtype=np.int64),
                   np.asarray(node_ids, dtype=np.int64), np.asarray(element_ids, dtype=np.int64))

def _topology(vertices, faces):
    """Return diagnostics and edge-connected face components, without mutation."""
    errors, warnings = [], []
    v, f = np.asarray(vertices), np.asarray(faces)
    result = {"valid": False, "errors": errors, "warnings": warnings,
              "vertex_count": len(v), "face_count": len(f), "area": None,
              "self_intersection_checked": False, "components": 0}
    if v.ndim != 2 or v.shape[1:] != (3,) or f.ndim != 2 or f.shape[1:] != (3,):
        errors.append("vertices and faces must have shape (N,3) and (M,3)")
        return result, []
    if not len(v) or not len(f):
        errors.append("empty triangle surface")
        return result, []
    if not np.issubdtype(f.dtype, np.integer):
        errors.append("triangle indices must be integers")
        return result, []
    if not np.isfinite(v).all():
        errors.append("nonfinite coordinates")
        return result, []
    if f.min() < 0 or f.max() >= len(v):
        errors.append("triangle references a missing vertex")
        return result, []
    edges, links = {}, [{} for _ in v]
    face_keys, degenerate = set(), []
    area = 0.0
    min_quality = 1.0
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for fi, tri in enumerate(f):
            a, b, c = map(int, tri)
            key = tuple(sorted((a, b, c)))
            if key in face_keys:
                errors.append(f"duplicate triangle at face {fi}")
            face_keys.add(key)
            if len(set(key)) != 3:
                degenerate.append(fi)
            ab, ac, bc = v[b] - v[a], v[c] - v[a], v[c] - v[b]
            scale = max(np.max(np.abs(ab)), np.max(np.abs(ac)), np.max(np.abs(bc)))
            if not np.isfinite(scale) or scale <= 0:
                degenerate.append(fi)
            else:
                ab, ac, bc = ab / scale, ac / scale, bc / scale
                cross = np.linalg.norm(np.cross(ab, ac))
                ell2 = max(ab @ ab, ac @ ac, bc @ bc)
                if not np.isfinite(cross) or cross <= 64 * np.finfo(float).eps * ell2:
                    degenerate.append(fi)
                triangle_area = (0.5 * cross * scale) * scale
                area += triangle_area
                min_quality = min(min_quality, float(cross / ell2))
            for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
                edges.setdefault(tuple(sorted((x, y))), []).append((fi, x, y))
                links[x].setdefault(y, set()).add(z)
                links[x].setdefault(z, set()).add(y)
    if degenerate:
        errors.append(f"numerically degenerate triangle(s): {sorted(set(degenerate))[:20]}")
    if not np.isfinite(area) or area <= 0:
        errors.append("total area is not a finite positive number; rescale input")
    else:
        result["area"] = float(area)
    result["min_twice_area_over_longest_edge_squared"] = float(min_quality)
    if min_quality < 1e-6:
        warnings.append("very slender triangles may destabilize parametrization")
    unused = sorted(set(range(len(v))) - set(map(int, f.flat)))
    if unused:
        errors.append(f"unreferenced vertices: {unused[:20]}")
    adjacent = [set() for _ in f]
    boundary = []
    nonmanifold, inconsistent = [], []
    for edge, incidence in edges.items():
        if len(incidence) == 1:
            boundary.append(edge)
        elif len(incidence) > 2:
            nonmanifold.append(edge)
        else:
            (i, a, b), (j, c, d) = incidence
            adjacent[i].add(j)
            adjacent[j].add(i)
            if (a, b) == (c, d):
                inconsistent.append(edge)
    if nonmanifold:
        errors.append(f"nonmanifold edges: {nonmanifold[:20]}")
    if inconsistent:
        errors.append(f"inconsistent face orientation across edges: {inconsistent[:20]}")
    pinched = []
    for i, link in enumerate(links):
        if not link:
            continue
        ends = sum(len(neighbors) == 1 for neighbors in link.values())
        visited, stack = set(), [next(iter(link))]
        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                stack.extend(link[node] - visited)
        if any(len(n) not in (1, 2) for n in link.values()) or ends not in (0, 2) or len(visited) != len(link):
            pinched.append(i)
    if pinched:
        errors.append(f"nonmanifold or vertex-only (pinched) connections at vertices: {pinched[:20]}")
    components, visited = [], set()
    for i in range(len(f)):
        if i in visited:
            continue
        component, stack = [], [i]
        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                component.append(node)
                stack.extend(adjacent[node] - visited)
        components.append(np.asarray(sorted(component), dtype=np.int64))
    boundary_graph = {}
    for a, b in boundary:
        boundary_graph.setdefault(a, set()).add(b)
        boundary_graph.setdefault(b, set()).add(a)
    if any(len(n) != 2 for n in boundary_graph.values()):
        errors.append("boundary edges do not form disjoint closed loops")
    boundary_loops, seen = 0, set()
    for node in boundary_graph:
        if node in seen:
            continue
        boundary_loops += 1
        stack = [node]
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(boundary_graph[current] - seen)
    if not boundary:
        errors.append("closed surface has no boundary for the existing LSCM parametrization")
    if boundary_loops > len(components):
        warnings.append("multiple boundary loops/holes: parametrization may fail or overlap; UV checks are required")
    chi = len(set(map(int, f.flat))) - len(edges) + len(f)
    result.update(components=len(components), boundary_edge_count=len(boundary),
                  boundary_loop_count=boundary_loops, euler_characteristic=chi,
                  manifold=not nonmanifold and not pinched,
                  orientation_consistent=not inconsistent, valid=not errors)
    warnings.append("full geometric self-intersection detection is not implemented")
    return result, components


def validate_part(part, config=None):
    """Validate a prepared target; return JSON-safe diagnostics, never normalize it."""
    result, _ = _topology(part.vertices, part.faces)
    return result


def compute_common_transform(config):
    """Compute x' = scale*x + translation once for an entire batch.

    ``coordinates.mode`` is ``input`` (identity), ``explicit`` (scale and
    translation), or ``prototype`` (the bbox rule in utils, computed from the
    explicitly configured unsplit ``original_mesh``). Unit strings are declared
    labels, never inferred from filenames or object dimensions.
    """
    coordinates = copy.deepcopy(config.get("coordinates", {}))
    mode = coordinates.get("mode", "input")
    input_unit = coordinates.get("input_unit", "unspecified")
    distance_unit = coordinates.get("distance_unit", input_unit)
    if not isinstance(input_unit, str) or not input_unit.strip() or not isinstance(distance_unit, str) or not distance_unit.strip():
        raise InputError("coordinates.input_unit and distance_unit must be nonempty strings")
    source = None
    if mode == "input":
        scale, translation = 1.0, np.zeros(3)
        if input_unit != distance_unit:
            raise InputError("identity coordinates require input_unit == distance_unit")
    elif mode == "explicit":
        if "scale" not in coordinates or "translation" not in coordinates:
            raise InputError("explicit coordinates require scale and translation")
        scale = float(coordinates["scale"])
        translation = np.asarray(coordinates["translation"], dtype=float)
    elif mode == "prototype":
        if not config.get("original_mesh"):
            raise InputError("prototype coordinates require explicit original_mesh; per-part normalization is forbidden")
        path = _path(config["original_mesh"], config.get("_base_dir", "."))
        original = read_msh22(path)
        low, high = original.vertices.min(axis=0), original.vertices.max(axis=0)
        extent = np.max(high - low)
        if not np.isfinite(extent) or extent <= 0:
            raise InputError("original mesh bounding box has no finite positive extent")
        object_scale = float(coordinates.get("object_scale", 240.0))
        scale = object_scale / extent
        shift = -(low + high) / 2
        if coordinates.get("place_atop_floor", False):
            shift[2] = -low[2]
        translation = scale * shift
        source = {"path": str(path), "sha256": _sha256(path), "object_scale": object_scale,
                  "place_atop_floor": bool(coordinates.get("place_atop_floor", False))}
    else:
        raise InputError(f"unsupported coordinates.mode: {mode!r}")
    if not np.isfinite(scale) or scale <= 0 or translation.shape != (3,) or not np.isfinite(translation).all():
        raise InputError("common transform needs finite scale > 0 and finite translation of length 3")
    return {"mode": mode, "scale": float(scale), "translation": translation.tolist(),
            "formula": "x_design_input = scale * x_file + translation", "input_unit": input_unit,
            "distance_unit": distance_unit, "normalization_source": source}


def _integer_array(value, name):
    if not isinstance(value, list) or any(type(x) is not int for x in value):
        raise InputError(f"metadata {name} must be an integer list")
    return np.asarray(value, dtype=np.int64)


def _metadata_provenance(path, mesh_path, mesh, side, original_path=None):
    """Check exact-cut or repaired metadata without guessing provenance."""
    metadata = json.loads(Path(path).read_text(encoding="utf-8"))
    schema = metadata.get("schema_version")
    if schema not in (1, 2) or metadata.get("index_base") != 0:
        raise InputError("unsupported cut metadata schema_version/index_base (expected 1/0 or 2/0)")
    repaired = schema == 2
    records = metadata.get("parts", [])
    if side is not None:
        candidates = [p for p in records if p.get("side") == side]
    else:
        candidates = [p for p in records if p.get("file") and
                      _path(p["file"], Path(path).parent) == Path(mesh_path)]
    if len(candidates) != 1:
        raise InputError("metadata part match must be unique; set metadata_side for relocated files")
    record = candidates[0]
    side = record["side"]
    if record.get("empty") or not record.get("file"):
        raise InputError("selected metadata part is empty")
    nv, nf = len(mesh.vertices), len(mesh.faces)
    if set(map(int, mesh.node_ids)) != set(range(1, nv + 1)) or set(map(int, mesh.element_ids)) != set(range(1, nf + 1)):
        raise InputError("cutter metadata requires unchanged MSH IDs 1..N; arbitrary renumbering cannot be verified")
    local_to_global = _integer_array(record.get("local_to_global"), "local_to_global")
    sources = _integer_array(record.get("source_face_index"), "source_face_index")
    if len(local_to_global) != nv or len(sources) != nf or len(set(map(int, local_to_global))) != nv:
        raise InputError("metadata local/global/source mapping counts are inconsistent")
    if np.any(sources < (-1 if repaired else 0)) or np.any(sources >= int(metadata["input"]["face_count"])):
        raise InputError("metadata source_face_index is outside original mesh face range")
    pool = {}
    for origin in metadata.get("vertices", []):
        gid = origin.get("global_vertex_id")
        if type(gid) is not int or gid in pool:
            raise InputError("metadata global vertex IDs must be unique integers")
        xyz = np.asarray(origin.get("position"), dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise InputError("metadata contains an invalid vertex position")
        pool[gid] = origin
    try:
        origins = [pool[int(local_to_global[node - 1])] for node in mesh.node_ids]
    except KeyError as exc:
        raise InputError("metadata references a missing global vertex") from exc
    expected = np.asarray([o["position"] for o in origins], dtype=float)
    # Cutter writes max_digits10 coordinates, so no geometric rematching is needed.
    if not np.array_equal(expected, mesh.vertices):
        raise InputError("metadata vertex coordinates do not match MSH IDs")
    local_faces = mesh.node_ids[mesh.faces] - 1
    if repaired:
        face_vertices = record.get("face_vertices")
        if not isinstance(face_vertices, list) or len(face_vertices) != nf:
            raise InputError("repaired metadata must record every triangle")
        recorded_faces = np.stack([_integer_array(face, "face_vertices") for face in face_vertices])
        if recorded_faces.shape != (nf, 3) or not np.array_equal(recorded_faces[mesh.element_ids - 1], local_faces):
            raise InputError("repaired metadata triangle connectivity does not match MSH IDs")
        other_side = {"positive": "negative", "negative": "positive"}.get(side)
        partners = [p for p in records if p.get("side") == other_side]
        if other_side is None or len(partners) != 1:
            raise InputError("repaired metadata must enumerate both cut sides")
        other_globals = _integer_array(partners[0].get("local_to_global"), "other side local_to_global")
    incidence = {}
    for tri in local_faces:
        for a, b in zip(tri, np.roll(tri, -1)):
            incidence.setdefault(tuple(sorted((int(a), int(b)))), []).append((int(a), int(b)))
    actual_boundary = {edge for edge, refs in incidence.items() if len(refs) == 1}
    recorded_boundary, cut_edges, original_edges = set(), [], []
    for boundary in metadata.get("cut_boundary", []):
        local = _integer_array(boundary.get(side + "_edge"), side + "_edge")
        if local.shape != (2,) or np.any(local < 0) or np.any(local >= nv):
            raise InputError("metadata cut boundary has an invalid local edge")
        glob = _integer_array(boundary.get("global_vertices"), "global_vertices")
        if sorted(map(int, local_to_global[local])) != sorted(map(int, glob)):
            raise InputError("metadata cut boundary local/global vertices disagree")
        edge = tuple(sorted(map(int, local)))
        if repaired:
            other = _integer_array(boundary.get(other_side + "_edge"), other_side + "_edge")
            if (other.shape != (2,) or np.any(other < 0) or np.any(other >= len(other_globals))
                    or not np.array_equal(local_to_global[local], other_globals[other[::-1]])
                    or incidence.get(edge) != [tuple(map(int, local))] or edge in recorded_boundary):
                raise InputError("repaired cut boundary edges must match in reverse orientation on both sides")
        recorded_boundary.add(edge)
        cut_edges.append(local.tolist())
    for boundary in metadata.get("original_boundary", []):
        if boundary.get("side") != side:
            continue
        local = _integer_array(boundary.get("local_edge"), "original_boundary.local_edge")
        if local.shape != (2,) or np.any(local < 0) or np.any(local >= nv):
            raise InputError("metadata original boundary has an invalid local edge")
        recorded_boundary.add(tuple(sorted(map(int, local))))
        original_edges.append(copy.deepcopy(boundary))
    if actual_boundary != recorded_boundary:
        raise InputError("metadata boundary connectivity does not match MSH triangles")
    diagnostic = metadata.get("diagnostics", {}).get(side, {})
    if diagnostic.get("face_count", nf) != nf:
        raise InputError("metadata diagnostic face count does not match MSH")
    if diagnostic.get("boundary_edge_count", len(actual_boundary)) != len(actual_boundary):
        raise InputError("metadata diagnostic boundary edge count does not match MSH")
    if "area" in diagnostic:
        # Use the cutter's scale-normalized cross product and a compensated sum.
        # The fixed tolerance does not trust a tolerance supplied by metadata.
        triangles = mesh.vertices[mesh.faces]
        ab, ac, bc = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], triangles[:, 2] - triangles[:, 1]
        scale = np.max(np.stack((np.abs(ab), np.abs(ac), np.abs(bc))), axis=(0, 2))
        with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
            cross = np.linalg.norm(np.cross(ab / scale[:, None], ac / scale[:, None]), axis=1)
            areas = (0.5 * cross * scale) * scale
        actual_area = math.fsum(map(float, areas))
        expected_area = float(diagnostic["area"])
        if not np.isfinite(actual_area) or not np.isfinite(expected_area) or expected_area <= 0 or not np.isclose(
                actual_area, expected_area, rtol=1e-10, atol=np.finfo(float).tiny):
            raise InputError("metadata diagnostic area does not match MSH")
    source_verified = False
    if original_path is not None:
        original = read_msh22(original_path)
        if set(map(int, original.node_ids)) != set(range(1, len(original.vertices) + 1)) or set(map(int, original.element_ids)) != set(range(1, len(original.faces) + 1)):
            raise InputError("original mesh IDs do not preserve the cutter's 1..N index contract")
        if len(original.vertices) != int(metadata["input"]["vertex_count"]) or len(original.faces) != int(metadata["input"]["face_count"]):
            raise InputError("original mesh counts disagree with cut metadata")
        ov = original.vertices[np.argsort(original.node_ids)]
        of = original.node_ids[original.faces[np.argsort(original.element_ids)]] - 1
        extent = float(np.max(np.ptp(ov, axis=0)))
        tolerance = 256 * np.finfo(float).eps * max(extent, float(np.max(np.abs(ov))), np.finfo(float).tiny)
        original_vertex_ids = set(range(len(ov)))
        for origin in origins:
            if origin.get("kind") == "OriginalVertex":
                oi = origin.get("original_vertex_index")
                if type(oi) is not int or oi not in original_vertex_ids:
                    raise InputError("metadata original_vertex_index is invalid")
                location = ov[oi]
            elif origin.get("kind") == "EdgeIntersection":
                edge = _integer_array(origin.get("original_edge"), "original_edge")
                t = float(origin.get("t"))
                if edge.shape != (2,) or any(int(x) not in original_vertex_ids for x in edge) or not np.isfinite(t) or not 0 <= t <= 1:
                    raise InputError("metadata edge intersection provenance is invalid")
                location = (1 - t) * ov[edge[0]] + t * ov[edge[1]]
            else:
                raise InputError("unknown metadata vertex origin kind")
            if not np.allclose(location, origin["position"], rtol=0, atol=tolerance):
                raise InputError("metadata origin does not reproduce its original-mesh position")
        for fi, face in enumerate(mesh.faces):
            source = int(sources[mesh.element_ids[fi] - 1])
            if source == -1:  # A changed triangle has no exact single source face.
                continue
            source_vertices = set(map(int, of[source]))
            for vertex in face:
                origin = origins[int(vertex)]
                origin_indices = ([origin["original_vertex_index"]] if origin["kind"] == "OriginalVertex"
                                  else origin["original_edge"])
                if not set(origin_indices).issubset(source_vertices):
                    raise InputError("triangle connectivity disagrees with recorded original source face")
            a, b, c = ov[of[source]]
            x, y, z = mesh.vertices[face]
            if np.dot(np.cross(b - a, c - a), np.cross(y - x, z - x)) <= 0:
                raise InputError("triangle orientation disagrees with recorded source face")
        source_verified = not np.any(sources == -1)
    if repaired:
        tracking = ("repaired_vertices_and_unchanged_faces_verified" if original_path is not None
                    else "repaired_recorded_without_original_mesh")
    else:
        tracking = "verified_against_original_mesh" if source_verified else "recorded_unverified_without_original_mesh"
    return {"available": True, "metadata_path": str(path), "metadata_sha256": _sha256(path),
            "schema_version": schema, "index_base": 0, "side": side,
            "verification": {"msh_id_contract": True, "vertex_coordinates": True,
                             "boundary_connectivity": True, "source_geometry": source_verified,
                             "interior_connectivity_recorded_in_schema": repaired},
            "source_tracking_status": tracking,
            "local_to_global": local_to_global[mesh.node_ids - 1].tolist(),
            "source_face_index": sources[mesh.element_ids - 1].tolist(),
            "vertex_origins": copy.deepcopy(origins), "cut_boundary_input_metadata_local_edges": cut_edges,
            "original_boundary_input_metadata_records": original_edges,
            "plane_contact_input_metadata_records": [copy.deepcopy(c) for c in metadata.get("plane_contact", [])
                if any(ref.get("side") == side for ref in c.get("output_references", []))]}


def _component_provenance(provenance, vertex_rows, face_rows, node_ids):
    p = copy.deepcopy(provenance)
    if not p.get("available"):
        return p
    p["local_to_global"] = [provenance["local_to_global"][i] for i in vertex_rows]
    p["source_face_index"] = [provenance["source_face_index"][i] for i in face_rows]
    p["vertex_origins"] = [copy.deepcopy(provenance["vertex_origins"][i]) for i in vertex_rows]
    local_map = {int(node_ids[row] - 1): i for i, row in enumerate(vertex_rows)}
    p["component_cut_boundary_edges"] = [[local_map[a], local_map[b]]
        for a, b in provenance["cut_boundary_input_metadata_local_edges"] if a in local_map and b in local_map]
    p["component_original_boundary"] = [dict(copy.deepcopy(record),
        component_edge=[local_map[i] for i in record["local_edge"]])
        for record in provenance["original_boundary_input_metadata_records"]
        if all(i in local_map for i in record["local_edge"])]
    contacts = []
    for record in provenance["plane_contact_input_metadata_records"]:
        references = [dict(copy.deepcopy(ref), component_vertices=[local_map[i] for i in ref["local_vertices"]])
            for ref in record.get("output_references", []) if ref.get("side") == p["side"]
            and all(i in local_map for i in ref.get("local_vertices", []))]
        if references:
            contacts.append(dict(copy.deepcopy(record), component_output_references=references))
    p["component_plane_contact"] = contacts
    return p


def load_parts(config):
    """Load selected MSHs and split valid disconnected surfaces in memory.

    Config accepts explicit ``parts=[{id, path, metadata_path?, metadata_side?}]``
    or ``metadata_path`` alone to select its nonempty, explicitly listed parts.
    A global ``metadata_path`` applies to explicit entries unless overridden.
    Paths are relative to ``_base_dir`` (cwd by default). Bad individual inputs
    become invalid Parts so a batch can record them and continue. Invalid shared
    configuration raises InputError before any batch computation begins.
    """
    base = config.get("_base_dir", ".")
    transform = compute_common_transform(config)
    entries = copy.deepcopy(config.get("parts"))
    global_metadata = config.get("metadata_path")
    if entries is None or (entries == [] and global_metadata):
        if not global_metadata:
            raise InputError("configure an explicit parts list or metadata_path")
        metadata_path = _path(global_metadata, base)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        entries = [{"id": p["side"], "path": str(_path(p["file"], metadata_path.parent)),
                    "metadata_path": str(metadata_path), "metadata_side": p["side"]}
                   for p in metadata.get("parts", []) if not p.get("empty") and p.get("file")]
    if not isinstance(entries, list) or not entries:
        raise InputError("parts must be a nonempty explicit list")
    if any(not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"].strip()
           or not entry.get("path") for entry in entries):
        raise InputError("each part requires a nonempty string id and path")
    ids = [entry["id"] for entry in entries]
    if len(set(ids)) != len(ids):
        raise InputError("part IDs must be unique")
    parts = []
    for entry in entries:
        info = {"input_id": entry["id"], "common_transform": copy.deepcopy(transform),
                "target_kind": "S_input_common_coordinates", "subdivision_applied": False}
        try:
            path = _path(entry["path"], base)
            info["path"] = str(path)
            info["sha256"] = _sha256(path)
            mesh = read_msh22(path)
            info.update(source_msh_node_ids=mesh.node_ids.tolist(), source_msh_element_ids=mesh.element_ids.tolist(),
                        input_vertex_count=len(mesh.vertices), input_face_count=len(mesh.faces))
            metadata_value = entry.get("metadata_path", global_metadata)
            if metadata_value:
                metadata_path = _path(metadata_value, base)
                original_path = _path(config["original_mesh"], base) if config.get("original_mesh") else None
                provenance = _metadata_provenance(metadata_path, path, mesh, entry.get("metadata_side"), original_path)
            else:
                provenance = {"available": False, "source_tracking_status": "unavailable",
                              "reason": "No cut metadata was configured; original region and cut-boundary tracking unavailable"}
            vertices = transform["scale"] * mesh.vertices + np.asarray(transform["translation"])
            validation, components = _topology(vertices, mesh.faces)
            info["input_validation"] = copy.deepcopy(validation)
            info["provenance"] = provenance
            info["input_local_index_namespace"] = ("cutter_metadata_local_index" if provenance.get("available")
                                                    else "MSH_reader_row_index")
            # Do not disguise pinched/nonmanifold inputs by separating their fans.
            if not validation["valid"]:
                info.update(component_index=None, component_count=len(components),
                            component_to_input_vertex_rows=list(range(len(vertices))),
                            component_to_input_face_rows=list(range(len(mesh.faces))),
                            component_to_input_local_vertex=((mesh.node_ids - 1).tolist() if provenance.get("available")
                                                             else list(range(len(vertices)))),
                            component_to_input_local_face=((mesh.element_ids - 1).tolist() if provenance.get("available")
                                                           else list(range(len(mesh.faces)))))
                parts.append(Part(entry["id"], vertices.copy(), mesh.faces.copy(), info, validation))
                continue
            for ci, face_rows in enumerate(components):
                vertex_rows = np.unique(mesh.faces[face_rows])
                reverse = np.full(len(vertices), -1, dtype=np.int64)
                reverse[vertex_rows] = np.arange(len(vertex_rows))
                component_info = copy.deepcopy(info)
                component_info.update(component_index=ci, component_count=len(components),
                    component_to_input_vertex_rows=vertex_rows.tolist(), component_to_input_face_rows=face_rows.tolist(),
                    component_to_input_local_vertex=((mesh.node_ids[vertex_rows] - 1).tolist() if provenance.get("available")
                                                     else vertex_rows.tolist()),
                    component_to_input_local_face=((mesh.element_ids[face_rows] - 1).tolist() if provenance.get("available")
                                                   else face_rows.tolist()),
                    component_msh_node_ids=mesh.node_ids[vertex_rows].tolist(),
                    component_msh_element_ids=mesh.element_ids[face_rows].tolist(),
                    provenance=_component_provenance(provenance, vertex_rows, face_rows, mesh.node_ids))
                identifier = entry["id"] if len(components) == 1 else f"{entry['id']}__component_{ci:03d}"
                part = Part(identifier, vertices[vertex_rows].copy(), reverse[mesh.faces[face_rows]], component_info)
                part.validation = validate_part(part, config)
                parts.append(part)
        except Exception as exc:
            info.update(input_error=str(exc), input_error_type=type(exc).__name__, traceback=traceback.format_exc())
            parts.append(Part(entry["id"], np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), info,
                              {"valid": False, "errors": [str(exc)], "warnings": [], "area": None,
                               "vertex_count": 0, "face_count": 0, "components": 0,
                               "self_intersection_checked": False}))
    output_ids = [part.id for part in parts]
    if len(set(output_ids)) != len(output_ids):
        raise InputError("component-generated IDs collide with configured part IDs; rename the configured parts")
    return parts

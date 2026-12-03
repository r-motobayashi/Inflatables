"""Deterministic one-plane catalog and existing-cutter preparation adapter.

This module never performs inverse design or restores optimizer state. Original
closed surfaces are accepted here; LSCM suitability is checked only after cutting.
The cutter owns clipping, triangulation and MSH output. Python checks its saved
contract and provenance before freezing the expected inverse-design parts.
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import shutil
import time
import traceback

import numpy as np


CATALOG_VERSION = "plane_catalog_binary64_v1"
AREA_RTOL = 1e-10


def _cache():
    import cut_configuration_cache
    return cut_configuration_cache


def _hash_file(path):
    return _cache().file_sha256(path)


def _write(path, data):
    _cache().atomic_write_json(path, data)


def _hash_arrays(*arrays):
    return _cache().array_hash(*arrays)


def _fingerprint(data):
    return _cache().fingerprint(data)


def _mesh(path):
    from inverse_design_batch_inputs import read_msh22
    return read_msh22(path)


def _areas(vertices, faces):
    if not len(faces):
        return np.empty(0, dtype=float)
    tri = np.asarray(vertices)[np.asarray(faces)]
    ab, ac, bc = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0], tri[:, 2]-tri[:, 1]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scales = np.max(np.stack((np.abs(ab), np.abs(ac), np.abs(bc))), axis=(0, 2))
        cross = np.linalg.norm(np.cross(ab/scales[:, None], ac/scales[:, None]), axis=1)
        longest2 = np.maximum.reduce((np.sum((ab/scales[:, None])**2, axis=1),
                                     np.sum((ac/scales[:, None])**2, axis=1),
                                     np.sum((bc/scales[:, None])**2, axis=1)))
        areas = (0.5*cross*scales)*scales
    if (not np.isfinite(areas).all() or np.any(areas <= 0)
            or np.any(cross <= 64*np.finfo(float).eps*longest2)):
        raise ValueError("Nonfinite or numerically degenerate triangle area")
    return areas


def _original_topology(vertices, faces):
    """Basic oriented manifold checks, allowing closed originals and unused nodes."""
    edges, links, unique = {}, [{} for _ in vertices], set()
    for fi, tri in enumerate(faces):
        a, b, c = map(int, tri)
        key = tuple(sorted((a, b, c)))
        if len(set(key)) != 3 or key in unique:
            raise ValueError(f"Original mesh repeated/duplicate triangle at face {fi}")
        unique.add(key)
        for x, y, z in ((a,b,c), (b,c,a), (c,a,b)):
            edges.setdefault(tuple(sorted((x,y))), []).append((x,y))
            links[x].setdefault(y,set()).add(z)
            links[x].setdefault(z,set()).add(y)
    for edge, refs in edges.items():
        if len(refs) > 2:
            raise ValueError(f"Original mesh nonmanifold edge {edge}")
        if len(refs) == 2 and refs[0] == refs[1]:
            raise ValueError(f"Original mesh inconsistent orientation at edge {edge}")
    for vi, link in enumerate(links):
        if not link:
            continue
        ends = sum(len(n) == 1 for n in link.values())
        if ends not in (0, 2) or any(len(n) not in (1, 2) for n in link.values()):
            raise ValueError(f"Original mesh nonmanifold vertex link {vi}")
        stack, visited = [next(iter(link))], set()
        while stack:
            v = stack.pop()
            if v not in visited:
                visited.add(v)
                stack.extend(link[v]-visited)
        if len(visited) != len(link):
            raise ValueError(f"Original mesh pinched vertex {vi}")
    return {"manifold": True, "orientation_consistent": True,
            "boundary_edge_count": sum(len(refs)==1 for refs in edges.values()),
            "self_intersection": "not_performed", "global_uv_overlap": "not_performed"}


def describe_input(config):
    """Describe the common original; only referenced vertices define A and L."""
    path = Path(config["original_mesh"]).expanduser().resolve()
    mesh = _mesh(path)
    if not np.array_equal(mesh.node_ids, np.arange(1,len(mesh.vertices)+1)) or not np.array_equal(mesh.element_ids, np.arange(1,len(mesh.faces)+1)):
        raise ValueError("Original MSH node/element IDs must be sequential in file order for the existing cutter")
    areas = _areas(mesh.vertices, mesh.faces)
    topology = _original_topology(mesh.vertices, mesh.faces)
    used = np.unique(mesh.faces)
    referenced = mesh.vertices[used]
    remapped = np.full(len(mesh.vertices), -1, dtype=np.int64)
    remapped[used] = np.arange(len(used))
    low, high = referenced.min(axis=0), referenced.max(axis=0)
    extent = high-low
    diagonal = float(np.linalg.norm(extent))
    area = math.fsum(map(float, areas))
    if not math.isfinite(diagonal) or diagonal <= 0 or not math.isfinite(area):
        raise ValueError("Original referenced bbox diagonal/area is not finite and positive")
    from inverse_design_batch_inputs import compute_common_transform
    batch = copy.deepcopy(config.get("batch_config", {}))
    batch["original_mesh"] = str(path)
    transform = compute_common_transform(batch)
    scale = transform["scale"]
    design_area, design_length = (area*scale)*scale, diagonal*scale
    if not math.isfinite(design_area) or not math.isfinite(design_length):
        raise ValueError("Common transform gives unrepresentable original area or diagonal")
    epsilon_config = config.get("cutter", {})
    epsilon = epsilon_config.get("epsilon")
    if epsilon is None:
        epsilon = float(epsilon_config.get("epsilon_relative_to_input_bbox_diagonal", 1e-9))*diagonal
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError("Resolved cutter epsilon must be finite and positive in input coordinates")
    return {"schema_version": 1, "original_mesh": str(path), "mesh_sha256": _hash_file(path),
            "geometry_hash": _hash_arrays(mesh.vertices, mesh.faces),
            "referenced_geometry_hash": _hash_arrays(referenced, remapped[mesh.faces]),
            "vertex_count": len(mesh.vertices), "face_count": len(mesh.faces),
            "referenced_vertex_count": len(used), "unused_vertex_count": len(mesh.vertices)-len(used),
            "bbox_min": low.tolist(), "bbox_max": high.tolist(), "bbox_center": (low+extent*.5).tolist(),
            "bbox_policy": "A and L use referenced vertices/faces; prototype normalization retains existing all-vertex bbox rule",
            "A_input": area, "A_design": design_area, "L_input": diagonal, "L_design": design_length,
            "input_unit": transform["input_unit"], "distance_unit": transform["distance_unit"],
            "common_transform": transform, "epsilon": float(epsilon), "validation": topology}


def _vector(value, name):
    original = np.asarray(value)
    if original.shape != (3,) or original.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain exactly three finite numbers")
    array = original.astype(float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain exactly three finite numbers")
    return array


def _unit_normal(value):
    vector = _vector(value, "normal")
    largest = float(np.max(np.abs(vector)))
    if largest == 0:
        raise ValueError("normal must be nonzero")
    scaled = vector/largest
    normal = scaled/np.linalg.norm(scaled)
    return normal


def _zero(value):
    return 0. if float(value) == 0 else float(value)


def _canonical(point, normal, center, length):
    unit = _unit_normal(normal)
    sign = 1 if unit[int(np.argmax(np.abs(unit)))] >= 0 else -1
    canonical = sign*unit
    offset = float(np.dot(canonical, _vector(point,"point")-center))
    if not math.isfinite(offset):
        raise ValueError("plane offset is not representable")
    normal_list = [_zero(x) for x in canonical]
    offset = _zero(offset)
    canonical_point = center+offset*np.asarray(normal_list)
    if not np.isfinite(canonical_point).all():
        raise ValueError("canonical plane point is not representable")
    form = {"normal": normal_list, "offset_over_L": _zero(offset/length),
            "float_serialization": "binary64.hex_negative_zero_normalized"}
    exact = {"normal": [float(x).hex() for x in normal_list], "offset_over_L": float(form["offset_over_L"]).hex()}
    return form, exact, canonical_point.tolist(), normal_list, sign, unit.tolist()


def build_candidate_catalog(config, input_manifest=None):
    """Return deterministic unique candidates; only exact canonical forms alias."""
    info = input_manifest or describe_input(config)
    original = _mesh(info["original_mesh"])
    used = original.vertices[np.unique(original.faces)]
    center, length = np.asarray(info["bbox_center"]), info["L_input"]
    sources = config.get("candidate_sources", {})
    specifications, labels = [], set()
    for item in sources.get("explicit", []):
        if not isinstance(item, dict) or set(item)-{"label","point","normal"}:
            raise ValueError("Explicit candidates accept only label, point, normal")
        specifications.append({**copy.deepcopy(item), "source": "explicit"})
    grid = sources.get("grid") or {}
    fractions = grid.get("position_fractions", [])
    for r in fractions:
        if isinstance(r,bool) or not isinstance(r,(int,float)) or not math.isfinite(r) or not 0 < r < 1:
            raise ValueError("Grid position fractions must satisfy 0 < r < 1")
    for ni, raw in enumerate(grid.get("normals", [])):
        n = _unit_normal(raw)
        projections = np.einsum("ij,j->i", used-center, n)
        minimum, maximum = float(projections.min()), float(projections.max())
        if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum == maximum:
            raise ValueError("Grid normal has no finite nonzero referenced-vertex extent")
        for ri, r in enumerate(fractions):
            h = (1-r)*minimum+r*maximum
            specifications.append({"label":f"grid_n{ni:03d}_r{ri:03d}", "point":(center+h*n).tolist(),
                                   "normal":list(raw), "source":"grid", "normal_index":ni,
                                   "fraction_index":ri, "position_fraction":r})
    catalog, aliases, diagnostics, seen = [], [], [], {}
    for specification in specifications:
        label = specification.get("label")
        if not isinstance(label,str) or not label.strip() or label in labels:
            raise ValueError("Every candidate label must be a distinct nonempty string")
        labels.add(label)
        form, exact, point, normal, sign, normalized_input = _canonical(
            specification.get("point"),specification.get("normal"),center,length)
        key = _fingerprint({"version":CATALOG_VERSION,"original_mesh_sha256":info["mesh_sha256"],"plane":exact})
        alias = {**copy.deepcopy(specification), "candidate_id":"cut_"+key[:20],
                 "input_point":list(specification["point"]), "input_normal":list(specification["normal"]),
                 "normalized_input_normal":normalized_input,
                 "positive_maps_to":"positive" if sign > 0 else "negative",
                 "negative_maps_to":"negative" if sign > 0 else "positive"}
        aliases.append(alias)
        if key in seen:
            alias["candidate_id"] = seen[key]["candidate_id"]
            seen[key]["aliases"].append(alias)
            continue
        short = "cut_"+key[:20]
        if any(c["candidate_id"]==short and c["full_hash"]!=key for c in catalog):
            short="cut_"+key
            alias["candidate_id"]=short
        candidate = {"schema_version":1,"candidate_id":short,"full_hash":key,"label":label,
                     "kind":"plane","source":specification["source"],"canonical_plane":form,
                     "canonical_plane_exact":exact,"plane":{"point":point,"normal":normal,"normalized_normal":normal,
                     "input_point":list(specification["point"]),"input_normal":list(specification["normal"])},
                     "point":point,"normal":normal,"epsilon":info["epsilon"],"aliases":[alias],
                     "position_fraction":specification.get("position_fraction"),
                     "normal_index":specification.get("normal_index")}
        for other in catalog:
            a=[*form["normal"],form["offset_over_L"]]
            b=[*other["canonical_plane"]["normal"],other["canonical_plane"]["offset_over_L"]]
            if np.allclose(a,b,rtol=0,atol=1e-12):
                diagnostics.append({"code":"near_duplicate_not_merged","candidate_ids":[other["candidate_id"],short]})
        catalog.append(candidate);seen[key]=candidate
    if sources.get("include_uncut_baseline",False):
        label="uncut_baseline"
        if label in labels:
            raise ValueError("Candidate label uncut_baseline is reserved when baseline is enabled")
        key=_fingerprint({"version":CATALOG_VERSION,"original_mesh_sha256":info["mesh_sha256"],"kind":"uncut"})
        catalog.append({"schema_version":1,"candidate_id":"uncut_"+key[:20],"full_hash":key,"label":label,
                        "kind":"uncut","plane":None,"canonical_plane":None,"aliases":[],"epsilon":info["epsilon"]})
    if not catalog:
        raise ValueError("Candidate catalog is empty")
    catalog.sort(key=lambda c:c["candidate_id"])
    for i,candidate in enumerate(catalog):candidate["catalog_index"]=i
    return {"schema_version":1,"version":CATALOG_VERSION,"candidates":catalog,"aliases":aliases,
            "diagnostics":diagnostics,"input_manifest":info,
            "unique_candidate_count":len(catalog),"specified_plane_count":len(specifications)}


def cutter_identity(config):
    executable=Path(config["cutter"]["executable"]).expanduser().resolve()
    if not executable.is_file() or not os.access(executable,os.X_OK):
        raise ValueError(f"Cutter executable is missing or not executable: {executable}")
    root=Path(__file__).resolve().parents[1]
    sources={str(p.relative_to(root)):_hash_file(p) for p in sorted((root/"mesh_plane_cut/src").glob("*.cc"))}
    header=root/"mesh_plane_cut/include/mesh_plane_cut/mesh_plane_cut.hh"
    if header.is_file():sources[str(header.relative_to(root))]=_hash_file(header)
    return {"executable":str(executable),"sha256":_hash_file(executable),"source_hashes":sources,
            "source_build_match":"not_verified","build_info":{"executable_size":executable.stat().st_size}}


def cut_fingerprint(candidate,config,input_manifest):
    exact_key = _cache().cut_fingerprint(input_manifest, candidate, cutter_identity(config))
    if _repair_enabled(candidate, config):
        paired = {"exact_cut_key": exact_key, "repair_boundary": True}
        method = config["cutter"].get("repair_method", "short-edge")
        if method != "short-edge":
            paired["repair_method"] = method
        return _cache().fingerprint(paired, domain="paired_cut")
    return exact_key


def _repair_enabled(candidate, config):
    return candidate.get("kind", "plane") == "plane" and config.get("cutter", {}).get("repair_boundary", False)


def run_cutter(candidate,config,output_dir,*,log_path,runner=None,repair_boundary=False):
    """Call the real CLI without shell expansion or precreating its output."""
    output=Path(output_dir).resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Cutter output directory must not exist: {output}")
    identity=cutter_identity(config)
    argv=[identity["executable"],"--input",str(Path(config["original_mesh"]).resolve()),
          "--point",*[repr(float(v)) for v in candidate["plane"]["point"]],
          "--normal",*[repr(float(v)) for v in candidate["plane"]["normal"]],
          "--output-dir",str(output),"--epsilon",repr(float(candidate["epsilon"]))]
    if not repair_boundary:
        argv.append("--no-repair")
    else:
        method = config["cutter"].get("repair_method", "short-edge")
        if method != "short-edge":
            argv.extend(["--repair-method", method])
    env=os.environ.copy()
    threads=config.get("execution",{}).get("threads")
    if threads is not None:
        env.update({name:str(threads) for name in ("MESHFEM_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS")})
    request={"schema_version":1,"argv":argv,"shell":False,"cwd":str(Path(__file__).resolve().parents[1]),
             "environment":{k:env[k] for k in ("MESHFEM_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS") if k in env},
             "timeout_seconds":config.get("cutter",{}).get("timeout_seconds"),"identity":identity}
    request_name = "repair_cutter_request.json" if repair_boundary else "cutter_request.json"
    _write(Path(log_path).parent/request_name,request)
    process=(runner or _cache().run_process)(argv,cwd=request["cwd"],env=env,log_path=log_path,
            timeout=request["timeout_seconds"])
    process["request"]=request
    return process


def _cross2(a,b):
    return float(a[0]*b[1]-a[1]*b[0])


def _overlap_area(first,second):
    """Convex triangle intersection area in source-face barycentric coordinates."""
    polygon=[np.array(p,copy=True) for p in first]
    for a,b in zip(second,np.roll(second,-1,axis=0)):
        clipped=[]
        if not polygon:break
        for x,y in zip(polygon,polygon[1:]+polygon[:1]):
            dx,dy=_cross2(b-a,x-a),_cross2(b-a,y-a)
            inside_x,inside_y=dx>=0,dy>=0
            if inside_x:clipped.append(x)
            if inside_x != inside_y:
                denominator=dx-dy
                if denominator:clipped.append(x+(dx/denominator)*(y-x))
        polygon=clipped
    if len(polygon)<3:return 0.
    return abs(math.fsum(_cross2(a,b) for a,b in zip(polygon,polygon[1:]+polygon[:1])))*.5


def validate_cut_output(candidate,config,input_manifest,cut_dir):
    """Check metadata/actual meshes, source-face partition, and shared cut edges."""
    directory=Path(cut_dir)
    metadata_path=directory/"cut_metadata.json"
    metadata=_cache().read_json(metadata_path)
    if metadata.get("schema_version")==2:
        raise ValueError("Cut comparison requires exact source-face coverage; generate the cut with --no-repair")
    if metadata.get("schema_version")!=1 or metadata.get("index_base")!=0:
        raise ValueError("Cutter metadata schema/index_base mismatch")
    original=_mesh(input_manifest["original_mesh"])
    meta_input=metadata.get("input",{})
    if meta_input.get("vertex_count")!=len(original.vertices) or meta_input.get("face_count")!=len(original.faces):
        raise ValueError("Metadata original mesh counts disagree")
    recorded_path=meta_input.get("file")
    if not isinstance(recorded_path,str):raise ValueError("Metadata original file is missing")
    if Path(recorded_path).is_file() and _hash_file(recorded_path)!=input_manifest["mesh_sha256"]:
        raise ValueError("Metadata original file bytes disagree with frozen input")
    plane=metadata.get("plane",{})
    p=np.asarray(candidate["plane"]["point"]);n=np.asarray(candidate["plane"]["normal"])
    if not np.array_equal(_vector(plane.get("point"),"metadata point"),p) or not np.array_equal(_vector(plane.get("normal"),"metadata normal"),n):
        raise ValueError("Metadata requested plane disagrees with frozen candidate")
    normal=_unit_normal(plane["normal"])
    if not np.allclose(_vector(plane.get("normalized_normal"),"normalized normal"),normal,rtol=1e-14,atol=1e-15):
        raise ValueError("Metadata normalized normal mismatch")
    if plane.get("epsilon")!=candidate["epsilon"] or not np.isclose(plane.get("L"),input_manifest["L_input"],rtol=1e-14,atol=0):
        raise ValueError("Metadata epsilon or input diagonal mismatch")
    records=metadata.get("parts")
    if not isinstance(records,list) or len(records)!=2 or {r.get("side") for r in records}!={"positive","negative"}:
        raise ValueError("Metadata must enumerate positive and negative sides exactly once")
    pool={v["global_vertex_id"]:v for v in metadata.get("vertices",[])}
    original_areas=_areas(original.vertices,original.faces)
    accumulated=np.zeros(len(original.faces));groups={};side_areas={};output_hashes={"cut_metadata.json":_hash_file(metadata_path)}
    nonempty=[]
    for record in records:
        side=record["side"];empty=record.get("empty")
        if type(empty) is not bool:raise ValueError("Metadata empty must be boolean")
        if empty:
            if record.get("file") is not None or record.get("local_to_global") or record.get("source_face_index"):
                raise ValueError("Empty side includes file or geometry mapping")
            side_areas[side]=0.;continue
        filename=record.get("file")
        if not isinstance(filename,str) or Path(filename).name!=filename or filename!=side+".msh":
            raise ValueError("Metadata part file must be its same-directory side.msh")
        path=directory/filename
        if not path.is_file():raise ValueError(f"Metadata nonempty side file missing: {filename}")
        mesh=_mesh(path);areas=_areas(mesh.vertices,mesh.faces);side_areas[side]=math.fsum(map(float,areas));nonempty.append(side)
        output_hashes[filename]=_hash_file(path)
        source=np.asarray(record.get("source_face_index"))
        ltg=np.asarray(record.get("local_to_global"))
        if source.dtype.kind not in "iu" or source.shape!=(len(mesh.faces),) or np.any(source<0) or np.any(source>=len(original.faces)):
            raise ValueError("Invalid source_face_index mapping")
        if ltg.dtype.kind not in "iu" or ltg.shape!=(len(mesh.vertices),):raise ValueError("Invalid local_to_global mapping")
        signed=np.einsum("ij,j->i", mesh.vertices-p, normal)
        if (side=="positive" and signed.min() < -candidate["epsilon"]*(1+1e-10)) or (side=="negative" and signed.max()>candidate["epsilon"]*(1+1e-10)):
            raise ValueError("Saved side crosses its allowed half-space")
        for row,face in enumerate(mesh.faces):
            sf=int(source[int(mesh.element_ids[row])-1]);accumulated[sf]+=areas[row]
            original_face=list(map(int,original.faces[sf]));bary=[]
            for vi in face:
                gid=int(ltg[int(mesh.node_ids[int(vi)])-1]);origin=pool.get(gid)
                if origin is None:raise ValueError("Missing global vertex provenance")
                b=np.zeros(3)
                if origin.get("kind")=="OriginalVertex":
                    b[original_face.index(origin["original_vertex_index"])]=1
                elif origin.get("kind")=="EdgeIntersection":
                    a,c=origin["original_edge"];t=origin["t"]
                    b[original_face.index(a)]+=1-t;b[original_face.index(c)]+=t
                else:raise ValueError("Unknown vertex origin kind")
                if np.any(b < -1e-12) or np.any(b > 1+1e-12):raise ValueError("Triangle leaves its source face")
                bary.append(b[1:])
            bary=np.asarray(bary)
            if _cross2(bary[1]-bary[0],bary[2]-bary[0])<=0:raise ValueError("Output orientation disagrees with source face")
            groups.setdefault(sf,[]).append(bary)
    relative=np.abs(accumulated-original_areas)/original_areas
    if np.any(relative>AREA_RTOL):raise ValueError("Per-source-face output area is not conserved")
    for sf,triangles in groups.items():
        for i,first in enumerate(triangles):
            for second in triangles[i+1:]:
                if _overlap_area(first,second)>.5*AREA_RTOL:
                    raise ValueError(f"Overlapping saved triangles within original face {sf}")
    seen=set();cut_length=0.
    for edge in metadata.get("cut_boundary",[]):
        ids=edge.get("global_vertices")
        if not isinstance(ids,list) or len(ids)!=2 or any(type(x) is not int or x not in pool for x in ids):
            raise ValueError("Invalid cut boundary global edge")
        key=tuple(sorted(ids))
        if key in seen:raise ValueError("Duplicate common cut-boundary edge")
        seen.add(key)
        cut_length+=float(np.linalg.norm(np.asarray(pool[ids[1]]["position"])-np.asarray(pool[ids[0]]["position"])))
    for key in ("half_space","per_source_area","source_orientation","boundary_correspondence","compact_indices"):
        if metadata.get("diagnostics",{}).get("validation",{}).get(key) is not True:
            raise ValueError(f"Cutter metadata missing successful validation record {key}")
    total=sum(side_areas.values());residual=abs(total-input_manifest["A_input"])/input_manifest["A_input"]
    if residual>AREA_RTOL:raise ValueError("Total cut area disagrees with frozen original")
    return {"metadata":metadata,"metadata_path":str(metadata_path.resolve()),"output_hashes":output_hashes,
            "side_areas_input":side_areas,"nonempty_sides":nonempty,"cut_boundary_edge_count":len(seen),
            "cut_length_input":cut_length,"cut_length_design":cut_length*input_manifest["common_transform"]["scale"],
            "coverage":{"verified":True,"relative_area_residual":residual,"max_source_face_relative_area_residual":float(relative.max()),
                        "per_source_face_area_checked":True,"source_face_nonoverlap_checked":True,
                        "provenance_verified":False,"A_input":input_manifest["A_input"],"A_parts_input":total,
                        "limitations":"Floating point geometric checks, no complete self-intersection test"}}


def _quality(part,original_area,scale,constraints):
    validation=part.validation;reasons=[]
    if not validation.get("valid"):
        reasons.append({"code":"invalid_part_geometry_or_topology","details":validation.get("errors",[])})
    if constraints.get("topology_policy","disk_required")=="disk_required" and (
            validation.get("boundary_loop_count")!=1 or validation.get("euler_characteristic")!=1 or validation.get("components")!=1):
        reasons.append({"code":"disk_topology_required","boundary_loops":validation.get("boundary_loop_count"),
                        "euler_characteristic":validation.get("euler_characteristic")})
    area_design=validation.get("area")
    area_input=(area_design/scale)/scale if area_design is not None else None
    ratio=area_input/original_area if area_input is not None else None
    if ratio is None or ratio<constraints.get("min_part_area_ratio",.01):
        reasons.append({"code":"part_area_ratio_below_limit","value":ratio,"limit":constraints.get("min_part_area_ratio",.01)})
    if constraints.get("max_faces_per_part") is not None and len(part.faces)>constraints["max_faces_per_part"]:
        reasons.append({"code":"part_face_budget_exceeded","value":len(part.faces),"limit":constraints["max_faces_per_part"]})
    quality={"minimum_angle_degrees":None,"minimum_edge_length_design":None,
             "minimum_twice_area_over_longest_edge_squared":validation.get("min_twice_area_over_longest_edge_squared")}
    if len(part.faces) and area_design:
        tri=part.vertices[part.faces]
        lengths=np.stack([np.linalg.norm(tri[:,(i+1)%3]-tri[:,i],axis=1) for i in range(3)],axis=1)
        quality["minimum_edge_length_design"]=float(lengths.min())
        angles=[]
        for i in range(3):
            a,b,c=lengths[:,i],lengths[:,(i+1)%3],lengths[:,(i+2)%3]
            cosine=np.clip((a*a+b*b-c*c)/(2*a*b),-1,1)
            angles.append(np.degrees(np.arccos(cosine)))
        quality["minimum_angle_degrees"]=float(np.min(angles))
        for key,actual in (("min_angle_degrees",quality["minimum_angle_degrees"]),
                           ("min_edge_length",quality["minimum_edge_length_design"]),
                           ("min_triangle_quality",quality["minimum_twice_area_over_longest_edge_squared"])):
            if constraints.get(key) is not None and (actual is None or actual<constraints[key]):
                reasons.append({"code":"mesh_quality_below_limit","measure":key,"value":actual,"limit":constraints[key]})
    return area_input,area_design,ratio,quality,reasons


def match_repaired_components(references, repaired_parts):
    """Match both cuts by retained global vertex IDs and unchanged coordinates."""
    owners = {}
    reference_by_id = {part.id: part for part in references}
    if len(reference_by_id) != len(references):
        raise ValueError("Duplicate exact-cut component IDs")
    for reference in references:
        provenance = reference.input_info.get("provenance", {})
        if not reference.validation["valid"] or not provenance.get("verification", {}).get("source_geometry"):
            raise ValueError("Reference cut failed geometry or original-region verification")
        for gid, position in zip(provenance["local_to_global"], reference.vertices, strict=True):
            key = (provenance["side"], gid)
            if key in owners:
                raise ValueError("Ambiguous vertex ownership in exact cut")
            owners[key] = (reference.id, position)

    reference_by_part = {}
    for part in repaired_parts:
        provenance = part.input_info.get("provenance", {})
        matches = set()
        for gid, position in zip(provenance.get("local_to_global", []), part.vertices, strict=True):
            owner = owners.get((provenance["side"], gid))
            if owner is None or not np.array_equal(position, owner[1]):
                raise ValueError("Repaired cut vertices do not match the exact cut")
            matches.add(owner[0])
        if len(matches) != 1 or part.id in reference_by_part:
            raise ValueError("Repaired component does not match exactly one original cut component")
        reference_by_part[part.id] = reference_by_id[matches.pop()]
    if len(reference_by_part) != len(references) or len({p.id for p in reference_by_part.values()}) != len(references):
        raise ValueError("Repaired and original cut components do not have a one-to-one correspondence")
    return reference_by_part


def _validate_repaired_cut(metadata_path, exact_cut, expected_method="short-edge"):
    metadata = _cache().read_json(metadata_path)
    exact_metadata = exact_cut["metadata"]
    diagnostics = metadata.get("diagnostics", {})
    repair = diagnostics.get("boundary_repair", {})
    if (metadata.get("index_base") != 0 or metadata.get("schema_version") not in (1, 2)
            or metadata.get("plane") != exact_metadata["plane"] or metadata.get("input") != exact_metadata["input"]):
        raise ValueError("Repaired cut metadata does not match the exact cut input and plane")
    if repair.get("enabled") is not True or repair.get("changed") is not (metadata["schema_version"] == 2):
        raise ValueError("Repaired cut has no consistent boundary repair record")
    if repair.get("method", "short-edge") != expected_method:
        raise ValueError(f"Repaired cut did not use the requested boundary repair method: {expected_method}")
    if not all(diagnostics.get("validation", {}).get(key) is True
               for key in ("half_space", "boundary_correspondence", "compact_indices")):
        raise ValueError("Repaired cut failed the cutter's half-space or shared-boundary checks")
    expected_sides = {part["side"]: part["empty"] for part in exact_metadata["parts"]}
    parts = metadata.get("parts", [])
    if len(parts) != len(expected_sides) or {part["side"]: part["empty"] for part in parts} != expected_sides:
        raise ValueError("Repaired and exact cuts do not preserve the same sides")
    for part in parts:
        expected_filename = None if part["empty"] else part["side"] + ".msh"
        if part.get("file") != expected_filename:
            raise ValueError("Repaired cut part file must be its same-directory side.msh")
        if (expected_filename and not repair["changed"]
                and _hash_file(metadata_path.parent / expected_filename) != exact_cut["output_hashes"][expected_filename]):
            raise ValueError("Repaired cut claims unchanged geometry but its mesh differs from the exact cut")
    return repair


def _copy_committed_cut(source, destination, manifest):
    """Recreate one cut directory from its committed payloads."""
    files = [Path(file).name for file in manifest["files"] if Path(file).parent == Path(destination.name)]
    if "cut_metadata.json" not in files:
        raise ValueError(f"Cut cache artifact has no committed metadata for {destination.name}")
    destination.mkdir()
    for name in files:
        shutil.copy2(source / destination.name / name, destination / name)


def _cutter_failed(process):
    return process.get("returncode") != 0 or process.get("timed_out") or process.get("interrupted")


def prepare_candidate(candidate,config,candidate_dir,input_manifest,*,cutter_runner=None,reuse_cut_artifact=None):
    """Cut/preflight into exclusive new artifacts, retaining every expected part."""
    started=time.monotonic();directory=Path(candidate_dir).resolve();directory.mkdir(parents=True,exist_ok=True)
    prep=directory/"preparation";prep.mkdir(exist_ok=False)
    manifest_path=prep/"parts_manifest.json"
    repair_enabled = _repair_enabled(candidate, config)
    repair = {"enabled": repair_enabled, "status": "skipped" if repair_enabled else "disabled"}
    result={"schema_version":1,"candidate_id":candidate["candidate_id"],"manifest_path":str(manifest_path),
            "candidate":copy.deepcopy(candidate),"expected_ids":[],"parts":[],"cut":{"status":"pending"},
            "precheck":{"status":"pending","reasons":[]},"coverage":{"verified":False},
            "common_transform":copy.deepcopy(input_manifest["common_transform"]),
            "original_mesh_sha256":input_manifest["mesh_sha256"],"reuse":{"cut":"computed"},
            "boundary_repair": repair}
    try:
        if _hash_file(config["original_mesh"])!=input_manifest["mesh_sha256"]:
            raise ValueError("Original mesh changed after input freeze")
        batch=copy.deepcopy(config["batch_config"])
        batch["original_mesh"]=input_manifest["original_mesh"]
        transform=input_manifest["common_transform"]
        batch["coordinates"]={"mode":"explicit","scale":transform["scale"],"translation":transform["translation"],
                              "input_unit":transform["input_unit"],"distance_unit":transform["distance_unit"]}
        if candidate["kind"]=="uncut":
            batch.update(parts=[{"id":"uncut","path":input_manifest["original_mesh"]}],metadata_path=None)
            result["cut"]={"status":"not_requested","reason":"explicit uncut baseline"}
            result["coverage"]={"verified":True,"A_input":input_manifest["A_input"],"A_parts_input":input_manifest["A_input"],
                                "relative_area_residual":0.,"provenance_verified":True,"baseline":True}
            result.update(cut_length_input=0.,cut_length_design=0.,side_areas_input={"uncut":input_manifest["A_input"]})
        else:
            attempt=directory/"cuts"/"attempt_000";attempt.mkdir(parents=True,exist_ok=False)
            cut_dir=attempt/"cut";key=cut_fingerprint(candidate,config,input_manifest)
            result["cut_key"]=key
            if reuse_cut_artifact is not None:
                source=Path(reuse_cut_artifact).resolve()
                check=_cache().validate_artifact(source,layer="cut",key=key)
                if not check.get("valid"):raise ValueError(f"Cut cache artifact failed validation: {check}")
                _copy_committed_cut(source, cut_dir, check["manifest"])
                (attempt/"cutter.log").write_text(f"Reused verified cut artifact from {source}\n")
                process={"returncode":None,"signal":None,"elapsed_seconds":0.,"reused":True}
                result["reuse"]={"cut":"reused","source":str(source)}
            else:
                try:
                    process=run_cutter(candidate,config,cut_dir,log_path=attempt/"cutter.log",runner=cutter_runner)
                except _cache().ProcessInterrupted as error:
                    result["cut"]={"status":"failed","process":error.result,"artifact_dir":str(attempt),
                                   "cut_directory":str(cut_dir),"key":key}
                    result["precheck"]={"status":"rejected","reasons":[{"code":"cutter_interrupted"}]}
                    _finish_preparation(result,manifest_path,started)
                    raise
            result["cut"]={"status":"pending","process":process,"artifact_dir":str(attempt),"cut_directory":str(cut_dir),"key":key}
            if not process.get("reused") and _cutter_failed(process):
                result["cut"]["status"]="failed"
                result["precheck"]={"status":"rejected","reasons":[{"code":"cutter_process_failed","process":process}]}
                return _finish_preparation(result,manifest_path,started)
            verified=validate_cut_output(candidate,config,input_manifest,cut_dir)
            result["cut"]["status"]="valid"
            result["cut_metadata_path"]=verified["metadata_path"]
            result["coverage"]=verified["coverage"]
            for key_name in ("cut_length_input","cut_length_design","side_areas_input","cut_boundary_edge_count","output_hashes"):
                result[key_name]=verified[key_name]
            constraints=config.get("constraints",{})
            ineffective=(constraints.get("require_both_sides",True) and len(verified["nonempty_sides"])!=2) or (
                         constraints.get("require_cut_boundary",True) and verified["cut_boundary_edge_count"]==0)
            if ineffective:
                result["cut"]["status"]="no_effective_split"
            batch.update(parts=[],metadata_path=verified["metadata_path"])
        from inverse_design_batch_inputs import load_parts
        reference_parts = parts = load_parts(batch)
        reference_by_part = {part.id: part for part in parts}
        if repair_enabled and result["cut"]["status"] == "valid":
            repaired_dir = attempt / "repaired_cut"
            repair.update(status="pending", cut_directory=str(repaired_dir))
            if reuse_cut_artifact is not None:
                _copy_committed_cut(source, repaired_dir, check["manifest"])
                repair["process"] = {"reused": True}
            else:
                try:
                    repair_process = run_cutter(candidate, config, repaired_dir, log_path=attempt / "repair_cutter.log",
                                                runner=cutter_runner, repair_boundary=True)
                except _cache().ProcessInterrupted as error:
                    repair.update(status="failed", process=error.result)
                    result["precheck"] = {"status": "rejected", "reasons": [{"code": "boundary_repair_interrupted"}]}
                    _finish_preparation(result, manifest_path, started)
                    raise
                repair["process"] = repair_process
                if _cutter_failed(repair_process):
                    repair["status"] = "failed"
                    result["precheck"] = {"status": "rejected",
                                          "reasons": [{"code": "boundary_repair_process_failed", "process": repair_process}]}
                    return _finish_preparation(result, manifest_path, started)
            solver_metadata = repaired_dir / "cut_metadata.json"
            diagnostics = _validate_repaired_cut(solver_metadata, verified, config["cutter"].get("repair_method", "short-edge"))
            parts = load_parts(dict(batch, metadata_path=str(solver_metadata)))
            reference_by_part = match_repaired_components(reference_parts, parts)
            if _hash_file(config["original_mesh"]) != input_manifest["mesh_sha256"]:
                raise ValueError("Original mesh changed during boundary repair")
            result.update(solver_cut_metadata_path=str(solver_metadata),
                          comparison_target_source="unrepaired_reference_cut")
            repair.update(status="applied" if diagnostics["changed"] else "unchanged", diagnostics=diagnostics)
        records=[];reasons=[];constraints=config.get("constraints",{})
        if len(parts)>constraints.get("max_parts",8):reasons.append({"code":"max_parts_exceeded","value":len(parts),"limit":constraints.get("max_parts",8)})
        if result["cut"]["status"]=="no_effective_split":reasons.append({"code":"no_effective_split"})
        part_dir=prep/"parts";part_dir.mkdir()
        for i,part in enumerate(parts):
            # Preserve normalization source for the campaign-wide transform while
            # avoiding prototype recomputation on each component.
            part.input_info["common_transform"]=copy.deepcopy(transform)
            ai,ad,ratio,quality,part_reasons=_quality(part,input_manifest["A_input"],transform["scale"],constraints)
            npz=part_dir/f"part_{i:03d}.npz";info=part_dir/f"part_{i:03d}.json"
            np.savez_compressed(npz,vertices=part.vertices,faces=part.faces)
            _write(info,{"schema_version":1,"part_id":part.id,"input_info":part.input_info,"validation":part.validation})
            provenance=part.input_info.get("provenance",{})
            record={"part_id":part.id,"area_input":ai,"area_design":ad,"area_ratio":ratio,
                    "geometry_hash":_hash_arrays(part.vertices,part.faces),"provenance_hash":_fingerprint(provenance),
                    "npz_path":str(npz),"input_info_path":str(info),
                    "npz_relative":str(npz.relative_to(prep)),"input_info_relative":str(info.relative_to(prep)),
                    "npz_sha256":_hash_file(npz),"input_info_sha256":_hash_file(info),
                    "validation":copy.deepcopy(part.validation),"side":provenance.get("side","uncut"),
                    "component_index":part.input_info.get("component_index"),"quality":quality,
                    "precheck":{"status":"rejected" if part_reasons else "accepted","reasons":part_reasons}}
            if result.get("comparison_target_source") == "unrepaired_reference_cut":
                reference = reference_by_part[part.id]
                reference_npz = part_dir / f"part_{i:03d}_reference.npz"
                np.savez_compressed(reference_npz, vertices=reference.vertices, faces=reference.faces)
                reference_area = reference.validation["area"]
                reference_area_input = reference_area / transform["scale"] / transform["scale"]
                record.update(solver_area_input=ai, solver_area_design=ad, solver_area_ratio=ratio,
                              area_input=reference_area_input, area_design=reference_area,
                              area_ratio=reference_area_input / input_manifest["A_input"],
                              reference_part_id=reference.id, reference_npz_path=str(reference_npz),
                              reference_npz_relative=str(reference_npz.relative_to(prep)),
                              reference_npz_sha256=_hash_file(reference_npz))
            records.append(record)
            reasons.extend(dict(r,part_id=part.id) for r in part_reasons)
        result["parts"]=records;result["expected_ids"]=[p.id for p in parts]
        result["part_count"]=len(parts)
        ratios=[r["area_ratio"] for r in records if r["area_ratio"] is not None]
        result["min_part_area_ratio"]=min(ratios) if ratios else None
        result["side_areas_design"]={k:(v*transform["scale"])*transform["scale"] for k,v in result.get("side_areas_input",{}).items()}
        actual=sum(r["area_input"] for r in records if r["area_input"] is not None)
        if len([r for r in records if r["area_input"] is not None])!=len(records) or not np.isclose(actual,input_manifest["A_input"],rtol=AREA_RTOL,atol=0):
            reasons.append({"code":"prepared_component_area_not_conserved","value":actual,"expected":input_manifest["A_input"]})
        verified_provenance= candidate["kind"]=="uncut" or all(p.input_info.get("provenance",{}).get("verification",{}).get("source_geometry") for p in reference_parts)
        result["coverage"]["provenance_verified"]=verified_provenance
        result["coverage"]["verified"]=bool(result["coverage"].get("verified") and verified_provenance and not any(r["code"]=="prepared_component_area_not_conserved" for r in reasons))
        if not verified_provenance:reasons.append({"code":"original_region_provenance_not_verified"})
        result["precheck"]={"status":"rejected" if reasons else "accepted","reasons":reasons,
                            "topology_policy":constraints.get("topology_policy","disk_required"),
                            "self_intersection":"not_performed","global_uv_overlap":"not_performed"}
        if candidate["kind"]!="uncut" and result["cut"]["status"]=="valid" and result["coverage"]["verified"]:
            cut_attempt=Path(result["cut"]["artifact_dir"])
            paths=[str(p.relative_to(cut_attempt)) for p in sorted((cut_attempt/"cut").iterdir()) if p.is_file()]
            if repair_enabled:
                paths.extend(str(p.relative_to(cut_attempt)) for p in sorted(repaired_dir.iterdir()) if p.is_file())
            _cache().commit_artifact(cut_attempt,layer="cut",key=result["cut_key"],paths=paths,
                                    metadata={"input_manifest":input_manifest,"candidate":candidate,
                                              "original_compute_seconds":result["cut"]["process"].get("elapsed_seconds"),
                                              "coverage":result["coverage"]})
    except Exception as error:
        if result["cut"]["status"]=="pending":result["cut"]["status"]="failed"
        code = "cut_or_precheck_exception"
        if repair["status"] == "pending":
            repair["status"] = "failed"
            code = "boundary_repair_validation_failed"
        result["precheck"]={"status":"rejected","reasons":[{"code":code,"type":type(error).__name__,
                              "message":str(error),"traceback":traceback.format_exc()}]}
    return _finish_preparation(result,manifest_path,started)


def _finish_preparation(result,path,started):
    result["preparation_seconds"]=time.monotonic()-started
    _write(path,result)
    return result


def load_prepared_parts(parts_manifest):
    """Recreate dependency-light Part objects from frozen NPZs, never a pickle."""
    from inverse_design_batch_inputs import Part
    if isinstance(parts_manifest,(str,Path)):
        path=Path(parts_manifest).expanduser().resolve();manifest=_cache().read_json(path);base=path.parent
    else:
        manifest=parts_manifest;base=Path(manifest["manifest_path"]).parent
    parts=[]
    for record in manifest["parts"]:
        npz=base/record["npz_relative"] if record.get("npz_relative") else Path(record["npz_path"])
        info=base/record["input_info_relative"] if record.get("input_info_relative") else Path(record["input_info_path"])
        if _hash_file(npz)!=record["npz_sha256"] or _hash_file(info)!=record["input_info_sha256"]:
            raise ValueError(f"Prepared part artifact hash mismatch: {record['part_id']}")
        reference_path = record.get("reference_npz_path")
        reference_relative = record.get("reference_npz_relative")
        reference_hash = record.get("reference_npz_sha256")
        if (manifest.get("comparison_target_source") == "unrepaired_reference_cut"
                or reference_path is not None or reference_relative is not None or reference_hash is not None):
            if not reference_hash or not (reference_relative or reference_path):
                raise ValueError(f"Prepared part is missing a paired reference target: {record['part_id']}")
            reference = base / reference_relative if reference_relative else Path(reference_path)
            if _hash_file(reference) != reference_hash:
                raise ValueError(f"Prepared reference target hash mismatch: {record['part_id']}")
        data=_cache().read_json(info)
        if data.get("part_id")!=record["part_id"]:raise ValueError("Prepared part ID mismatch")
        with np.load(npz,allow_pickle=False) as saved:
            vertices=saved["vertices"].copy();faces=saved["faces"].copy()
        if _hash_arrays(vertices,faces)!=record["geometry_hash"]:raise ValueError("Prepared part geometry hash mismatch")
        parts.append(Part(record["part_id"],vertices,faces,data["input_info"],data["validation"]))
    if [p.id for p in parts]!=manifest["expected_ids"]:raise ValueError("Prepared expected part IDs mismatch")
    return parts

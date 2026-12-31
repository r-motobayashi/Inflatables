"""Native-worker hooks for exact recursive reference cuts and campaign scoring."""

from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

import cut_configuration_batch as batch
import cut_configuration_cache as cache
import cut_configuration_candidates as cuts
import cut_configuration_comparison as comparison
from inverse_design_batch_inputs import _topology, load_parts, read_msh22
import plane_cut_bayesian_optimization_backend as backend
from plane_cut_bayesian_optimization_state import StateError, read_json, sha256

_DESCRIBE = cuts.describe_input
_PREPARE = batch.prepare_candidate
_COMPARE = comparison._compare_candidate
_CATALOG = cuts.build_candidate_catalog
_RUN_PROCESS = cache.run_process


def inspect_root(plan):
    config = batch.resolve_config(backend._candidate_config(plan, plan["campaign_config"]["output_root"]))
    inspected = backend._inspect_environment(plan, config)
    mesh = read_msh22(config["original_mesh"])
    topology, components = _topology(mesh.vertices, mesh.faces)
    errors = [error for error in topology["errors"]
              if error != "closed surface has no boundary for the existing LSCM parametrization"]
    if errors or len(components) != 1:
        raise ValueError(f"Expected one consistently oriented manifold surface: {errors or topology}")
    inspected["topology"] = topology
    inspected["disk"] = topology["valid"] and topology["boundary_loop_count"] == topology["euler_characteristic"] == 1
    return inspected


def _describe(config, *, recursive):
    result = _DESCRIBE(config)
    result["epsilon"] = recursive["epsilon"]
    return result


def _isolated_process(argv, *, cwd, log_path, **kwargs):
    # The existing launchers use absolute script/input paths.
    return _RUN_PROCESS(argv, cwd=Path(log_path).parent, log_path=log_path, **kwargs)


def _catalog(config, *args, **kwargs):
    # An explicit sentinel preserves the BO campaign request contract.
    baseline = {**config, "candidate_sources": {"include_uncut_baseline": True}}
    return _CATALOG(baseline, *args, **kwargs)


def _boundary_on_plane(mesh, plane, epsilon):
    vertices = mesh.vertices
    edges = mesh.faces[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = vertices[edges[counts == 1]]
    distances = (boundary - plane["point"]) @ np.asarray(plane["normal"])
    return boundary[np.all(np.abs(distances) <= epsilon, axis=1)]


def _covers_segments(segments, comparison_segments, epsilon):
    """Check coverage along each straight segment, allowing subdivision."""
    for start, end in segments:
        delta = end - start
        length = np.linalg.norm(delta)
        if length <= epsilon:
            continue
        tangent = delta / length
        displacement = comparison_segments - start
        t = displacement @ tangent
        residual = displacement - t[:, :, None] * tangent
        matching = t[np.all(np.linalg.norm(residual, axis=2) <= epsilon, axis=1)]
        reach = 0.
        for first, last in sorted(map(sorted, matching)):
            if first > reach + epsilon:
                break
            reach = max(reach, last)
        if reach < length - epsilon:
            return False
    return True


def _part_paths(metadata, side):
    path = Path(metadata).parent / (side + ".msh")
    return {"path": str(path), "sha256": sha256(path)}


def _reference_children(candidate, config, manifest, prepared, recursive, runner):
    reference = recursive["reference"]
    if sha256(reference["path"]) != reference["sha256"]:
        raise StateError("Inherited reference mesh changed")
    design_meta = prepared["cut_metadata_path"]
    solver_meta = prepared.get("solver_cut_metadata_path", design_meta)
    if reference["sha256"] == manifest["mesh_sha256"]:
        ref_meta = design_meta
        coverage = prepared["coverage"]
    else:
        directory = Path(prepared["manifest_path"]).parent / "reference_cut"
        ref_config = {**config, "original_mesh": reference["path"]}
        ref_manifest = _describe(ref_config, recursive=recursive)
        log = directory.parent / "reference_cutter.log"
        process = cuts.run_cutter(candidate, ref_config, directory, log_path=log, runner=runner)
        prepared["recursive_reference_process"] = process
        if cuts._cutter_failed(process):
            raise ValueError("Reference cutter failed")
        verified = cuts.validate_cut_output(candidate, ref_config, ref_manifest, directory)
        if set(verified["nonempty_sides"]) != {"positive", "negative"} or not verified["cut_boundary_edge_count"]:
            raise ValueError("Reference plane does not split both sides")
        ref_meta, coverage = verified["metadata_path"], verified["coverage"]

    transform = manifest["common_transform"]
    coordinates = {key: transform[key] for key in ("scale", "translation", "input_unit", "distance_unit")}
    ref_parts = load_parts({**config["batch_config"], "coordinates": {"mode": "explicit", **coordinates},
                            "parts": [], "original_mesh": reference["path"], "metadata_path": ref_meta})
    sides = {part.input_info["provenance"]["side"]: part for part in ref_parts}
    if len(ref_parts) != 2 or len(sides) != 2:
        raise ValueError("Expected one connected reference component on each side")
    if any(not part.input_info["provenance"]["verification"]["source_geometry"] for part in ref_parts):
        raise ValueError("Reference source-face provenance could not be verified")
    prepared["recursive_coverage"] = {**coverage, "provenance_verified": True,
                                      "parent": reference, "metadata": {"path": ref_meta, "sha256": sha256(ref_meta)}}
    epsilon = recursive["epsilon"]
    paths = {}
    for entry in prepared["parts"]:
        side = entry["side"]
        reference_part = sides[side]
        v = reference_part.validation
        if not v["valid"] or v["components"] != 1 or v["euler_characteristic"] != 1 or v["boundary_loop_count"] != 1:
            raise ValueError(f"Reference {side} is not a disk")
        if v["area"] < config["constraints"]["min_part_area_ratio"] * recursive["reference_area"]:
            raise ValueError(f"Reference {side} is below the minimum area ratio")

        design = read_msh22(_part_paths(solver_meta, side)["path"])
        exact = read_msh22(_part_paths(design_meta, side)["path"])
        target = read_msh22(_part_paths(ref_meta, side)["path"])
        signed = (target.vertices - candidate["plane"]["point"]) @ np.asarray(candidate["plane"]["normal"])
        interior = target.vertices[np.abs(signed) > epsilon]
        if not len(interior) or not np.any(cKDTree(design.vertices).query(interior)[0] <= epsilon):
            raise ValueError(f"Design and reference {side} lack a common vertex inside the half-space")

        ancestor_boundaries = []
        for ancestor in recursive["plane_path"]:
            plane = ancestor["plane"]
            old, new, ref = [_boundary_on_plane(mesh, plane, epsilon) for mesh in (exact, design, target)]
            changed = not (_covers_segments(old, new, epsilon) and _covers_segments(new, old, epsilon))
            ancestor_boundaries.append({"ancestor": ancestor["node_id"], "design_edges_before_repair": len(old),
                                        "design_edges": len(new), "reference_edges": len(ref),
                                        "repair_changed_boundary": changed})
        paths[side] = {"design": _part_paths(solver_meta, side), "reference": _part_paths(ref_meta, side),
                       "ancestor_boundaries": ancestor_boundaries, "topology": entry["validation"],
                       "reference_topology": v}

        if ref_meta != design_meta:
            npz = Path(entry["npz_path"]).with_name(f"{entry['part_id']}_recursive_reference.npz")
            np.savez_compressed(npz, vertices=reference_part.vertices, faces=reference_part.faces)
            for name in ("area_input", "area_design", "area_ratio"):
                entry.setdefault(f"solver_{name}", entry[name])
            area = v["area"]
            entry.update(area_design=area, area_input=area / transform["scale"] ** 2,
                         area_ratio=area / recursive["reference_area"], reference_part_id=reference_part.id,
                         reference_npz_path=str(npz), reference_npz_sha256=sha256(npz),
                         reference_npz_relative=str(npz.relative_to(Path(prepared["manifest_path"]).parent)))
            prepared["comparison_target_source"] = "unrepaired_reference_cut"
    prepared["recursive_children"] = paths


def _prepare(candidate, config, directory, manifest, *, recursive, **kwargs):
    runner = kwargs.pop("cutter_runner", None) or _isolated_process
    # A cut cache is local to the new candidate. Recursive reference geometry
    # and its proofs are frozen separately in the prepared parts manifest.
    prepared = _PREPARE(candidate, config, directory, manifest, cutter_runner=runner, **kwargs)
    if prepared["precheck"]["status"] != "accepted":
        return prepared
    if candidate["kind"] == "uncut":
        prepared["cut"]["status"] = "baseline"
        entry = prepared["parts"][0]
        info_path = Path(entry["input_info_path"])
        info = read_json(info_path)
        provenance = info["input_info"]["provenance"]
        provenance.update(side="uncut", source_tracking_status="verified_complete_uncut_input")
        cache.atomic_write_json(info_path, info)
        entry.update(input_info_sha256=sha256(info_path), provenance_hash=cache.fingerprint(provenance))
    else:
        try:
            if sorted(p["side"] for p in prepared["parts"]) != ["negative", "positive"]:
                raise ValueError("Expected exactly one design disk on each side")
            _reference_children(candidate, config, manifest, prepared, recursive, runner)
        except (OSError, ValueError, KeyError) as exc:
            prepared["precheck"]["status"] = "rejected"
            prepared["precheck"]["reasons"].append({"code": "recursive_reference_invalid", "message": str(exc)})
    cache.atomic_write_json(prepared["manifest_path"], prepared)
    return prepared


def _compare(candidate, campaign, config, manifest, environment, spec, output, *, recursive):
    # Preserve the campaign's solver-input identity and comparison signature.
    # Only the area used for coverage and the normalization length are changed.
    metric_context = {**manifest, "A_design": recursive["reference_area"], "L_design": recursive["diagonal"]}
    return _COMPARE(candidate, campaign, config, metric_context, environment, spec, output)


def native_worker(request_path):
    from recursive_plane_cut_single_search import baseline_prepared_status

    plan = read_json(request_path)["plan"]
    recursive = plan["recursive"]
    describe = partial(_describe, recursive=recursive)
    # Install adapters in this private stage process before invoking the
    # existing worker entry, which owns receipts, recovery and cache checks.
    with ExitStack() as stack:
        for module, name, function in (
            (cuts, "describe_input", describe), (batch, "describe_input", describe),
            (batch, "prepare_candidate", partial(_prepare, recursive=recursive)),
            (comparison, "_compare_candidate", partial(_compare, recursive=recursive)),
            (batch, "run_process", _isolated_process),
        ):
            stack.enter_context(patch.object(module, name, function))
        if recursive["baseline"]:
            import plane_cut_grid_search_export as fabrication

            for module in (cuts, batch):
                stack.enter_context(patch.object(module, "build_candidate_catalog", _catalog))
            stack.enter_context(patch.object(backend, "_prepared_status", baseline_prepared_status))
            stack.enter_context(patch.object(fabrication, "SIDES", ("uncut",)))
        return backend._worker_entry(request_path)


if __name__ == "__main__":
    if sys.argv[1] == "inspect":
        import json
        print(json.dumps(inspect_root(json.load(sys.stdin)), allow_nan=False))
    else:
        raise SystemExit(native_worker(Path(sys.argv[1])))

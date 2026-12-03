"""Prepare a standalone cut-part remeshing experiment without changing the cutter."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

import inverse_design_batch as batch
from inverse_design_batch_inputs import Part, read_msh22, validate_part


def mesh_edges(faces):
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)


def check_disk(vertices, faces):
    result = validate_part(Part("remesh", vertices, faces))
    if not result["valid"] or (result["components"], result["boundary_loop_count"],
                               result["euler_characteristic"]) != (1, 1, 1):
        raise ValueError(f"Expected one valid disk surface: {result['errors'] or result}")
    return result


def collapse_short_boundary_edges(vertices, faces, threshold):
    """Merge only short boundary edges, rejecting topology changes and face flips."""
    vertices = vertices.copy()
    collapsed = 0
    while True:
        edges, counts = mesh_edges(faces)
        boundary = edges[counts == 1]
        if len(boundary) <= 3:
            break
        lengths = np.linalg.norm(vertices[boundary[:, 0]] - vertices[boundary[:, 1]], axis=1)
        short = np.flatnonzero(lengths < threshold)
        for i in short[np.argsort(lengths[short])]:
            keep, remove = boundary[i]
            has_keep = (faces == keep).any(axis=1)
            has_remove = (faces == remove).any(axis=1)
            # A boundary contraction is valid only when the endpoints share
            # exactly the opposite vertex of the triangle on that edge.
            common = np.intersect1d(faces[has_keep], faces[has_remove])
            if len(common) != 3:
                continue
            affected = (has_keep | has_remove) & ~(has_keep & has_remove)
            new_faces = faces[~(has_keep & has_remove)].copy()
            new_faces[new_faces == remove] = keep
            new_vertices = vertices.copy()
            new_vertices[keep] = (vertices[keep] + vertices[remove]) / 2
            old_triangles = vertices[faces[affected]]
            new_indices = faces[affected].copy()
            new_indices[new_indices == remove] = keep
            new_triangles = new_vertices[new_indices]
            old_normals = np.cross(old_triangles[:, 1] - old_triangles[:, 0],
                                   old_triangles[:, 2] - old_triangles[:, 0])
            new_normals = np.cross(new_triangles[:, 1] - new_triangles[:, 0],
                                   new_triangles[:, 2] - new_triangles[:, 0])
            if np.any(np.sum(old_normals * new_normals, axis=1) <= 0):
                continue
            vertices, faces = new_vertices, new_faces
            collapsed += 1
            break
        else:
            break
    used, indices = np.unique(faces, return_inverse=True)
    vertices, faces = vertices[used], indices.reshape(faces.shape)
    check_disk(vertices, faces)
    return vertices, faces, collapsed


def quality(vertices, faces):
    edges, counts = mesh_edges(faces)
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    tri = vertices[faces]
    vectors = np.roll(tri, 1, axis=1) - tri
    other = np.roll(tri, -1, axis=1) - tri
    angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(vectors, other), axis=2),
                                   np.sum(vectors * other, axis=2))).min(axis=1)
    return {"vertices": len(vertices), "faces": len(faces),
            "shortest_boundary_edge": float(lengths[counts == 1].min()),
            "minimum_angle_deg": float(angles.min()),
            "face_minimum_angle_p01_deg": float(np.percentile(angles, 1))}


def remesh(vertices, faces, target_length, rings, iterations):
    try:
        import pymeshlab as ml
    except ImportError as exc:
        raise ValueError("Install PyMeshLab: uv --no-cache pip install --python .venv/bin/python pymeshlab==2025.7.post1") from exc

    vertices, faces, collapsed = collapse_short_boundary_edges(vertices, faces, 0.25 * target_length)
    edges, counts = mesh_edges(faces)
    front = np.zeros(len(vertices), dtype=bool)
    front[edges[counts == 1].ravel()] = True
    for _ in range(rings):
        selected = front[faces].any(axis=1)
        front[faces[selected].ravel()] = True
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=vertices, face_matrix=faces.astype(np.int32),
                       f_scalar_array=selected.astype(float)))
    ms.compute_selection_by_condition_per_face(condselect="fq > 0.5")
    ms.meshing_isotropic_explicit_remeshing(
        selectedonly=True, adaptive=False, iterations=iterations,
        targetlen=ml.PureValue(target_length), checksurfdist=True,
        maxsurfdist=ml.PureValue(0.25 * target_length), reprojectflag=True,
    )
    mesh = ms.current_mesh()
    vertices, faces = mesh.vertex_matrix(), mesh.face_matrix()
    check_disk(vertices, faces)
    return vertices, faces, collapsed


def write_msh(path, vertices, faces):
    with path.open("x", encoding="ascii") as stream:
        stream.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(vertices)}\n")
        for i, (x, y, z) in enumerate(vertices, start=1):
            stream.write(f"{i} {x:.17g} {y:.17g} {z:.17g}\n")
        stream.write(f"$EndNodes\n$Elements\n{len(faces)}\n")
        for i, (a, b, c) in enumerate(faces + 1, start=1):
            stream.write(f"{i} 2 0 {a} {b} {c}\n")
        stream.write("$EndElements\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--baseline-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory")
    parser.add_argument("--target-length", type=float, help="In input mesh units; default: median input edge length")
    parser.add_argument("--rings", type=int, default=2, help="Face layers from the cut boundary")
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if args.rings < 1 or args.iterations < 1:
        parser.error("--rings and --iterations must be positive")
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"Output directory already exists: {output}")
    config = batch.load_config(args.baseline_config)
    source = read_msh22(args.input)
    check_disk(source.vertices, source.faces)
    edges, _ = mesh_edges(source.faces)
    length = args.target_length
    if length is None:
        length = float(np.median(np.linalg.norm(source.vertices[edges[:, 0]] - source.vertices[edges[:, 1]], axis=1)))
    if not math.isfinite(length) or length <= 0:
        parser.error("--target-length must be finite and positive")

    vertices, faces, collapsed = remesh(source.vertices, source.faces, length, args.rings, args.iterations)
    report = {"input": str(args.input.resolve()), "target_length": length,
              "rings": args.rings, "iterations": args.iterations, "collapsed_boundary_edges": collapsed,
              "before": quality(source.vertices, source.faces), "after": quality(vertices, faces)}
    output.mkdir(parents=True, exist_ok=False)
    msh_path = output / "remeshed.msh"
    write_msh(msh_path, vertices, faces)
    config.update(parts=[{"id": "negative_remeshed", "path": str(msh_path)}],
                  metadata_path=None, output_root=str(output / "batch_results"))
    batch.write_json(output / "config.json", config)
    batch.write_json(output / "mesh_quality.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

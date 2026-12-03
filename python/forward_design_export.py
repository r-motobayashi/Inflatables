"""Export a flat optimized sheet as ForwardDesign curves and region seeds."""
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize
from shapely.strtree import STRtree


def design_arrays(vertices, triangles, wall_triangles, fused_vertices):
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=int)
    walls = np.asarray(wall_triangles, dtype=bool)
    fused = np.asarray(fused_vertices, dtype=bool)
    if vertices.ndim != 2 or vertices.shape[1] not in (2, 3):
        raise ValueError("Expected planar Nx2 or Nx3 vertices.")
    if not np.isfinite(vertices).all() or len(vertices) == 0:
        raise ValueError("Vertices must be nonempty and finite.")
    if vertices.shape[1] == 3 and not np.allclose(vertices[:, 2], vertices[0, 2]):
        raise ValueError("Export the flat design mesh, not the inflated surface.")
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) == 0
            or triangles.min() < 0 or triangles.max() >= len(vertices)):
        raise ValueError("Expected valid triangle indices.")
    if walls.shape != (len(triangles),) or fused.shape != (len(vertices),):
        raise ValueError("Wall and fused flags must match the mesh.")
    xy = vertices[:, :2]
    polygons = [Polygon(xy[t]) for t in triangles]
    if any(not p.is_valid or p.area <= 0 for p in polygons):
        raise ValueError("Degenerate or invalid design triangle.")

    incident = {}
    for ti, tri in enumerate(triangles):
        for a, b in zip(tri, np.roll(tri, -1)):
            incident.setdefault(tuple(sorted((int(a), int(b)))), []).append(ti)
    edges, boundary = [], []
    neighbors = [[] for _ in triangles]
    for edge, faces in incident.items():
        if len(faces) > 2:
            raise ValueError("Non-manifold design edge.")
        if len(faces) == 1:
            boundary.append(LineString(xy[list(edge)]))
            edges.append(edge)
            continue
        a, b = faces
        if walls[a] and walls[b]:
            neighbors[a].append(b)
            neighbors[b].append(a)
        # Preserve zero-width seams between air triangles as well as wall borders.
        if walls[a] != walls[b] or (not walls[a] and fused[list(edge)].all()):
            edges.append(edge)

    seeds, visited = [], set()
    for ti in np.flatnonzero(walls):
        if ti in visited:
            continue
        pending, component = [ti], []
        visited.add(ti)
        while pending:
            current = pending.pop()
            component.append(current)
            for other in neighbors[current]:
                if other not in visited:
                    visited.add(other)
                    pending.append(other)
        # A triangle centroid is strictly inside its component, even for concave walls.
        largest = max(component, key=lambda i: polygons[i].area)
        seeds.append(xy[triangles[largest]].mean(axis=0))

    tree = STRtree(polygons)
    holes = []
    for region in polygonize(boundary):
        point = region.representative_point()
        if len(tree.query(point, predicate="intersects")) == 0:
            holes.append(point.coords[0])
    edges = np.asarray(edges, dtype=int).reshape((-1, 2))
    used, remapped = np.unique(edges, return_inverse=True)
    return (xy[used], remapped.reshape((-1, 2)),
            np.asarray(seeds, dtype=float).reshape((-1, 2)),
            np.asarray(holes, dtype=float).reshape((-1, 2)))


def write_forward_design(sheet, output_prefix):
    """Write OBJ line segments and XY seeds, in simulation units (no fabrication scale)."""
    m = sheet.mesh()
    vertices, edges, fused_points, hole_points = design_arrays(
        m.vertices(), m.triangles(),
        [sheet.isWallTri(i) for i in range(m.numTris())],
        [sheet.isWallVtx(i) for i in range(m.numVertices())])
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = [Path(str(prefix) + suffix)
             for suffix in (".obj", "_fusedPts.txt", "_holePts.txt")]
    with paths[0].open("w") as out:
        for x, y in vertices:
            out.write(f"v {x:.17g} {y:.17g} 0\n")
        for a, b in edges:
            out.write(f"l {a + 1} {b + 1}\n")
    np.savetxt(paths[1], fused_points, fmt="%.17g")
    np.savetxt(paths[2], hole_points, fmt="%.17g")
    return paths

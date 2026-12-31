"""Flat, printable rings for the adopted cuts in a saved recursive run."""
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely as geo


def _boundary(run, leaf):
    path = Path(leaf["artifacts"]["input_target_path"])
    if "nodes" in path.parts:
        path = run.joinpath(*path.parts[path.parts.index("nodes"):])
    elif not path.is_absolute():
        path = run / path
    with np.load(path, allow_pickle=False) as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if np.any(counts > 2):
        raise ValueError(f"{path}: 非多様体の辺があります")
    return vertices[edges[counts == 1]]


def _outline(segments, label):
    # The two sides can have different subdivisions along the same cut.
    lines = geo.union_all(geo.linestrings(segments), grid_size=1e-6)
    merged = geo.line_merge(lines)
    loops = list(geo.get_parts(merged))
    if not loops or not merged.is_simple:
        raise ValueError(f"{label}: 輪郭が交差または分岐しています")
    return geo.MultiLineString(loops)


def _solid(ring, thickness):
    # Use the triangulation's own boundary edges so both caps and walls
    # share exactly the same vertices, including along the central opening.
    caps = geo.constrained_delaunay_triangles(geo.orient_polygons(ring))
    triangles = []
    border = set()
    for face in geo.get_parts(geo.orient_polygons(caps)):
        top = [(*xy, thickness) for xy in list(face.exterior.coords)[:-1]]
        bottom = [(x, y, 0.) for x, y, _ in top]
        triangles.extend([top, bottom[::-1]])
        for a, b in zip(bottom, bottom[1:] + bottom[:1]):
            if (b, a) in border:
                border.remove((b, a))
            else:
                border.add((a, b))
    for a, b in sorted(border):
        c, d = (*b[:2], thickness), (*a[:2], thickness)
        triangles.extend([[a, b, c], [a, c, d]])

    mesh = np.asarray(triangles, dtype=np.float32)
    normals = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    edges = Counter((tuple(a), tuple(b)) for tri in mesh
                    for a, b in zip(tri, np.roll(tri, -1, axis=0)))
    if (not np.all(lengths > 0) or
            any(n != 1 or edges[b, a] != 1 for (a, b), n in edges.items())):
        raise ValueError("STLの面が閉じていません")
    volume = np.sum(mesh[:, 0] * normals, dtype=np.float64) / 6
    if not np.isclose(volume, ring.area * thickness, rtol=1e-5):
        raise ValueError("STLの体積が設計と一致しません")
    data = bytearray(struct.pack("<80sI", b"Inflatables support mm", len(mesh)))
    for normal, tri in zip(normals / lengths[:, None], mesh):
        data.extend(struct.pack("<12fH", *normal, *tri.ravel(), 0))
    return bytes(data)


def build_rings(run, width_mm, thickness_mm, mm_per_unit=None):
    """Build one flat support per contour, in local XY millimetres."""
    run = Path(run).expanduser().resolve()
    tree = json.loads((run / "tree.json").read_text())
    root = json.loads((run / "root_context.json").read_text())
    transform = root["comparison_conditions"]["common_transform"]
    leaves = {key: tree["nodes"][key] for key in tree["leaves"]}
    if not leaves:
        raise ValueError("最終パーツがありません")
    if mm_per_unit is None:
        scales = {leaf["fabrication"]["settings"]["scale_factor"] for leaf in leaves.values()}
        if len(scales) != 1:
            raise ValueError("製作倍率が異なります。mm_per_unit を指定してください")
        mm_per_unit = scales.pop()
    if not all(np.isfinite(x) and x > 0 for x in (width_mm, thickness_mm, mm_per_unit)):
        raise ValueError("幅・厚さ・倍率は正の有限値で指定してください")

    cuts = defaultdict(lambda: defaultdict(dict))
    for key, leaf in leaves.items():
        edges = _boundary(run, leaf)
        for step in leaf["plane_path"]:
            node = step["node_id"]
            plane = tree["nodes"][node]["cut_plane"]
            normal = np.asarray(plane["normal"])
            normal = normal / np.linalg.norm(normal)
            origin = np.asarray(plane["point"]) * transform["scale"] + transform["translation"]
            relative = (edges - origin) * mm_per_unit
            on_plane = np.all(np.abs(relative @ normal) < 1e-5, axis=1)
            if not on_plane.any():
                continue
            x = np.cross(np.eye(3)[np.argmin(abs(normal))], normal)
            x /= np.linalg.norm(x)
            basis = np.column_stack([x, np.cross(normal, x)])
            cuts[node][step["side"]][key] = relative[on_plane] @ basis

    results = []
    for node, info in tree["nodes"].items():
        if not info["children"]:
            continue
        sides = cuts[node]
        if set(sides) != {"negative", "positive"}:
            raise ValueError(f"{node}: 両側の切断境界が必要です")
        outlines = {side: _outline(np.concatenate(list(parts.values())), f"{node} {side}")
                    for side, parts in sides.items()}
        outline = outlines["negative"]
        gap = outline.hausdorff_distance(outlines["positive"])
        if gap > 0.01:
            raise ValueError(f"{node}: 左右の輪郭の差が {gap:.4f} mm あります")
        for index, loop in enumerate(sorted(outline.geoms, key=lambda g: g.bounds), 1):
            # Later cuts can end on an earlier cut. Keep these ends flat.
            ring = loop.buffer(width_mm / 2, cap_style="flat")
            if (ring.geom_type != "Polygon" or not ring.is_valid or
                    len(ring.interiors) != int(loop.is_ring)):
                raise ValueError(f"{node}: 開口を維持できません。幅を狭くしてください")
            x0, y0, x1, y1 = ring.bounds
            ring = geo.affinity.translate(ring, -x0, -y0)
            contacts = {side: [key for key, segments in parts.items()
                               if np.any(geo.distance(geo.points(segments.mean(axis=1)), loop) < 0.01)]
                        for side, parts in sides.items()}
            results.append(dict(name=f"support_{node}_{index:02d}", contacts=contacts,
                                size_mm=(x1 - x0, y1 - y0, thickness_mm), scale=mm_per_unit,
                                gap_mm=gap, ring=ring, outline=geo.affinity.translate(loop, -x0, -y0),
                                stl=_solid(ring, thickness_mm)))
    if not results:
        raise ValueError("採用された切断面がありません")
    return results

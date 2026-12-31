"""Generate three closed comparison surfaces for recursive plane-cut experiments."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))
from inverse_design_batch_inputs import _topology, read_msh22
from remesh_cut_part import write_msh


def icosphere(frequency=10):
    phi = (1 + np.sqrt(5)) / 2
    corners = np.array([np.roll([0, a, b * phi], axis)
                        for axis in range(3) for a in (-1, 1) for b in (-1, 1)])
    points = []
    for a, b, c in corners[ConvexHull(corners).simplices]:
        for i in range(frequency + 1):
            for j in range(frequency + 1 - i):
                points.append(i*a + j*b + (frequency-i-j)*c)
    # Merge shared edge samples before projecting onto the unit sphere.
    v = np.unique(np.round(points, 12), axis=0)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = ConvexHull(v).simplices.copy()
    inward = np.linalg.det(v[f]) < 0
    f[inward] = f[inward, ::-1]
    return v, f


def shapes(sphere):
    x, y, z = sphere.T
    # One width maximum near z=-0.32; the narrow end bends toward +X.
    r = np.exp(-0.36*z)
    shoulder = x*r
    pear = np.column_stack((shoulder + 0.14*shoulder**2 + 0.05*(1+z)**2,
                            y*r*(1+0.08*x), z))
    # Rotate the elliptical section by 60 degrees from bottom to top.
    angle = np.deg2rad(30)*z
    u, v = (1-0.14*z)*x, (1-0.14*z)*0.55*y
    coin = np.column_stack((u*np.cos(angle)-v*np.sin(angle),
                            u*np.sin(angle)+v*np.cos(angle), z))
    # A broad off-axis indentation on the +Y face, not a through-hole.
    direction = np.array([0.38, 1., -0.23])
    direction /= np.linalg.norm(direction)
    depth = 0.16 * np.exp(-np.sum((sphere-direction)**2, axis=1)/0.23)
    pebble = sphere * (1-depth[:, None])
    pebble[:, 0] += 0.08*pebble[:, 2]**2
    for name, vertices, width, depth in (
            ("curved_pear", pear, 0.72, 0.58),
            ("twisted_oval", coin, 0.78, 0.53),
            ("dimpled_pebble", pebble, 0.82, 0.66)):
        vertices -= (vertices.max(axis=0) + vertices.min(axis=0))/2
        vertices *= np.array([2*width, 2*depth, 2])/np.ptp(vertices, axis=0)
        yield name, vertices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "examples")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sphere, faces = icosphere()
    for name, vertices in shapes(sphere):
        # A positive radial orientation on every face preserves the spherical
        # projection of the original oriented mesh, including in the dimple.
        if not np.all(np.linalg.det(vertices[faces]) > 0):
            raise ValueError(f"{name}: folded or degenerate radial projection")
        path = args.output_dir / (name + ".msh")
        write_msh(path, vertices, faces)
        mesh = read_msh22(path)
        topo, components = _topology(mesh.vertices, mesh.faces)
        errors = [e for e in topo["errors"] if e !=
                  "closed surface has no boundary for the existing LSCM parametrization"]
        if errors or (len(components), topo["boundary_loop_count"],
                      topo["euler_characteristic"]) != (1, 0, 2):
            raise ValueError(f"{name}: expected a single closed sphere: {topo}")
        print(path, len(vertices), len(faces), np.ptp(vertices, axis=0))


if __name__ == "__main__":
    main()

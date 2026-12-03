"""Test forward-design region selection without loading native extensions."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np


class ForwardDesignMeshingTests(unittest.TestCase):
    def test_fused_region_selection(self):
        source = Path(__file__).resolve().parents[1] / "python" / "sheet_meshing.py"
        tree = ast.parse(source.read_text())
        function = next(n for n in tree.body
                        if isinstance(n, ast.FunctionDef) and n.name == "forward_design_mesh")
        for selected in ([], [1], [0, 2]):
            with self.subTest(selected=selected):
                components = np.array([0, 0, 1, 1, 2, 2])
                vertices = np.zeros((3, 2))
                faces = np.array([[0, 1, 2]])

                def sample(points, values):
                    self.assertEqual(points.shape, (len(selected), 2))
                    self.assertEqual(values.shape, (6, 1))
                    return np.array(selected, dtype=float)[:, None]

                namespace = dict(
                    np=np,
                    triangulation=SimpleNamespace(triangulate=lambda *a, **k:
                                                   (vertices, faces, [], [])),
                    mesh=SimpleNamespace(Mesh=lambda *a: None),
                    meshComponents=lambda *a: (3, components),
                    field_sampler=SimpleNamespace(FieldSampler=lambda *a:
                                                   SimpleNamespace(sample=sample)),
                    newMeshingAlgorithm=lambda v, f, sdf, *a, **k: sdf,
                )
                exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"),
                     namespace)
                points = [[float(c), 0.] for c in selected]
                sdf = namespace["forward_design_mesh"](vertices, [], points, [], 1.)
                np.testing.assert_array_equal(sdf, np.where(np.isin(components, selected),
                                                            -1, components))
                np.testing.assert_array_equal(components, [0, 0, 1, 1, 2, 2])


if __name__ == "__main__":
    unittest.main()

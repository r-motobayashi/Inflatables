from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from forward_design_export import design_arrays, write_forward_design


class ExportTests(unittest.TestCase):
    def grid(self, hole=False):
        vertices = np.array([(x, y) for y in range(4) for x in range(4)], dtype=float)
        faces = []
        for y in range(3):
            for x in range(3):
                if hole and (x, y) == (1, 1):
                    continue
                a = y * 4 + x
                faces.extend([[a, a + 1, a + 5], [a, a + 5, a + 4]])
        return vertices, np.array(faces)

    def test_hole_and_multiple_walls(self):
        v, f = self.grid(hole=True)
        walls = np.zeros(len(f), dtype=bool)
        walls[:2] = walls[-2:] = True
        fused = np.zeros(len(v), dtype=bool)
        fused[f[walls].ravel()] = True
        vertices, edges, seeds, holes = design_arrays(v, f, walls, fused)
        self.assertEqual(seeds.shape, (2, 2))
        self.assertEqual(holes.shape, (1, 2))
        self.assertTrue(((holes > 1) & (holes < 2)).all())
        self.assertTrue((seeds[0] < 1).all())
        self.assertTrue((seeds[1] > 2).all())
        self.assertTrue(np.isfinite(vertices).all())
        self.assertLess(edges.max(), len(vertices))

    def test_zero_width_seam(self):
        v = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        f = np.array([[0, 1, 2], [0, 2, 3]])
        _, e, seeds, holes = design_arrays(v, f, [False, False], [True, False, True, False])
        self.assertEqual(len(e), 5)
        self.assertEqual(seeds.shape, (0, 2))
        self.assertEqual(holes.shape, (0, 2))

    def test_files_and_flatness(self):
        v, f = self.grid()
        mesh = SimpleNamespace(vertices=lambda: v, triangles=lambda: f,
                               numTris=lambda: len(f), numVertices=lambda: len(v))
        sheet = SimpleNamespace(mesh=lambda: mesh, isWallTri=lambda i: False,
                                isWallVtx=lambda i: False)
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_forward_design(sheet, Path(tmp) / "nested" / "pattern")
            self.assertEqual(len(paths), 3)
            self.assertIn("\nl ", paths[0].read_text())
            self.assertEqual(paths[1].read_text(), "")
            self.assertEqual(paths[2].read_text(), "")
        v3 = np.column_stack([v, np.arange(len(v))])
        with self.assertRaisesRegex(ValueError, "flat design"):
            design_arrays(v3, f, np.zeros(len(f)), np.zeros(len(v)))


if __name__ == "__main__":
    unittest.main()

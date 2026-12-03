import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from test_cli import binary_msh


MODULE_PATH = Path(__file__).resolve().parent.parent / "mesh_plane_cut_gui.py"
SPEC = importlib.util.spec_from_file_location("mesh_plane_cut_gui", MODULE_PATH)
GUI = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(GUI)


class GuiCoreTest(unittest.TestCase):
    def test_angles_form_unit_vectors(self):
        np.testing.assert_allclose(GUI.normal_from_angles(0, 0), [1, 0, 0], atol=1e-15)
        np.testing.assert_allclose(GUI.normal_from_angles(90, 0), [0, 1, 0], atol=1e-15)
        np.testing.assert_allclose(GUI.normal_from_angles(0, 90), [0, 0, 1], atol=1e-15)

    def test_plane_geometry(self):
        normal = GUI.normal_from_angles(37, -28)
        center = np.array([1.0, 2.0, 3.0])
        point, corners = GUI.plane_geometry(center, 4.0, normal, 0.25)
        np.testing.assert_allclose(point, center + normal)
        np.testing.assert_allclose((corners - point) @ normal, 0, atol=1e-15)

    def test_reader_and_command(self):
        content = """$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
3
1 0 0 0
2 1 0 0
3 0 1 0
$EndNodes
$Elements
1
1 2 0 1 2 3
$EndElements
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.msh"
            path.write_text(content)
            vertices, faces = GUI.read_msh22(path)
            np.testing.assert_array_equal(vertices, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
            np.testing.assert_array_equal(faces, [[0, 1, 2]])
            command = GUI.cutter_command(Path("cut"), path, Path("out"), [0, 0, 0], [1, 0, 0])
            self.assertEqual(command[:3], ["cut", "--input", str(path)])
            self.assertEqual(command[-2:], ["--output-dir", "out"])

    def test_reader_rejects_msh4(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.msh"
            path.write_text("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n")
            with self.assertRaisesRegex(ValueError, "MSH 2.2"):
                GUI.read_msh22(path)

    def test_binary_preview_matches_ascii_for_both_byte_orders(self):
        vertices = [[i, i % 2, 0] for i in range(10)]
        faces = [[0, 1, 2], [7, 8, 9]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "binary.msh"
            for endian in ("<", ">"):
                for newline in (b"\n", b"\r\n"):
                    path.write_bytes(binary_msh(vertices, faces, endian, newline))
                    actual_vertices, actual_faces = GUI.read_msh22(path)
                    np.testing.assert_array_equal(actual_vertices, vertices)
                    np.testing.assert_array_equal(actual_faces, faces)
            payload = path.read_bytes()
            for end in (15, 35, 80, len(payload)-10):
                path.write_bytes(payload[:end])
                with self.assertRaises(ValueError):
                    GUI.read_msh22(path)

    def test_reader_reports_truncated_binary_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.msh"
            path.write_bytes(b"$MeshFormat\n2.2 1 8\n\xff\x00")
            with self.assertRaisesRegex(ValueError, "バイナリMSH"):
                GUI.read_msh22(path)


if __name__ == "__main__":
    unittest.main()

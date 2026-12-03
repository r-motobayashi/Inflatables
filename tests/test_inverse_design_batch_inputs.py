"""Pure NumPy/stdlib input and cutter-provenance regression tests."""

import json
import struct
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from inverse_design_batch_inputs import (InputError, Part, compute_common_transform,
                                         load_parts, read_msh22, validate_part)


def write_msh(path, vertices, faces, node_order=None, face_order=None):
    node_order = list(range(len(vertices))) if node_order is None else node_order
    face_order = list(range(len(faces))) if face_order is None else face_order
    path.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n" + str(len(vertices)) + "\n" +
        "".join(f"{i+1} " + " ".join(format(float(x), ".17g") for x in vertices[i]) + "\n" for i in node_order) +
        "$EndNodes\n$Elements\n" + str(len(faces)) + "\n" +
        "".join(f"{i+1} 2 0 " + " ".join(str(x+1) for x in faces[i]) + "\n" for i in face_order) +
        "$EndElements\n", encoding="utf-8")


def binary_msh(vertices, faces, endian="<", newline=b"\n", node_ids=None, element_ids=None):
    node_ids = node_ids or list(range(1, len(vertices) + 1))
    element_ids = element_ids or list(range(1, len(faces) + 1))
    data = b"$MeshFormat" + newline + b"2.2 1 8" + newline
    data += struct.pack(endian + "i", 1) + newline + b"$EndMeshFormat" + newline
    data += b"$Nodes" + newline + str(len(vertices)).encode() + newline
    for nid, xyz in zip(node_ids, vertices):
        data += struct.pack(endian + "i3d", nid, *xyz)
    data += newline + b"$EndNodes" + newline + b"$Elements" + newline + str(len(faces)).encode() + newline
    for eid, face in zip(element_ids, faces):
        data += struct.pack(endian + "3i", 2, 1, 2)
        data += struct.pack(endian + "6i", eid, 7, -3, *[node_ids[i] for i in face])
    return data + newline + b"$EndElements" + newline


def cutter_metadata(path, vertices, faces):
    incidence = {}
    for tri in faces:
        for a, b in zip(tri, tri[1:] + tri[:1]):
            incidence.setdefault(tuple(sorted((a, b))), []).append([a, b])
    data = {"schema_version": 1, "index_base": 0,
        "input": {"file": "original.msh", "vertex_count": len(vertices), "face_count": len(faces)},
        "vertices": [{"global_vertex_id": 10+i, "position": list(v), "kind": "OriginalVertex",
                      "original_vertex_index": i} for i, v in enumerate(vertices)],
        "parts": [{"side": "positive", "file": "positive.msh", "empty": False,
                   "local_to_global": [10+i for i in range(len(vertices))], "source_face_index": list(range(len(faces)))},
                  {"side": "negative", "file": None, "empty": True, "local_to_global": [], "source_face_index": []}],
        "cut_boundary": [], "original_boundary": [{"side": "positive", "local_edge": refs[0], "original_edge": list(edge)}
            for edge, refs in incidence.items() if len(refs) == 1],
        "plane_contact": [{"kind": "OnPlaneVertex", "original_vertices": [0],
                           "output_references": [{"side": "positive", "local_vertices": [0]}]}],
        "diagnostics": {"positive": {"face_count": len(faces)}}}
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


class InputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, entries, **extra):
        return {"_base_dir": str(self.root), "parts": entries,
                "coordinates": {"mode": "input", "input_unit": "declared_test_unit"}, **extra}

    def test_msh_ids_survive_reordered_rows(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
        faces = [[0, 1, 2], [1, 3, 2]]
        path = self.root / "reordered.msh"
        write_msh(path, vertices, faces, [2, 0, 3, 1], [1, 0])
        mesh = read_msh22(path)
        self.assertEqual(mesh.node_ids.tolist(), [3, 1, 4, 2])
        self.assertEqual(mesh.element_ids.tolist(), [2, 1])
        np.testing.assert_array_equal(mesh.node_ids[mesh.faces], [[2, 4, 3], [1, 2, 3]])

    def test_part_ids_and_targets_do_not_depend_on_processing_order(self):
        for name, z in (("a", 2), ("b", 9)):
            write_msh(self.root / (name + ".msh"), [[0, 0, z], [1, 0, z], [0, 1, z]], [[0, 1, 2]])
        config = self.config([{"id": "high", "path": "b.msh"}, {"id": "low", "path": "a.msh"}])
        parts = load_parts(config)
        self.assertEqual([p.id for p in parts], ["high", "low"])
        self.assertTrue(all(p.validation["valid"] for p in parts))
        self.assertEqual(parts[0].vertices[0, 2], 9)
        self.assertEqual(parts[1].vertices[0, 2], 2)
        self.assertFalse(parts[0].input_info["provenance"]["available"])
        config["parts"].reverse()
        reordered = {part.id: part for part in load_parts(config)}
        for part in parts:
            np.testing.assert_array_equal(part.vertices, reordered[part.id].vertices)

    def test_one_common_prototype_transform_preserves_shared_cut_points(self):
        original = [[-2, -1, 0], [2, -1, 0], [2, 1, 0], [-2, 1, 0]]
        write_msh(self.root / "original.msh", original, [[0, 1, 2], [0, 2, 3]])
        write_msh(self.root / "left.msh", [[-2, -1, 0], [0, -1, 0], [0, 1, 0]], [[0, 1, 2]])
        write_msh(self.root / "right.msh", [[0, -1, 0], [2, -1, 0], [0, 1, 0]], [[0, 1, 2]])
        config = self.config([{"id": "left", "path": "left.msh"}, {"id": "right", "path": "right.msh"}],
                             original_mesh="original.msh")
        config["coordinates"].update(mode="prototype", object_scale=240, distance_unit="declared_design_unit")
        parts = load_parts(config)
        np.testing.assert_array_equal(parts[0].vertices[1:], parts[1].vertices[[0, 2]])
        self.assertEqual(parts[0].input_info["common_transform"]["scale"], 60)
        self.assertEqual(parts[0].input_info["common_transform"], parts[1].input_info["common_transform"])
        np.testing.assert_array_equal(parts[0].vertices[:, 0], [-120, 0, 0])

    def test_components_keep_reader_metadata_and_source_ids(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [4, 0, 0], [5, 0, 0], [4, 1, 0]]
        faces = [[0, 1, 2], [3, 4, 5]]
        write_msh(self.root / "positive.msh", vertices, faces, [4, 2, 0, 5, 1, 3], [1, 0])
        write_msh(self.root / "original.msh", vertices, faces)
        cutter_metadata(self.root / "cut_metadata.json", vertices, faces)
        parts = load_parts(self.config([{"id": "patch", "path": "positive.msh"}],
            metadata_path="cut_metadata.json", original_mesh="original.msh"))
        self.assertEqual([p.id for p in parts], ["patch__component_000", "patch__component_001"])
        for part in parts:
            self.assertTrue(part.validation["valid"])
            info, provenance = part.input_info, part.input_info["provenance"]
            self.assertTrue(provenance["verification"]["source_geometry"])
            self.assertEqual(provenance["source_face_index"], info["component_to_input_local_face"])
            self.assertEqual(provenance["local_to_global"], [10+i for i in info["component_to_input_local_vertex"]])
            self.assertEqual(len(provenance["component_original_boundary"]), 3)
            for edge in provenance["component_original_boundary"]:
                self.assertTrue(all(0 <= i < 3 for i in edge["component_edge"]))
        self.assertEqual(parts[0].input_info["provenance"]["source_face_index"], [1])
        self.assertEqual(parts[1].input_info["provenance"]["source_face_index"], [0])

    def test_metadata_only_selects_nonempty_explicit_records(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        write_msh(self.root / "positive.msh", vertices, [[0, 1, 2]])
        cutter_metadata(self.root / "cut_metadata.json", vertices, [[0, 1, 2]])
        parts = load_parts({"_base_dir": str(self.root), "parts": [], "metadata_path": "cut_metadata.json"})
        self.assertEqual([p.id for p in parts], ["positive"])
        self.assertTrue(parts[0].validation["valid"])
        provenance = parts[0].input_info["provenance"]
        self.assertFalse(provenance["verification"]["source_geometry"])
        self.assertEqual(provenance["source_tracking_status"], "recorded_unverified_without_original_mesh")

    def test_bad_input_isolated_and_metadata_mismatch_rejected(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        write_msh(self.root / "positive.msh", vertices, [[0, 1, 2]])
        data = cutter_metadata(self.root / "cut_metadata.json", vertices, [[0, 1, 2]])
        data["vertices"][1]["position"][0] = 99
        (self.root / "cut_metadata.json").write_text(json.dumps(data))
        parts = load_parts(self.config([{"id": "missing", "path": "absent.msh"},
            {"id": "mismatch", "path": "positive.msh", "metadata_path": "cut_metadata.json"},
            {"id": "okay", "path": "positive.msh"}]))
        self.assertEqual([p.validation["valid"] for p in parts], [False, False, True])
        self.assertIn("coordinates do not match", parts[1].validation["errors"][0])
        self.assertIn("traceback", parts[0].input_info)
        self.assertEqual(parts[0].input_info["path"], str((self.root / "absent.msh").resolve()))

    def test_truncated_binary_mesh_is_rejected(self):
        path = self.root / "binary.msh"
        path.write_bytes(b"$MeshFormat\n2.2 1 8\n\xff\x00")
        with self.assertRaisesRegex(InputError, "truncated binary MSH"):
            read_msh22(path)
        with self.assertRaisesRegex(InputError, "truncated binary MSH"):
            compute_common_transform({"_base_dir": str(self.root), "original_mesh": "binary.msh",
                                      "coordinates": {"mode": "prototype"}})

    def test_binary_ids_endianness_and_blocks(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
        faces = [[0, 1, 2], [1, 3, 2]]
        path = self.root / "binary.msh"
        for endian in ("<", ">"):
            for newline in (b"\n", b"\r\n"):
                path.write_bytes(binary_msh(vertices, faces, endian, newline,
                                           node_ids=[30, 1, 10, 9], element_ids=[42, 7]))
                mesh = read_msh22(path)
                np.testing.assert_array_equal(mesh.vertices, vertices)
                np.testing.assert_array_equal(mesh.faces, faces)
                self.assertEqual(mesh.node_ids.tolist(), [30, 1, 10, 9])
                self.assertEqual(mesh.element_ids.tolist(), [42, 7])

    def test_binary_common_transform_and_cut_provenance(self):
        vertices = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
        faces = [[0, 1, 2]]
        for name in ("original.msh", "positive.msh"):
            (self.root / name).write_bytes(binary_msh(vertices, faces))
        cutter_metadata(self.root / "cut_metadata.json", vertices, faces)
        cfg = self.config([], metadata_path="cut_metadata.json", original_mesh="original.msh")
        cfg["coordinates"].update(mode="prototype", object_scale=240)
        parts = load_parts(cfg)
        self.assertTrue(parts[0].validation["valid"])
        self.assertTrue(parts[0].input_info["provenance"]["verification"]["source_geometry"])
        self.assertEqual(parts[0].input_info["common_transform"]["scale"], 120)

    def test_malformed_binary_data_is_rejected(self):
        data = binary_msh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
        path = self.root / "binary.msh"
        marker = data.index(b"2.2 1 8\n") + len(b"2.2 1 8\n")
        nodes = data.index(b"$Nodes\n3\n") + len(b"$Nodes\n3\n")
        elements = data.index(b"$Elements\n1\n") + len(b"$Elements\n1\n")
        bad = [data[:n] for n in (marker+2, nodes+7, elements+15)]
        for start, payload in [(marker, struct.pack('<i', 2)),
                (nodes+28, struct.pack('<i', 1)), (nodes+4, struct.pack('<d', float('nan'))),
                (elements, struct.pack('<i', 4)), (elements+4, struct.pack('<i', 2)),
                (elements+8, struct.pack('<i', -1)), (elements+24, struct.pack('<i', 99))]:
            bad.append(data[:start] + payload + data[start+len(payload):])
        bad.append(data + b"$Unexpected\n")
        for payload in bad:
            path.write_bytes(payload)
            with self.assertRaises(InputError):
                read_msh22(path)

    def test_metadata_diagnostic_area_and_boundary_count_checked(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        write_msh(self.root / "positive.msh", vertices, [[0, 1, 2]])
        data = cutter_metadata(self.root / "cut_metadata.json", vertices, [[0, 1, 2]])
        for field, value, message in (("area", 2, "area"), ("boundary_edge_count", 2, "boundary edge count")):
            with self.subTest(field=field):
                data["diagnostics"]["positive"] = {"face_count": 1, "area": 0.5, "boundary_edge_count": 3, field: value}
                (self.root / "cut_metadata.json").write_text(json.dumps(data))
                parts = load_parts(self.config([{"id": "bad", "path": "positive.msh"}], metadata_path="cut_metadata.json"))
                self.assertFalse(parts[0].validation["valid"])
                self.assertIn(message, parts[0].validation["errors"][0])
        data["diagnostics"]["positive"] = {"face_count": 1, "area": 0.5, "boundary_edge_count": 3}
        (self.root / "cut_metadata.json").write_text(json.dumps(data))
        self.assertTrue(load_parts(self.config([{"id": "good", "path": "positive.msh"}],
            metadata_path="cut_metadata.json"))[0].validation["valid"])

    def test_source_face_mapping_checked_against_original_connectivity(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [4, 0, 0], [5, 0, 0], [4, 1, 0]]
        faces = [[0, 1, 2], [3, 4, 5]]
        write_msh(self.root / "positive.msh", vertices, faces)
        write_msh(self.root / "original.msh", vertices, faces)
        data = cutter_metadata(self.root / "cut_metadata.json", vertices, faces)
        data["parts"][0]["source_face_index"] = [1, 0]
        (self.root / "cut_metadata.json").write_text(json.dumps(data))
        parts = load_parts(self.config([{"id": "bad", "path": "positive.msh"}],
            metadata_path="cut_metadata.json", original_mesh="original.msh"))
        self.assertFalse(parts[0].validation["valid"])
        self.assertIn("source face", parts[0].validation["errors"][0])

    def test_pinched_nonmanifold_degenerate_and_closed_surfaces_diagnosed(self):
        cases = [
            ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], [[0, 1, 2], [0, 3, 4]], "pinched"),
            ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], [[0, 1, 2], [1, 0, 3], [0, 1, 4]], "nonmanifold"),
            ([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]], "degenerate"),
            ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], "closed")]
        for vertices, faces, message in cases:
            with self.subTest(message=message):
                part = Part("bad", np.array(vertices, float), np.array(faces, int))
                result = validate_part(part)
                self.assertFalse(result["valid"])
                self.assertTrue(any(message in text for text in result["errors"]))

    def test_shared_configuration_rejects_per_part_normalization(self):
        with self.assertRaisesRegex(InputError, "per-part normalization"):
            compute_common_transform({"coordinates": {"mode": "prototype"}})
        with self.assertRaises(InputError):
            compute_common_transform({"coordinates": {"mode": "explicit", "scale": 0, "translation": [0, 0, 0]}})
        transform = compute_common_transform({"coordinates": {"mode": "explicit", "scale": 2,
            "translation": [1, 2, 3], "input_unit": "unknown", "distance_unit": "custom"}})
        self.assertEqual(transform["translation"], [1, 2, 3])
        self.assertEqual(transform["distance_unit"], "custom")


if __name__ == "__main__":
    unittest.main()

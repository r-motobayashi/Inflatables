"""Check angular grid resolution against the existing campaign catalog."""
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
import json
import math
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from cut_configuration_candidates import build_candidate_catalog, describe_input, prepare_candidate
from inverse_design_batch import default_config
from inverse_design_batch_inputs import read_msh22
from plane_cut_bayesian_optimization_proposals import PlaneGeometry
from plane_cut_grid_search_grid import bind_plane_grid, resolve_plane_grid


def settings(phi, psi, offsets, mode="input_length"):
    return {"phi_deg": phi, "psi_deg": psi, "offset": {"mode": mode, "values": offsets}}


class PlaneGridTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "original_mesh": str(ROOT / "mesh_plane_cut/examples/square.msh"),
            "batch_config": default_config(),
        }
        self.input = describe_input(self.config)

    def bind(self, grid, input_manifest=None):
        info = self.input if input_manifest is None else input_manifest
        resolved = resolve_plane_grid(grid, info)
        catalog = build_candidate_catalog({"candidate_sources": {"explicit": resolved["explicit"]}}, info)
        return bind_plane_grid(resolved, catalog)

    def test_coarse_grid_counts_and_json_serialization(self):
        grid = self.bind(settings([0, 90, 180, 270], [-45, 0, 45], [-0.1, 0, 0.1], "bbox_fraction"))
        self.assertEqual(grid["raw_point_count"], 36)
        self.assertEqual(grid["angular_unique_plane_count"], 18)
        self.assertEqual(grid["unique_candidate_count"], 18)
        self.assertEqual(grid["alias_count"], 18)
        self.assertEqual(sum(point["is_representative"] for point in grid["grid_points"]), 18)
        self.assertEqual(grid["axes"]["offset"]["unit"], "L_input")
        self.assertEqual(grid["input_unit"], "unspecified")
        self.assertEqual(json.loads(json.dumps(grid, allow_nan=False)), grid)

    def test_decimal_antipodes_and_periodic_aliases_keep_orientation(self):
        grid = self.bind(settings([0.1, 180.1, 360.1], [0], [-0.25, 0.25]))
        first_neg, first_pos, flipped_neg, flipped_pos, periodic_neg, periodic_pos = grid["grid_points"]
        self.assertEqual(first_neg["candidate_id"], flipped_pos["candidate_id"])
        self.assertEqual(first_neg["candidate_id"], periodic_neg["candidate_id"])
        self.assertEqual(first_pos["candidate_id"], flipped_neg["candidate_id"])
        self.assertEqual(first_pos["candidate_id"], periodic_pos["candidate_id"])
        self.assertNotEqual(first_neg["candidate_id"], first_pos["candidate_id"])
        self.assertEqual(first_neg["positive_maps_to"], "positive")
        self.assertEqual(flipped_pos["positive_maps_to"], "negative")
        self.assertEqual(flipped_pos["negative_maps_to"], "positive")
        self.assertAlmostEqual(first_neg["effective_d_input"], -0.25)
        self.assertAlmostEqual(flipped_pos["effective_d_input"], 0.25)
        self.assertEqual(first_neg["representative_grid_index"], first_neg["grid_index"])

    def test_antipodal_angles_do_not_add_unrequested_planes(self):
        grid = self.bind(settings([0, 180], [0], [0.25]))
        self.assertEqual(grid["raw_point_count"], 2)
        self.assertEqual(grid["unique_candidate_count"], 2)
        self.assertEqual({row["cutter_d_input"] for row in grid["candidates"]}, {-0.25, 0.25})
        self.assertEqual({row["display_grid"]["d_input"] for row in grid["candidates"]}, {0.25})

    def test_projection_grid_places_the_same_planes_as_bo(self):
        path = ROOT / "examples/asymmetric_gourd.msh"
        mesh = read_msh22(path)
        info = describe_input(dict(self.config, original_mesh=str(path)))
        geometry = PlaneGeometry(mesh.vertices, mesh.faces, info, [0.05, 0.95])
        grid = self.bind(settings([0, 45, 225], [-45, 0, 45], [0.2, 0.5, 0.8], "projection_fraction"), info)
        explicit = {plane["label"]: plane for plane in grid["explicit"]}
        self.assertEqual(grid["axes"]["offset"]["values"], [0.2, 0.5, 0.8])
        for point in grid["grid_points"]:
            plane = geometry.from_angles(point["phi_deg"], point["psi_deg"], point["u"])
            spec = explicit[point["angular_label"]]
            self.assertEqual(spec["point"], plane["point"])
            self.assertEqual(spec["normal"], plane["normal"])
            self.assertEqual(point["d_input"], point["raw_to_angular_sign"] * plane["d"])
        for row in grid["candidates"]:
            self.assertEqual(set(row["display_grid"]), {"phi_deg", "psi_deg", "u", "d_input", "d_over_L_input"})

    def test_projection_fraction_reflects_u_for_opposite_normals(self):
        grid = self.bind(settings([0, 180], [0], [0.25, 0.75], "projection_fraction"))
        forward_low, forward_high, backward_low, backward_high = grid["grid_points"]
        self.assertEqual(grid["unique_candidate_count"], 2)
        self.assertEqual(forward_low["candidate_id"], backward_high["candidate_id"])
        self.assertEqual(forward_high["candidate_id"], backward_low["candidate_id"])
        self.assertNotEqual(forward_low["candidate_id"], backward_low["candidate_id"])
        self.assertEqual(forward_low["d_input"], -backward_high["d_input"])
        self.assertEqual(backward_high["positive_maps_to"], "negative")
        with self.assertRaisesRegex(ValueError, "must be between 0 and 1"):
            self.bind(settings([0], [0], [1.1], "projection_fraction"))

    def test_poles_cardinal_normals_and_negative_zero(self):
        grid = self.bind(settings([-0.0, 42, 360], [-90, 90], [-0.0]))
        self.assertEqual(grid["unique_candidate_count"], 1)
        self.assertEqual(grid["candidates"][0]["plane"]["normal"], [0, 0, 1])
        self.assertEqual({point["positive_maps_to"] for point in grid["grid_points"] if point["psi_deg"] < 0},
                         {"negative"})
        self.assertEqual({point["positive_maps_to"] for point in grid["grid_points"] if point["psi_deg"] > 0},
                         {"positive"})
        self.assertEqual(math.copysign(1, grid["axes"]["offset"]["values"][0]), 1)
        equatorial = self.bind(settings([0, 90, 180, 270, 360], [0], [0]))
        self.assertEqual({tuple(row["plane"]["normal"]) for row in equatorial["candidates"]},
                         {(1, 0, 0), (0, 1, 0)})

    def test_display_uses_a_requested_point_and_ids_survive_axis_reordering(self):
        phi, psi, offsets = [45, 225, 405, 180], [0, 1, -1], [0.1, -0.1, 0]
        first = self.bind(settings(phi, psi, offsets))
        reversed_grid = self.bind(settings(phi[::-1], psi[::-1], offsets[::-1]))
        index = {tuple(point["grid_index"]): point for point in first["grid_points"]}
        for row in first["candidates"]:
            point = index[tuple(row["display_grid_index"])]
            self.assertEqual(row["display_grid"], {key: point[key] for key in row["display_grid"]})
            self.assertEqual(row["candidate_id"], point["candidate_id"])
        self.assertEqual({row["candidate_id"]: row["display_grid"] for row in first["candidates"]},
                         {row["candidate_id"]: row["display_grid"] for row in reversed_grid["candidates"]})

    def test_catalog_flip_can_differ_from_the_angular_flip(self):
        grid = self.bind(settings([180], [15], [0.25]))
        raw, = grid["grid_points"]
        row, = grid["candidates"]
        self.assertEqual(raw["raw_to_angular_sign"], 1)
        self.assertEqual(raw["positive_maps_to"], "negative")
        self.assertAlmostEqual(row["cutter_d_input"], -0.25)

    def test_nearby_planes_are_retained(self):
        grid = self.bind(settings([Decimal("359.99999999999999999"), 360], [0], [0, 1e-14]))
        self.assertEqual(grid["unique_candidate_count"], 4)
        self.assertTrue(any(item["code"] == "near_duplicate_not_merged" for item in grid["diagnostics"]))

    def test_non_origin_bbox_and_input_and_fraction_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "translated.msh"
            path.write_text(
                "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n4\n"
                "1 11 -6 2\n2 14 -6 2\n3 14 -2 2\n4 11 -2 2\n$EndNodes\n"
                "$Elements\n2\n1 2 0 1 2 3\n2 2 0 1 3 4\n$EndElements\n"
            )
            info = describe_input(dict(self.config, original_mesh=str(path)))
            self.assertEqual(info["bbox_center"], [12.5, -4, 2])
            self.assertEqual(info["L_input"], 5)
            first = self.bind(settings([30], [25], [0.5]), info)
            second = self.bind(settings([30], [25], [0.1], "bbox_fraction"), info)
            self.assertEqual(first["candidates"][0]["candidate_id"], second["candidates"][0]["candidate_id"])
            self.assertAlmostEqual(first["grid_points"][0]["d_over_L_input"], 0.1)
            for data in (first, second):
                row, = data["candidates"]
                n = np.asarray(row["plane"]["normal"])
                p = np.asarray(row["plane"]["point"])
                self.assertAlmostEqual(np.dot(n / np.linalg.norm(n), p - info["bbox_center"]), 0.5)

    def test_lost_offsets_and_catalog_aliases_are_diagnosed(self):
        info = dict(self.input, bbox_center=[1e16, 0, 0])
        grid = self.bind(settings([0], [0], [0, 0.25, 2.25]), info)
        self.assertEqual(grid["angular_unique_plane_count"], 3)
        self.assertEqual(grid["unique_candidate_count"], 2)
        self.assertEqual(grid["catalog_alias_count"], 1)
        self.assertEqual([row["effective_d_input"] for row in grid["grid_points"]], [0, 0, 2])
        self.assertEqual(sum(item["code"] == "offset_resolution_loss" for item in grid["diagnostics"]), 2)
        collapsed, = [item for item in grid["diagnostics"] if item["code"] == "binary64_plane_alias"]
        self.assertEqual(collapsed["requests"], [{"phi_deg": "0", "psi_deg": "0", "d": "0"},
                                                {"phi_deg": "0", "psi_deg": "0", "d": "0.25"}])

    def test_rejects_invalid_axes_bbox_and_nonfinite_conversion(self):
        invalid = [
            settings([], [0], [0]), settings([math.nan], [0], [0]),
            settings([0], [math.inf], [0]), settings([0], [Decimal("90.000000000000000001")], [0]),
            settings([0], [0], [False]), settings(["0"], [0], [0]),
            settings([0], [0], [0], "position_fraction"),
        ]
        for grid in invalid:
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                resolve_plane_grid(grid, self.input)
        for length in (0, -1, math.inf):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "L_input"):
                resolve_plane_grid(settings([0], [0], [0]), dict(self.input, L_input=length))
        with self.assertRaisesRegex(ValueError, "offset in input units"):
            resolve_plane_grid(settings([0], [0], [1e308], "bbox_fraction"), self.input)
        with self.assertRaisesRegex(ValueError, "point"):
            resolve_plane_grid(settings([0], [0], [1e308]), dict(self.input, bbox_center=[1e308, 0, 0]))
        with self.assertRaisesRegex(ValueError, "offset.values underflows"):
            resolve_plane_grid(settings([0], [0], [Decimal("1e-1000000000")]), self.input)

    def test_binding_rejects_a_changed_alias(self):
        resolved = resolve_plane_grid(settings([0], [0], [0]), self.input)
        catalog = build_candidate_catalog({"candidate_sources": {"explicit": resolved["explicit"]}}, self.input)
        wrong = deepcopy(catalog)
        wrong["aliases"][0]["input_point"] = [1, 0, 0]
        with self.assertRaisesRegex(ValueError, "specification"):
            bind_plane_grid(resolved, wrong)
        wrong = deepcopy(catalog)
        wrong["input_manifest"]["mesh_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "input geometry"):
            bind_plane_grid(resolved, wrong)

    def test_real_cut_preserves_two_positive_components_and_alias_sides(self):
        cutter = ROOT / "mesh_plane_cut/build/mesh_plane_cut"
        if not cutter.is_file():
            self.skipTest("Existing mesh_plane_cut executable not available")
        # Three connected strips form a U. Cutting across both arms leaves
        # two components on the positive side and one on the negative side.
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            mesh = directory / "u.msh"
            cells = [(i, j) for i in range(3) for j in range(3) if i == 0 or j != 1]
            quads = [[(i, j), (i+1, j), (i+1, j+1), (i, j+1)] for i, j in cells]
            vertices = sorted({vertex for quad in quads for vertex in quad})
            indices = {vertex: index for index, vertex in enumerate(vertices, 1)}
            faces = []
            for quad in quads:
                a, b, c, d = (indices[vertex] for vertex in quad)
                faces.extend([(a, b, c), (a, c, d)])
            mesh.write_text(
                f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(vertices)}\n"
                + "".join(f"{i} {x} {y} 0\n" for (x, y), i in indices.items())
                + f"$EndNodes\n$Elements\n{len(faces)}\n"
                + "".join(f"{i} 2 0 {a} {b} {c}\n" for i, (a, b, c) in enumerate(faces, 1))
                + "$EndElements\n"
            )
            config = dict(self.config, original_mesh=str(mesh), cutter={"executable": str(cutter)})
            info = describe_input(config)
            resolved = resolve_plane_grid(settings([0, 180, 360], [0], [0]), info)
            config["candidate_sources"] = {"explicit": resolved["explicit"]}
            catalog = build_candidate_catalog(config, info)
            grid = bind_plane_grid(resolved, catalog)
            candidate, = catalog["candidates"]
            prepared = prepare_candidate(candidate, config, directory / "candidate", info)
            self.assertEqual(prepared["precheck"]["status"], "accepted", prepared["precheck"])
            self.assertEqual({(p["side"], p["component_index"]) for p in prepared["parts"]},
                             {("positive", 0), ("positive", 1), ("negative", 0)})
            self.assertEqual([p["positive_maps_to"] for p in grid["grid_points"]],
                             ["positive", "negative", "positive"])


if __name__ == "__main__":
    unittest.main()

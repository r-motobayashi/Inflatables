"""Finite-candidate/preparation tests; no inverse-design solver is run."""
from pathlib import Path
import copy
import json
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import cut_configuration_candidates as candidates
from cut_configuration_cache import file_sha256, run_process, validate_artifact
from inverse_design_batch import default_config
from inverse_design_batch_inputs import Part


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cut configuration candidate tests ")
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        batch = default_config()
        batch["coordinates"] = {"mode": "input", "input_unit": "u", "distance_unit": "u"}
        self.config = {"original_mesh": str(ROOT / "mesh_plane_cut/examples/square.msh"),
            "batch_config": batch, "cutter": {"executable": str(ROOT / "mesh_plane_cut/build/mesh_plane_cut"),
                "epsilon_relative_to_input_bbox_diagonal": 1e-9, "timeout_seconds": 10},
            "candidate_sources": {"explicit": [{"label": "x", "point": [0,0,0], "normal": [1,0,0]}]},
            "constraints": {"topology_policy": "disk_required", "min_part_area_ratio": .01, "max_parts": 8},
            "execution": {"threads": 1}}

    def catalog(self):
        return candidates.build_candidate_catalog(self.config)

    def prepare(self, name="candidate", **kwargs):
        catalog = self.catalog()
        return candidates.prepare_candidate(catalog["candidates"][0], self.config,
            self.directory/name, catalog["input_manifest"], **kwargs)

    def require_cutter(self):
        if not Path(self.config["cutter"]["executable"]).is_file():
            self.skipTest("Existing mesh_plane_cut executable not available")

    def use_boundary_repair(self):
        self.require_cutter()
        self.config["original_mesh"] = str(ROOT / "mesh_plane_cut/examples/octahedron.msh")
        self.config["candidate_sources"]["explicit"][0].update(point=[1, 0, -.001], normal=[.1, .2, 1])
        self.config["cutter"]["repair_boundary"] = True

    def test_explicit_aliases_normal_sign_scale_and_point_along_plane(self):
        self.config["candidate_sources"]["explicit"] += [
            {"label": "double", "point": [0,2,-4], "normal": [2,0,0]},
            {"label": "negative", "point": [0,-3,2], "normal": [-1,0,0]}]
        first, second = self.catalog(), self.catalog()
        self.assertEqual(first, second)
        self.assertEqual(first["unique_candidate_count"], 1)
        self.assertEqual(len(first["aliases"]), 3)
        self.assertEqual(first["aliases"][-1]["positive_maps_to"], "negative")
        self.assertEqual(first["aliases"][-1]["negative_maps_to"], "positive")

    def test_grid_positions_use_normal_projection_and_not_z_extent(self):
        self.config["candidate_sources"] = {"grid": {"normals": [[1,1,0]], "position_fractions": [.25,.5,.75]}}
        catalog = self.catalog()
        by_fraction = {c["position_fraction"]: c for c in catalog["candidates"]}
        np.testing.assert_allclose(by_fraction[.25]["point"], [-.5,-.5,0])
        np.testing.assert_allclose(by_fraction[.75]["point"], [.5,.5,0])
        self.assertEqual(catalog, self.catalog())

    def test_invalid_normals_ratios_duplicate_labels_and_extra_elements_rejected(self):
        for mutate in (
            lambda c: c["candidate_sources"]["explicit"][0].update(normal=[0,0,0]),
            lambda c: c["candidate_sources"]["explicit"][0].update(point=[0,0,0,0]),
            lambda c: c["candidate_sources"].update(grid={"normals": [[1,0,0]], "position_fractions": [0]}),
            lambda c: c["candidate_sources"]["explicit"].append({"label":"x","point":[.2,0,0],"normal":[1,0,0]}),
            lambda c: c["candidate_sources"]["explicit"][0].update(unrecognized=True),
            lambda c: c["candidate_sources"].update(grid={"normals": [[0,0,1]], "position_fractions": [.5]}),
        ):
            config = copy.deepcopy(self.config); mutate(config)
            with self.subTest(config=config), self.assertRaises(ValueError):
                candidates.build_candidate_catalog(config)

    def test_nearby_planes_are_warned_not_merged_and_huge_normals_are_safe(self):
        self.config["candidate_sources"]["explicit"] += [{"label":"near","point":[1e-14,0,0],"normal":[1e308,0,0]}]
        catalog = self.catalog()
        self.assertEqual(len(catalog["candidates"]), 2)
        self.assertTrue(any(d["code"] == "near_duplicate_not_merged" for d in catalog["diagnostics"]))

    def test_closed_original_is_allowed_and_referenced_bbox_has_explicit_policy(self):
        self.config["original_mesh"] = str(ROOT / "mesh_plane_cut/examples/octahedron.msh")
        info = candidates.describe_input(self.config)
        self.assertEqual(info["validation"]["boundary_edge_count"], 0)
        self.assertAlmostEqual(info["A_input"], 4*np.sqrt(3))
        self.assertAlmostEqual(info["L_input"], np.sqrt(12))
        self.assertIn("referenced", info["bbox_policy"])

    def test_common_transform_scales_area_and_diagonal_once(self):
        self.config["batch_config"]["coordinates"] = {"mode":"explicit","scale":3.,"translation":[4,5,6],
            "input_unit":"input_u","distance_unit":"design_u"}
        info = candidates.describe_input(self.config)
        self.assertEqual(info["A_design"], info["A_input"]*9)
        self.assertEqual(info["L_design"], info["L_input"]*3)
        self.assertEqual(info["common_transform"]["translation"], [4,5,6])

    def test_real_cutter_freezes_full_parts_and_committed_cut_without_mutating_input(self):
        self.require_cutter()
        before = file_sha256(self.config["original_mesh"])
        result = self.prepare()
        self.assertEqual(result["cut"]["status"], "valid")
        self.assertEqual(result["precheck"]["status"], "accepted")
        self.assertEqual(set(result["expected_ids"]), {"positive", "negative"})
        self.assertTrue(result["coverage"]["verified"])
        self.assertTrue(result["coverage"]["source_face_nonoverlap_checked"])
        self.assertAlmostEqual(result["cut_length_input"], 2.)
        self.assertTrue(validate_artifact(result["cut"]["artifact_dir"],layer="cut",key=result["cut_key"])["valid"])
        parts = candidates.load_prepared_parts(result["manifest_path"])
        self.assertTrue(all(p.validation["valid"] for p in parts))
        self.assertEqual(file_sha256(self.config["original_mesh"]), before)
        for record, part in zip(result["parts"], parts):
            self.assertEqual(record["part_id"],part.id)
            self.assertEqual(record["side"],part.input_info["provenance"]["side"])
            self.assertEqual(record["area_design"],part.validation["area"])

    def test_paths_with_spaces_and_cut_output_not_precreated(self):
        self.require_cutter()
        original=self.directory/"original target with spaces.msh"
        executable=self.directory/"cutter executable with spaces"
        shutil.copy2(self.config["original_mesh"],original)
        shutil.copy2(self.config["cutter"]["executable"],executable)
        self.config["original_mesh"]=str(original);self.config["cutter"]["executable"]=str(executable)
        result=self.prepare("candidate with spaces")
        self.assertEqual(result["precheck"]["status"],"accepted")
        request=result["cut"]["process"]["request"]
        self.assertFalse(request["shell"])
        self.assertEqual(Path(request["argv"][2]),original.resolve())
        with self.assertRaises(FileExistsError):
            c=self.catalog()["candidates"][0]
            candidates.run_cutter(c,self.config,result["cut"]["cut_directory"],log_path=self.directory/"never.log")

    def test_qem_flip_is_forwarded_only_to_repair_and_has_separate_cache(self):
        self.use_boundary_repair()
        legacy = self.prepare("short-edge")
        self.config["cutter"]["repair_method"] = "qem-flip"
        qem = self.prepare("qem-flip")
        self.assertEqual(qem["boundary_repair"]["status"], "applied")
        self.assertEqual(qem["boundary_repair"]["diagnostics"]["method"], "qem-flip")
        self.assertNotEqual(qem["cut_key"], legacy["cut_key"])
        self.assertEqual(qem["output_hashes"], legacy["output_hashes"])
        raw_args = qem["cut"]["process"]["request"]["argv"]
        self.assertIn("--no-repair", raw_args)
        self.assertNotIn("--repair-method", raw_args)
        self.assertEqual(qem["boundary_repair"]["process"]["request"]["argv"][-2:],
                         ["--repair-method", "qem-flip"])

    def test_cutter_failure_signal_timeout_and_missing_metadata_are_distinct(self):
        self.require_cutter()
        variants = [
            ({"returncode":1,"signal":None,"timed_out":False},"failed"),
            ({"returncode":-11,"signal":11,"timed_out":False},"failed"),
            ({"returncode":-15,"signal":15,"timed_out":True},"failed"),
            ({"returncode":0,"signal":None,"timed_out":False},"failed"),
        ]
        for i,(process,status) in enumerate(variants):
            def fake(argv,**kwargs):
                output=Path(argv[argv.index("--output-dir")+1]);self.assertFalse(output.exists())
                Path(kwargs["log_path"]).write_text("fake fixture")
                return dict(process)
            result=self.prepare(f"variant_{i}",cutter_runner=fake)
            self.assertEqual(result["cut"]["status"],status)
            self.assertEqual(result["precheck"]["status"],"rejected")
            if i<3:self.assertEqual(result["cut"]["process"]["returncode"],process["returncode"])

    def test_no_effective_split_and_tiny_parts_are_not_removed(self):
        self.require_cutter()
        self.config["candidate_sources"]["explicit"][0]["point"]=[10,0,0]
        result=self.prepare("outside")
        self.assertEqual(result["cut"]["status"],"no_effective_split")
        self.assertEqual(result["precheck"]["status"],"rejected")
        self.assertEqual(len(result["expected_ids"]),1)
        self.config["candidate_sources"]["explicit"][0]["point"]=[.99,0,0]
        result=self.prepare("tiny")
        self.assertEqual(len(result["expected_ids"]),2)
        self.assertEqual(result["precheck"]["status"],"rejected")
        self.assertIn("part_area_ratio_below_limit",[r["code"] for r in result["precheck"]["reasons"]])

    def test_closed_uncut_baseline_is_rejected_but_retained(self):
        self.config["original_mesh"] = str(ROOT/"mesh_plane_cut/examples/octahedron.msh")
        self.config["candidate_sources"]={"include_uncut_baseline":True}
        result=self.prepare()
        self.assertEqual(result["cut"]["status"],"not_requested")
        self.assertEqual(result["expected_ids"],["uncut"])
        self.assertEqual(result["precheck"]["status"],"rejected")
        self.assertIn("disk_topology_required",[r["code"] for r in result["precheck"]["reasons"]])

    def test_cut_cache_reuse_does_not_call_cutter_and_revalidates_payload(self):
        self.require_cutter()
        first=self.prepare("first")
        def forbidden(*args,**kwargs):raise AssertionError("cutter must not run on verified hit")
        second=self.prepare("second",cutter_runner=forbidden,reuse_cut_artifact=first["cut"]["artifact_dir"])
        self.assertEqual(second["precheck"]["status"],"accepted")
        self.assertEqual(second["reuse"]["cut"],"reused")
        payload=Path(first["cut"]["cut_directory"])/"positive.msh"
        payload.write_text(payload.read_text()+"\ncorrupt\n")
        third=self.prepare("third",cutter_runner=forbidden,reuse_cut_artifact=first["cut"]["artifact_dir"])
        self.assertEqual(third["precheck"]["status"],"rejected")
        self.assertIn("validation",third["precheck"]["reasons"][0]["message"])

    def test_prepared_part_bytes_are_validated_before_reloading(self):
        self.require_cutter();result=self.prepare()
        part=result["parts"][0];Path(part["npz_path"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"hash mismatch"):
            candidates.load_prepared_parts(result)

    def test_boundary_repair_keeps_exact_target_and_validates_solver_mesh(self):
        self.use_boundary_repair()
        result = self.prepare("paired")
        self.assertEqual(result["precheck"]["status"], "accepted")
        self.assertTrue(result["coverage"]["verified"])
        self.assertEqual(result["boundary_repair"]["status"], "applied")
        self.assertGreater(result["boundary_repair"]["diagnostics"]["shared_edge_collapses"], 0)
        self.assertEqual(result["comparison_target_source"], "unrepaired_reference_cut")
        self.assertEqual(json.loads(Path(result["cut_metadata_path"]).read_text())["schema_version"], 1)
        self.assertEqual(json.loads(Path(result["solver_cut_metadata_path"]).read_text())["schema_version"], 2)
        self.assertIn("--no-repair", result["cut"]["process"]["request"]["argv"])
        self.assertNotIn("--no-repair", result["boundary_repair"]["process"]["request"]["argv"])
        self.assertAlmostEqual(sum(p["area_input"] for p in result["parts"]), result["coverage"]["A_input"])
        for record, part in zip(result["parts"], candidates.load_prepared_parts(result)):
            self.assertNotEqual(record["reference_npz_sha256"], record["npz_sha256"])
            self.assertNotEqual(record["area_design"], record["solver_area_design"])
            self.assertEqual(record["solver_area_design"], part.validation["area"])
            self.assertEqual(record["reference_part_id"], record["part_id"])
            self.assertEqual(part.input_info["provenance"]["schema_version"], 2)

        changed = copy.deepcopy(result)
        del changed["parts"][0]["reference_npz_sha256"]
        with self.assertRaisesRegex(ValueError, "missing a paired reference"):
            candidates.load_prepared_parts(changed)
        Path(result["parts"][0]["reference_npz_path"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "reference target hash mismatch"):
            candidates.load_prepared_parts(result)

    def test_paired_cut_cache_commits_both_meshes_and_separates_unrepaired_mode(self):
        self.use_boundary_repair()
        first = self.prepare("first_paired")
        source = first["cut"]["artifact_dir"]
        cache = validate_artifact(source, layer="cut", key=first["cut_key"])
        self.assertTrue(cache["valid"])
        self.assertIn("cut/positive.msh", cache["manifest"]["files"])
        self.assertIn("repaired_cut/positive.msh", cache["manifest"]["files"])
        def forbidden(*args, **kwargs):
            self.fail("cutter must not run on a verified paired hit")
        second = self.prepare("second_paired", cutter_runner=forbidden, reuse_cut_artifact=source)
        self.assertEqual(second["precheck"]["status"], "accepted")
        self.assertTrue(second["boundary_repair"]["process"]["reused"])
        self.assertEqual(second["boundary_repair"]["status"], "applied")
        self.config["cutter"]["repair_boundary"] = False
        exact = self.prepare("exact")
        self.assertNotEqual(exact["cut_key"], first["cut_key"])
        self.assertEqual(exact["boundary_repair"]["status"], "disabled")
        self.assertFalse(any("reference_npz_path" in part for part in exact["parts"]))

        self.config["cutter"]["repair_boundary"] = True
        wrong_mode = self.prepare("wrong_mode", cutter_runner=forbidden, reuse_cut_artifact=exact["cut"]["artifact_dir"])
        self.assertEqual(wrong_mode["precheck"]["status"], "rejected")
        self.assertIn("fingerprint mismatch", wrong_mode["precheck"]["reasons"][0]["message"])
        (Path(first["boundary_repair"]["cut_directory"]) / "positive.msh").write_text("corrupt")
        corrupt = self.prepare("corrupt", cutter_runner=forbidden, reuse_cut_artifact=source)
        self.assertEqual(corrupt["precheck"]["status"], "rejected")
        self.assertIn("repaired_cut/positive.msh", corrupt["precheck"]["reasons"][0]["message"])

    def test_failed_repair_does_not_fall_back_to_the_exact_cut(self):
        self.use_boundary_repair()
        def fail_repair(argv, **kwargs):
            if "--no-repair" not in argv:
                return {"returncode": 1}
            return run_process(argv, **kwargs)
        result = self.prepare(cutter_runner=fail_repair)
        self.assertEqual(result["cut"]["status"], "valid")
        self.assertEqual(result["boundary_repair"]["status"], "failed")
        self.assertEqual(result["precheck"]["status"], "rejected")
        self.assertEqual(result["precheck"]["reasons"][0]["code"], "boundary_repair_process_failed")
        self.assertFalse(result["expected_ids"])
        self.assertFalse((Path(result["cut"]["artifact_dir"]) / "COMMITTED.json").exists())

    def test_boundary_repair_can_finish_with_unchanged_geometry(self):
        self.require_cutter()
        self.config["cutter"]["repair_boundary"] = True
        result = self.prepare()
        self.assertEqual(result["precheck"]["status"], "accepted")
        self.assertEqual(result["boundary_repair"]["status"], "unchanged")
        self.assertTrue(result["coverage"]["verified"])
        self.assertEqual(len(candidates.load_prepared_parts(result)), 2)
        for part in result["parts"]:
            self.assertEqual(part["npz_sha256"], part["reference_npz_sha256"])

    def test_repaired_component_matching_uses_provenance_over_component_order(self):
        def component(part_id, side, offset, ids):
            return Part(part_id, np.array([[offset, 0, 0], [offset+1, 0, 0], [offset, 1, 0]]),
                        np.array([[0, 1, 2]]),
                        {"provenance": {"side": side, "local_to_global": ids,
                                        "verification": {"source_geometry": True}}},
                        {"valid": True})

        first = component("positive_0", "positive", 0, [0, 1, 2])
        second = component("positive_1", "positive", 3, [3, 4, 5])
        other_side = component("negative", "negative", 0, [0, 1, 6])
        reference = [first, second, other_side]
        repaired = [component("positive_0", "positive", 3, [3, 4, 5]),
                    component("positive_1", "positive", 0, [0, 1, 2]), other_side]
        pairs = candidates.match_repaired_components(reference, repaired)
        self.assertIs(pairs["positive_0"], second)
        self.assertIs(pairs["positive_1"], first)
        with self.assertRaisesRegex(ValueError, "one-to-one correspondence"):
            candidates.match_repaired_components(reference, repaired[:1] + [other_side])
        repaired[0].vertices += 1
        with self.assertRaisesRegex(ValueError, "vertices do not match"):
            candidates.match_repaired_components(reference, repaired)

    def test_source_face_overlap_validator_detects_overlap(self):
        a=np.array([[0.,0],[1,0],[0,1]])
        self.assertAlmostEqual(candidates._overlap_area(a,a),.5)
        self.assertEqual(candidates._overlap_area(a,a+[2,0]),0)


if __name__ == "__main__":
    unittest.main()

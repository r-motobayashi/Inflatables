"""Fabrication inventories, adopted provenance and immutable ZIP publication."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from cut_configuration_cache import atomic_write_json, commit_artifact, file_sha256, fingerprint, read_json
from plane_cut_grid_search_export import (
    OPTIONAL_SVGS, PAYLOAD_FILES, REQUIRED_SVGS, export_fabrication_zip, freeze_fabrication,
)


SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0L1 1"/></svg>'


class FabricationExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.settings = {"enabled": True, "scale_factor": 1.15}
        self.cid = "cut_test"
        self.run = self.root / "candidates" / self.cid / "design_attempts/attempt_000/batch_results/run_example"
        self.row = {
            "candidate_id": self.cid, "plane": {"normal": [1, 0, 0], "point": [0, 0, 0]},
            "expected_ids": [], "parts": [], "observed_eligible": False, "verified_eligible": False,
        }
        self.selections, self.expected, self.sources = {}, [], {}
        self.run.mkdir(parents=True)
        atomic_write_json(self.run / "config.json", {"fabrication": self.settings})
        self.export_root = self.root / "exports"

    def add_part(self, side, component, *, optional=False, state="completed", saved_run=False,
                 inventory_edit=None, source_settings=None, attempt_id="attempt_000", prepared_source_digest="same"):
        pid = f"{side}_{component}"
        source_settings = source_settings or self.settings
        run = self.run if attempt_id == "attempt_000" else self.run.parents[2] / attempt_id / "batch_results/run_other"
        source = run / f"part_{len(self.expected):03d}"
        source.mkdir(parents=True)
        atomic_write_json(run / "config.json", {"fabrication": source_settings})
        directory = source / "fabrication"
        directory.mkdir()
        files = list(REQUIRED_SVGS) + ([OPTIONAL_SVGS[0]] if optional else [])
        for name in files:
            (directory / name).write_bytes(SVG)
        fabrication = {"status": state, "settings": source_settings, "path": str(directory),
                       "files": files if inventory_edit is None else inventory_edit(files),
                       "scale_applies_to": "fabrication_only"}
        record = {"part_id": pid, "final_surface_path": str(source / "final_surface.npz"),
                  "output_dir": str(source), "fabrication": fabrication}
        atomic_write_json(source / "status.json", record)
        atomic_write_json(source / "pipeline_result.json", record)
        transform = {"scale": 1., "translation": [0., 0., 0.], "input_unit": "test", "distance_unit": "test"}
        provenance = {"side": side, "metadata_path": str(run / "source-cut.json"), "metadata_sha256": "same"}
        atomic_write_json(source / "input_info.json", {"part_id": pid, "component_index": component,
                                                      "common_transform": transform, "provenance": provenance})
        for name in ("input_target", "design_target", "final_surface"):
            np.savez(source / f"{name}.npz", vertices=np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
                     faces=np.array([[0, 1, 2]]))
        artifact = self.root / "adopted" / pid
        artifact.mkdir(parents=True)
        for name in PAYLOAD_FILES.values():
            (artifact / name).write_bytes((source / name).read_bytes())
        design_key = "design-" + pid
        if saved_run:
            self.row["source_run"] = str(run)
            summary_path = run / "summary.json"
            summary = read_json(summary_path) if summary_path.exists() else {"run_dir": str(run), "results": []}
            summary["results"].append(record)
            atomic_write_json(summary_path, summary)
            design_key = None
        else:
            commit_artifact(
                artifact, layer="design", key=design_key, paths=PAYLOAD_FILES.values(),
                metadata={"candidate_id": self.cid, "part_id": pid, "source_dir": str(source),
                          "attempt_id": attempt_id, "geometry_hash": "input-array-hash",
                          "provenance_hash": fingerprint(provenance)},
            )
        self.selections[pid] = {"part_id": pid, "source_dir": str(artifact),
                                "artifact_dir": None if saved_run else str(artifact), "design_key": design_key,
                                "attempt_id": None if saved_run else attempt_id,
                                "original_source_dir": str(artifact)}
        self.row["expected_ids"].append(pid)
        self.row["parts"].append({"part_id": pid, "source_dir": str(artifact), "design_key": design_key,
                                  "hashes": {key: file_sha256(source / name) for key, name in PAYLOAD_FILES.items()}})
        prepared_provenance = {**provenance, "metadata_path": str(self.root / "prepared-cut.json"),
                               "metadata_sha256": prepared_source_digest}
        prepared_info = self.root / f"prepared_{pid}.json"
        atomic_write_json(prepared_info, {"part_id": pid, "input_info": {"provenance": prepared_provenance,
                                                                      "common_transform": transform}})
        self.expected.append({"part_id": pid, "side": side, "component_index": component,
                              "geometry_hash": "input-array-hash", "provenance_hash": fingerprint(prepared_provenance),
                              "input_info_path": str(prepared_info), "input_info_sha256": file_sha256(prepared_info)})
        self.sources[pid] = source
        return source

    def freeze(self):
        return {**self.row, **freeze_fabrication(self.row, self.selections, self.expected, self.settings)}

    def export(self, row):
        return export_fabrication_zip(row, output_root=self.export_root,
                                      metadata={"experiment_id": "experiment-test", "report_id": "report-test"})

    def assert_incomplete(self, row, code, *, pid="positive_0", file=None):
        result = self.export(row)
        self.assertFalse(result["fabrication_complete"])
        self.assertIsNone(result["path"])
        self.assertFalse(self.export_root.exists())
        matching = [reason for reason in result["fabrication_reasons"]
                    if reason["code"] == code and reason["part_id"] == pid]
        self.assertTrue(matching, result["fabrication_reasons"])
        if file:
            self.assertEqual(matching[0]["file"], file)

    def test_mixed_attempt_components_and_byte_verified_zip(self):
        self.add_part("negative", 0)
        self.add_part("positive", 0, optional=True)
        self.add_part("positive", 1, attempt_id="attempt_001")
        self.selections["positive_1"]["attempt_id"] = "explicit_selection"
        self.row["parts"][2].update(quality={"optimization_quality": "nonconverged"},
                                    record={"convergence": {"final_equilibrium": {"success": True}},
                                            "saved_state_verification": {"status": "disabled"}})
        row = self.freeze()
        self.assertTrue(row["fabrication_complete"], row["fabrication_reasons"])
        self.assertFalse(row["observed_eligible"])
        before = {path: file_sha256(path) for path in self.run.parents[2].rglob("*") if path.is_file()}
        result = self.export(row)
        first = Path(result["path"])
        self.assertEqual(result["part_counts"], {"positive": 2, "negative": 1})
        self.assertEqual(result["file_counts"], {"positive": 7, "negative": 3})
        self.assertNotEqual(self.export(row)["path"], result["path"])
        with ZipFile(first) as archive:
            self.assertIsNone(archive.testzip())
            manifest = json.loads(archive.read("cut_parameters.json"))
            self.assertEqual(manifest["experiment_id"], "experiment-test")
            self.assertEqual(manifest["parts"][2]["attempt_id"], "attempt_001")
            self.assertEqual(manifest["parts"][2]["selection_attempt_id"], "explicit_selection")
            self.assertEqual(manifest["parts"][2]["convergence"]["quality"]["optimization_quality"], "nonconverged")
            self.assertEqual({name.split("/")[0] for name in archive.namelist()}, {"positive", "negative", "cut_parameters.json"})
            for entry in manifest["files"]:
                data = archive.read(entry["path"])
                self.assertEqual(data, Path(entry["source_file"]).read_bytes())
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
        self.assertEqual(before, {path: file_sha256(path) for path in before})

    def test_external_saved_run_uses_summary_identity(self):
        self.add_part("negative", 0, saved_run=True)
        self.add_part("positive", 0, saved_run=True)
        summary = read_json(self.run / "summary.json")
        summary["results"].reverse()
        atomic_write_json(self.run / "summary.json", summary)
        row = self.freeze()
        self.assertTrue(row["fabrication_complete"], row["fabrication_reasons"])
        self.assertEqual(self.export(row)["part_counts"], {"positive": 1, "negative": 1})

    def test_missing_required_with_complete_ranked_evaluation(self):
        self.add_part("negative", 0)
        source = self.add_part("positive", 0)
        (source / "fabrication" / REQUIRED_SVGS[1]).unlink()
        self.row.update(observed_eligible=True, observed_rank=1, normalized_rms=0.01)
        row = self.freeze()
        self.assertTrue(row["observed_eligible"])
        self.assert_incomplete(row, "missing_required_svg", file=REQUIRED_SVGS[1])

    def test_missing_inventory_optional_after_freeze(self):
        self.add_part("negative", 0)
        source = self.add_part("positive", 0, optional=True)
        row = self.freeze()
        self.assertTrue(row["fabrication_complete"])
        (source / "fabrication" / OPTIONAL_SVGS[0]).unlink()
        self.assert_incomplete(row, "missing_inventory_svg", file=OPTIONAL_SVGS[0])

    def test_valid_svg_edit_after_freeze(self):
        self.add_part("negative", 0)
        source = self.add_part("positive", 0)
        row = self.freeze()
        (source / "fabrication" / REQUIRED_SVGS[0]).write_bytes(SVG + b"\n")
        self.assert_incomplete(row, "svg_changed")

    def test_incomplete_report_keeps_original_diagnostics_and_rechecks_other_parts(self):
        negative = self.add_part("negative", 0, optional=True)
        positive = self.add_part("positive", 0)
        missing = positive / "fabrication" / REQUIRED_SVGS[0]
        missing.unlink()
        row = self.freeze()
        missing.write_bytes(SVG)
        (negative / "fabrication" / OPTIONAL_SVGS[0]).unlink()
        self.assert_incomplete(row, "missing_required_svg", file=REQUIRED_SVGS[0])
        self.assert_incomplete(row, "missing_inventory_svg", pid="negative_0", file=OPTIONAL_SVGS[0])

    def test_partial_disabled_and_not_run_remain_distinct(self):
        self.add_part("negative", 0, state="failed")
        self.add_part("positive", 0, state="disabled")
        self.add_part("positive", 1, state="not_run")
        row = self.freeze()
        self.assert_incomplete(row, "fabrication_failed", pid="negative_0")
        self.assert_incomplete(row, "disabled")
        self.assert_incomplete(row, "not_run", pid="positive_1")

    def test_cached_settings_must_match(self):
        self.add_part("negative", 0)
        self.add_part("positive", 0, attempt_id="attempt_001", source_settings={"enabled": True, "scale_factor": 2})
        row = self.freeze()
        self.assert_incomplete(row, "settings_mismatch")
        self.assertEqual(row["fabrication_parts"][1]["settings"]["scale_factor"], 2)

    def test_cached_metadata_location_can_change_but_content_must_match(self):
        self.add_part("negative", 0)
        self.add_part("positive", 0, prepared_source_digest="different")
        row = self.freeze()
        self.assert_incomplete(row, "provenance_unverified")
        self.assertIn("differs from the prepared part", row["fabrication_reasons"][0]["message"])

    def test_committed_source_removed(self):
        self.add_part("negative", 0)
        source = self.add_part("positive", 0)
        row = self.freeze()
        source.rename(source.with_name("old_part"))
        self.assert_incomplete(row, "source_missing")

    def test_escaping_inventory_and_svg_symlink(self):
        negative = self.add_part("negative", 0)
        positive = self.add_part("positive", 0, inventory_edit=lambda paths: [*paths, "../other.svg"])
        link = positive / "fabrication" / REQUIRED_SVGS[1]
        link.unlink()
        link.symlink_to(negative / "fabrication" / REQUIRED_SVGS[1])
        row = self.freeze()
        self.assert_incomplete(row, "invalid_inventory_path", file="../other.svg")
        self.assert_incomplete(row, "invalid_svg", file=REQUIRED_SVGS[1])

    def test_corrupt_xml_and_changed_source_attempt(self):
        self.add_part("negative", 0)
        source = self.add_part("positive", 0)
        (source / "fabrication" / REQUIRED_SVGS[0]).write_text("<html/>", encoding="utf-8")
        self.assert_incomplete(self.freeze(), "invalid_svg", file=REQUIRED_SVGS[0])
        self.selections["positive_0"]["attempt_id"] = "attempt_005"
        self.assert_incomplete(self.freeze(), "provenance_unverified")


if __name__ == "__main__":
    unittest.main()

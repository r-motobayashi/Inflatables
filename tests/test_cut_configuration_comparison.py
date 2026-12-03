"""Saved-only comparison: paired targets, coverage, quality and renderer adapter."""
import copy
from pathlib import Path
import pickle
import unittest
from unittest.mock import patch
import numpy as np
import test_cut_configuration_batch as fixtures
from cut_configuration_cache import read_json,atomic_write_json,file_sha256
import cut_configuration_comparison as comparison
import cut_configuration_batch as batch


class ComparisonTests(unittest.TestCase):
    setUp=fixtures.CampaignTests.setUp
    def compute(self,scale=1):
        cfg=copy.deepcopy(self.config)
        cfg['candidate_sources']['explicit']=cfg['candidate_sources']['explicit'][:1]
        cfg['batch_overrides']['coordinates'].update(mode='explicit',scale=scale,translation=[2,4,6])
        prepared=batch.prepare_campaign(cfg);campaign=Path(prepared['campaign_dir'])
        def offset(config,parts,attempt):
            fixtures.saved_adapter(config,parts,attempt)
            for source in batch._worker_sources(attempt).values():
                for name,delta in [('final_surface',scale),('design_target',4*scale)]:
                    with np.load(source/f'{name}.npz') as data:v=data['vertices'].copy();f=data['faces'].copy()
                    v[:,2]+=delta;np.savez(source/f'{name}.npz',vertices=v,faces=f)
        batch.run_campaign(campaign,candidate_runner=offset)
        return campaign

    def compute_repaired(self):
        config = copy.deepcopy(self.config)
        config["original_mesh"] = str(fixtures.ROOT / "mesh_plane_cut/examples/octahedron.msh")
        config["cutter"] = {"repair_boundary": True}
        config["candidate_sources"]["explicit"] = [
            {"label": "near_vertex", "point": [1, 0, -.001], "normal": [.1, .2, 1]},
        ]
        prepared = batch.prepare_campaign(config)
        campaign = Path(prepared["campaign_dir"])
        state, = prepared["candidate_states"].values()
        self.assertEqual(state["precheck"]["status"], "accepted", state["precheck"])
        manifest = read_json(state["parts_manifest_path"])
        parts_by_id = {part["part_id"]: part for part in manifest["parts"]}

        def save_geometry(config, solver_parts, attempt):
            fixtures.saved_adapter(config, solver_parts, attempt)
            solver_sources = batch._worker_sources(attempt)
            changed = False
            for part in solver_parts:
                raw_path = parts_by_id[part.id]["reference_npz_path"]
                with np.load(raw_path, allow_pickle=False) as reference:
                    vertices, faces = reference["vertices"], reference["faces"]
                    changed |= not np.array_equal(faces, part.faces) or not np.array_equal(vertices, part.vertices)
                    # Only scoring against the frozen raw target gives zero error.
                    np.savez(solver_sources[part.id] / "final_surface.npz", vertices=vertices, faces=faces)
            self.assertTrue(changed, "Fixture must change the solver geometry")

        computed = batch.run_campaign(campaign, candidate_runner=save_geometry)
        state, = computed["candidate_states"].values()
        self.assertEqual(set(state["selected_parts"]), set(parts_by_id), state["failures"])
        return campaign, parts_by_id

    def test_paired_input_target_scaling_and_saved_only_view(self):
        normalized=[]
        for scale in (1,2):
            campaign=self.compute(scale)
            with patch('inverse_design_batch.run_batch',side_effect=AssertionError('solver called')), \
                 patch.object(batch,'run_process',side_effect=AssertionError('process called')), \
                 patch.object(pickle,'load',side_effect=AssertionError('pickle loaded')):
                report=comparison.compare_campaign(campaign,campaign/'reports/offset')
                row=report['candidates'][0]
                self.assertTrue(row['observed_eligible']);self.assertAlmostEqual(row['symmetric_rms'],scale)
                self.assertAlmostEqual(row['S_design_forward_rms'],3*scale)
                normalized.append(row['normalized_rms'])
                view=comparison.build_comparison_view(report,color_mode='error')
                self.assertIsNotNone(view.current)
                self.assertEqual(view.current.scene['target_kind'],'S_input')
                self.assertEqual(view.current.render_transform['scale'][0],view.render_transform['scale'])
                view.close();self.assertTrue(view.closed)
        self.assertAlmostEqual(*normalized)

    def test_missing_part_cannot_rank_even_when_remaining_error_is_zero(self):
        campaign=self.compute();manifest=read_json(campaign/'campaign_manifest.json')
        state=next(iter(manifest['candidate_states'].values()))
        state['selected_parts'].pop(next(iter(state['selected_parts'])))
        atomic_write_json(Path(state['candidate_dir'])/'candidate_result.json',state)
        report=comparison.compare_campaign(campaign,campaign/'reports/missing')
        row=report['candidates'][0]
        self.assertFalse(row['observed_eligible']);self.assertIsNone(row['observed_rank'])
        self.assertEqual(len(row['missing_ids']),1)
        bundle=read_json(Path(row['view_dir'])/'summary.json')
        self.assertEqual(len(bundle['results']),2)

    def test_changed_committed_payload_is_rejected(self):
        campaign=self.compute();state=next(iter(read_json(campaign/'campaign_manifest.json')['candidate_states'].values()))
        entry=next(iter(state['selected_parts'].values()));source=Path(entry['source_dir'])
        with np.load(source/'final_surface.npz') as data:v=data['vertices'].copy();f=data['faces'].copy()
        v[:,2]+=.01;np.savez(source/'final_surface.npz',vertices=v,faces=f)
        report=comparison.compare_campaign(campaign,campaign/'reports/tampered')
        self.assertFalse(report['candidates'][0]['observed_eligible'])
        self.assertIn('integrity',str(report['candidates'][0]['parts']))

    def test_repaired_campaign_scores_and_displays_exact_reference(self):
        campaign, expected = self.compute_repaired()
        with patch.object(batch, "run_process", side_effect=AssertionError("process called")):
            report = comparison.compare_campaign(campaign, campaign / "reports/repaired")
        row, = report["candidates"]
        self.assertEqual(row["comparison_target_source"], "unrepaired_reference_cut")
        self.assertTrue(row["observed_eligible"])
        self.assertAlmostEqual(row["coverage_input"], 1)
        self.assertAlmostEqual(row["symmetric_rms"], 0)
        self.assertGreater(row["S_design_forward_rms"], 0)
        for index, part in enumerate(row["parts"]):
            reference = Path(expected[part["part_id"]]["reference_npz_path"])
            self.assertEqual(part["reference_target_path"], str(reference))
            self.assertEqual(part["hashes"]["reference_target"], file_sha256(reference))
            bundle = Path(row["view_dir"]) / f"part_{index:03d}"
            self.assertEqual(file_sha256(bundle / "input_target.npz"), file_sha256(reference))
            self.assertTrue((bundle / "solver_input_target.npz").is_file())

    def test_repaired_campaign_rejects_changed_solver_and_reference_arrays(self):
        campaign, expected = self.compute_repaired()
        part = next(iter(expected.values()))
        for key, message in (("npz_path", "Frozen prepared solver input changed"),
                             ("reference_npz_path", "Frozen unmodified comparison target changed")):
            with self.subTest(key=key):
                path = Path(part[key])
                original = path.read_bytes()
                path.write_bytes(original + b"changed digest")
                try:
                    report = comparison.compare_campaign(campaign, campaign / "reports" / key)
                    row, = report["candidates"]
                    self.assertFalse(row["observed_eligible"])
                    self.assertIsNone(row["observed_rank"])
                    index, diagnostic = next((i, p) for i, p in enumerate(row["parts"])
                                             if p["part_id"] == part["part_id"])
                    self.assertEqual(diagnostic["evaluation"], "invalid")
                    self.assertTrue(any(message in reason for reason in diagnostic["reasons"]))
                    bundle = Path(row["view_dir"]) / f"part_{index:03d}"
                    self.assertFalse((bundle / "input_target.npz").exists())
                    self.assertTrue((bundle / "solver_input_target.npz").is_file())
                finally:
                    path.write_bytes(original)

    def test_notebook_regression_with_explicit_comparison_opt_out(self):
        path=fixtures.ROOT/'python/Demos/CutConfigurationComparison.ipynb'
        nb=read_json(path);namespace={'__name__':'__main__'}
        with patch.object(batch,'prepare_campaign',side_effect=AssertionError('prepare called')), \
             patch.object(batch,'run_campaign',side_effect=AssertionError('run called')), \
             patch.object(batch,'resume_campaign',side_effect=AssertionError('resume called')), \
             patch.object(comparison,'compare_campaign',side_effect=AssertionError('compare called')), \
             patch('cut_configuration_saved_runs.compare_saved_runs',side_effect=AssertionError('saved comparison called')):
            for cell in nb['cells']:
                if cell['cell_type'] != 'code':
                    continue
                source = ''.join(cell['source'])
                if cell['id'] == 'cut-comparison-13':
                    source = source.replace('COMPARE = True', 'COMPARE = False', 1)
                exec(compile(source, str(path), 'exec'), namespace)
        for key in ('PREPARE','RUN','RESUME','COMPARE','SHOW'):self.assertFalse(namespace[key])

if __name__=='__main__':unittest.main()

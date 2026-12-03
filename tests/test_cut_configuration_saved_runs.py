"""Saved-run import tests: real cuts, synthetic final shapes, no inverse solver."""
import copy
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT / '3rdparty/MeshFEM/python'))
import inverse_design_batch as batch
import cut_configuration_saved_runs as saved
import cut_configuration_comparison as comparison
from inverse_design_batch_inputs import load_parts


class SavedRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.original = self.root / 'original.msh'
        shutil.copy2(ROOT / 'mesh_plane_cut/examples/square.msh', self.original)

    def make_run(self, label, point=0, offset=.1, snapshot=False, custom_ids=False,
                 normal=(1, 0, 0), no_repair=False):
        cut = self.root / (label + '_cut')
        point = (point, 0, 0) if np.isscalar(point) else point
        subprocess.run([str(ROOT / 'mesh_plane_cut/build/mesh_plane_cut'), '--input', str(self.original),
                        '--point', *map(str, point), '--normal', *map(str, normal), '--output-dir', str(cut),
                        *(['--no-repair'] if no_repair else [])],
                       check=True, capture_output=True)
        cfg = batch.default_config()
        cfg.update(original_mesh=str(self.original), metadata_path=str(cut / 'cut_metadata.json'),
                   output_root=str(self.root), _base_dir=str(self.root))
        cfg['coordinates'].update(input_unit='u', distance_unit='u')
        cfg['evaluation'].update(sample_count=30, seed=42, save_plot=False)
        if custom_ids:
            cfg['parts'] = [{'id': 'custom_' + name, 'path': str(cut / (name + '.msh')),
                             'metadata_side': name} for name in ('positive', 'negative')]
        parts = load_parts(cfg)
        run = self.root / label
        run.mkdir()
        batch.write_json(run / 'config.json', cfg)
        records = []
        for i, part in enumerate(parts):
            dest = run / f'part_{i:03d}'
            dest.mkdir()
            info = copy.deepcopy(part.input_info)
            info['part_id'] = part.id
            batch.write_json(dest / 'input_info.json', info)
            for name in ('input_target', 'design_target', 'final_surface'):
                v = part.vertices.copy()
                if name == 'final_surface': v[:, 2] += offset
                np.savez(dest / (name + '.npz'), vertices=v, faces=part.faces)
            status = {'part_id': part.id, 'status': 'completed', 'completed': True,
                      'output_dir': str(dest), 'final_surface_path': str(dest / 'final_surface.npz'),
                      'final_fitting_weight': 1e-8,
                      'convergence': {'final_equilibrium': {'success': True},
                          'regularized_parameterization': [{'success': True}],
                          'design_optimization': [{'success': True}, {'success': True}]}}
            for name in ('status.json', 'pipeline_result.json'): batch.write_json(dest / name, status)
            records.append(status)
        batch.write_json(run / 'summary.json', {'results': records, 'part_count': len(parts)})
        if snapshot:
            with patch('cut_configuration_cache.collect_environment', return_value={'fingerprint': 'test_env'}):
                saved.snapshot_batch_inputs(run, cfg, parts)
        return {'label': label, 'run_dir': str(run)}, parts

    def compare(self, entries, name='comparison'):
        with patch.object(batch, 'run_batch', side_effect=AssertionError('solver called')), \
             patch.object(saved, 'run_cutter', side_effect=AssertionError('cut called')), \
             patch.object(pickle, 'load', side_effect=AssertionError('pickle called')):
            return saved.compare_saved_runs(entries, self.root / name)

    def test_old_runs_rank_by_error_without_recutting_and_preserve_sources(self):
        a, _ = self.make_run('a', -.2, .2, custom_ids=True)
        b, _ = self.make_run('b', .2, .1)
        before = {p: saved._hash(p) for e in (a, b) for p in Path(e['run_dir']).rglob('*') if p.is_file()}
        report = self.compare([a, b])
        rows = report['candidates']
        self.assertEqual(len(report['groups']), 1)
        self.assertEqual([r['observed_rank'] for r in rows], [2, 1])
        self.assertTrue(all(r['verified_rank'] is None for r in rows))
        self.assertAlmostEqual(rows[0]['symmetric_rms'], .2)
        self.assertAlmostEqual(rows[1]['symmetric_rms'], .1)
        self.assertEqual(before, {p: saved._hash(p) for p in before})
        view = comparison.build_comparison_view(report)
        self.assertIsNotNone(view.current)
        view.close()
        self.assertFalse(list(Path(report['report_dir']).rglob('*.pkl*')))

    def test_repaired_run_scores_and_displays_the_unmodified_reference_cut(self):
        shutil.copy2(ROOT / 'mesh_plane_cut/examples/octahedron.msh', self.original)
        plane = dict(point=(1, 0, -.001), normal=(.1, .2, 1))
        raw, raw_parts = self.make_run('raw', no_repair=True, snapshot=True, **plane)
        repaired, repaired_parts = self.make_run('repaired', snapshot=True, custom_ids=True, **plane)
        self.assertTrue(any(not np.array_equal(a.faces, b.faces) for a, b in zip(raw_parts, repaired_parts)))
        # Use the exact-cut geometry as a synthetic final shape. Only the
        # unmodified reference target gives zero error for both parts.
        for i, part in enumerate(raw_parts):
            dest = Path(repaired['run_dir']) / f'part_{i:03d}'
            np.savez(dest / 'final_surface.npz', vertices=part.vertices, faces=part.faces)
        with patch.object(batch, 'run_batch', side_effect=AssertionError('solver called')), \
             patch.object(saved, 'run_cutter', wraps=saved.run_cutter) as cutter:
            report = saved.compare_saved_runs([raw, repaired], self.root / 'comparison')
        self.assertEqual(cutter.call_count, 1)
        self.assertEqual(len(report['groups']), 1)
        row = report['candidates'][1]
        self.assertEqual(row['comparison_target_source'], 'unrepaired_reference_cut')
        self.assertEqual(row['observed_rank'], 1)
        self.assertAlmostEqual(row['coverage_input'], 1)
        self.assertAlmostEqual(row['symmetric_rms'], 0)
        for i, part in enumerate(raw_parts):
            dest = Path(row['view_dir']) / f'part_{i:03d}'
            vertices, faces, _ = saved._surface(dest / 'input_target.npz', 'comparison view target')
            np.testing.assert_array_equal(vertices, part.vertices)
            np.testing.assert_array_equal(faces, part.faces)
            self.assertTrue((dest / 'solver_input_target.npz').is_file())

    def test_new_snapshots_survive_input_removal_and_enable_verified_rank(self):
        a, _ = self.make_run('a', snapshot=True)
        shutil.rmtree(self.root / 'a_cut')
        self.original.unlink()
        moved = self.root / 'moved_run'
        Path(a['run_dir']).rename(moved)
        a['run_dir'] = str(moved)
        row = self.compare([a])['candidates'][0]
        self.assertEqual(row['verified_rank'], 1)
        self.assertEqual(row['conditions_evidence'], 'captured_at_run_start')

    def test_incomplete_and_failed_equilibrium_never_rank(self):
        a, _ = self.make_run('missing')
        shutil.rmtree(Path(a['run_dir']) / 'part_001')
        b, _ = self.make_run('failed', .2)
        for file in ('status.json', 'pipeline_result.json'):
            p = Path(b['run_dir']) / 'part_000' / file
            d = saved._json(p); d['convergence']['final_equilibrium']['success'] = False
            batch.write_json(p, d)
        report = self.compare([a, b])
        self.assertTrue(all(r['observed_rank'] is None for r in report['candidates']))
        self.assertEqual(len(report['candidates'][0]['expected_ids']), 2)
        self.assertLess(report['candidates'][0]['coverage_input'], 1)

    def test_different_frequency_gets_separate_group(self):
        a, _ = self.make_run('a')
        b, _ = self.make_run('b', .2)
        p = Path(b['run_dir']) / 'config.json'
        cfg = saved._json(p); cfg['pipeline']['stripe_frequency'] = .3
        batch.write_json(p, cfg)
        self.assertEqual(len(self.compare([a, b])['groups']), 2)

    def test_wrong_cut_input_and_changed_snapshot_rejected(self):
        a, _ = self.make_run('a')
        b, _ = self.make_run('b', .2)
        a['metadata_path'] = str(self.root / 'b_cut/cut_metadata.json')
        with self.assertRaisesRegex(ValueError, 'match'):
            self.compare([a], 'wrong_cut')
        self.assertFalse((self.root / 'wrong_cut').exists())
        c, _ = self.make_run('c', snapshot=True)
        p = Path(c['run_dir']) / 'config.json'
        cfg = saved._json(p); cfg['pipeline']['stripe_frequency'] = .3
        batch.write_json(p, cfg)
        with self.assertRaisesRegex(ValueError, 'settings changed'):
            self.compare([c], 'tampered')

    def test_old_runs_can_supply_metadata_afterwards(self):
        a, _ = self.make_run('a')
        run = Path(a['run_dir'])
        cfg = saved._json(run / 'config.json'); cfg['metadata_path'] = None
        batch.write_json(run / 'config.json', cfg)
        for p in run.glob('part_*/input_info.json'):
            info = saved._json(p); info['provenance'] = {'available': False}
            batch.write_json(p, info)
        a['metadata_path'] = str(self.root / 'a_cut/cut_metadata.json')
        self.assertEqual(self.compare([a])['candidates'][0]['observed_rank'], 1)

    def test_imported_campaign_cannot_run_and_payload_changes_fail(self):
        a, _ = self.make_run('a')
        campaign = saved.prepare_saved_runs([a], self.root / 'imported')
        import cut_configuration_batch
        with self.assertRaisesRegex(ValueError, 'comparison-only'):
            cut_configuration_batch.run_campaign(campaign)
        manifest = saved._json(campaign / 'campaign_manifest.json')
        state = next(iter(manifest['candidate_states'].values()))
        p = Path(next(iter(state['selected_parts'].values()))['source_dir']) / 'final_surface.npz'
        with np.load(p) as data: v, f = data['vertices'].copy(), data['faces'].copy()
        v[:, 2] += 1; np.savez(p, vertices=v, faces=f)
        row = comparison.compare_campaign(campaign, self.root / 'bad_report')['candidates'][0]
        self.assertIsNone(row['observed_rank'])
        self.assertIn('payload changed', str(row['parts']))

    def test_batch_automatically_preserves_comparison_inputs(self):
        entry, parts = self.make_run('initial')
        config = saved._json(Path(entry['run_dir']) / 'config.json')
        with patch.object(batch, 'run_one_part', return_value={'part_id': parts[0].id, 'status': 'failed'}):
            summary = batch.run_batch(config, parts=parts[:1], pipeline_runner=lambda *args: None)
        run = Path(summary['run_dir'])
        snapshot = saved._snapshot(run)
        self.assertTrue(snapshot['available'])
        self.assertEqual(len(snapshot['parts']), 1)
        self.assertTrue((run / 'comparison_inputs/negative.msh').is_file())

    def test_output_inside_source_run_is_rejected_without_writes(self):
        entry, _ = self.make_run('initial')
        dest = Path(entry['run_dir']) / 'report'
        with self.assertRaisesRegex(ValueError, 'outside'):
            saved.compare_saved_runs([entry], dest)
        self.assertFalse(dest.exists())

if __name__ == '__main__':
    unittest.main()

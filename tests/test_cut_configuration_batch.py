"""Campaign integration using the real cutter and explicit saved-geometry adapter."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
import cut_configuration_batch as batch
import cut_configuration_comparison as comparison
from cut_configuration_cache import atomic_write_json, read_json


def saved_adapter(config, parts, attempt):
    root = Path(config['output_root'])/'run_fixture'
    root.mkdir(parents=True)
    atomic_write_json(root/'config.json',config)
    for i,part in enumerate(parts):
        directory=root/f'part_{i:03d}';directory.mkdir()
        info=copy.deepcopy(part.input_info);info['part_id']=part.id
        atomic_write_json(directory/'input_info.json',info)
        for name in ('final_surface','input_target','design_target'):
            np.savez(directory/f'{name}.npz',vertices=part.vertices,faces=part.faces)
        record={'part_id':part.id,'status':'success','completed':True,
                'convergence':{'final_equilibrium':{'success':True},
                    'regularized_parameterization':[{'success':True}],
                    'design_optimization':[{'success':True},{'success':True}]},
                'final_surface_path':str(directory/'final_surface.npz'),'final_fitting_weight':1e-8}
        atomic_write_json(directory/'status.json',record)
        atomic_write_json(directory/'pipeline_result.json',record)


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='cut campaign tests ');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.config={'original_mesh':str(ROOT/'mesh_plane_cut/examples/square.msh'),
            'batch_template':str(ROOT/'python/Demos/inverse_design_batch_config.example.json'),
            'python_executable':str(ROOT/'.venv/bin/python'), 'output_root':str(self.root),
            'candidate_sources':{'explicit':[{'label':'left','point':[-.2,0,0],'normal':[1,0,0]},
                {'label':'right','point':[.2,0,0],'normal':[1,0,0]}]},
            'batch_overrides':{'coordinates':{'mode':'input','input_unit':'u','distance_unit':'u'},
                               'evaluation':{'sample_count':20,'save_plot':False}}}

    def prepare(self,config=None):
        return batch.prepare_campaign(config or self.config)

    def test_plan_has_no_outputs_aliases_and_standard_profile(self):
        config=copy.deepcopy(self.config)
        config['candidate_sources']['explicit'].append({'label':'alias','point':[-.2,4,2],'normal':[-2,0,0]})
        plan=batch.plan_campaign(config)
        self.assertEqual(len(plan['catalog']['candidates']),2)
        self.assertEqual(list(self.root.iterdir()),[])
        self.assertFalse(plan['config']['batch_config']['fabrication']['enabled'])
        self.assertTrue(plan['config']['batch_config']['execution']['isolate_parts'])

    def test_run_resume_comparison_cache_and_evaluation_only(self):
        prepared=self.prepare();campaign=prepared['campaign_dir'];calls=[]
        def runner(config,parts,attempt):
            calls.append([p.id for p in parts]);saved_adapter(config,parts,attempt)
        result=batch.run_campaign(campaign,candidate_runner=runner)
        self.assertEqual(len(calls),2)
        self.assertTrue(all(len(s['selected_parts'])==2 for s in result['candidate_states'].values()))
        resumed=batch.resume_campaign(campaign,candidate_runner=runner)
        self.assertEqual(len(calls),2)
        self.assertEqual(sum(s['reused_part_count'] for s in resumed['candidate_states'].values()),4)
        report=comparison.compare_campaign(campaign,Path(campaign)/'reports/first')
        self.assertEqual(len(report['groups']),1)
        self.assertTrue(all(r['observed_eligible'] and r['verified_eligible'] for r in report['candidates']))
        self.assertTrue(all(r['symmetric_rms']<1e-12 for r in report['candidates']))
        again=comparison.compare_campaign(campaign,Path(campaign)/'reports/same')
        changed=comparison.compare_campaign(campaign,Path(campaign)/'reports/new_seed',evaluation_overrides={'sample_count':30,'seed':123})
        self.assertEqual(len(calls),2)
        self.assertNotEqual(report['candidates'][0]['comparison_group'],changed['candidates'][0]['comparison_group'])
        self.assertFalse(list((Path(campaign)/'reports').rglob('*.pkl*')))
        other=copy.deepcopy(self.config);other['reuse']={'search_campaigns':[campaign]}
        second=self.prepare(other)
        reused=batch.run_campaign(second['campaign_dir'],candidate_runner=lambda *a:self.fail('unexpected compute'))
        self.assertEqual(sum(len(s['selected_parts']) for s in reused['candidate_states'].values()),4)
        self.assertEqual(sum(len(s['attempts']) for s in reused['candidate_states'].values()),0)

    def test_interrupt_preserves_completed_part_and_resumes_only_missing(self):
        config=copy.deepcopy(self.config);config['candidate_sources']['explicit']=config['candidate_sources']['explicit'][:1]
        campaign=self.prepare(config)['campaign_dir'];seen=[]
        def interrupted(config,parts,attempt):
            saved_adapter(config,parts[:1],attempt);raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):batch.run_campaign(campaign,candidate_runner=interrupted)
        state=next(iter(read_json(Path(campaign)/'campaign_manifest.json')['candidate_states'].values()))
        self.assertEqual(len(state['selected_parts']),1)
        def finish(config,parts,attempt):
            seen.extend(p.id for p in parts);saved_adapter(config,parts,attempt)
        result=batch.resume_campaign(campaign,candidate_runner=finish)
        self.assertEqual(len(seen),1)
        state=next(iter(result['candidate_states'].values()));self.assertEqual(len(state['attempts']),2)
        self.assertEqual(len(state['selected_parts']),2)

    def test_all_failed_report_and_config_frozen(self):
        config=copy.deepcopy(self.config);config['candidate_sources']['explicit'][0]['point']=[4,0,0]
        prepared=self.prepare(config);campaign=Path(prepared['campaign_dir'])
        report=comparison.compare_campaign(campaign,campaign/'reports/uncomputed')
        self.assertIsNone(report['observed_best_candidate_id'])
        self.assertEqual(len(report['failures']),2)
        path=campaign/'campaign_config.json';raw=read_json(path);raw['execution']['threads']=2;atomic_write_json(path,raw)
        with self.assertRaises(ValueError):batch.resume_campaign(campaign,candidate_runner=saved_adapter)

    def test_override_allowlist_and_quality(self):
        with self.assertRaises(ValueError):comparison._evaluation_spec({}, {'pressure':1})
        q=comparison.classify_quality({'convergence':{'final_equilibrium':{'success':True},'design_optimization':[{'message':'CONVERGENCE'}]}})
        self.assertEqual(q['optimization_quality'],'unknown')
        q=comparison.classify_quality({'convergence':{'final_equilibrium':{'success':True},'design_optimization':[{'message':'STOP: TOTAL NO. of ITERATIONS REACHED LIMIT'}]}})
        self.assertEqual(q['optimization_quality'],'nonconverged')

if __name__=='__main__':unittest.main()

"""Opt-in four-part native check; run explicitly, never by unittest discovery.

Creates a small curved mesh in a new output directory. Uses two independent cuts,
a duplicate alias and a deliberately rejected plane, reduced iteration budgets,
and one thread. Reports convergence honestly; no optimizer restore is involved.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
import cut_configuration_batch as batch
from cut_configuration_cache import atomic_write_json,read_json
from cut_configuration_comparison import compare_campaign


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',required=True)
    parser.add_argument('--repeat',action='store_true')
    args=parser.parse_args()
    output=Path(args.output_root).absolute();output.mkdir(parents=True,exist_ok=False)
    n=9;xy=np.linspace(-40,40,n)
    vertices=np.array([[x,y,.0018*(x*x+.7*y*y)] for y in xy for x in xy]);faces=[]
    for j in range(n-1):
        for i in range(n-1):
            a=j*n+i;faces.extend([[a,a+1,a+n+1],[a,a+n+1,a+n]])
    mesh=output/'curved_patch.msh'
    with mesh.open('w') as stream:
        stream.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n'+str(len(vertices))+'\n')
        for i,v in enumerate(vertices,1):stream.write(f'{i} {v[0]:.17g} {v[1]:.17g} {v[2]:.17g}\n')
        stream.write('$EndNodes\n$Elements\n'+str(len(faces))+'\n')
        for i,f in enumerate(faces,1):stream.write(f'{i} 2 0 {f[0]+1} {f[1]+1} {f[2]+1}\n')
        stream.write('$EndElements\n')
    config={'original_mesh':str(mesh),'batch_template':str(ROOT/'python/Demos/inverse_design_batch_config.example.json'),
        'python_executable':str(ROOT/'.venv/bin/python'),'output_root':str(output/'campaigns'),
        'candidate_sources':{'explicit':[{'label':'x_minus7','point':[-7,0,0],'normal':[1,0,0]},
            {'label':'x_plus6','point':[6,0,0],'normal':[1,0,0]},
            {'label':'alias_minus7','point':[-7,12,0],'normal':[-2,0,0]},
            {'label':'outside','point':[50,0,0],'normal':[1,0,0]}]},
        'batch_overrides':{'coordinates':{'mode':'input','input_unit':'test_unit','distance_unit':'test_unit'},
            'pipeline':{'loop_subdivisions':0,'local_global_iterations':100,'rparam_niter':30,
                'upsample_subdivisions':1,'stripe_frequency':.08,'min_contour_length':5,
                'tri_area':30,'inflation_niter':100,'design_max_iterations':2},
            'evaluation':{'sample_count':100,'seed':20261025,'save_plot':False}},
        'execution':{'threads':1,'candidate_timeout_seconds':240}}
    atomic_write_json(output/'specification.json',config)
    prepared=batch.prepare_campaign(config);campaign=Path(prepared['campaign_dir'])
    accepted=[s for s in prepared['candidate_states'].values() if s['precheck']['status']=='accepted']
    assert len(accepted)==2,[(s['label'],s['precheck']) for s in prepared['candidate_states'].values()]
    assert sum(len(s['expected_part_ids']) for s in accepted)==4
    started=time.monotonic();computed=batch.run_campaign(campaign)
    report=compare_campaign(campaign,campaign/'reports/base')
    before=sum(len(s['attempts']) for s in computed['candidate_states'].values())
    resumed=batch.resume_campaign(campaign)
    assert sum(len(s['attempts']) for s in resumed['candidate_states'].values())==before
    assert sum(s['reused_part_count'] for s in resumed['candidate_states'].values())==4, 'Not all four parts saved valid final equilibrium; inspect logs'
    alternate=compare_campaign(campaign,campaign/'reports/new_evaluation',evaluation_overrides={'sample_count':140,'seed':123})
    same=compare_campaign(campaign,campaign/'reports/reused_evaluation')
    assert all(p['evaluation_reuse']=='reused' for r in same['candidates'] for p in r['parts'] if p['evaluation']=='valid')
    verification={'schema_version':1,'campaign_dir':str(campaign),'elapsed_seconds':time.monotonic()-started,
        'native_part_count':4,'resume_new_attempt_count':0,'evaluation_only_new_attempt_count':0,
        'rows':[{k:r[k] for k in ('label','K','observed_eligible','verified_eligible','normalized_rms','optimization_quality','reasons')} for r in report['candidates']]}
    partial=batch.prepare_campaign(config)
    partial_campaign=partial['campaign_dir'];preserved=0
    for cid,state in computed['candidate_states'].items():
        for pid,entry in state['selected_parts'].items():
            if preserved < 3:
                batch.select_part_artifact(partial_campaign,cid,pid,entry['artifact_dir'],
                    reason='Native integration check: retain three completed parts and resume the missing fourth')
                preserved+=1
    partial_result=batch.resume_campaign(partial_campaign)
    partial_attempts=[a for state in partial_result['candidate_states'].values() for a in state['attempts']]
    assert len(partial_attempts)==1 and len(partial_attempts[0]['part_ids'])==1
    assert sum(len(state['selected_parts']) for state in partial_result['candidate_states'].values())==4
    compare_campaign(partial_campaign,Path(partial_campaign)/'reports/partial_resume')
    verification['native_partial_resume']={'campaign_dir':partial_campaign,'preserved_native_parts':3,
                                         'new_native_part_count':1,'all_native_parts_complete':True}
    if args.repeat:
        repeated=batch.prepare_campaign(config);batch.run_campaign(repeated['campaign_dir'])
        repeat_report=compare_campaign(repeated['campaign_dir'],Path(repeated['campaign_dir'])/'reports/base')
        verification['repeat_campaign']=repeated['campaign_dir']
        verification['repeat_absolute_normalized_rms_difference']={r['candidate_id']:abs(r['normalized_rms']-next(q for q in repeat_report['candidates'] if q['candidate_id']==r['candidate_id'])['normalized_rms']) for r in report['candidates'] if r['observed_eligible']}
        verification['rng_note']='One thread and evaluation seed fixed. Native design RNG in fresh grandchildren is not promised deterministic.'
    atomic_write_json(output/'verification.json',verification)
    print(json.dumps(verification,ensure_ascii=False,indent=2));return 0

if __name__=='__main__':sys.exit(main())

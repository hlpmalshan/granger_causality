"""Stationarity-gated basin tables, figures and the twenty requested answers."""
import json
from pathlib import Path
from src.stats.bas38_support import GRID,unit,name,direct_job,point_key,reference_key,atomic_json,atomic_csv
from src.stats.bas38_metrics import paired,closure,direct_summary,decision
from src.utils.geom38_cache import state_path
from src.utils.gp_nonvar_model_checkpoint import load_model


def gather(root,digest):
    root=Path(root);path=root/'work_manifest.json'
    tasks=json.loads(path.read_text()) if path.exists() else []
    fits={};trace=[];summaries=[]
    for task in tasks:
        item=task['item'];key=task['name'];value=unit(root,digest,key)
        state=None
        if value:
            fits[key]=value;state=value['state'];row=dict(value['summary'],work_unit=key,finalized=True)
        else:
            state=load_model(state_path(root,key),digest)
            if state is None:continue
            row=dict(item,work_unit=key,stationary=False,status='IN_PROGRESS',finalized=False,
                observed_loglik=state.ll,charged_evaluations=state.used,verification_streak=state.verification_streak)
            fits[key]=dict(item=item,state=state,param=None,summary=row)
        summaries.append(row)
        if state is not None:trace.extend(dict(item,work_unit=key,**r) for r in state.history_)
    alphas=sorted(set(GRID)|{t['item']['alpha'] for t in tasks if t['item']['kind']=='MIDPOINT'})
    points={(branch,a):unit(root,digest,point_key(branch,a)) for branch in ('HIGH','LOW') for a in alphas}
    references={(branch,a):unit(root,digest,reference_key(branch,a)) for branch,a in (('HIGH',0.),('HIGH',1.),('LOW',0.))}
    for branch in ('HIGH','LOW'):
        imported=references[branch,0.]
        if imported:
            summaries.insert(0,dict(imported['summary'],kind='REFERENCE',work_unit=reference_key(branch,0.),finalized=True,imported=True))
    return fits,trace,summaries,points,references,alphas


def save(root,cfg,digest,status,reason=None,plots=True):
    root=Path(root);fits,trace,summaries,points,refs,alphas=gather(root,digest)
    direct=fits.get(name(direct_job()));direct_row=direct_summary(direct,refs['HIGH',1.],cfg)
    rows=[paired(points.get(('HIGH',a)),points.get(('LOW',a)),a,cfg) for a in alphas]
    closures=[closure(refs['HIGH',1.],points.get(('HIGH',1.)),'HIGH_ENDPOINT',cfg),
        closure(direct,points.get(('LOW',1.)),'LOW_ENDPOINT',cfg)]
    d=decision(rows,closures,direct_row,status);d['reason']=reason
    midpoint_path=root/'adaptive_midpoint_log.json'
    midpoints=json.loads(midpoint_path.read_text()) if midpoint_path.exists() else []
    branch_path=root/'branch_status.json'
    branches=json.loads(branch_path.read_text()) if branch_path.exists() else []
    d['failed_intervals']=[b['failure'] for b in branches if b['failure']]
    if direct and not direct_row['stationary']:d['failed_intervals'].append(dict(branch='DIRECT_S0',target_alpha=1.))
    clocks=[dict(work_unit=p.name[:-11],**json.loads(p.read_text())) for p in (root/'logs').glob('*_clock.json')]
    selected=[dict(value['summary'],coarse_grid=alpha in GRID,selected_branch_point=True)
        for (branch,alpha),value in points.items() if value]
    tables=dict(alpha1_direct_S0_trace=[r for r in trace if r['kind']=='DIRECT'],alpha1_direct_S0_summary=[direct_row],
        high_branch_trace=[r for r in trace if r['branch']=='HIGH'],low_branch_trace=[r for r in trace if r['branch']=='LOW'],
        branch_stationarity=summaries,branch_likelihoods=selected,basin_gap_by_alpha=rows,
        parameter_distance_by_alpha=[{k:r[k] for k in ('alpha','coarse_grid','available','D_theta','D_A','D_B','D_Q')} for r in rows],
        branch_closure_tests=closures,adaptive_midpoint_log=midpoints,decision_summary=[d],runtime_summary=clocks)
    for filename,values in tables.items():atomic_csv(values,root/(filename+'.csv'))
    atomic_json(dict(d,direct_alpha1=direct_row,basin_map=rows,closure_tests=closures),root/'decision_details.json')
    report(root,d,direct_row,rows,closures)
    if plots:
        from src.stats.bas38_figures import render
        render(root,tables,d,refs)
    return d


def report(root,d,direct,rows,closures):
    compact=lambda value:json.dumps(value,default=str)
    validation_path=Path(root)/'reference_checkpoint_validation.csv'
    imports='See reference_checkpoint_validation.csv.' if validation_path.exists() else 'UNASSESSED: required reference import not complete.'
    movement=[]
    for r in rows:
        if r['available']:
            best=max(r[k] for k in ('D_A','D_B','D_Q'))
            labels=[k for k in ('D_A','D_B','D_Q') if abs(r[k]-best)<=1e-12*max(1,abs(best))]
            movement.append(dict(alpha=r['alpha'],largest_normalized_block=labels,**{k:r[k] for k in ('D_A','D_B','D_Q')}))
    answers=[
        imports+' Each stationary reference must replay within 1e-8 and retain five ordinary verification sweeps; no CSV reconstruction is used.',
        str(direct['stationary'])+'; '+direct['status']+'. Acceleration never counts toward the five-sweep verification gate.',
        str(direct['observed_loglik'])+'; charged evaluations='+str(direct['charged_evaluations'])+'. Nonstationary likelihoods are not basin evidence.',
        str(direct['signed_gap'])+' (imported high minus direct S0).',
        str(direct['DISTINCT_STATIONARY_BASIN_AT_ALPHA1'])+'; direction relative to imported high: '+direct['direction']+'.',
        str(d['all_high_coarse_points_stationary']),str(d['all_low_coarse_points_stationary']),
        compact([{k:r[k] for k in ('alpha','high_loglik','low_loglik','available')} for r in rows]),
        compact([{k:r[k] for k in ('alpha','signed_gap','absolute_gap','ordering')} for r in rows])+'. H/L labels track ancestry and do not guarantee likelihood ordering.',
        'Persistent-family criteria: '+str(d['persistent_basin_families'])+'. A nonstationary or absent continuation point is not evidence that a basin disappeared.',
        'Candidate merge='+str(d['candidate_merge'])+'; validated continuation remains common='+str(d['merge_persists'])+'. Gap <=0.5 and canonical distance <=1e-3 are descriptive tracking criteria.',
        str(d['merge_alpha'])+' (first tested candidate-merge alpha; persistence is reported separately).',
        compact(d['likelihood_equivalent_parameter_distinct_alphas']),
        compact(movement)+'. These are normalized geometric block distances; they do not identify independent causal contributions.',
        compact(closures[0])+'. The imported high alpha=1 endpoint is never substituted for the continued endpoint.',
        compact(closures[1])+'. Both direct and continued low solutions must be stationary before comparison.',
        str(d['additional_stationary_basin_candidates'])+'. Closure mismatches suggest additional stationary structures; they do not prove three distinct likelihood basins.',
        d['primary_diagnosis']+'. Branch continuation maps the selected starts and tested alpha values, not every possible optimum.',
        'Multiple stationary basins and similar high-endpoint likelihoods do not establish weak observed-data identification or optimization as the primary limitation. No profile curvature, retention ratio, nuisance decomposition or compensator ranking is calculated.',
        str(d['safe_for_high_basin_profile'])+'; next experiment='+d['NEXT_EXPERIMENT']+'. Failed intervals='+compact(d['failed_intervals'])+'. Any next profile experiment must preserve the validated branch; none is launched here.'
    ]
    text='# Experiment 38T aligned stationary basin mapping\n\nExecution status: '+d['execution_status']+'\n\n'+'\n\n'.join(f'{i}. {answer}' for i,answer in enumerate(answers,1))
    path=Path(root)/'scientific_report.md';pending=path.with_suffix('.md.pending');pending.write_text(text,encoding='utf8');pending.replace(path)


def console(root,d):
    import pandas as pd
    print('EXPERIMENT 38T COMPLETE' if d['complete'] else 'EXPERIMENT 38T: '+d['execution_status'])
    for title,filename in [('REFERENCE CHECKS','reference_checkpoint_validation'),('DIRECT ALPHA1 S0','alpha1_direct_S0_summary'),
        ('BASIN MAP','basin_gap_by_alpha'),('BRANCH CLOSURE','branch_closure_tests')]:
        path=Path(root)/(filename+'.csv')
        if path.exists():print(title+'\n'+pd.read_csv(path).to_string(index=False))
    print('BASIN TOPOLOGY')
    for key in ('all_high_coarse_points_stationary','all_low_coarse_points_stationary','high_endpoint_closure_passed',
        'low_endpoint_closure_passed','persistent_basin_families','candidate_merge','merge_alpha','merge_persists',
        'likelihood_equivalent_parameter_distinct_alphas','additional_stationary_basin_candidates','primary_diagnosis','NEXT_EXPERIMENT'):
        print(key+': '+str(d[key]))

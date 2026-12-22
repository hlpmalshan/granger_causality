"""39A stationary catalog, topology report and required plots."""
import json
from pathlib import Path
from src.stats.topo39_support import unit,atomic_csv,atomic_json
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.geom38_cache import state_path
from src.stats.topo39_metrics import topology


def gather(root,digest):
    root=Path(root);solutions={};trace=[];summaries=[]
    for pattern in ('REF_*.pkl','POINT_*.pkl'):
        for path in sorted((root/'artifacts').glob(pattern)):
            value=unit(root,digest,path.stem)
            if value and value['summary']['stationary']:solutions[path.stem]=value
    manifest=root/'work_manifest.json';tasks=json.loads(manifest.read_text()) if manifest.exists() else []
    for task in tasks:
        key,item=task['name'],task['item'];value=unit(root,digest,key);state=None
        if value:row=dict(value['summary'],work_unit=key,finalized=True);state=value['state']
        else:
            state=load_model(state_path(root,key),digest)
            if state is None:continue
            row=dict(item,work_unit=key,stationary=False,status='IN_PROGRESS',finalized=False,observed_loglik=state.ll,charged_evaluations=state.used)
        summaries.append(row)
        if state is not None:trace.extend(dict(item,work_unit=key,**r) for r in state.history_)
    return solutions,trace,summaries


def save(root,cfg,digest,status,reason=None,plots=True):
    root=Path(root);solutions,trace,summaries=gather(root,digest)
    path=root/'branch_status.json';branches=json.loads(path.read_text()) if path.exists() else {}
    result=topology(solutions,cfg,branches,status);d=result['decision'];d['reason']=reason
    path=root/'adaptive_step_log.json';adaptive=json.loads(path.read_text()) if path.exists() else []
    for row in adaptive:
        summary=next((r for r in summaries if r['work_unit']==row['work_unit']),{})
        row['prediction']=summary.get('prediction')
    tables=dict(stationary_solution_catalog=result['catalog'],stationary_cluster_assignments=result['assignments'],
        stationary_cluster_summary=result['clusters'],stationary_cluster_distances=result['cluster_pairs'],pairwise_stationary_solution_distances=result['pairs'],
        high_forward_backward_overlap=result['overlap'],local_truth_closure=result['closures'],local_known_basin_comparison=result['known_checks'],
        adaptive_step_log=adaptive,local_profile_safety_summary=[{k:v for k,v in d.items() if k.startswith('local_') or k=='SAFE_FOR_HIGH_BASIN_PROFILE'}],
        branch_topology_summary=[d],decision_summary=[d],all_corrector_stationarity=summaries,
        runtime_summary=[dict(work_unit=p.name[:-11],**json.loads(p.read_text())) for p in (root/'logs').glob('*_clock.json')])
    for branch,prefix in [('HIGH_FORWARD','high_forward'),('HIGH_BACKWARD','high_backward'),('DIRECT_S0_BRANCH','direct_s0_branch'),
        ('LOCAL_TRUTH_LOWER','local_truth_lower'),('LOCAL_TRUTH_UPPER','local_truth_upper')]:
        tables[prefix+'_trace']=[r for r in trace if r['branch']==branch]
        tables[prefix+'_stationary_points']=[dict(v['summary'],solution_id=k,phase=v['item'].get('phase')) for k,v in solutions.items() if v['summary']['branch']==branch]
    for filename,rows in tables.items():atomic_csv(rows,root/(filename+'.csv'))
    atomic_json(dict(d,branches=branches,clusters=result['clusters'],overlap=result['overlap'],local_closure=result['closures']),root/'decision_details.json')
    report(root,d,branches,result)
    if plots:
        from src.stats.topo39_figures import render
        render(root,tables,result)
    return d


def report(root,d,branches,result):
    compact=lambda x:json.dumps(x,default=str)
    largest=[]
    for row in result['pairs']:
        if row['same_solution']:continue
        block=max(('D_A','D_B','D_Q'),key=lambda k:row[k])
        largest.append(dict(alpha=row['alpha'],solution_a=row['solution_a'],solution_b=row['solution_b'],largest_normalized_block=block,
            **{k:row[k] for k in ('D_A','D_B','D_Q')}))
    validation=Path(root)/'reference_checkpoint_validation.csv'
    if validation.exists():
        import pandas as pd
        replay=pd.read_csv(validation);reference_answer=compact(replay[['reference','replay_error']].to_dict('records'))
    else:reference_answer='UNASSESSED'
    answers=[reference_answer,
        'REF_IND / NO_JITTER throughout. Exact data, C, R, basis, input ordering and fixed initial-state hashes are recorded in model_compatibility.json; no new realization or estimator is introduced.',
        compact(branches.get('HIGH_FORWARD',{}).get('stationary_alphas',[])),compact(branches.get('HIGH_BACKWARD',{}).get('stationary_alphas',[])),
        compact([r['alpha'] for r in result['overlap']]),compact(result['overlap']),
        str(d['HIGH_BRANCH_CONNECTED'])+'. This is connection by the tested stationary continuation sequence, not a mathematical continuity theorem.',
        compact(d['narrowest_unresolved_interval'])+'. Endpoint gap/failure records: '+compact({k:v.get('failed_interval') for k,v in branches.items() if k.startswith('HIGH_')}),
        compact({k:v.get('minimum_step_attempted') for k,v in branches.items() if k.startswith('HIGH_')}),
        str(d['HIGH_BRANCH_GAP_OR_FOLD_SUSPECTED'])+'. A fold or bifurcation is never established by this finite-resolution diagnostic.',
        str(d['DIRECT_S0_BRANCH_PERSISTENT'])+'; separate alphas='+compact(d['direct_separate_alphas'])+'; merged alphas='+compact(d['direct_merged_alphas']),
        compact(d['number_of_clusters_by_alpha']),compact(result['clusters']),
        compact([c for c in result['clusters'] if c['highest_likelihood_cluster']]),
        compact([r for r in result['pairs'] if r['likelihood_equivalent_parameter_distinct']]),
        compact(largest)+'. These normalized block distances are descriptive, not causal attribution. Ties follow A, B, Q display order.',
        compact(d['local_stationary_alphas']),compact(result['closures']),str(d['SAFE_FOR_HIGH_BASIN_PROFILE'])+'. '+d['local_known_lower_scope'],
        d['NEXT_EXPERIMENT'],d['primary_diagnosis']+'. Only the mapped starts, paths and resolution are covered; clustering does not prove all stationary families have been found.',
        '39A does not establish weak observed-edge identification or optimization as the primary limitation. Profile curvature and downstream inference are not calculated.'
    ]
    text='# Experiment 39A high-likelihood multibasin structure\n\nExecution status: '+d['execution_status']+'\n\n'+'\n\n'.join(f'{i}. {a}' for i,a in enumerate(answers,1))
    path=Path(root)/'scientific_report.md';pending=path.with_suffix('.md.pending');pending.write_text(text,encoding='utf8');pending.replace(path)


def console(root,d):
    import pandas as pd
    print('EXPERIMENT 39A COMPLETE' if d['complete'] else 'EXPERIMENT 39A: '+d['execution_status'])
    print('MODEL: Mx=20 My=40 T=1000 p=5 q=20; aligned observed likelihood; REF_IND; NO_JITTER')
    branches_path=Path(root)/'branch_status.json'
    if branches_path.exists():
        for branch,details in json.loads(branches_path.read_text()).items():
            print(branch+': '+json.dumps(details))
    for title,file in [('REFERENCE REPLAY','reference_checkpoint_validation'),('HIGH FORWARD','high_forward_stationary_points'),
        ('HIGH BACKWARD','high_backward_stationary_points'),('DIRECT-S0 BRANCH','direct_s0_branch_stationary_points'),
        ('STATIONARY CLUSTERS','stationary_cluster_summary'),('LOCAL CLOSURE','local_truth_closure')]:
        path=Path(root)/(file+'.csv')
        if path.exists():
            data=pd.read_csv(path);columns=[c for c in ('reference','replay_error','alpha','phase','observed_loglik','cluster_id','likelihood_max','member_sources','same_solution','same_cluster_as_H1') if c in data]
            print(title+'\n'+data[columns or list(data.columns)].to_string(index=False))
    for key in ('HIGH_BRANCH_CONNECTED','FORWARD_HIGH_COMPLETE','BACKWARD_HIGH_COMPLETE','DIRECT_S0_BRANCH_PERSISTENT',
        'HIGH_BRANCH_HYSTERESIS','HIGH_BRANCH_GAP_OR_FOLD_SUSPECTED','narrowest_unresolved_interval','direct_merged_alphas',
        'local_stationary_alphas','local_closure_passed','SAFE_FOR_HIGH_BASIN_PROFILE','primary_diagnosis','NEXT_EXPERIMENT'):
        print(key+': '+str(d[key]))

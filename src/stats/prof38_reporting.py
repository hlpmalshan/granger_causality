"""Stationarity-gated 38R tables and the nineteen requested report answers."""
import json
from pathlib import Path
from src.stats.prof38_support import unit,atomic_csv,atomic_json,endpoint,center,profiles,name
from src.stats.prof38_metrics import curve,decomposition,compensators,decision,nested_consistency
from src.ssm.prof38_model import NAMES
from src.utils.gp_nonvar_model_checkpoint import load_model


def gather(root,digest):
    root=Path(root);ends=[];points=[];trace=[];fits={}
    items=[endpoint(a,s) for s in ('S2_TRUTH','S0_IND') for a in (0.,1.)]+[center(j) for j in range(4)]+profiles()
    for item in items:
        key=name(item);value=unit(root,digest,key);state=None;row=None
        if value:
            fits[key]=value;row=dict(value['summary'],finalized=True);state=value['state']
        else:
            pointer=root/'checkpoints'/key/'state.pkl'
            if pointer.with_suffix('.pkl.model.json').exists():state=load_model(pointer,digest)
            if state is not None:
                row=dict(item,profile_name=NAMES[item['level']],stationary=False,status='IN_PROGRESS',finalized=False,
                    observed_loglik=state.ll,initial_loglik=state.initial_ll,charged_evaluations=state.used,
                    final_residual=state.history_[-1].get('fixed_point_residual') if state.history_ else None)
        if row is not None:
            (ends if item['kind']=='ENDPOINT' else points).append(row)
        if state is not None:
            trace.extend(dict(item,**r) for r in state.history_)
    centers={r['level']:r['observed_loglik'] for r in points if r['kind']=='CENTER' and r['stationary']}
    return ends,points,trace,fits,centers


def basin_rows(ends,required):
    rows=[]
    for alpha in (0.,1.):
        pair={r['start_label']:r for r in ends if r['alpha']==alpha}
        valid=all(s in pair and pair[s]['stationary'] for s in ('S2_TRUTH','S0_IND'))
        gap=pair['S2_TRUTH']['observed_loglik']-pair['S0_IND']['observed_loglik'] if valid else None
        rows.append(dict(alpha=alpha,required=required,validated=valid,signed_S2_minus_S0=gap,
            absolute_gap=abs(gap) if valid else None,distinct_stationary_basins=bool(abs(gap)>2) if valid else None,
            status='VALIDATED' if valid else ('UNASSESSED' if required else 'NOT_OPENED'),primary_S2_preserved=True,alternative_basin_direction=('HIGHER' if gap<0 else 'LOWER' if gap>0 else 'EQUAL') if valid else None))
    return rows


def save(root,cfg,digest,status,reason=None,plots=True):
    root=Path(root);ends,points,trace,fits,centers=gather(root,digest)
    basins=basin_rows(ends,True);curves=[curve(points,centers.get(level),level,cfg) for level in range(4)]
    complete=unit(root,digest,'COMPLETE_GRID')
    if complete is None:
        complete=dict(level=-1,name='COMPLETE_DATA',estimate=None,CURVATURE_RELIABLE=False,rows=[])
    consistency=nested_consistency(points,cfg.get('nesting_tolerance',.01))
    finished=status in ('COMPLETED','MULTIPLE_STATIONARY_BASINS','BASIN_CHECK_INCONCLUSIVE','STATIONARY_CHECKPOINT_VALIDATION_FAILURE')
    d=decision(ends,basins,curves,complete,consistency,finished,status)
    interpretable=d['basin_check_complete'] and not d['multiple_stationary_basins'] and d['PROFILE_NESTING_CONSISTENT'] is True
    losses,dominant=decomposition(curves,complete,interpretable)
    d.update(reason=reason,dominant_compensation_source=dominant)
    rankings=[];movement={}
    pair=[fits.get(name(dict(endpoint(1+s*.08),kind='PROFILE',level=3,h=.08,sign=s))) for s in (-1,1)]
    if all(v and v['summary']['stationary'] for v in pair):rankings,movement=compensators(pair[0]['param'],pair[1]['param'])
    curve_rows=[dict(row,CURVATURE_RELIABLE=c['CURVATURE_RELIABLE'],median_estimate=c['estimate'],relative_spread=c.get('relative_spread'),
        locally_concave=c.get('locally_concave')) for c in [complete]+curves for row in c['rows']]
    comparison=[dict(level=c['level'],name=c['name'],complete_curvature=complete['estimate'],observed_curvature=c['estimate'],
        CURVATURE_RELIABLE=c['CURVATURE_RELIABLE'],locally_concave=c['locally_concave']) for c in curves]
    clocks=[dict(work_unit=p.name[:-11],**json.loads(p.read_text())) for p in (root/'logs').glob('*_clock.json')]
    summaries=[{k:v for k,v in c.items() if k!='rows'} for c in [complete]+curves]
    tables=dict(stationary_endpoint_trace=[r for r in trace if r['kind']=='ENDPOINT'],stationary_endpoint_summary=ends,
        profile_optimizer_trace=[r for r in trace if r['kind']!='ENDPOINT'],basin_diagnostics=basins,
        basin_trace=[r for r in trace if r['kind']=='ENDPOINT'],basin_summary=basins,
        profile_points=points,profile_stationarity=[dict(r) for r in points],profile_nested_consistency=consistency,
        profile_curvature=curve_rows,profile_curvature_by_h=curve_rows,profile_curvature_summary=summaries,
        complete_vs_observed_curvature=comparison,
        information_retention=[{k:d[k] for k in ('PROFILE_INFORMATION_RETENTION','INFORMATION_LOSS_CLASS','full_curvature_positive_reliable','complete_curvature','observed_full_curvature','COMPLETE_CURVATURE_RELIABLE')}],
        nuisance_curvature_decomposition=losses,compensator_rankings=rankings[:10],all_recurrent_compensators=rankings,
        nuisance_parameter_movement=[movement] if movement else [],decision_summary=[d],runtime_summary=clocks)
    for file,rows in tables.items():atomic_csv(rows,root/(file+'.csv'))
    atomic_json(dict(d,curvature_summaries=summaries,nuisance_movement=movement),root/'decision_details.json')
    report(root,d,ends,basins,curves,losses,rankings,movement)
    if plots:
        from src.stats.prof38_figures import render
        render(root,tables,d)
    return d


def report(root,d,ends,basins,curves,losses,rankings,movement):
    compact=lambda x:json.dumps(x,default=str)
    values=[dict(level=c['name'],curvature=c['estimate'],reliable=c['CURVATURE_RELIABLE'],relative_spread=c['relative_spread']) for c in curves]
    answers=[
        str(d['primary_references_stationary'])+'. Imported primary checkpoints are checked against exact 38S exports, likelihoods, and five ordinary verification sweeps; they are never refitted.',
        'Delta='+str(d['Delta_loglik'])+'; expected 0.24464530403201934 with error <1e-8. '+d['endpoint_decision']+'. This comparison is frozen.',
        compact([{k:r[k] for k in ('alpha','validated','status')} for r in basins]),
        compact(basins)+'. An unfinished S0 check cannot exclude alternative basins; a distinct S0 solution never replaces S2.',
        str(d['complete_curvature'])+'; reliable='+str(d['COMPLETE_CURVATURE_RELIABLE'])+'. Median finite-difference curvature on h=0.02,0.04,0.08. Historical complete profile conditions on five initial states (995 transitions); observed EM retains 999 transitions.',
        compact(values[0]),compact(values[1]),compact(values[2]),compact(values[3]),
        str(d['PROFILE_INFORMATION_RETENTION'])+'. Requires reliable positive N3 and complete curvature, completed basin checks, and consistent nested profiles.',
        d['INFORMATION_LOSS_CLASS']+'. Thresholds 0.10 and 0.30 are descriptive project conventions.',
        compact(losses)+'. Largest positive loss stage: '+d['dominant_compensation_source']+'. Signed losses are divided by complete curvature; these are nested diagnostics, not independent causal effects.',
        'Top ten five-lag recurrent changes between alpha=0.92 and 1.08: '+compact(rankings[:10]),
        'External-input movement: '+compact({k:v for k,v in movement.items() if 'B' in k})+'. Separate B materiality is unassessed because N2 jointly releases input coefficients and process noise.',
        'Process-noise movement: '+compact({k:v for k,v in movement.items() if 'Q' in k})+'. Separate Q materiality is unassessed; no cross-unit movement comparison is used.',
        str(d['primary_diagnosis']=='WEAK_OBSERVED_EDGE_IDENTIFICATION')+'; primary diagnosis: '+d['primary_diagnosis']+'. Identification claims require every prescribed validity gate.',
        'Geometry: '+d['primary_diagnosis']+'. Negative curvature is retained as a signed estimate; inconsistent or nonstationary results are not interpreted.',
        '38S resolved endpoint stationarity and showed nearly equivalent aligned endpoints. 38R separates local information loss from slow optimization; 38L-38Q diagnostics alone do not settle this distinction. This selected-edge analysis is not a structural-identifiability proof or a formal test.',
        d['NEXT_EXPERIMENT']+'. No follow-on experiment is launched.'
    ]
    text='# Experiment 38R aligned profile geometry rerun\n\nExecution status: '+d['execution_status']+'\n\n'+'\n\n'.join(f'{i}. {a}' for i,a in enumerate(answers,1))
    temp=Path(root)/'scientific_report.md.pending';temp.write_text(text,encoding='utf8');temp.replace(Path(root)/'scientific_report.md')


def console(root,d):
    import pandas as pd
    print('EXPERIMENT 38R RERUN COMPLETE' if d['complete'] else 'EXPERIMENT 38R RERUN: '+d['execution_status'])
    for title,file in [('38S CHECKPOINTS','stationary_checkpoint_validation'),('ENDPOINT COMPARISON','endpoint_confirmation'),
        ('BASIN CHECK','basin_summary'),('PROFILE CURVATURE','profile_curvature_summary'),
        ('CURVATURE LOSS','nuisance_curvature_decomposition'),('TOP RECURRENT COMPENSATORS','compensator_rankings')]:
        path=Path(root)/(file+'.csv')
        if path.exists():print(title+'\n'+pd.read_csv(path).to_string(index=False))
    for k in ('Delta_loglik','ENDPOINTS_EQUIVALENT','multiple_stationary_basins','full_curvature_positive_reliable',
        'PROFILE_NESTING_CONSISTENT','PROFILE_INFORMATION_RETENTION','INFORMATION_LOSS_CLASS',
        'dominant_compensation_source','primary_diagnosis','NEXT_EXPERIMENT'):
        print(k+': '+str(d[k]))

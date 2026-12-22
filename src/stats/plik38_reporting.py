"""Bounded-memory profile tables, paired mechanisms and forty report answers."""
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats.plik38_support import *
from src.stats.plik38_geometry import mechanism,pipeline
from src.stats.plik38_workflow import plan
from src.ssm.plik38_likelihood import B
from src.ssm.hybrid_gp_refit import array_hash
from src.utils.gp_nonvar_io import _commit


def collect(root,digest,prefix):
    return [unit(root,digest,p.stem) for p in sorted((Path(root)/'artifacts').glob(prefix+'*.pkl'))]


def write(rows,path):
    atomic_csv(rows if rows else pd.DataFrame(columns=['network_seed','replicate','rho_u','target','source','profile_level','status']),path)


def summary_row(profile):
    row=dict(metadata(profile['item'],profile['T'],profile['scope']),profile_level=LEVELS[profile['level']],**profile['summary'])
    if profile['points'] and profile['summary']['reliable']:
        best=min((r for r in profile['points'] if r['converged']),key=lambda r:(-r['observed_loglik'],r['alpha'],r['start_label']))
        row.update({name:best[name] for name in ('other_target_A_change_norm','target_B_change_norm','target_Q_change',
            'global_A_change_norm','global_B_change_norm','global_Q_change_norm')})
    return row


def endpoint(profile,alpha,root,digest):
    points=[r for r in profile['points'] if r['alpha']==alpha and r['converged']]
    if not points:
        return None
    best=min(points,key=lambda r:(-r['observed_loglik'],r['start_label']))
    return unit(root,digest,profile['results'][alpha,best['start_label']])['result']['param']


def trace_csv(root,digest,profiles):
    # Full histories live in per-start artifacts. Stream one at a time rather
    # than loading all100-iteration traces into the coordinator's memory.
    fields=list(ID)+['edge_kind','T','scope','profile_level','alpha','start_label','iteration','observed_loglik',
        'previous_observed_loglik','relative_likelihood_change','nuisance_relative_change','gamma','spectral_radius',
        'unconstrained_Mstep_spectral_radius','tested_edge_constraint_error','target_Q','Q_floor_activated']
    target=Path(root)/'profile_convergence_diagnostics.csv'; temporary=target.with_suffix('.pending.csv')
    seen=set()
    with temporary.open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for profile in profiles:
            for name in profile['results'].values():
                if name in seen:
                    continue
                seen.add(name); value=unit(root,digest,name); point=value['row']
                for iteration in value['result']['history']:
                    row={k:point.get(k) for k in fields}; row.update(iteration); writer.writerow({k:row.get(k) for k in fields})
    _commit(temporary,target)


def next_experiment(diagnosis):
    return dict(OPTIMIZATION_OR_FIXED_POINT_LIMITATION='MULTISTART_CONTINUATION_EM_REMEDY',
        WEAK_OBSERVED_EDGE_IDENTIFIABILITY='IDENTIFIABILITY_AWARE_REGULARIZATION',
        OBSERVED_LIKELIHOOD_MISALIGNED_WITH_TRUE_EDGE='OBSERVATION_MODEL_AND_STRUCTURAL_IDENTIFIABILITY',
        FINITE_SAMPLE_COMPLETE_DATA_LIMITATION='VARX_FINITE_SAMPLE_IDENTIFIABILITY').get(diagnosis,'UNASSESSED_OR_MIXED')


def save_results(root,cfg,digest,status,reason=None,plots=False):
    root=Path(root); profiles=collect(root,digest,'PROFILE_'); summaries=[summary_row(p) for p in profiles]
    points=[row for p in profiles for row in p['points']]
    indexed={(edge_key(p['item']),p['T'],p['scope'],p['level']):p for p in profiles}
    comparisons=[]; compensation=[]; rankings=[]; multistart=[]
    for p in profiles:
        item,T,scope,level=p['item'],p['T'],p['scope'],p['level']; summary=p['summary']; identity=edge_key(item),T,scope
        if level in (0,1,2,3):
            complete=indexed.get((*identity,4))
            if complete is not None:
                c=complete['summary']; o=summary; ratio=o['profile_curvature']/c['profile_curvature'] if o['profile_curvature']>0 and c['profile_curvature']>0 else np.nan
                comparisons.append(dict(metadata(item,T,scope),profile_level=LEVELS[level],observed_alpha=o['alpha_hat_refined'],
                    complete_alpha=c['alpha_hat_refined'],observed_classification=o['profile_classification'],
                    complete_classification=c['profile_classification'],observed_truth_loss=o['truth_loss'],complete_truth_loss=c['truth_loss'],
                    RELATIVE_PROFILE_CURVATURE=ratio,mechanism=mechanism(o,c)))
        if level in (1,3) and item['edge_kind']=='MISSED':
            a,b=endpoint(p,0.,root,digest),endpoint(p,1.,root,digest)
            if a is not None and b is not None:
                i,j=int(item['target']),int(item['source']); order=sorted((s for s in range(len(a['Q'])) if s!=j),
                    key=lambda s:(-np.linalg.norm(b['A'][:,i,s]-a['A'][:,i,s]),s))
                for rank,source in enumerate(order[:5],1):
                    rankings.append(dict(metadata(item,T,scope),profile_level=LEVELS[level],compensator_rank=rank,
                        compensating_source=source,lag_vector_change_norm=float(np.linalg.norm(b['A'][:,i,source]-a['A'][:,i,source])),
                        endpoint_B_change_norm=float(np.linalg.norm(B(b)[:,i]-B(a)[:,i])),endpoint_Q_change=float(b['Q'][i,i]-a['Q'][i,i])))
        if level==3:
            for alpha in sorted({r['alpha'] for r in p['points']}):
                candidates=[r for r in p['points'] if r['alpha']==alpha and r['converged']]
                winner=min(candidates,key=lambda r:(-r['observed_loglik'],r['start_label'])) if candidates else None
                ind=next((r['observed_loglik'] for r in candidates if r['start_label']=='S0_IND'),np.nan)
                for row in [r for r in p['points'] if r['alpha']==alpha]:
                    multistart.append(dict(row,best_at_alpha=bool(winner and row['start_label']==winner['start_label']),
                        likelihood_gain_over_IND=row['observed_loglik']-ind))
            for row in p.get('skipped_starts',[]):
                multistart.append(dict(metadata(item,T,scope),profile_level=LEVELS[level],**row,
                    converged=False,profile_status='CONTINUATION_NOT_ATTEMPTED',observed_loglik=np.nan))
    panels=freeze_panels(root)
    # Report exact paired panel entries even when an identical retained curve
    # was computed only once. Primary diagnosis uses the six missed instances.
    selected={edge_key(r) for r in panels['L3'] if r['edge_kind']=='MISSED'}
    primary=[r for r in comparisons if r['scope']=='PRIMARY' and r['profile_level']==LEVELS[3] and r['edge_kind']=='MISSED' and edge_key(r) in selected]
    # Additional weak-curvature evidence uses only a positive, matched retained
    # curvature and is not manufactured at boundary/unreliable maxima.
    for row in primary:
        original=next(r for r in panels['L3'] if edge_key(r)==edge_key(row)); control=dict(original,edge_kind='RETAINED',source=original['control_source'])
        a=indexed.get((edge_key(original),1000,'PRIMARY',3)); b=indexed.get((edge_key(control),1000,'PRIMARY',3))
        if a and b and a['summary']['reliable'] and b['summary']['reliable']:
            ca,cb=a['summary']['profile_curvature'],b['summary']['profile_curvature']
            row['relative_curvature_to_retained']=ca/cb if ca>0 and cb>0 else np.nan
            if row['mechanism']=='INCONCLUSIVE' and row['complete_classification']=='COMPLETE_TRUTH_SUPPORTED' and ca>0 and cb>0 and ca/cb<=.1:
                row['mechanism']='OBSERVED_PROFILE_FLAT_BUT_COMPLETE_SUPPORTS_TRUTH'
    for item in unique_items(profiles):
        k,T,scope=edge_key(item['item']),item['T'],item['scope']; align={}
        for level in (0,1,2,3):
            value=indexed.get((k,T,scope,level)); align[level]=value['summary']['likelihood_alignment'] if value else np.nan
        compensation.append(dict(metadata(item['item'],T,scope),delta_01=align[1]-align[0],delta_12=align[2]-align[1],delta_23=align[3]-align[2]))
    Ts=[]
    for item in panels['T']:
        own={T:indexed.get((edge_key(item),T,'T',3)) for T in (500,1000,2000)}
        comp={T:indexed.get((edge_key(item),T,'T',4)) for T in (500,1000,2000)}
        reliable=all(p and p['summary']['reliable'] for p in (*own.values(),*comp.values()))
        row=dict(metadata(item,scope='T'),T_analysis_reliable=reliable)
        for T in (500,1000,2000):
            s=own[T]['summary'] if own[T] else {}; c=comp[T]['summary'] if comp[T] else {}
            for suffix,field in [('alpha_hat_observed','alpha_hat_refined'),('truth_loss_per_sample','truth_loss_per_sample'),
                ('profile_curvature_per_sample','profile_curvature_per_sample'),('W2','W2')]:
                row[f'{suffix}_T{T}']=s.get(field,np.nan)
            row[f'alpha_hat_complete_T{T}']=c.get('alpha_hat_refined',np.nan)
            row[f'complete_classification_T{T}']=c.get('profile_classification','UNASSESSED')
        improved=bool(reliable and row['alpha_hat_observed_T2000']-row['alpha_hat_observed_T500']>=.25 and
            row['truth_loss_per_sample_T2000']<row['truth_loss_per_sample_T500'])
        complete_true=reliable and all(comp[T]['summary']['profile_classification']=='COMPLETE_TRUTH_SUPPORTED' for T in comp)
        persists=bool(complete_true and (own[2000]['summary']['profile_classification'] in ('PROFILE_ATTENUATION_SUPPORTED','PROFILE_WEAKLY_IDENTIFIED') or row['alpha_hat_observed_T2000']-row['alpha_hat_observed_T500']<.25))
        row.update(PROFILE_MOVES_TOWARD_TRUTH_WITH_T=improved,PERSISTENT_OBSERVED_AMBIGUITY=persists,
            T_interpretation='AMBIGUITY_PERSISTS_THROUGH_T2000' if persists else 'PROFILE_MOVES_TOWARD_TRUTH_WITH_T' if improved else 'UNASSESSED_OR_MIXED')
        Ts.append(row)
    manifest=[n for _,jobs in plan(panels) for n,_ in jobs]; existing={p.stem for p in (root/'artifacts').glob('*.pkl')}
    completed=sum(n in existing for n in manifest); finished=completed==len(manifest)
    primary_complete=len(primary)==6
    diagnosis=pipeline(primary,primary_complete)
    if status in ('38M_38L_REPLAY_FAILURE','38M_IMPLEMENTATION_FAILURE'):
        diagnosis=status
    decision=dict(execution_status=status,reason=reason,primary_diagnosis=diagnosis,complete=bool(status=='COMPLETED' and finished),
        primary_diagnosis_scope='prospectively selected six L3 missed instances; not all22',
        primary_L3_missed_count=len(primary),all22_missed_count=22,primary_mechanisms=primary,
        NEXT_EXPERIMENT=next_experiment(diagnosis),**cfg['closed_branches'])
    tables={
        'L0_fixed_profile':[r for r in points if r['scope']=='PRIMARY' and r['profile_level']==LEVELS[0]],
        'L1_row_profile':[r for r in points if r['scope']=='PRIMARY' and r['profile_level']==LEVELS[1]],
        'L2_row_q_profile':[r for r in points if r['scope']=='PRIMARY' and r['profile_level']==LEVELS[2]],
        'L3_full_nuisance_profile':[r for r in points if r['scope']=='PRIMARY' and r['profile_level']==LEVELS[3]],
        'complete_data_profile':[r for r in points if r['profile_level']==LEVELS[4]],
        'profile_summary':summaries,'profile_classification':summaries,'complete_vs_observed_summary':comparisons,
        'nuisance_compensation_summary':compensation,'compensator_rankings':rankings,'multistart_diagnostics':multistart,
        'T_sensitivity_profiles':[r for r in points if r['scope']=='T'],'T_sensitivity_summary':Ts,
        'T_specific_IND_parameters':[dict(k=path.stem,T=value['T'],converged=value['converged'],status=value['status'],
            T_PANEL_REUSES_HISTORICAL_PREFIX=value['T_PANEL_REUSES_HISTORICAL_PREFIX'],parameter_artifact=str(path),
            Q_diagonal=np.diag(value['param']['Q']).tolist(),B_SHA256=array_hash(B(value['param'])),
            **{name+'_SHA256':array_hash(array) for name,array in value['param'].items()}) for path in sorted((root/'artifacts').glob('BASE_*.pkl')) for value in [unit(root,digest,path.stem)]],
        'runtime_summary':[dict(json.loads(p.read_text()),work_unit=p.name.removesuffix('_cost.json')) for p in sorted((root/'logs').glob('*_cost.json'))],
        'dataset_manifest':[dict(network_seed=c[0],replicate=c[1],rho_u=c[2],T=1000,scope='DEV',confirmation_used=False) for c in cases()],
        'decision_summary':[{k:v for k,v in decision.items() if not isinstance(v,(dict,list))}],
        'prefix_validation_summary':[dict(case_key=p.stem.removeprefix('COMMON_'),T_PANEL_REUSES_HISTORICAL_PREFIX=v['T_PANEL_REUSES_HISTORICAL_PREFIX'],
            independent_panel_seed_offset=v['independent_panel_seed_offset'],**v['seeds'],**v['prefix_errors']) for p in sorted((root/'artifacts').glob('COMMON_*.pkl')) for v in [unit(root,digest,p.stem)]],
    }
    for name,rows in tables.items():
        write(rows,root/(name+'.csv'))
    if plots:
        trace_csv(root,digest,profiles)
        from src.stats.plik38_figures import figures,report
        figures(root,tables,panels); report(root,cfg,decision,tables)
    atomic_json(decision,root/'decision_details.json')
    atomic_json(dict(execution_status=status,configuration_digest=digest,completed_work_units=completed,
        required_work_units=len(manifest),complete=decision['complete']),root/'progress_status.json')
    return decision


def unique_items(profiles):
    result=[]; seen=set()
    for p in profiles:
        k=edge_key(p['item']),p['T'],p['scope']
        if k not in seen:
            seen.add(k); result.append(p)
    return result

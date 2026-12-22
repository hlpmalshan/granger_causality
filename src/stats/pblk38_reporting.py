"""Atomic, network-aware 38L tables and conservative mechanism decisions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats.pblk38_support import REGIMES,ROOT,unit,key,cases
from src.stats.pblk38_attribution import METRICS,EDGE_METRICS,attribution,phase_a_decision,moment_decision
from src.stats.pblk38_interventions import summarize_curve,response_decision
from src.utils.qshrink38_io import atomic_json,atomic_csv

IDS=('scope','network_seed','replicate','rho_u','regime','phase','method','experiment','confirmation_label','truth_only_diagnostic')


def collect(root,digest,prefix):
    return [unit(root,digest,p.stem) for p in sorted((Path(root)/'artifacts').glob(prefix+'*.pkl'))]


def aggregate(entries):
    if not entries:
        return {}
    rows=[v['row'] for v in entries]; missed=[r for v in entries for r in v['missed']]
    keys=set.intersection(*(set(r) for r in rows))
    output={k:float(np.mean([r[k] for r in rows])) for k in keys if k not in IDS and isinstance(rows[0][k],(int,float,np.number))}
    active=sum(r['active_total'] for r in rows); tp=sum(r['fixedK_TP'] for r in rows)
    networks=[]
    for seed in sorted({r['network_seed'] for r in rows}):
        own=[r for r in rows if r['network_seed']==seed]; total=sum(r['active_total'] for r in own)
        networks.append(sum(r['fixedK_TP'] for r in own)/total if total else np.nan)
    output.update(n_cases=len(rows),active_total=active,fixedK_TP=tp,fixedK_pooled_recall=tp/active if active else np.nan,
        fixedK_min_network_recall=min(networks) if networks else np.nan,n_missed=len(missed),
        MISSED_ACTIVE_RMSE=float(np.sqrt(np.mean([r['lag_vector_RMSE']**2 for r in missed]))) if missed else np.nan,
        MISSED_ACTIVE_RANK_MEAN=float(np.mean([r['coefficient_rank'] for r in missed])) if missed else np.nan,
        MISSED_ACTIVE_RANK_MEDIAN=float(np.median([r['coefficient_rank'] for r in missed])) if missed else np.nan,
        MISSED_ACTIVE_TOPK_FRACTION=float(np.mean([r['selected_fixedK'] for r in missed])) if missed else np.nan,
        MISSED_ACTIVE_NORM_RATIO=float(np.mean([r['norm_ratio'] for r in missed])) if missed else np.nan,
        ESCAPE2_MISSED_ACTIVE_RESCUE_RATE=float(np.mean([r['escape2'] for r in missed])) if missed else np.nan)
    return output


def strata():
    yield 'POOLED',{},lambda r:True
    for seed in (370100,370101,370102):
        yield 'NETWORK',dict(network_seed=seed),lambda r,seed=seed:r['meta']['network_seed']==seed
    for rho in (0.,.95):
        yield 'RHO',dict(rho_u=rho),lambda r,rho=rho:r['meta']['rho_u']==rho


def write(rows,path):
    atomic_csv(rows if rows else pd.DataFrame(columns=['scope','network_seed','replicate','rho_u','regime','status']),path)


def next_experiment(a,b):
    primary=a['primary_diagnosis']
    if primary=='A_POSTERIOR_FEEDBACK_DOMINANT' and b.get('EDGE_SPECIFIC_A_FEEDBACK_SUPPORTED'):
        return 'A_FEEDBACK_REMEDY_DIAGNOSTIC'
    return dict(Q_POSTERIOR_UNCERTAINTY_DOMINANT='Q_UPDATE_AND_POSTERIOR_UNCERTAINTY_DIAGNOSTIC',
        B_STIMULUS_ATTRIBUTION_DOMINANT='TRF_RECURRENT_ATTRIBUTION_DIAGNOSTIC',
        AQ_INTERACTION_DOMINANT='JOINT_A_Q_FEEDBACK_DIAGNOSTIC',AB_INTERACTION_DOMINANT='JOINT_A_B_ATTRIBUTION_DIAGNOSTIC',
        NO_PARAMETER_BLOCK_EXPLAINS_DEGRADATION='EDGE_SPECIFIC_OBSERVABILITY_AND_LIKELIHOOD_GEOMETRY').get(primary,'UNASSESSED_OR_MIXED_MECHANISM')


def save_results(root,cfg,digest,status,reason=None,plots=False):
    root=Path(root); posts=collect(root,digest,'POST_'); reads=collect(root,digest,'READ_'); responses=collect(root,digest,'RESP_')
    indexed={(p['meta']['network_seed'],p['meta']['replicate'],p['meta']['rho_u'],p['meta']['regime']):p for p in posts}
    for read in reads:
        m=read['meta']; post=indexed[m['network_seed'],m['replicate'],m['rho_u'],m['regime']]
        for method in ('primary','secondary'):
            read[method]['row']=dict(read[method]['row'],**post['state'])
    summaries=[]; shapley=[]; effects=[]; degradation=[]; by_stratum={}; decisions=[]; decomp=[]; moment_diag='INCONCLUSIVE'
    for level,ids,belongs in strata():
        own=[r for r in reads if belongs(r)]; data={}
        for regime in REGIMES:
            chosen=[r for r in own if r['meta']['regime']==regime]
            if not chosen:
                continue
            s=aggregate([r['primary'] for r in chosen]); data[regime]=s
            summaries.append(dict(scope='DEV',aggregation_level=level,**ids,regime=regime,method='PM_OLS',**s))
            for label in ('D0','D1','D2','D3'):
                d=aggregate([r['decomposed'][label] for r in chosen])
                decomp.append(dict(scope='DEV',aggregation_level=level,**ids,regime=regime,decomposition=label,**d))
        complete=len(own)==18*8 if level=='POOLED' else len(data)==8 and all(
            len([r for r in own if r['meta']['regime']==g])==(6 if level=='NETWORK' else 9) for g in REGIMES)
        results={}
        if complete:
            for metric in METRICS:
                values={r:data[r].get(metric,np.nan) for r in REGIMES}; a=attribution(values,metric); a['truth_value']=values['TTT']; results[metric]=a
                for block in 'ABQ':
                    shapley.append(dict(scope='DEV',aggregation_level=level,**ids,metric=metric,block=block,
                        contribution=a['phi'][block],share=a['shares'][block],total_degradation=a['total_degradation'],
                        efficiency_error=a['efficiency_error'],normalization_valid=a['normalization_valid'],attribution_status=a['status']))
                for label,e in a['effects'].items():
                    effects.append(dict(scope='DEV',aggregation_level=level,**ids,metric=metric,
                        effect_name=('main_' if len(label)==1 else 'interaction_')+label,**e,
                        total_degradation=a['total_degradation'],positive_degradation=a['positive_degradation']))
                for regime in REGIMES:
                    degradation.append(dict(scope='DEV',aggregation_level=level,**ids,metric=metric,regime=regime,
                        value=values[regime],TTT=values['TTT'],III=values['III'],total_degradation=a['total_degradation'],
                        degradation_fraction=a['degradation'][regime],recovery_fraction=a['recovery'][regime],normalization_status=a['status']))
        decision=phase_a_decision(results,complete); decisions.append(dict(aggregation_level=level,**ids,**decision))
        by_stratum[(level,tuple(ids.items()))]=dict(values=data,attributions=results,decision=decision)
        if level=='POOLED' and complete:
            d={r['decomposition']:r for r in decomp if r['aggregation_level']=='POOLED' and r['regime']=='III'}
            moment_diag=moment_decision(d,results)
    pooled=by_stratum['POOLED',()]; a=pooled['decision']; phaseA_complete=len(reads)==144 and len(posts)==144
    gate=root/'phaseB_gate.json'
    opened=bool(phaseA_complete and a['PHASE_B_OPENED'])
    if phaseA_complete:
        atomic_json(dict(opened=opened,phaseA_decision=a,configuration_digest=digest),gate)
    panel_path=root/'edge_intervention_manifest.json'
    panel=json.loads(panel_path.read_text()) if panel_path.exists() else []
    response_rows=[]
    for item in panel:
        for value in responses:
            row=value['row']
            if all(row[k]==item[k] for k in ('network_seed','replicate','rho_u','kind','target','source')):
                response_rows.append(dict(row,matched_missed_source=item['matched_missed_source']))
    grouped={}
    for row in response_rows:
        ids=tuple(row[k] for k in ('network_seed','replicate','rho_u','kind','target','source','matched_missed_source'))
        grouped.setdefault(ids,[]).append(row)
    curves=[summarize_curve(rows) for rows in grouped.values()]
    planned=root/'phaseB_work_manifest.json'
    expected=len(json.loads(planned.read_text())) if planned.exists() else 0
    phaseB_complete=bool(opened and planned.exists() and len(responses)==expected)
    b=response_decision(curves,phaseB_complete)
    if not opened:
        b.update(phaseB_diagnosis='INCONCLUSIVE',phaseB_status='NOT_OPENED' if phaseA_complete else 'UNASSESSED')
    complete=bool(status=='COMPLETED' and phaseA_complete and (not opened or phaseB_complete))
    diagnosis=a['primary_diagnosis']
    if status in ('38L_POSTERIOR_REPLAY_FAILURE','38L_IMPLEMENTATION_FAILURE'):
        diagnosis=status
    decision=dict(execution_status=status,reason=reason,complete=complete,primary_diagnosis=diagnosis,
        secondary_moment_diagnosis=moment_diag,PHASE_B_OPENED=opened,phaseA_complete=phaseA_complete,
        phaseB_complete=phaseB_complete,phaseA=a,phaseB=b,NEXT_EXPERIMENT=next_experiment(a,b) if phaseA_complete else 'UNASSESSED',
        FULL_DANTZIG_EM_RECOMMENDED=False,LYU_INFERENCE_EXTENSION_WORTH_DERIVING=False,
        NOISE_AWARE_INDEPENDENT_YW_BRANCH='closed',NEW_SPARSE_OPTIMIZER_SEARCH=False,SCALE_READY=False,
        confirmation_opened=False,optional_null_controls=cfg['include_null_controls'])
    states=[dict(p['meta'],**p['state']) for p in posts]
    postrows=[dict(p['meta'],**p['state'],**p['moment_summary'],observed_loglik=p['info']['observed_log_likelihood'],input_spectral_radius=p['input_spectral_radius']) for p in posts]
    likelihood=[]
    for p in posts:
        m=p['meta']; ident=(m['network_seed'],m['replicate'],m['rho_u']); T=indexed.get((*ident,'TTT')); I=indexed.get((*ident,'III'))
        ll=p['info']['observed_log_likelihood']
        likelihood.append(dict(m,observed_loglik=ll,observed_loglik_per_sample=ll/cfg['T'],
            delta_loglik_vs_TTT=ll-T['info']['observed_log_likelihood'] if T else np.nan,
            delta_loglik_vs_III=ll-I['info']['observed_log_likelihood'] if I else np.nan))
    tables={
        'hybrid_parameter_manifest':[dict(p['meta'],**p['parameters'],A_source=p['meta']['regime'][0],B_source=p['meta']['regime'][1],Q_source=p['meta']['regime'][2],C_source='TRUE',R_source='TRUE') for p in posts],
        'hybrid_posterior_summary':postrows,'state_recovery_summary':states,
        'state_sourcewise_summary':[r for p in posts for r in p['state_sources']],
        'posterior_calibration_summary':states,'posterior_moment_summary':[dict(p['meta'],**p['moment_summary']) for p in posts],
        'posterior_moment_distance':[r['distance'] for r in reads],
        'profiled_moment_distance':[row for r in reads for row in r['profile_distances']],
        'moment_decomposition_summary':decomp,'pm_ols_recovery_summary':[r['primary']['row'] for r in reads],
        'group_lasso_secondary_summary':[dict(r['secondary']['row'],reused_38K=r['secondary_reused_38K']) for r in reads],
        'missed_active_hybrid_summary':[row for r in reads for method in ('primary','secondary') for row in r[method]['missed']],
        'pressure_hybrid_summary':[r for p in posts for r in p['pressure']],
        'gc_aonly_hybrid_summary':[r['primary']['row'] for r in reads],
        'trf_hybrid_summary':[r['primary']['row'] for r in reads],
        'observed_likelihood_summary':likelihood,'degradation_fraction_summary':degradation,
        'shapley_attribution':shapley,'factorial_effects':effects,'phaseA_decision_summary':decisions,
        'network_cluster_summary':summaries,'phaseB_decision_summary':[b],
        'edge_intervention_manifest':panel,'missed_edge_response':[r for r in response_rows if r['kind']=='MISSED'],
        'retained_edge_response':[r for r in response_rows if r['kind']=='RETAINED'],
        'null_edge_response':[r for r in response_rows if r['kind']=='NULL'],
        'edge_pressure_response':response_rows,'edge_likelihood_response':response_rows,
        'edge_response_summary':[{k:v for k,v in r.items() if k!='local_slopes'} for r in curves],
        'edge_local_response_slopes':[dict({k:v for k,v in r.items() if k!='local_slopes'},**local) for r in curves for local in r['local_slopes']],
        'runtime_summary':[dict(json.loads(p.read_text()),work_unit=p.name.removesuffix('_cost.json')) for p in sorted((root/'logs').glob('*_cost.json'))],
        'dataset_manifest':[dict(network_seed=c[0],replicate=c[1],rho_u=c[2],case_key=key(*c),scope='DEV',N_eff=999,confirmation_used=False) for c in cases()],
        'decision_summary':[{k:v for k,v in decision.items() if not isinstance(v,dict)}],
    }
    for name,rows in tables.items():
        write(rows,root/(name+'.csv'))
    atomic_json(decision,root/'decision_details.json')
    counts=dict(execution_status=status,configuration_digest=digest,completed_posteriors=len(posts),required_posteriors=144,
        completed_readouts=len(reads),required_readouts=144,completed_edge_interventions=len(responses),
        required_edge_interventions=expected if opened else 0,phaseB_opened=opened,complete=complete)
    atomic_json(counts,root/'progress_status.json')
    if plots:
        from src.stats.pblk38_figures import save_figures,report
        save_figures(root,tables,decision)
        report(root,cfg,decision,tables,pooled,by_stratum)
    return decision

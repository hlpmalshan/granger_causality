"""Atomic frozen-posterior diagnostics and clustered comparisons."""
import json
import numpy as np
import pandas as pd
from src.stats.dntk38_support import *
from src.stats.dntk38_case import REGCODE
from src.stats.dntk38_decision import aggregate,decide
from src.utils.dntk38_io import unit
from src.utils.qshrink38_io import atomic_csv

IDS=['scope','network_seed','replicate','rho_u','posterior_regime','method']


def write(rows,path,columns=None):
    atomic_csv(rows if len(rows) else pd.DataFrame(columns=columns or IDS),path)


def collect(root,digest,prefix):
    return [unit(root,digest,p.stem) for p in sorted((root/'artifacts').glob(prefix+'*.pkl'))]


def grouping(values):
    if not values:
        return
    yield 'SCOPE',dict(scope='DEV'),values
    for rho in (0.,.95):
        part=[v for v in values if v['meta']['rho_u']==rho]
        if part:
            yield 'RHO',dict(scope='DEV',rho_u=rho),part
    for n in (370100,370101,370102):
        part=[v for v in values if v['meta']['network_seed']==n]
        if not part:
            continue
        yield 'NETWORK',dict(scope='DEV',network_seed=n),part
        for rho in (0.,.95):
            sub=[v for v in part if v['meta']['rho_u']==rho]
            if sub:
                yield 'NETWORK_RHO',dict(scope='DEV',network_seed=n,rho_u=rho),sub
    for r in (0,1,2):
        part=[v for v in values if v['meta']['replicate']==r]
        if part:
            yield 'REPLICATE',dict(scope='DEV',replicate=r),part


def save_results(root,cfg,digest,status,reason=None,plots=False):
    from src.utils.dntk38_convergence import save_csv
    save_csv(root)
    values=collect(root,digest,'FIT_'); posteriors=collect(root,digest,'POST_')
    parameters=[f['row'] for v in values for f in v['fits'].values()]; edges=[r for v in values for r in v['edges']]
    selection=[r for v in values for r in v['selection']]; paths=[r for v in values for r in v['pathrows']]
    pressure=[r for v in posteriors for r in v['pressure']]; profiles=[r for v in posteriors for r in v['profiles']]
    summaries=[]
    for reg in REGIMES:
        part=[v for v in values if v['meta']['posterior_regime']==reg]
        for level,meta,subset in grouping(part):
            for method,s in aggregate(subset).items():
                summaries.append(dict(meta,aggregation_level=level,posterior_regime=reg,method=method,**s))
    diagnostics=[]; regimes=[]
    for post in posteriors:
        d=dict(post['meta'],**post['info']['diagnostics']); problems=post['profiles']
        d.update(profiled_G_min_eig=min(r['profiled_G_min_eig'] for r in problems),
            profiled_G_max_eig=max(r['profiled_G_max_eig'] for r in problems),profiled_G_condition=max(r['profiled_G_condition'] for r in problems),
            max_nuisance_profile_replay_error=max(r['nuisance_profile_replay_error'] for r in problems))
        diagnostics.append(d)
        regimes.append(dict(post['meta'],posterior_moment_N_eff=d['N_eff'],historical_N_eff=cfg['historical_N_eff'],
            one_E_step=True,parameters_updated=False,posterior_information_frozen=True,observed_log_likelihood=post['info']['observed_log_likelihood'],
            **{k+'_SHA256':v for k,v in post['info']['parameter_input_SHA256'].items()}))
    write(diagnostics,root/'posterior_moment_diagnostics.csv'); write(profiles,root/'profiled_problem_diagnostics.csv')
    write(regimes,root/'posterior_regime_manifest.csv'); write(paths,root/'solver_diagnostics.csv')
    write(paths,root/'regularization_path_summary.csv'); write(selection,root/'matchedK_selection.csv')
    write(pressure,root/'dantzig_pressure_summary.csv',IDS+['target','source','reference_vector','pressure_rank'])
    missed_pressure=[r for r in pressure if r['historically_missed_38F']]
    write(missed_pressure,root/'dantzig_pressure_missed_edges.csv',IDS+['target','source','reference_vector','pressure_rank'])
    write(parameters,root/'parameter_recovery_summary.csv'); write(summaries,root/'principal_comparison_summary.csv')
    write(summaries,root/'support_recovery_summary.csv')
    missed=[r for r in edges if r['historically_missed_38F']]
    write(edges,root/'edge_score_table.csv'); write(missed,root/'missed_active_summary.csv',IDS+['target','source'])
    write(summaries,root/'missed_active_aggregate.csv'); write(parameters,root/'trf_recovery_summary.csv'); write(parameters,root/'gc_aonly_summary.csv')
    write([r for r in summaries if r['aggregation_level'] in ('NETWORK','NETWORK_RHO')],root/'network_cluster_summary.csv')
    write([r for r in summaries if r['aggregation_level']=='REPLICATE'],root/'replicate_consistency_summary.csv')
    write([r for v in values for r in v['sensitivity']],root/'support_threshold_sensitivity.csv')
    gaps=[]
    for method in METHODS:
        for level in ('SCOPE','RHO','NETWORK','NETWORK_RHO','REPLICATE'):
            true=[r for r in summaries if r['method']==method and r['posterior_regime']==TRUE_POST and r['aggregation_level']==level]
            for t in true:
                ids={k:t[k] for k in ('network_seed','rho_u','replicate') if k in t}
                ind=next((r for r in summaries if r['method']==method and r['posterior_regime']==IND_POST and r['aggregation_level']==level and all(r.get(k)==v for k,v in ids.items())),None)
                if ind is None:
                    continue
                gaps.append(dict(scope='DEV',method=method,aggregation_level=level,**ids,
                    **{k+'_TRUE_minus_IND':t[k]-ind[k] for k in ('A_norm_AUPRC','fixedK_pooled_recall','MISSED_ACTIVE_TOPK_FRACTION',
                        'MISSED_ACTIVE_RANK_MEDIAN','MISSED_ACTIVE_RMSE','GC_AONLY_AUPRC')}))
    write(gaps,root/'posterior_regime_gap.csv')
    runtime=[v['runtime'] for v in values]; write(runtime,root/'runtime_summary.csv')
    decision=decide(values,posteriors,status,reason); atomic_json(decision,root/'decision_details.json')
    write([dict({k:v for k,v in decision.items() if not isinstance(v,(dict,list))},**decision['flags'])],root/'decision_summary.csv')
    seen=set(); manifest=[]
    for record in regimes:
        k=key(record['network_seed'],record['replicate'],record['rho_u'])
        if k in seen:
            continue
        seen.add(k); manifest.append(dict(scope='DEV',network_seed=record['network_seed'],replicate=record['replicate'],rho_u=record['rho_u'],
            historical_N_eff=cfg['historical_N_eff'],posterior_moment_N_eff=cfg['historical_N_eff'],
            DATA_SHA256=file_hash(root/'artifacts'/('DATA_'+k+'.pkl')),HIST_SHA256=file_hash(root/'artifacts'/('HIST_'+k+'.pkl')),
            moment_boundary_rule=cfg['moment_boundary_rule'],historical_TRUE_X_reference_N_eff=990,confirmation_used=False))
    write(manifest,root/'dataset_manifest.csv')
    counts=dict(configuration_digest=digest,execution_status=status,completed_posteriors=len(posteriors),required_posteriors=54,
        completed_posterior_comparisons=len(values),required_posterior_comparisons=54,completed_one_shot_Mstep_estimates=5*len(values),
        required_one_shot_Mstep_estimates=270,complete=decision['complete'],confirmation_opened=False)
    atomic_json(counts,root/'progress_status.json')
    if plots:
        from src.stats.dntk38_figures import save_figures,report
        save_figures(root,values,posteriors,summaries,gaps)
        report(root,cfg,decision,values,posteriors,summaries)
    return decision

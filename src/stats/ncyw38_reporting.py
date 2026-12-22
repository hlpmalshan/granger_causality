"""38I saved-data summaries, fixed-cardinality counts and conditional evidence."""
import json
import numpy as np
import pandas as pd
from src.stats.ncyw38_support import *
from src.stats.ncyw38_gates import aggregate
from src.stats.ncyw38_metrics import missed_metrics
from src.stats.ncyw38_profile_summary import match_nulls,summarize
from src.stats.ncyw38_decision import decide
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv

IDS=['scope','network_seed','replicate','rho_u','method']


def write(rows,path,columns=None):
    atomic_csv(rows if len(rows) else pd.DataFrame(columns=columns or IDS),path)


def collect(root,digest):
    values=[unit(root,digest,p.stem) for p in sorted((root/'artifacts').glob('CASE_*.pkl'))]
    profiles=[unit(root,digest,p.stem) for p in sorted((root/'artifacts').glob('LP_*.pkl'))]
    return values,match_nulls(profiles)


def summarize_support(values):
    rows=[]; missed=[]; escape=[]
    for scope in ('DEV','CONF'):
        cases_scope=[v for v in values if v['meta']['scope']==scope]
        groups=[('SCOPE',{},cases_scope)]
        for rho in (0.,.95):
            groups.append(('SCOPE_RHO',dict(rho_u=rho),[v for v in cases_scope if v['meta']['rho_u']==rho]))
        for n in sorted({v['meta']['network_seed'] for v in cases_scope}):
            groups.append(('NETWORK',dict(network_seed=n),[v for v in cases_scope if v['meta']['network_seed']==n]))
            for rho in (0.,.95):
                groups.append(('NETWORK_RHO',dict(network_seed=n,rho_u=rho),[v for v in cases_scope if v['meta']['network_seed']==n and v['meta']['rho_u']==rho]))
        for level,meta,subset in groups:
            if not subset:
                continue
            a=aggregate(subset)
            for method,s in a['methods'].items():
                rows.append(dict(scope=scope,aggregation_level=level,**meta,method=method,n_cases=len(subset),
                    support_recall=s['pooled_recall'],pooled_recall=s['pooled_recall'],minimum_network_recall=s['minimum_network_recall'],
                    support_precision=s['support_precision'],active_retained=s['active_retained'],active_total=s['active_total'],
                    selected_offdiag=s['selected_offdiag'],support_false_negatives=s['active_total']-s['active_retained'] if s['support_valid'] else np.nan,
                    support_false_positives=s['selected_offdiag']-s['active_retained'] if s['support_valid'] else np.nan,support_valid=s['support_valid']))
                missing=missed_metrics([e for v in subset for e in v['edges']],ALIASES[method])
                missed.append(dict(scope=scope,aggregation_level=level,**meta,method=method,**missing))
            escape.append(dict(scope=scope,aggregation_level=level,**meta,**a['escape']))
    return rows,missed,escape


def save_results(root,cfg,digest,status,reason=None,plots=False):
    values,profiles=collect(root,digest)
    runs=[f['row'] for v in values for f in v['fits'].values()]
    edges=[e for v in values for e in v['edges']]
    projection=[dict(v['meta'],**v['projection']['row']) for v in values]
    noise=[dict(v['meta'],**v['proxy_noise']['row']) for v in values]
    geometry=[dict(v['meta'],**{k:vv for k,vv in v['fits'][NC]['row'].items() if k not in v['meta']}) for v in values]
    support,missing,escape=summarize_support(values)
    frame=pd.DataFrame(runs); summary=pd.DataFrame(); clusters=pd.DataFrame()
    metrics=[]
    if not frame.empty:
        excluded=set(IDS)|{'network','data_seed','input_seed','process_seed','observation_seed','eta'}
        metrics=[c for c in frame.select_dtypes(include=[np.number,bool]).columns if c not in excluded]
        summary=frame.groupby(['scope','rho_u','method'],as_index=False)[metrics].mean()
        clusters=frame.groupby(['scope','network_seed','rho_u','method'],as_index=False)[metrics].mean()
        # Replace averages over unequal/empty missed populations with pooled
        # edge-instance quantities. Scalar global recovery remains paired means.
        if missing:
            for level,keys,target in [('SCOPE_RHO',['scope','rho_u','method'],'summary'),('NETWORK_RHO',['scope','network_seed','rho_u','method'],'clusters')]:
                p=pd.DataFrame([r for r in missing if r['aggregation_level']==level]).drop(columns='aggregation_level')
                q=summary if target=='summary' else clusters
                q=q.drop(columns=[c for c in p if c in q and c not in keys]).merge(p,on=keys,how='left')
                if target=='summary':
                    summary=q
                else:
                    clusters=q
    write(runs,root/'per_run_metrics.csv'); write(summary,root/'principal_comparison_summary.csv')
    write(clusters,root/'network_cluster_summary.csv'); write(edges,root/'edge_score_table.csv')
    write(projection,root/'projection_diagnostics.csv'); write(noise,root/'proxy_noise_validation.csv')
    write(geometry,root/'corrected_gram_diagnostics.csv'); write(support,root/'fixed_cardinality_support_summary.csv')
    write([r for v in values for r in v['support']],root/'per_dataset_support.csv')
    write(escape,root/'escape2_summary.csv'); write(missing,root/'missed_active_summary.csv')
    for method,name in ((ORACLE,'oracle_varx_results'),(NAIVE,'naive_varx_results'),(NC,'nc_varx_results'),(HOYW,'hoyw_iv_varx_results')):
        write([r for r in runs if r['method']==method],root/(name+'.csv'))
    for name,prefixes in [('parameter_recovery_summary',('A_','active_','TPR_','Precision_')),
        ('trf_recovery_summary',('Theta_','B_','H_u_')),('q_recovery_summary',('Q_','trace_Q')),
        ('gc_recovery_summary',('GC_','AONLY_FP','ENDTOEND_FP','integrated_GC','peak_frequency'))]:
        columns=['scope','rho_u','method']+[c for c in summary if c not in ('scope','rho_u','method') and c.startswith(prefixes)]
        write(summary[columns] if not summary.empty else [],root/(name+'.csv'),columns)
    write(profiles,root/'profile_likelihood_results.csv')
    ps=summarize(profiles)
    psummary=[dict(aggregation_level='OVERALL',**ps)]
    for n in sorted({r['network_seed'] for r in profiles}):
        for rho in (0.,.95):
            subset=[r for r in profiles if r['network_seed']==n and r['rho_u']==rho]
            if subset:
                psummary.append(dict(aggregation_level='NETWORK_RHO',network_seed=n,rho_u=rho,**summarize(subset)))
    write(psummary,root/'profile_likelihood_summary.csv')
    if not (root/'profile_candidate_manifest.csv').exists():
        write([],root/'profile_candidate_manifest.csv',IDS+['target','source','candidate_role','is_truth_free_candidate','is_historical_truth_diagnostic'])
    runtime=[dict(v['runtime'],operation='FOUR_INDEPENDENT_METHODS_AND_EVALUATION') for v in values]
    for p in sorted((root/'logs').glob('PROFILE_*_cost.json')):
        runtime.append(dict(json.loads(p.read_text()),operation='DEVELOPMENT_FIXED_NUISANCE_PROFILE'))
    write(runtime,root/'runtime_summary.csv')
    write([r for v in values for r in v.get('context_38d',[])],root/'historical_38d_context.csv')
    development=[v for v in values if v['meta']['scope']=='DEV']; confirmation=[v for v in values if v['meta']['scope']=='CONF']
    p=root/'development_decision.json'; devgate=json.loads(p.read_text()) if p.exists() else {}
    decision=decide(development,confirmation,profiles,devgate,cfg,status,reason)
    decision.update(execution_status=status,reason=reason,historical_training_window_difference_explicit=True,
        numerical_rules_frozen=True,profiles_development_only=True)
    atomic_json(decision,root/'decision_details.json')
    write([dict(item='PRIMARY_DIAGNOSIS',result=decision['primary_diagnosis']),
        dict(item='INDEPENDENT_EDGE_IDENTIFIER_VALIDATED',result=decision['edge_identification_success']),
        dict(item='FULL_ESTIMATOR_SUCCESS',result=decision['full_estimator_success']),
        dict(item='NEXT_PIPELINE_STEP',result=decision['next_pipeline_step'])],root/'decision_summary.csv')
    # The localization table retains all requested coefficient/rank fields and
    # adds available profile amplitudes/gains without substituting zeros for NA.
    write(decision['localization'],root/'missed_active_independent_estimation.csv')
    opening=root/'profile_opening.json'; opened=json.loads(opening.read_text()).get('opened',False) if opening.exists() else False
    expected=len(pd.read_csv(root/'profile_candidate_manifest.csv')) if opened else 0
    complete=bool(status=='COMPLETED' and len(values)==36 and len(profiles)==expected and decision['complete'])
    atomic_json(dict(completed_cases=len(values),completed_development_cases=len(development),completed_confirmation_cases=len(confirmation),
        completed_independent_fits=4*len(values),required_independent_fits=144,reused_historical_fits=2*len(values),
        profiles_opened=opened,completed_profiles=len(profiles),required_profiles=expected,confirmation_opened=(root/'confirmation_opened.json').exists(),complete=complete),root/'progress_status.json')
    from src.stats.ncyw38_figures import figures,scientific_report
    scientific_report(root,summary,pd.DataFrame(support),pd.DataFrame(missing),pd.DataFrame(escape),decision,values)
    if plots:
        figures(root,summary,pd.DataFrame(support),pd.DataFrame(missing),pd.DataFrame(escape),pd.DataFrame(edges),pd.DataFrame(profiles),values)
    return decision

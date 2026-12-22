"""Atomic 38J summaries; absent phases remain explicitly unassessed."""
import json
import numpy as np
import pandas as pd
from src.stats.psdj38_support import *
from src.stats.psdj38_gates import aggregate,confirmation,decide
from src.utils.qshrink38_io import atomic_csv

IDS=['scope','network_seed','replicate','rho_u','method']


def write(rows,path,columns=None):
    atomic_csv(rows if len(rows) else pd.DataFrame(columns=columns or IDS),path)


def collect(root,digest,prefix):
    return [unit(root,digest,p.stem) for p in sorted((root/'artifacts').glob(prefix+'*.pkl'))]


def grouping(values):
    for scope in ('DEV','CONF'):
        subset=[v for v in values if v['meta']['scope']==scope]
        if not subset:
            continue
        yield 'SCOPE',dict(scope=scope),subset
        for rho in (0.,.95):
            part=[v for v in subset if v['meta']['rho_u']==rho]
            if part:
                yield 'SCOPE_RHO',dict(scope=scope,rho_u=rho),part
        for n in sorted({v['meta']['network_seed'] for v in subset}):
            part=[v for v in subset if v['meta']['network_seed']==n]
            yield 'NETWORK',dict(scope=scope,network_seed=n),part
            for rho in (0.,.95):
                sub=[v for v in part if v['meta']['rho_u']==rho]
                if sub:
                    yield 'NETWORK_RHO',dict(scope=scope,network_seed=n,rho_u=rho),sub


def save_results(root,cfg,digest,status,reason=None,plots=False):
    values=collect(root,digest,'CASE_'); profiles=collect(root,digest,'LP_'); decompositions=collect(root,digest,'DECOMP_')
    rows=[f['row'] for v in values for f in v['fits'].values()]; edges=[e for v in values for e in v['edges']]
    geometry=[f['row'] for v in values for m,f in v['fits'].items() if m in METHODS]
    summary=[]
    for level,meta,subset in grouping(values):
        for method,s in aggregate(subset).items():
            summary.append(dict(meta,aggregation_level=level,method=method,**{k:v for k,v in s.items() if k!='network_recall_rows'}))
    write(rows,root/'per_run_metrics.csv'); write(summary,root/'principal_comparison_summary.csv')
    write([r for r in summary if r['aggregation_level'] in ('NETWORK','NETWORK_RHO')],root/'network_cluster_summary.csv')
    write([dict(v['meta'],**v['projection']['row']) for v in values],root/'projection_diagnostics.csv')
    whitening=[dict(v['meta'],**v['shared']['row']) for v in values]
    write(whitening,root/'whitening_diagnostics.csv')
    write(geometry,root/'conditional_covariance_diagnostics.csv'); write(geometry,root/'psd_geometry_summary.csv')
    write(geometry,root/'shrinkage_coefficients.csv')
    cvloss=[]; cvsummary=[]
    for v in values:
        for method in v['methods']:
            cv=v['fits'][method].get('cv')
            if cv is not None:
                cvloss.extend(dict(v['meta'],**r,method=method) for r in cv['losses'])
                cvsummary.extend(dict(v['meta'],**r,method=method,rho_selected=cv['rho'],selection_status=cv['status'],
                    rho_min=cv.get('rho_min'),SE_min=cv.get('SE_min'),one_SE_threshold=cv.get('one_SE_threshold')) for r in cv['summary'])
    write(cvloss,root/'cv_fold_losses.csv',IDS+['fold','rho','loss','admissible'])
    write(cvsummary,root/'cv_selection_summary.csv',IDS+['rho','mean_loss','SE','globally_admissible','rho_selected'])
    write(rows,root/'parameter_recovery_summary.csv'); write(edges,root/'edge_score_table.csv')
    write(summary,root/'fixed_cardinality_support_summary.csv'); write(summary,root/'escape2_summary.csv')
    missed=[e for e in edges if e['true_active'] and not e['selected_38f']]
    write(missed,root/'missed_active_summary.csv',IDS+['target','source','true_group_norm'])
    write(summary,root/'missed_active_aggregate_summary.csv')
    write(rows,root/'trf_recovery_summary.csv'); write(rows,root/'q_recovery_summary.csv')
    write(rows,root/'gc_aonly_summary.csv'); write(rows,root/'gc_endtoend_summary.csv')
    write([r for d in decompositions for r in d['rows']],root/'diagnostic_decomposition.csv')
    write([dict(status='NOT_RUN_OPTIONAL',scope='DEV',used_for_selection=False,reason='Optional cross-replicate benchmark disabled prospectively')],root/'crossrep_covariance_diagnostic.csv')
    write(profiles,root/'profile_likelihood_results.csv',IDS+['target','source','profile_delta_loglik'])
    profile_summary=[]
    for active in (True,False):
        part=[r for r in profiles if r['true_active']==active]
        profile_summary.append(dict(scope='DEV',true_active=active,n_profiles=len(part),
            n_positive=sum(bool(r.get('profile_gain_beyond_numerical_tolerance')) for r in part),
            median_gain=float(np.median([r['profile_delta_loglik'] for r in part])) if part else np.nan,
            status='ASSESSED' if part else 'UNASSESSED'))
    write(profile_summary,root/'profile_likelihood_summary.csv')
    runtime=[v['runtime'] for v in values]; write(runtime,root/'runtime_summary.csv')
    write([r for v in values for r in v['sensitivity']],root/'condition_sensitivity_diagnostics.csv')
    correlations=[]
    for method in METHODS:
        part=[]
        for v in values:
            if method not in v['fits']:
                continue
            old=v['fits'][RAW]['row']; projection=v['projection']['row']
            part.append(dict(rho=v['fits'][method]['row'].get('shrinkage_rho',np.nan),
                negative_eigenvalue_count=old['negative_eigenvalue_count'],relative_frobenius_repair=old['relative_frobenius_repair'],
                proxy_noise_trace=projection['V_trace'],proxy_noise_condition=projection['V_condition_number'],
                rho_u=v['meta']['rho_u'],network_seed=v['meta']['network_seed']))
        frame=pd.DataFrame(part)
        if not frame.empty:
            for field in frame.columns.drop('rho'):
                valid=frame[['rho',field]].dropna()
                coefficient=float(valid.corr().iloc[0,1]) if len(valid)>1 and (valid.std()>0).all() else np.nan
                correlations.append(dict(method=method,variable=field,Pearson_r=coefficient,n_cases=len(valid),descriptive_only=True))
    write(correlations,root/'shrinkage_difficulty_correlations.csv')
    dev=json.loads((root/'development_decision.json').read_text()) if (root/'development_decision.json').exists() else None
    selected=(dev or {}).get('selected_method'); conf_values=[v for v in values if v['meta']['scope']=='CONF']
    conf=confirmation(conf_values,selected,cfg) if selected else None
    decision=decide(dev,conf,decompositions,profiles,status,reason)
    atomic_json(decision,root/'decision_details.json'); write([{k:v for k,v in decision.items() if not isinstance(v,(dict,list))}],root/'decision_summary.csv')
    manifest=[dict(v['meta'],N_eff=cfg['N_eff'],historical_fit_N_eff=999,historical_training_window_differs=True,
        **{field+'_SHA256':file_hash(root/'artifacts'/(field+'_'+key(v['meta']['network_seed'],v['meta']['replicate'],v['meta']['rho_u'])+'.pkl'))
            for field in ('DATA','HIST')}) for v in values]
    write(manifest,root/'dataset_manifest.csv')
    if not (root/'profile_candidate_manifest.csv').exists():
        write([],root/'profile_candidate_manifest.csv',IDS+['target','source','candidate_role'])
    dev_count=sum(v['meta']['scope']=='DEV' for v in values); conf_count=len(conf_values)
    opening=json.loads((root/'profile_opening.json').read_text()) if (root/'profile_opening.json').exists() else {}
    required_profiles=len(pd.read_csv(root/'profile_candidate_manifest.csv')) if opening.get('opened') else 0
    profiles_complete=len(profiles)==required_profiles
    gate_closed=bool(dev and dev['complete'] and not dev['SHRUNK_NC_EDGE_SIGNAL_PRESENT'])
    complete=bool(dev_count==18 and len(decompositions)==18 and profiles_complete and (gate_closed or conf_count==18))
    atomic_json(dict(execution_status=status,configuration_digest=digest,completed_development_cases=dev_count,
        completed_confirmation_cases=conf_count,completed_new_fits=sum(len(v['methods']) for v in values),
        required_new_fits=90 if gate_closed else 108,completed_decomposition_cases=len(decompositions),
        completed_profiles=len(profiles),required_profiles=required_profiles,complete=complete),root/'progress_status.json')
    if plots:
        from src.stats.psdj38_figures import save_figures,report
        save_figures(root,values,summary,decompositions,selected or ISO)
        report(root,cfg,decision,values,summary,profiles)
    return decision

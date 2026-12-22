"""Read-only aggregation of bridge work units, unbounded gap fractions and figures."""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.utils.qshrink38_io import unit,atomic_csv,atomic_json
from src.stats.brdg38_support import case_key,cases
from src.stats.brdg38_curves import gap_fraction,ratio,matched_error_points

PRIMARY=('A_self_RMSE','GC_AUPRC')
FIELDS=('state_MSE','A_self_RMSE','A_active_RMSE','A_cross_RMSE','B_RMSE','H_u_NRMSE',
        'Q_RMSE','GC_AUPRC','GC_NRMSE','GC_AONLY_AUPRC','GC_AONLY_NRMSE','GC_ENDTOEND_AUPRC','GC_ENDTOEND_NRMSE')
COMPARE=('A_self_RMSE','B_RMSE','H_u_NRMSE','GC_AUPRC','GC_NRMSE')


def write(rows,path,reason='Required work units not yet completed'):
    atomic_csv(rows if rows else [dict(status='NOT_RUN',reason=reason)],path)


def collect(root,digest):
    references=[unit(root,digest,p.stem) for p in sorted((root/'artifacts').glob('REF_*.pkl'))]
    refits=[unit(root,digest,p.stem) for prefix in ('F_','M_') for p in sorted((root/'artifacts').glob(prefix+'*.pkl'))]
    posteriors=[unit(root,digest,p.stem) for p in sorted((root/'artifacts').glob('P_*.pkl'))]
    states=[unit(root,digest,p.stem) for p in sorted((root/'artifacts').glob('STATE_*.pkl'))]
    return references,refits,posteriors,states


def fractions(row,oracle,full):
    result={}
    for field,name,higher in (('A_self_RMSE','A_self',False),('GC_AUPRC','GC_AUPRC',True),
        ('B_RMSE','B',False),('H_u_NRMSE','Hu',False),('GC_NRMSE','GC_NRMSE',False),
        ('GC_ENDTOEND_AUPRC','GC_ENDTOEND_AUPRC',True),('GC_ENDTOEND_NRMSE','GC_ENDTOEND_NRMSE',False)):
        result['gap_fraction_'+name]=gap_fraction(row[field],oracle[field],full[field],higher)
    return result


def group_rows(rows,keys,fields):
    if not rows:
        return []
    frame=pd.DataFrame(rows); result=[]
    for group_key,group in frame.groupby(keys,dropna=False):
        if not isinstance(group_key,tuple):
            group_key=(group_key,)
        row=dict(zip(keys,group_key)); row['n_records']=len(group)
        if 'converged' in group:
            row['n_converged']=int(group['converged'].sum())
        for field in fields:
            if field in group:
                values=pd.to_numeric(group[field],errors='raise').dropna()
                row[field]=float(values.mean()) if len(values) else np.nan
                row[field+'_median']=float(values.median()) if len(values) else np.nan
                row[field+'_SD']=float(values.std(ddof=1)) if len(values)>1 else np.nan
        result.append(row)
    return result


def principal_summary(branches,by_network=False):
    keys=['rho_u']+(['network_seed'] if by_network else [])+['branch']
    rows=group_rows(branches,keys,FIELDS)
    lookup={tuple(r[k] for k in keys):r for r in rows}
    for row in rows:
        stem=tuple(row[k] for k in keys[:-1])
        oracle,full=lookup.get((*stem,'TRUE_STATE_ORACLE')),lookup.get((*stem,'FULL_EM_38C'))
        if oracle and full:
            row.update(fractions(row,oracle,full))
    return rows


def classify_fractions(tp_mean,tp_moments,lp_mean,config):
    near,large,minor=config['near_oracle_fraction'],config['large_fraction'],config['minor_fraction']
    a=np.array([tp_mean['gap_fraction_A_self'],tp_mean['gap_fraction_GC_AUPRC']])
    b=np.array([tp_moments['gap_fraction_A_self'],tp_moments['gap_fraction_GC_AUPRC']])
    c=np.array([lp_mean['gap_fraction_A_self'],lp_mean['gap_fraction_GC_AUPRC']])
    if not np.isfinite(np.r_[a,b,c]).all():
        return 'INCONCLUSIVE',[]
    candidates=[]
    if np.all(c<=minor):
        candidates.append('STATE_ERROR_NOT_SUFFICIENT')
    if np.all(a>=large) and np.all(b<=near):
        candidates.append('POSTERIOR_MEAN_APPROXIMATION_DOMINANT')
    if np.all(b<=near) and np.all(c-a>=minor):
        candidates.append('EM_PARAMETER_FEEDBACK_DOMINANT')
    if np.all(a>=large) and np.all(b>=large) and np.all(c-a<=minor):
        candidates.append('INTRINSIC_POSTERIOR_UNCERTAINTY_DOMINANT')
    if np.all(a>=minor) and np.all(c-a>=minor):
        candidates.append('MIXED_POSTERIOR_AND_EM_FEEDBACK')
    return (candidates[0] if candidates else 'INCONCLUSIVE'),candidates[1:]


def decisions(summary,clusters,curves,moments,config,technical):
    rows=[]
    for rho in config['rho_u_values']:
        group={r['branch']:r for r in summary if r['rho_u']==rho}
        complete=all(key in group and group[key]['n_records']==9 for key in (
            'TRUE_STATE_ORACLE','TP_MEAN_REFIT','TP_POSTERIOR_MOMENTS','LP_MEAN_REFIT','FULL_EM_38C'))
        relevant=[r for r in curves+moments if r['rho_u']==rho]
        converged=bool(len(relevant)==99 and all(r['converged'] for r in relevant))
        primary='INCONCLUSIVE'; secondary=[]; reason='Complete converged branch/curve evidence required'
        if technical and complete and converged:
            oracle,full=group['TRUE_STATE_ORACLE'],group['FULL_EM_38C']
            adverse=full['A_self_RMSE']>oracle['A_self_RMSE'] and oracle['GC_AUPRC']>full['GC_AUPRC']
            if adverse:
                primary,secondary=classify_fractions(group['TP_MEAN_REFIT'],group['TP_POSTERIOR_MOMENTS'],group['LP_MEAN_REFIT'],config)
                network_labels=[]
                for network in config['primary_networks']:
                    ng={r['branch']:r for r in clusters if r['rho_u']==rho and r['network_seed']==network}
                    label,_=classify_fractions(ng['TP_MEAN_REFIT'],ng['TP_POSTERIOR_MOMENTS'],ng['LP_MEAN_REFIT'],config)
                    network_labels.append(label)
                if any(label!=primary for label in network_labels):
                    reason='Network-cluster mechanism classifications disagree'; primary='INCONCLUSIVE'
                else:
                    reason='Both self-A and primary AONLY GC fractions support the predeclared category in all three clusters'
            else:
                reason='No adverse full-EM gap in both primary metrics; mechanistic fractions not interpretable as failure attribution'
        row=dict(rho_u=rho,TECHNICAL_VALIDITY='PASS' if technical else 'NOT_ASSESSED',
            TRUE_PARAMETER_STATE_QUALITY='REPORTED_IN_STATE_TABLE',TP_MEAN_RECOVERY='NOT_ASSESSED',TP_MOMENT_RECOVERY='NOT_ASSESSED',
            LP_STATE_DEGRADATION='REPORTED_IN_STATE_TABLE',TP_STATE_ERROR_GAP_EXPLAINED=np.nan,
            LP_STATE_ERROR_GAP_EXPLAINED=np.nan,RHO_ERROR_AMPLIFICATION_PRESENT='SEE_RHO_SENSITIVITY',
            PRIMARY_LATENT_FAILURE_MECHANISM=primary,SECONDARY_FAILURE_MECHANISM=';'.join(secondary),
            OVERALL_38D_DIAGNOSIS=primary,reason=reason,all_curve_and_moment_fits_converged=converged)
        if complete:
            for branch,field in (('TP_MEAN_REFIT','TP_MEAN_RECOVERY'),('TP_POSTERIOR_MOMENTS','TP_MOMENT_RECOVERY')):
                r=group[branch]
                near=all(r[k]<=config['near_oracle_fraction'] for k in ('gap_fraction_A_self','gap_fraction_GC_AUPRC'))
                large=all(r[k]>=config['large_fraction'] for k in ('gap_fraction_A_self','gap_fraction_GC_AUPRC'))
                row[field]='NEAR_ORACLE' if near else 'LARGE_DEGRADATION' if large else 'MIXED_OR_INTERMEDIATE'
            row['TP_STATE_ERROR_GAP_EXPLAINED']=json.dumps({k:group['TP_MEAN_REFIT'][k] for k in ('gap_fraction_A_self','gap_fraction_GC_AUPRC')})
            row['LP_STATE_ERROR_GAP_EXPLAINED']=json.dumps({k:group['LP_MEAN_REFIT'][k] for k in ('gap_fraction_A_self','gap_fraction_GC_AUPRC')})
        rows.append(row)
    return rows


def curve_analysis(curves):
    slopes=[]; matched=[]; rho_matched=[]; differences=[]
    frame=pd.DataFrame(curves)
    if not len(frame):
        return slopes,matched,rho_matched,differences
    for (n,rep,rho,family),group in frame.groupby(['network_seed','replicate','rho_u','error_source']):
        lookup={float(r['alpha']):r for r in group.to_dict('records')}
        if 0. in lookup and .25 in lookup:
            first,next_row=lookup[0.],lookup[.25]
            delta=next_row['state_error_MSE']-first['state_error_MSE']
            row=dict(network_seed=n,replicate=rep,rho_u=rho,error_source=family,
                S_A=ratio(next_row['A_self_RMSE']-first['A_self_RMSE'],delta),
                S_GC=ratio(next_row['GC_AUPRC']-first['GC_AUPRC'],delta),
                sensitivity_converged=bool(first['converged'] and next_row['converged']))
            for field in ('A_self_RMSE','B_RMSE','GC_NRMSE','GC_AUPRC'):
                values=group[field].to_numpy(); x=group['state_error_MSE'].to_numpy()
                row['Spearman_state_MSE_'+field]=float(spearmanr(x,values).statistic) if len(group)>=3 and np.ptp(values)>0 and np.ptp(x)>0 else np.nan
            slopes.append(row)
    for (n,rep,rho),group in frame.groupby(['network_seed','replicate','rho_u']):
        tp=group[group.error_source=='TP'].to_dict('records'); lp=group[group.error_source=='LP'].to_dict('records')
        if len(tp)==5 and len(lp)==5:
            matched.extend(dict(network_seed=n,replicate=rep,rho_u=rho,first_family='TP',second_family='LP',**r)
                for r in matched_error_points(tp,lp,COMPARE))
            by_tp={r['alpha']:r for r in tp}; by_lp={r['alpha']:r for r in lp}
            for alpha in sorted(by_tp):
                a,b=by_tp[alpha],by_lp[alpha]
                differences.append(dict(network_seed=n,replicate=rep,rho_u=rho,alpha=alpha,
                    delta_state_MSE_LP_minus_TP=b['state_error_MSE']-a['state_error_MSE'],
                    **{'delta_'+field+'_LP_minus_TP':b[field]-a[field] for field in COMPARE}))
    for (n,rep,family),group in frame.groupby(['network_seed','replicate','error_source']):
        low=group[group.rho_u==0].to_dict('records'); high=group[group.rho_u==.95].to_dict('records')
        if len(low)==5 and len(high)==5:
            rho_matched.extend(dict(network_seed=n,replicate=rep,error_source=family,first_rho=0.,second_rho=.95,**r)
                for r in matched_error_points(low,high,COMPARE))
    return slopes,matched,rho_matched,differences


def save_results(root,config,digest,status,reason=None,plots=False):
    refs,refits,posteriors,states=collect(root,digest)
    references={case_key(r['meta']['network_seed'],r['meta']['replicate'],r['meta']['rho_u']):r for r in refs}
    curves=[r['row'].copy() for r in refits if r['meta']['branch']!='TP_POSTERIOR_MOMENTS']
    moments=[r['row'].copy() for r in refits if r['meta']['branch']=='TP_POSTERIOR_MOMENTS']
    branches=[]
    for ref in refs:
        branches.extend((ref['oracle'].copy(),ref['full'].copy()))
        for family in ('TP','LP'):
            curves.append({**ref['oracle'],'error_source':family,'alpha':0.,'reused':True,'runtime_seconds':0.})
    branches += [r.copy() for r in curves if r['alpha']==1.]+moments
    long_gap=[]; wide_gap=[]
    for row in branches:
        ref=references[case_key(row['network_seed'],row['replicate'],row['rho_u'])]
        row.update(fractions(row,ref['oracle'],ref['full']))
        long_gap.append(row.copy())
    for ref in refs:
        same=[r for r in branches if (r['network_seed'],r['replicate'],r['rho_u'])==
              (ref['meta']['network_seed'],ref['meta']['replicate'],ref['meta']['rho_u'])]
        by_branch={r['branch']:r for r in same}
        wide={**ref['meta']}
        for family in ('TP','LP'):
            endpoint=by_branch.get(family+'_MEAN_REFIT')
            if endpoint:
                wide.update({f'fraction_full_gap_explained_A_self_{family}':endpoint['gap_fraction_A_self'],
                    f'fraction_full_gap_explained_GC_AUPRC_{family}':endpoint['gap_fraction_GC_AUPRC'],
                    f'fraction_full_gap_explained_GC_ENDTOEND_AUPRC_{family}':endpoint['gap_fraction_GC_ENDTOEND_AUPRC']})
        if 'TP_MEAN_REFIT' in by_branch and 'TP_POSTERIOR_MOMENTS' in by_branch:
            a,b=by_branch['TP_MEAN_REFIT'],by_branch['TP_POSTERIOR_MOMENTS']
            wide.update(delta_A_self_moments_vs_mean=b['A_self_RMSE']-a['A_self_RMSE'],
                delta_B_moments_vs_mean=b['B_RMSE']-a['B_RMSE'],delta_Hu_moments_vs_mean=b['H_u_NRMSE']-a['H_u_NRMSE'],
                delta_GC_AUPRC_moments_vs_mean=b['GC_AUPRC']-a['GC_AUPRC'])
        wide_gap.append(wide)
    groups=principal_summary(branches); clusters=principal_summary(branches,True)
    slopes,matched,rho_matched,differences=curve_analysis(curves)
    ratios=[]
    for slope in slopes:
        if slope['rho_u']!=0:
            continue
        high=next((r for r in slopes if (r['network_seed'],r['replicate'],r['error_source'],r['rho_u'])==
            (slope['network_seed'],slope['replicate'],slope['error_source'],.95)),None)
        if high:
            ratios.append(dict(network_seed=slope['network_seed'],replicate=slope['replicate'],error_source=slope['error_source'],
                S_A_low=slope['S_A'],S_A_high=high['S_A'],S_GC_low=slope['S_GC'],S_GC_high=high['S_GC'],
                A_slope_ratio_high_over_low=ratio(high['S_A'],slope['S_A']),
                GC_slope_ratio_high_over_low=ratio(high['S_GC'],slope['S_GC']),
                adverse_A_both=slope['S_A']>0 and high['S_A']>0,
                adverse_GC_both=slope['S_GC']<0 and high['S_GC']<0))
    technical=(root/'unit_test_summary.json').exists() and json.loads((root/'unit_test_summary.json').read_text()).get('passed',False)
    decision=decisions(groups,clusters,curves,moments,config,technical)
    state_rows=[r['row'] for r in states]
    slope_ratio_summary=[]
    for family in ('TP','LP'):
        values=[r for r in ratios if r['error_source']==family]
        if values:
            mean=lambda key:float(np.mean([r[key] for r in values]))
            slope_ratio_summary.append(dict(error_source=family,n_records=len(values),
                A_slope_ratio_high_over_low=ratio(mean('S_A_high'),mean('S_A_low')),
                GC_slope_ratio_high_over_low=ratio(mean('S_GC_high'),mean('S_GC_low')),
                note='ratios of paired arithmetic mean sensitivities; signed GC slope'))
    amplification=[]
    for family in ('TP','LP'):
        family_rows=[r for r in ratios if r['error_source']==family]
        if len(family_rows)==9:
            okay=True
            for network in config['primary_networks']:
                cluster=[r for r in family_rows if r['network_seed']==network]
                mean=lambda field:float(np.mean([r[field] for r in cluster]))
                okay &= bool(all(r['adverse_A_both'] and r['adverse_GC_both'] for r in cluster) and
                    ratio(mean('S_A_high'),mean('S_A_low'))>=1.05 and
                    ratio(mean('S_GC_high'),mean('S_GC_low'))>=1.05)
            if okay:
                amplification.append(family)
    for row in decision:
        relevant=[r for r in state_rows if r['rho_u']==row['rho_u']]
        if len(relevant)==9:
            tp=float(np.mean([r['TP_state_MSE'] for r in relevant])); lp=float(np.mean([r['LP_state_MSE'] for r in relevant]))
            row['TRUE_PARAMETER_STATE_QUALITY']=json.dumps(dict(mean_MSE=tp,
                mean_global_corr=float(np.mean([r['TP_state_global_corr'] for r in relevant]))))
            row['LP_STATE_DEGRADATION']='MSE_MORE_THAN_5PCT_HIGHER' if lp>1.05*tp else 'MSE_WITHIN_5PCT_OR_LOWER'
            row['LP_over_TP_mean_MSE']=ratio(lp,tp)
        row['RHO_ERROR_AMPLIFICATION_PRESENT']=';'.join(amplification) if amplification else 'NOT_ESTABLISHED'
    posterior_rows=[r['row'] for r in posteriors]
    tables=dict(true_parameter_smoother_metrics=[r for r in posterior_rows if r.get('family')=='TP'],
        smoother_comparison=state_rows,posterior_error_by_source=[r for s in states for r in s['sources']],
        tp_mean_refit_metrics=[r for r in branches if r['branch']=='TP_MEAN_REFIT'],
        lp_mean_refit_metrics=[r for r in branches if r['branch']=='LP_MEAN_REFIT'],tp_posterior_moment_metrics=moments,
        alpha_response_metrics=curves,
        alpha_response_group_summary=group_rows(curves,['rho_u','error_source','alpha'],('state_error_MSE',)+FIELDS[1:]),
        alpha_response_network_summary=group_rows(curves,['rho_u','network_seed','error_source','alpha'],('state_error_MSE',)+FIELDS[1:]),
        gap_decomposition=wide_gap,branch_gap_decomposition=long_gap,principal_branch_summary=groups,
        principal_branch_network_summary=clusters,rho_sensitivity_summary=slopes,rho_slope_ratios=ratios,
        rho_slope_ratio_summary=slope_ratio_summary,
        rho_sensitivity_group_summary=group_rows(slopes,['rho_u','error_source'],('S_A','S_GC')),
        matched_state_error_comparison=matched,matched_rho_state_error=rho_matched,TP_LP_alpha_contrasts=differences,
        full_em_38c_reference=[ref['full'] for ref in refs],decision_summary=decision)
    for name,rows in tables.items():
        write(rows,root/(name+'.csv'),reason or 'Required work units not yet completed')
    costs=[json.loads(p.read_text()) for p in sorted((root/'logs').glob('*_cost.json'))]
    write(costs,root/'runtime_summary.csv')
    diagnoses=[r['OVERALL_38D_DIAGNOSIS'] for r in decision]
    overall=diagnoses[0] if diagnoses and len(set(diagnoses))==1 else 'INCONCLUSIVE'
    atomic_json(dict(execution_status=status,reason=reason,configuration_digest=digest,
        completed_single_E_steps=len(posteriors),required_single_E_steps=36,
        completed_new_refits=len(refits),required_new_refits=162,
        response_rows=len(curves),required_response_rows=180,
        overall_diagnosis=overall,rho_specific_diagnoses=decision),root/'progress_status.json')
    atomic_json(dict(overall_diagnosis=overall,rho_specific=decision),root/'decision_summary.json')
    report(root,config,groups,decision,state_rows,slopes,status,reason)
    if plots:
        plot_results(root,groups,curves,branches,state_rows)
    return overall


def report(root,config,groups,decisions,state_rows,slopes,status,reason):
    def table(rows,fields):
        frame=pd.DataFrame(rows)
        return frame[[f for f in fields if f in frame]].to_string(index=False,float_format=lambda x:f'{x:.6g}') if len(frame) else 'Not yet available'
    text=f'''# Experiment 38D — oracle-smoother decomposition

Execution: {status}. Reason: {reason}.

The true-parameter smoother is not a source-state oracle. It knows the generative parameters
but infers x solely from y,u using the unchanged structured RTS algorithm. No true trajectory
or truth-based state initialization is passed to the smoother. Exactly one TP E-step and one
LP final replay are used per case; no complete EM is rerun.

## Principal comparison

Primary GC uses estimated A with true Q (AONLY). End-to-end GC uses estimated A and estimated Q.
Both the oracle and FULL_EM reference are scored separately under each convention; denominators
never mix AONLY and END_TO_END metrics. The GC_AUPRC/GC_NRMSE aliases in this report mean AONLY.

```text
{table(groups,['rho_u','branch','n_records','n_converged','state_MSE','A_self_RMSE','B_RMSE','H_u_NRMSE','GC_AUPRC','GC_NRMSE','gap_fraction_A_self','gap_fraction_GC_AUPRC'])}
```

## Frozen-posterior versus mean fitting

TP_MEAN_REFIT and LP_MEAN_REFIT fit fixed posterior means with the exact fully observed 38C
q20 oracle updates (995 transitions). TP_POSTERIOR_MOMENTS fits the same complete TP posterior
statistics without refreshing them (historical 999 ghost-lag transitions). This existing four-row
boundary difference is retained and documented, rather than silently changing 38C conventions.
Joint A/Theta means, conditional q(A) covariance, ARD, stability projection, one-step recentering
and diagonal Q_FIX_010 remain unchanged. Inner optimization uses the conditional/expected complete
transition likelihood, not a newly recomputed observed sensor likelihood. No E-step occurs in a refit.

## TP versus LP state quality

```text
{table(state_rows,['network_seed','replicate','rho_u','TP_state_MSE','LP_state_MSE','LP_over_TP_state_MSE','TP_LP_error_cosine_similarity','error_lag1_autocorr_median_TP','error_lag1_autocorr_median_LP'])}
```

## Empirical response and gap accounting

x(alpha)=(1-alpha)x_true+alpha*posterior_mean, with exact endpoint identities. No error whitening,
normalization, resampling or additional noise. State MSE is measured and checked against alpha^2
times endpoint MSE. Alpha zero reuses one original 38C oracle per case, shared by both curves;
alpha one is the corresponding mean refit. FULL_EM is an independent reference, never an alpha point.
Fractions are unbounded: negative values and values above one are preserved. Numerically negligible
denominators are NA using 64 float64 eps times metric scale. Group fractions are ratios of mean gaps,
with all nine observation records and separate three-network-cluster summaries.

Near-oracle means <=20% of the full gap in both self-A and AONLY GC AUPRC. Large/minor fractions
are >=0.70 / <=0.30. Category precedence is recorded in experiment_config.json, secondary mechanisms
are retained, and inconsistent network/rho evidence remains inconclusive. Nonconverged fits are visible.

## Local state-error sensitivity

```text
{table(slopes,['network_seed','replicate','rho_u','error_source','S_A','S_GC','sensitivity_converged'])}
```

Finite differences use alpha=0 and 0.25. GC sensitivity is signed (negative means deterioration).
Matched-state-MSE comparisons use interpolation only inside both observed ranges, never extrapolation.
These descriptive curves diagnose amplification; correlation alone is not proof of a mechanism.

## Mechanism diagnosis

```text
{table(decisions,['rho_u','TECHNICAL_VALIDITY','TP_MEAN_RECOVERY','TP_MOMENT_RECOVERY','PRIMARY_LATENT_FAILURE_MECHANISM','SECONDARY_FAILURE_MECHANISM','reason'])}
```

The required comparisons are oracle vs TP mean (unavoidable mean error); TP mean vs TP moments
(second-order information); TP vs LP posterior (parameter-induced distortion); LP alpha=1 vs FULL_EM
(whether final mean error is sufficient); and rho=0 vs .95 error sensitivities (design amplification).
All quantitative evidence is in the branch, gap, state comparison and sensitivity tables above.

## Reproducibility and limits

18 exact 38C endpoint cases, fixed lead field/noise/q20 basis, one BLAS thread, at most two RAM-safe
workers. True and learned parameter hashes, compressed float64 posterior covariances and lag cross
covariances, frozen sufficient-statistic hashes and convergence deltas are saved. Prior outputs remain
read-only. Nine observation records share three latent-process/network clusters: no independent-record
p-values are reported. Fixed-posterior optimization, empirical mean refitting and full EM are different
diagnostics; none introduces a new final estimator, uncertainty calibration or SNR regime.
'''
    (root/'scientific_report.md').write_text(text,encoding='utf8')
    (root/'execution_report.md').write_text(f'# 38D execution\n\nStatus: {status}. Reason: {reason}.\n'
        'Same command resumes atomic work units; checkpoints every 10 inner iterations and each completed fit.\n'
        'Expected: 36 one-step posteriors, 144 curve refits, 18 fixed-moment refits and 180 deduplicated response rows.\n',encoding='utf8')


def plot_results(root,groups,curves,branches,state_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=root/'plots'; folder.mkdir(parents=True,exist_ok=True)
    if not curves or not state_rows:
        atomic_json(dict(status='NOT_RUN',reason='Response/state work units not yet completed'),folder/'status.json')
        return
    frame=pd.DataFrame(curves); branch_frame=pd.DataFrame(branches); state_frame=pd.DataFrame(state_rows)
    colors={('TP',0.):'tab:blue',('TP',.95):'tab:cyan',('LP',0.):'tab:orange',('LP',.95):'tab:red'}
    full=branch_frame[branch_frame.branch=='FULL_EM_38C']
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    for field,label,name in (('state_MSE','State MSE','tp_vs_lp_state_mse'),('state_global_corr','State correlation','tp_vs_lp_state_corr')):
        fig,ax=plt.subplots(figsize=(6,4))
        for family in ('TP','LP'):
            for rho in (0.,.95):
                values=state_frame[state_frame.rho_u==rho][family+'_'+field]
                x=(0 if family=='TP' else 1)+(.12 if rho==.95 else -.12)
                ax.scatter(np.full(len(values),x),values,alpha=.45,color=colors[family,rho])
                ax.scatter([x],[values.mean()],marker='D',s=55,color=colors[family,rho],label=f'{family} rho={rho:g}')
        ax.set(xticks=[0,1],xticklabels=['True-parameter','Learned-parameter'],ylabel=label); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=170); plt.close(fig)
    comparisons=(('A_self_RMSE','tp_mean_vs_moment_A_self'),('B_RMSE','tp_mean_vs_moment_B'),
                 ('GC_AUPRC','tp_mean_vs_moment_GC_AUPRC'))
    principal=('TRUE_STATE_ORACLE','TP_MEAN_REFIT','TP_POSTERIOR_MOMENTS','LP_MEAN_REFIT','FULL_EM_38C')
    for field,name in comparisons+(( 'A_self_RMSE','oracle_tpmean_tpmoments_fullem_A_self'),
                                   ('GC_AUPRC','oracle_tpmean_tpmoments_fullem_GC')):
        selected=('TP_MEAN_REFIT','TP_POSTERIOR_MOMENTS') if name.startswith('tp_mean_') else principal
        fig,ax=plt.subplots(figsize=(max(6,len(selected)*1.7),4))
        for rho in (0.,.95):
            means=[branch_frame[(branch_frame.rho_u==rho)&(branch_frame.branch==b)][field].mean() for b in selected]
            ax.plot(np.arange(len(selected)),means,'o-',label=f'rho={rho:g}')
        ax.set(xticks=np.arange(len(selected)),xticklabels=[b.replace('_','\n') for b in selected],ylabel=field)
        ax.legend(); fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=170); plt.close(fig)
    alpha_fields=(('A_self_RMSE','A_self_RMSE_vs_alpha_TP_LP'),('B_RMSE','B_RMSE_vs_alpha_TP_LP'),
        ('H_u_NRMSE','Hu_NRMSE_vs_alpha_TP_LP'),('GC_AUPRC','GC_AUPRC_vs_alpha_TP_LP'),('GC_NRMSE','GC_NRMSE_vs_alpha_TP_LP'))
    for rho in (0.,.95):
        destination=folder/f'r{round(rho*100):03d}'; destination.mkdir(exist_ok=True)
        group=frame[frame.rho_u==rho]
        for field,name in alpha_fields:
            fig,ax=plt.subplots(figsize=(6,4))
            for family in ('TP','LP'):
                values=group[group.error_source==family]
                for _,case in values.groupby(['network_seed','replicate']):
                    case=case.sort_values('alpha'); ax.plot(case.alpha,case[field],alpha=.15,color=colors[family,rho])
                average=values.groupby('alpha')[field].mean()
                ax.plot(average.index,average,'o-',linewidth=2,color=colors[family,rho],label=family)
            level=full[full.rho_u==rho][field].mean()
            if np.isfinite(level):
                ax.axhline(level,color='black',linestyle=':',label='FULL_EM level (not alpha point)')
            ax.set(xlabel='State-error interpolation alpha',ylabel=field,title=f'rho={rho:g}'); ax.legend(fontsize=7)
            fig.tight_layout(); fig.savefig(destination/(name+'.png'),dpi=170); plt.close(fig)
    main_fields=(('A_self_RMSE','A_self_RMSE_vs_state_error'),('B_RMSE','B_RMSE_vs_state_error'),
                 ('GC_AUPRC','GC_AUPRC_vs_state_error'),('GC_NRMSE','GC_NRMSE_vs_state_error'))
    for field,name in main_fields:
        fig,ax=plt.subplots(figsize=(7,4.5))
        for (family,rho),group in frame.groupby(['error_source','rho_u']):
            means=group.groupby('alpha')[['state_error_MSE',field]].mean()
            ax.plot(means['state_error_MSE'],means[field],'o-',color=colors[family,rho],linewidth=2,label=f'{family} rho={rho:g}')
        for rho,values in full.groupby('rho_u'):
            ax.scatter([values['state_MSE'].mean()],[values[field].mean()],marker='*',s=160,edgecolor='black',
                color='black' if rho==0 else 'magenta',label=f'FULL_EM_38C rho={rho:g}')
        ax.set(xlabel='Measured state-error MSE',ylabel=field); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(folder/(name+'.png'),dpi=190); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for (family,rho),group in frame.groupby(['error_source','rho_u']):
        values=group.groupby('alpha')[['state_error_MSE','A_self_RMSE','GC_AUPRC']].mean()
        for ax,x,y in ((axes[0],'state_error_MSE','A_self_RMSE'),(axes[1],'A_self_RMSE','GC_AUPRC')):
            ax.plot(values[x],values[y],'o-',color=colors[family,rho],label=f'{family} rho={rho:g}')
    for rho,values in full.groupby('rho_u'):
        axes[0].scatter(values.state_MSE.mean(),values.A_self_RMSE.mean(),marker='*',s=150,color='black',label=f'FULL_EM rho={rho:g}')
        axes[1].scatter(values.A_self_RMSE.mean(),values.GC_AUPRC.mean(),marker='*',s=150,color='black')
    axes[0].set(xlabel='Measured state MSE',ylabel='Self-A RMSE'); axes[1].set(xlabel='Self-A RMSE',ylabel='A-only GC AUPRC')
    axes[0].legend(fontsize=7); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(folder/'state_error_to_A_to_GC.png',dpi=220)
    fig.savefig(folder/'state_error_to_A_to_GC.pdf'); plt.close(fig)

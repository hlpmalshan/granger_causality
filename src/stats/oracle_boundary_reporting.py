"""Absolute oracle diagnostics, boundary/control tables and resource reports."""
import json
import os
import numpy as np
import pandas as pd
from src.stats.oracle_boundary_support import PHASES,atomic_csv,atomic_json,file_hash
from src.stats.oracle_boundary_metrics import association
from src.utils.pipeline_resource_monitor import aggregate_resource_sessions

REQUIRED={PHASES[1]:('oracle_filtered_recovery','oracle_smoothed_recovery','source_level_recovery','posterior_uncertainty','observability_gramian'),
    PHASES[2]:('geometry_by_dimension','coarse_oracle_recovery','coarse_boundary_decisions','observability_by_dimension'),
    PHASES[3]:('refinement_history','confirmation_recovery'),PHASES[4]:('random_mixing_geometry','oracle_recovery','paired_meg_vs_random'),
    PHASES[5]:('geometry_candidates','static_pareto_front','oracle_triage','selected_geometry_confirmation')}
FIGURES=('static_condition_vs_Mx','entropy_effective_rank_vs_Mx','stable_rank_vs_Mx','coherence_vs_Mx',
    'oracle_global_corr_vs_Mx','oracle_median_source_corr_vs_Mx','oracle_q10_source_corr_vs_Mx','oracle_NMSE_vs_Mx',
    'static_vs_dynamic_boundary','observability_gramian_effective_rank_vs_horizon','observability_gramian_condition_vs_horizon',
    'filter_vs_smoother_recovery','posterior_variance_fraction_vs_Mx','meg_vs_random_singular_spectrum',
    'meg_vs_random_oracle_recovery','candidate_pool_geometry_metrics','selector_comparison_84x155',
    'weak_subspace_loading_vs_source_recovery','oracle_wall_time_vs_Mx','kalman_wall_time_vs_Mx','rts_wall_time_vs_Mx','peak_RAM_vs_Mx','CPU_utilization_vs_stage')
FINAL_SENTENCE='Experiment 37I identifies the oracle dynamic-observability boundary of the current synthetic-MEG latent VARX model and determines whether temporal dynamics rescue source dimensions that appear poorly conditioned under static lead-field diagnostics.'


def csv(rows,path,reason=None):
    atomic_csv(rows if len(rows) else [{'status':'NOT_RUN','reason':reason or 'Required stage not reached'}],path)


def phase_evaluations(study,phase):
    return [study.evaluations[name] for name in study.uses[phase]]


def write_tables(study):
    root=study.root
    exact=phase_evaluations(study,PHASES[1])
    all_gram=[r for rows in study.gramians.values() for r in rows]
    for key,file in (('filtered','oracle_filtered_recovery'),('smoothed','oracle_smoothed_recovery'),('uncertainty','posterior_uncertainty')):
        csv([e[key] for e in exact],root/PHASES[1]/(file+'.csv'),study.reason)
    csv([r for e in exact for r in e['source']],root/PHASES[1]/'source_level_recovery.csv',study.reason)
    csv([r for r in all_gram if r['geometry_id']=='CURRENT_SELECTOR_336_84' and r['network'] in study.config['exact_networks']],root/PHASES[1]/'observability_gramian.csv',study.reason)
    current=[study.geometries[name]['summary'] for name in study.current.values()]
    csv(current,root/PHASES[2]/'geometry_by_dimension.csv',study.reason)
    csv([e['smoothed'] for e in phase_evaluations(study,PHASES[2])],root/PHASES[2]/'coarse_oracle_recovery.csv',study.reason)
    csv([study.coarse[m] for m in study.config['grid'] if m in study.coarse],root/PHASES[2]/'coarse_boundary_decisions.csv',study.reason)
    csv([r for r in all_gram if r['geometry_id'].startswith('CURRENT_SELECTOR_336_')],root/PHASES[2]/'observability_by_dimension.csv',study.reason)
    csv(study.refinement,root/PHASES[3]/'refinement_history.csv',study.reason)
    csv([e['smoothed'] for e in phase_evaluations(study,PHASES[3]) if e['smoothed']['M_x'] in study.confirmations],root/PHASES[3]/'confirmation_recovery.csv',study.reason)
    gaussian=phase_evaluations(study,PHASES[4])
    csv([g['summary'] for g in study.geometries.values() if g['summary']['selector']=='GAUSSIAN'],root/PHASES[4]/'random_mixing_geometry.csv',study.reason)
    csv([{**e[key],'posterior_variance_fraction':e['uncertainty']['posterior_variance_fraction']} for e in gaussian for key in ('filtered','smoothed')],root/PHASES[4]/'oracle_recovery.csv',study.reason)
    index={(e['smoothed']['network'],e['smoothed']['replicate']):e for e in exact}
    paired=[]
    for e in gaussian:
        r=e['smoothed']
        original=index.get((r['network'],r['replicate']))
        if original:
            for key in ('global_correlation','median_source_correlation','q10_source_correlation','minimum_source_correlation','state_MSE','normalized_state_MSE'):
                for estimate in ('filtered','smoothed'):
                    paired.append({'network':r['network'],'replicate':r['replicate'],'estimate':estimate,'metric':key,
                        'MEG':original[estimate][key],'Gaussian':e[estimate][key],'Gaussian_minus_MEG':e[estimate][key]-original[estimate][key]})
    csv(paired,root/PHASES[4]/'paired_meg_vs_random.csv',study.reason)
    candidate=[study.geometries[name]['summary'] for name in study.audit_geometries]
    csv(candidate+study.audit_failures,root/PHASES[5]/'geometry_candidates.csv',study.reason)
    csv([r for r in candidate if r.get('pareto_non_dominated')],root/PHASES[5]/'static_pareto_front.csv',study.reason)
    audit=phase_evaluations(study,PHASES[5])
    csv([e['smoothed'] for e in audit if e['smoothed']['replicate']==0],root/PHASES[5]/'oracle_triage.csv',study.reason)
    selected_id=study.geometries[study.selected]['geometry_id'] if study.selected else None
    csv([e['smoothed'] for e in audit if e['smoothed']['geometry_id']==selected_id],root/PHASES[5]/'selected_geometry_confirmation.csv',study.reason)
    for phase,name,key in ((PHASES[1],'exact84_gate','exact84'),(PHASES[3],'boundary_summary','boundary'),(PHASES[5],'selected_geometry','selected_geometry')):
        if not (root/phase/(name+'.json')).exists():
            atomic_json(study.gates.get(key,{'status':'NOT_RUN','reason':study.reason}),root/phase/(name+'.json'))
    source=[r for e in study.evaluations.values() for r in e['source']]
    csv(source,root/'all_source_level_recovery.csv',study.reason)
    csv([e['uncertainty'] for e in study.evaluations.values()],root/'all_posterior_uncertainty.csv',study.reason)
    csv([e['smoothed'] for e in study.evaluations.values()],root/'all_oracle_smoothed_recovery.csv',study.reason)
    csv(all_gram,root/'all_observability_gramians.csv',study.reason)
    return current,source,all_gram


def associations(study,source):
    rows=[]
    if source:
        frame=pd.DataFrame(source)
        grouped=frame.groupby(['geometry_id','source_index']).mean(numeric_only=True).reset_index()
        for geometry,group in list(grouped.groupby('geometry_id'))+[('ALL_TESTED_GEOMETRIES',grouped)]:
            for x in ('whitened_source_gain','source_observability','weak_subspace_loading','posterior_variance','max_abs_source_coherence'):
                for y in ('smoothed_correlation','posterior_variance_fraction','smoothed_MSE'):
                    rows.append({'geometry_id':geometry,'predictor':x,'outcome':y,**association(group[x],group[y]),
                        'scope':'descriptive source means over observed oracle networks/replicates; not independent inference'})
    csv(rows,study.root/'source_property_associations.csv',study.reason)
    static=[]
    scores=pd.DataFrame([e['smoothed'] for e in study.evaluations.values()])
    if len(scores):
        mean=scores.groupby('geometry_id').mean(numeric_only=True)
        for g in study.geometries.values():
            if g['geometry_id'] in mean.index:
                static.append({**g['summary'],**mean.loc[g['geometry_id']].to_dict()})
    result=[]
    if len(static)>2:
        frame=pd.DataFrame(static)
        for x in ('condition_number','entropy_effective_rank','stable_rank','max_abs_coherence'):
            for y in ('global_correlation','q10_source_correlation','normalized_state_MSE'):
                result.append({'predictor':x,'outcome':y,**association(frame[x],frame[y]),'scope':'one mean per tested geometry; descriptive only'})
    csv(result,study.root/'static_dynamic_associations.csv',study.reason)
    return rows,result


def scaling(study):
    rows=[]
    costs=[r for r in study.costs.values() if r.get('work_unit_kind')=='oracle']
    for quantity,column in (('oracle_wall_seconds','wall_seconds'),('kalman_wall_seconds','filter_seconds'),('rts_wall_seconds','RTS_seconds'),('peak_RAM_bytes','peak_RAM_bytes')):
        if not costs:
            continue
        frame=pd.DataFrame(costs)
        # Primary slope uses the fixed current-selector coarse sweep: three networks per dimension.
        selected=frame[(frame.selector=='CURRENT_SELECTOR')&(frame.replicate==0)&(frame.network>=3900000)&frame.M_x.isin(study.config['grid'])]
        means=selected.groupby('M_x')[column].mean()
        for m,value in means.items():
            rows.append({'quantity':quantity,'M_x':int(m),'mean':float(value),'units':'bytes' if column=='peak_RAM_bytes' else 'seconds',
                'scope':'current-selector coarse sweep, one observation per network'})
        if len(means)>=2:
            b,a=np.polyfit(np.log(means.index.to_numpy(float)),np.log(means.to_numpy(float)),1)
            rows.append({'quantity':quantity,'log_log_intercept':float(a),'log_log_slope':float(b),'dimensions':len(means),
                'scope':'descriptive empirical slope; not an asymptotic complexity theorem'})
    csv(rows,study.root/'computational_scaling_summary.csv',study.reason)
    return costs,rows


def figures(study,current,source,gram,costs,resources):
    import matplotlib.pyplot as plt
    current=pd.DataFrame(current)
    recovery=pd.DataFrame([e['smoothed'] for e in phase_evaluations(study,PHASES[2])])
    uncertainty=pd.DataFrame([e['uncertainty'] for e in study.evaluations.values()])
    grams=pd.DataFrame(gram)
    stages=resources['stages']
    manifest=[]
    for name in FIGURES:
        fig,ax=plt.subplots(figsize=(10,5))
        available=False
        static={'static_condition_vs_Mx':('condition_number',25),'entropy_effective_rank_vs_Mx':('entropy_effective_rank',None),
            'stable_rank_vs_Mx':('stable_rank',None),'coherence_vs_Mx':('max_abs_coherence',.85)}
        dynamic={'oracle_global_corr_vs_Mx':('global_correlation',.85),'oracle_median_source_corr_vs_Mx':('median_source_correlation',.80),
            'oracle_q10_source_corr_vs_Mx':('q10_source_correlation',.50),'oracle_NMSE_vs_Mx':('normalized_state_MSE',None)}
        if name in static and len(current):
            key,threshold=static[name]
            ordered=current.sort_values('M_x')
            ax.plot(ordered.M_x,ordered[key],'o-',label='Current selector')
            if threshold:
                ax.axhline(threshold,color='black',ls='--',label='Static threshold')
            elif key=='entropy_effective_rank':
                ax.plot(ordered.M_x,[34 if m==84 else .4*m for m in ordered.M_x],'--',label='Static threshold')
            else:
                ax.plot(ordered.M_x,[12 if m==84 else .143*m for m in ordered.M_x],'--',label='Static threshold')
            ax.set(xlabel='Mx (155 sensors)',ylabel=key)
            ax.legend()
            available=True
        elif name in dynamic and len(recovery):
            key,threshold=dynamic[name]
            for network,group in recovery.groupby(recovery.network%1000):
                group=group.sort_values('M_x')
                ax.plot(group.M_x,group[key],'o-',label=f'Network index {network}')
            if threshold:
                ax.axhline(threshold,color='black',ls='--',label='Dynamic threshold')
            ax.set(xlabel='Mx (155 sensors)',ylabel=key)
            ax.legend()
            available=True
        elif name=='static_vs_dynamic_boundary' and study.gates.get('boundary'):
            boundary=study.gates['boundary']
            values=[boundary.get('M_x_static_star'),boundary.get('M_x_star')]
            if any(v is not None for v in values):
                ax.bar(['Static (tested)','Dynamic (confirmed)'],[v or 0 for v in values])
                for j,v in enumerate(values):
                    if v is None:
                        ax.text(j,1,'Not identified',ha='center')
                ax.set_ylabel('Largest tested qualified Mx')
                available=True
        elif name.startswith('observability_gramian_') and len(grams):
            key='entropy_effective_rank' if 'effective_rank' in name else 'condition_number_positive_spectrum'
            chosen=grams[(grams.M_x==84)&(grams.geometry_id=='CURRENT_SELECTOR_336_84')]
            for network,group in chosen.groupby('network'):
                ax.plot(group.horizon,group[key],'o-',label=str(network))
            if len(chosen):
                ax.set(xlabel='Horizon',ylabel=key)
                ax.set_xscale('log')
                if 'condition' in name:
                    ax.set_yscale('log')
                ax.legend()
                available=True
        elif name=='filter_vs_smoother_recovery' and study.evaluations:
            for e in phase_evaluations(study,PHASES[1]):
                ax.plot([0,1],[e['filtered']['global_correlation'],e['smoothed']['global_correlation']],'o-',alpha=.7)
            ax.axhline(.85,ls='--',color='black')
            ax.set(xticks=[0,1],xticklabels=['Filter','RTS smoother'],ylabel='Global correlation (exact failed 37H geometry)')
            available=bool(study.uses[PHASES[1]])
        elif name=='posterior_variance_fraction_vs_Mx' and len(uncertainty):
            subset=uncertainty[uncertainty.selector=='CURRENT_SELECTOR']
            ax.scatter(subset.M_x,subset.posterior_variance_fraction,alpha=.6)
            ax.set(xlabel='Mx',ylabel='Posterior trace / empirical signal variance')
            available=True
        elif name=='meg_vs_random_singular_spectrum':
            selected=[g for g in study.geometries.values() if g['geometry_id'] in ('CURRENT_SELECTOR_336_84','GAUSSIAN_84')]
            if len(selected)==2:
                for g in selected:
                    ax.semilogy(np.arange(1,85),g['singular_values'],label=g['summary']['selector'])
                ax.set(xlabel='Singular value index',ylabel='Singular value at matched median gain')
                ax.legend()
                available=True
        elif name in ('meg_vs_random_oracle_recovery','selector_comparison_84x155'):
            evaluations=list(study.evaluations.values())
            names=sorted({e['smoothed']['geometry_id'] for e in evaluations if e['smoothed']['M_x']==84})
            if name.startswith('meg_vs_random'):
                names=[n for n in names if n in ('CURRENT_SELECTOR_336_84','GAUSSIAN_84')]
            if names:
                ax.boxplot([[e['smoothed']['global_correlation'] for e in evaluations if e['smoothed']['geometry_id']==n] for n in names],tick_labels=names)
                ax.tick_params(axis='x',rotation=25)
                ax.axhline(.85,color='black',ls='--')
                ax.set_ylabel('Oracle smoothed global correlation; completed datasets')
                available=True
        elif name=='candidate_pool_geometry_metrics' and study.audit_geometries:
            for selector in study.config['selectors']:
                selected=[study.geometries[n]['summary'] for n in study.audit_geometries if study.geometries[n]['summary']['selector']==selector]
                ax.plot([g['candidate_pool'] for g in selected],[g['condition_number'] for g in selected],'o-',label=selector)
            ax.axhline(25,color='black',ls='--')
            ax.set(xlabel='Candidate pool size',ylabel='Condition number',yscale='log')
            ax.legend()
            available=True
        elif name=='weak_subspace_loading_vs_source_recovery' and source:
            frame=pd.DataFrame(source)
            means=frame.groupby(['geometry_id','source_index']).mean(numeric_only=True)
            ax.scatter(means.weak_subspace_loading,means.smoothed_correlation,alpha=.25,s=10)
            ax.set(xlabel='Loading in weakest 20% right singular subspace',ylabel='Mean oracle source correlation')
            available=True
        elif name in ('oracle_wall_time_vs_Mx','kalman_wall_time_vs_Mx','rts_wall_time_vs_Mx','peak_RAM_vs_Mx') and costs:
            key={'oracle_wall_time_vs_Mx':'wall_seconds','kalman_wall_time_vs_Mx':'filter_seconds','rts_wall_time_vs_Mx':'RTS_seconds','peak_RAM_vs_Mx':'peak_RAM_bytes'}[name]
            frame=pd.DataFrame(costs)
            ax.scatter(frame.M_x,frame[key]/(2**30 if key=='peak_RAM_bytes' else 1),alpha=.4)
            ax.set(xlabel='Mx',ylabel='Peak process-tree RSS (GiB)' if key=='peak_RAM_bytes' else 'Seconds',xscale='log',yscale='log')
            available=True
        elif name=='CPU_utilization_vs_stage' and len(stages):
            selected=stages.groupby('stage').mean_normalized_CPU_percent.apply(lambda s:pd.to_numeric(s,errors='coerce').mean()).dropna().sort_values().tail(14)
            if len(selected):
                ax.barh(selected.index,selected.values)
                ax.set_xlabel('Mean normalized process-tree CPU %')
                available=True
        if not available:
            ax.axis('off')
            ax.text(.5,.55,'NOT_RUN',ha='center',va='center',fontsize=22)
            ax.text(.5,.4,study.reason or 'Required stage not reached',ha='center',va='center',wrap=True)
        ax.set_title(name.replace('_',' '))
        fig.tight_layout()
        temporary=study.root/'plots'/(name+'.tmp')
        fig.savefig(temporary,format='png',dpi=130)
        plt.close(fig)
        os.replace(temporary,study.root/'plots'/(name+'.png'))
        manifest.append({'figure':name+'.png','status':'AVAILABLE' if available else 'NOT_RUN'})
    atomic_csv(manifest,study.root/'figure_manifest.csv')


def display(value):
    if isinstance(value,(float,np.floating)):
        return f'{value:.8g}'
    return str(value)


def report(study,source_associations,static_associations,resources,scaling_rows):
    rows=[]
    exact=phase_evaluations(study,PHASES[1])
    for estimate in ('filtered','smoothed'):
        for key in ('global_correlation','median_source_correlation','q10_source_correlation','minimum_source_correlation','state_MSE','normalized_state_MSE'):
            values=[e[estimate][key] for e in exact]
            rows.append({'estimate':estimate,'metric':key,'mean':float(np.mean(values)) if len(values)==9 else 'NOT_RUN',
                'completed_datasets':len(values),'required_datasets':9})
    csv(rows,study.root/'exact84_absolute_summary.csv',study.reason)
    boundary=study.gates.get('boundary',{})
    controls=study.gates.get('Gaussian',{})
    if study.status=='EXACT_84_DYNAMICALLY_QUALIFIED':
        action='rerun full 37H estimator pipeline on the original 84x155 geometry, replacing the static stop gate with the validated dynamic-oracle gate.'
    elif study.status=='CURRENT_SELECTOR_LIMITS_84_BUT_GEOMETRY_CAN_SUPPORT_IT':
        action='validate the new geometry selector independently, then rerun production inference at 84x155.'
    elif study.status=='DIMENSION_SAMPLE_REGIME_LIMITS_84_EVEN_WITH_RANDOM_MIXING':
        action='investigate sample length / dynamic complexity before further geometry work.'
    elif 'COMPUTE_LIMITED' in study.status or 'INCOMPLETE' in study.status or 'REPRODUCTION_FAILURE' in study.status:
        action='resolve the recorded computational or reproducibility limitation and resume this unchanged diagnostic before choosing a production experiment.'
    else:
        action='run the production estimator at the confirmed dynamic boundary Mx*, then separately study whether more sensors/SNR/trials can extend the boundary.'
    decisions=[{'quantity':'primary_status','value':study.status},{'quantity':'M_x_star','value':boundary.get('M_x_star','NOT_DETERMINED')},
        {'quantity':'M_x_static_star','value':boundary.get('M_x_static_star','NOT_DETERMINED')},
        {'quantity':'delta_M','value':boundary.get('delta_M','NOT_DETERMINED')},{'quantity':'next_action','value':action}]
    atomic_csv(decisions,study.root/'decision_summary.csv')
    run=pd.read_csv(study.root/'run_resource_summary.csv').iloc[0].to_dict()
    lines=['# Experiment 37I execution report','',f"Primary status: **{study.status}**.",'',study.reason or 'The six diagnostic phases completed under the frozen configuration.','',
        f"Completed phases: {study.phase}/6. Unique completed oracle passes: {len(study.evaluations)}. Production estimator fits: 0.",'',
        '## A. Does the exact 37H geometry recover dynamically?','',json.dumps(study.gates.get('exact84',{'status':'NOT_RUN'}),sort_keys=True),'',
        '| Estimate | Metric | Mean across all nine datasets |','|---|---|---:|']
    lines += [f"| {r['estimate']} | {r['metric']} | {display(r['mean'])} |" for r in rows]
    lines += ['','The exact rejected 37H C matrix is reused without modification. Static qualification does not stop any 37I oracle evaluation. Per-dataset qualifications and every source correlation are preserved in the Phase-1 tables.','',
        '## B. What does smoothing add?','']
    for key in ('delta_correlation','delta_NMSE','posterior_variance_fraction','realized_MSE','expected_MSE','realized_to_expected_MSE_ratio'):
        values=[e['uncertainty'][key] for e in exact]
        lines.append(f"{key}: {display(float(np.mean(values))) if len(values)==9 else 'NOT_RUN (all nine required)' }.")
    lines += ['','NMSE uses the sum of squared errors divided by the sum of squared signal deviations from each source\'s temporal mean. The posterior fraction U is mean posterior trace divided by empirical centered signal variance. Realized versus posterior-expected MSE is descriptive calibration only.','',
        '## C/D. Dynamic and static boundaries','',json.dumps(boundary,sort_keys=True),'',
        'Mx* denotes the largest tested dimension that satisfies pooled thresholds and 2/3 passing observations in every network. Coarse passes require all three one-replicate networks. Non-monotone reversals and any disagreement of coarse and robust confirmation are retained; untested source counts are not asserted to pass. If all coarse points pass through 84, the study establishes no upper boundary above 84.','',
        '## E. Where do the metrics deteriorate?','',
        'geometry_by_dimension.csv and the boundary curves give every tested dimension. Static descriptive limits are condition number <=25, entropy rank >=0.4 Mx (34 at 84), stable rank >=0.143 Mx (12 at 84), and coherence <=0.85. Dynamic limits remain global >=0.85, median >=0.80 and q10 >=0.50. No post-hoc deterioration cutoff is introduced. Posterior fractions and NMSE are shown as continuous diagnostics.','',
        '## F. Does temporal dynamics expand observable dimensionality?','',
        'all_observability_gramians.csv reports horizons 1, 5, 10, 25 and 50 for every evaluated geometry/network, including entropy/stable-rank gains relative to horizon 1. Positive eigenvalues use the fixed 1e-10 relative threshold. Regularized logdet uses max(1e-14, 1e-10 trace(W)/dim(W)). These Gramians characterize deterministic observability; recovery also depends on ongoing process noise and observation noise.','',
        '## G. Is 84/155 dimensionality itself limiting?','',json.dumps(controls,sort_keys=True),'',
        'The Gaussian matrix is generated once with seed 3984155. It uses the same true A/B/Q, x/u trajectory and observation-noise seeds as Phase 1. Only C changes. Its median whitened gain matches 1.262740501157872 with one global scalar. Paired absolute results are in paired_meg_vs_random.csv. Gaussian success uses the same robust dynamic criterion, as approved before execution.','',
        '## H/I. Selector and candidate-pool limitations','',json.dumps(study.gates.get('geometry_audit',{'status':'NOT_RUN'}),sort_keys=True),'',
        'The original 336 candidates are the prefix of every enlarged pool. The additional 2352 sources are generated once with fixed new seeds 3990301/3990302/3990303. Sensors/normals remain exactly those of 37H. Current selection is unchanged; RRQR uses deterministic column-pivoted QR; greedy logdet uses the specified fixed ridge and Schur-complement determinant increments. Every geometry uses one global SNR scalar, preserving relative physical column sensitivities.','',
        'Non-dominated geometries are shortlisted using only condition number, entropy/stable rank, coherence, pool size and the approved selector tie-break. At most four are triaged. The one diagnostic winner is frozen using the predeclared coarse-oracle ordering before completing its three-noise confirmation. This use of triage recovery is limited to the explicitly requested diagnostic selection; no production selector is adopted. All conclusions about synthetic MEG are limited to the finite tested pools and shortlist, not a proof of intrinsic impossibility.','',
        '## J. Which source property predicts recovery?','']
    eligible=[r for r in source_associations if r['geometry_id']=='ALL_TESTED_GEOMETRIES' and r['outcome']=='smoothed_correlation' and isinstance(r['Spearman_rho'],float)]
    if eligible:
        best=max(eligible,key=lambda r:abs(r['Spearman_rho']))
        lines.append(f"Largest absolute pooled descriptive association with source correlation: {best['predictor']}, Spearman rho={best['Spearman_rho']:.6g}. Geometry-specific correlations are retained and may differ.")
    else:
        lines.append('NOT_RUN: source diagnostics are unavailable.')
    lines += ['','source_property_associations.csv compares whitened column gain, squared observability, weak-subspace loading, posterior variance and source coherence. Source summaries average repeated observations within geometry/source before association. static_dynamic_associations.csv uses one recovery mean per geometry. These are descriptive associations without p-values, FDR, or causal attribution. The weak subspace uses the bottom ceil(20% of Mx) right singular vectors.','',
        '## K. Computational scaling','',json.dumps(run,sort_keys=True),'',
        f"Current-session wall time before report generation, including startup checks: {getattr(study,'elapsed_before_reporting',0):.3f} seconds. Final status records the additional reporting/integrity wall time. Process-tree sampling covers the diagnostic pipeline after preflight; resumed coordinator sessions are combined in resource summaries.",'',
        '| Quantity | Log-log slope | Tested dimensions |','|---|---:|---:|']
    lines += [f"| {r['quantity']} | {r['log_log_slope']:.6g} | {r['dimensions']} |" for r in scaling_rows if 'log_log_slope' in r]
    lines += ['','The scaling fits use current-selector coarse runs only. They describe measured KF, RTS, oracle work-unit wall time and peak RAM; they are not asymptotic complexity claims. Full predicted/filtered companion covariance histories are retained during an oracle pass, while the backward RTS covariance is streamed. Full current-state means and covariance blocks are saved. This storage reduction preserves the KF/RTS arithmetic and is tested against the historical smoother; no model dimension or sampling setting is reduced.','',
        f"Hard limits remain 24 hours per work unit and {study.config['limits']['RAM_bytes']/2**30:.4f} GiB process-tree RSS, with the inherited disk reserve. Historical 12-hour/16-GiB warning flags do not stop a unit. A hard failure is recorded and yields a compute-limited outcome without relabelling it a dynamic failure. GPU metrics are optional; no GPU solver is introduced.",'',
        '## Next action','',action,'','Historical inputs and sources are protected by hashes and a before/after inventory. The next experiment is not implemented here.','',FINAL_SENTENCE]
    temporary=study.root/'execution_report.md.tmp'
    temporary.write_text('\n'.join(lines)+'\n',encoding='utf8')
    os.replace(temporary,study.root/'execution_report.md')


def finish(study):
    study.save()
    resources=aggregate_resource_sessions(study.root)
    current,source,gram=write_tables(study)
    source_relations,static_relations=associations(study,source)
    costs,scaling_rows=scaling(study)
    figures(study,current,source,gram,costs,resources)
    report(study,source_relations,static_relations,resources,scaling_rows)
    required=[study.root/phase/(file+'.csv') for phase,files in REQUIRED.items() for file in files]
    required += [study.root/'plots'/(name+'.png') for name in FIGURES]
    required += [study.root/file for file in ('experiment_config.json','historical_input_hashes.json','resource_monitor_config.json',
        'resource_samples.csv','stage_resource_summary.csv','run_resource_summary.csv','computational_scaling_summary.csv','source_manifest.csv',
        'decision_summary.csv','execution_report.md')]
    missing=[str(p) for p in required if not p.exists() or not p.stat().st_size]
    if missing:
        raise RuntimeError(f'37I required output integrity failed: {missing}')
    atomic_json({'passed':True,'required_outputs':[{'path':str(p),'SHA256':file_hash(p)} for p in required],
        'all_requested_phases_completed':study.phase==6},study.root/'output_integrity.json')

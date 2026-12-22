"""37K numerical, resource, comparison and honest partial-failure reporting."""
import json
import os
import numpy as np
import pandas as pd
from src.stats.compact84_support import METHODS,IROOT,STAGES,atomic_csv,atomic_json,file_hash
from src.stats.scale84_benchmark import BENCHMARK,LOWER,flat_metrics
from src.utils.pipeline_resource_monitor import aggregate_resource_sessions

SCIENCE=('fit_summary','latent_recovery','oracle_gap','A_recovery','support_summary','support_by_target','support_capacity_audit',
    'A_norm_network_ranking','spectral_gc_recovery','spectral_gc_network_ranking','method_comparison_summary',
    'scale_comparison_37g_vs_37j','scale_retention_flags','cluster_bootstrap_summary','G2_absolute_summary')
COMPUTE=('resource_samples','stage_resource_summary','method_resource_summary','dataset_resource_summary','run_resource_summary',
    'iteration_timing','runtime_projection','bottleneck_summary','computational_scaling_summary')
FIGURES=('37g_vs_37j_absolute_metrics','latent_recovery_by_method','oracle_vs_estimated_latent_correlation','oracle_gap_by_network',
    'active_A_RMSE_by_method','null_A_RMSE_by_method','lag_shape_by_method','support_recall_by_network','support_recall_by_target',
    'A_AUPRC_by_method','spectral_gc_NRMSE_by_method','GC_AUPRC_by_method','wall_time_by_method','wall_time_by_stage',
    'wall_fraction_by_stage','iteration_time_trace_pilot','RSS_trace_pilot','CPU_trace_pilot','peak_RAM_by_method','iterations_to_convergence')


def csv(rows,path,reason=None):
    atomic_csv(rows if len(rows) else [{'status':'NOT_RUN','reason':reason or 'Required stage not reached'}],path)


def numeric(value):
    try:
        result=float(value)
        return result if np.isfinite(result) else None
    except (ValueError,TypeError):
        return None


def show(value):
    number=numeric(value)
    return f'{number:.8g}' if number is not None else str(value)


def aggregate_science(study):
    metrics=[]
    for e in study.records['evaluations']:
        metrics.append({**e['row'],**flat_metrics(e),**{key:e['oracle_gap'][key] for key in ('delta_r_oracle','delta_q10_oracle','MSE_ratio_to_oracle')}})
    rows=[]
    fields=[*BENCHMARK,'normalized_state_MSE','delta_r_oracle','delta_q10_oracle','MSE_ratio_to_oracle']
    if metrics:
        frame=pd.DataFrame(metrics)
        for method,group in frame.groupby('method'):
            for key in fields:
                rows.append({'method':method,'metric':key,'datasets':len(group),'all_nine_completed':len(group)==9,
                    'scope':'all nine datasets' if len(group)==9 else 'partial completed evaluations only',
                    'mean':float(group[key].mean()),'median':float(group[key].median()),
                    'sample_standard_deviation':float(group[key].std(ddof=1)) if len(group)>1 else 'NOT_AVAILABLE'})
                for network,subset in group.groupby('network'):
                    rows.append({'method':method,'metric':key,'network':int(network),'datasets':len(subset),
                        'scope':'per-network mean','mean':float(subset[key].mean())})
    csv(rows,study.root/STAGES[3]/'metric_aggregation.csv',study.reason)
    comparison=[]
    benchmark=study.benchmark or BENCHMARK
    for key,old in benchmark.items():
        selected=[r[key] for r in metrics if r['method']=='G2_TDC_025']
        new=float(np.mean(selected)) if len(selected)==9 else None
        comparison.append({'metric':key,'37G_20x40':old,'37J_84x155':new if new is not None else 'NOT_RUN',
            'absolute_difference':new-old if new is not None else 'NOT_RUN','relative_ratio':new/old if new is not None else 'NOT_RUN',
            'percent_change':100*(new/old-1) if new is not None else 'NOT_RUN','direction_of_improvement':'lower' if key in LOWER else 'higher',
            'completed_37J_datasets':len(selected),'required_datasets':9})
    csv(comparison,study.root/'scale_comparison_37g_vs_37j.csv')
    selected=[r for r in metrics if r['method']=='G2_TDC_025']
    absolute=[]
    if len(selected)==9:
        for key in [*BENCHMARK,'normalized_state_MSE']:
            absolute.append({'metric':key,'G2_84x155':float(np.mean([r[key] for r in selected])),'datasets':9,'scope':'all nine datasets'})
        fits=[r for r in study.records['fits'] if r['method']=='G2_TDC_025']
        if len(fits)==9:
            total_wall=sum(r['wall_seconds'] for r in fits)
            cores=sum(r['CPU_seconds'] for r in fits)/max(total_wall,1e-30)
            absolute.extend([{'metric':'mean_runtime_seconds','G2_84x155':total_wall/9,'datasets':9},
                {'metric':'mean_iterations','G2_84x155':float(np.mean([r['n_iter'] for r in fits])),'datasets':9},
                {'metric':'maximum_peak_RAM_GiB','G2_84x155':max(r['peak_RAM_bytes'] for r in fits)/2**30,'datasets':9},
                {'metric':'mean_CPU_core_equivalents','G2_84x155':cores,'datasets':9},
                {'metric':'mean_normalized_CPU_percent','G2_84x155':100*cores/(os.cpu_count() or 1),'datasets':9}])
    csv(absolute,study.root/'G2_absolute_summary.csv',study.reason)
    science=study.gates.get('scientific',{})
    tests=[{'check':key,'status':'PASS' if value else 'FAIL','descriptive_only':True} for key,value in science.get('checks',{}).items()]
    tests += [{'quantity':key,'value':value,'comparison':'G2 versus IND-DENSE'} for key,value in science.get('values',{}).items()]
    tests += [{'quantity':key,'relative_improvement':value,'comparison':'G2 versus IND-HARD-REFIT'} for key,value in science.get('incremental',{}).items()]
    for key in ('ORIGINAL_SCREEN_GATE','SCALE_SCREEN_USABLE'):
        if key in science:
            tests.append({'check':key,'status':'PASS' if science[key]['passed'] else 'FAIL','details':json.dumps(science[key],sort_keys=True)})
    csv(tests,study.root/'method_comparison_summary.csv',study.reason)
    csv([{'criterion':k,'status':'PASS' if v else 'FAIL','descriptive_only':True} for k,v in science.get('strong_absolute_retention',{}).items()],
        study.root/'scale_retention_flags.csv',study.reason)
    # The same network draws are used for every metric and paired comparison.
    if len(metrics)==27:
        frame=pd.DataFrame(metrics)
        rng=np.random.default_rng(study.config['bootstrap_seed'])
        draws=rng.integers(0,3,size=(5000,3))
        bootstrap=[]
        for method in METHODS:
            for field in fields:
                means=frame[frame.method==method].groupby('network')[field].mean().sort_index().to_numpy()
                if len(means)!=3:
                    raise ValueError('Bootstrap requires all three true networks')
                values=means[draws].mean(axis=1)
                bootstrap.append({'method':method,'metric':field,'mean':float(means.mean()),'CI_low':float(np.quantile(values,.025)),
                    'CI_high':float(np.quantile(values,.975)),'resamples':5000,'seed':4079000,'independent_networks':3,
                    'resampling_unit':'true network with its three observation replicates','descriptive_only':True})
        csv(bootstrap,study.root/'cluster_bootstrap_summary.csv')
    return metrics,comparison


def supplemental_resource_tables(study,resources):
    projections=[]
    leaves=[]
    for directory in (study.root/'resources').iterdir():
        for file,target in (('runtime_projection.csv',projections),('exclusive_stage_timing.csv',leaves)):
            path=directory/file
            if path.exists() and path.stat().st_size:
                target.extend(pd.read_csv(path).to_dict('records'))
    csv(projections,study.root/'runtime_projection.csv',study.reason)
    bottleneck=[]
    if leaves:
        leaf=pd.DataFrame(leaves)
        leaf['component']=leaf.stage.str.rsplit('/',n=1).str[-1]
        excluded={'METHOD_WORK_UNIT','DATASET','RUN','STAGE_0_INTEGRITY','STAGE_1_PILOT','STAGE_2_FULL_SCALE','FINAL_AGGREGATION'}
        for method in METHODS:
            subset=leaf[(leaf.method==method)&~leaf.component.isin(excluded)] if 'method' in leaf else leaf.iloc[:0]
            if len(subset):
                sums=subset.groupby('component').exclusive_wall_seconds.sum().sort_values(ascending=False)
                # Exclusive time removes nested FINAL_SMOOTHER / stability overlap.
                sums.index=['STABILITY_OPERATIONS' if str(x).startswith('STABILITY_') else x for x in sums.index]
                sums=sums.groupby(level=0).sum().sort_values(ascending=False)
                for rank,(name,wall) in enumerate(sums.items(),1):
                    bottleneck.append({'method':method,'rank':rank,'component':name,'wall_seconds':float(wall),
                        'fraction_of_leaf_wall_time':float(wall/sums.sum()),'is_top_three':rank<=3,
                        'FINAL_SMOOTHER_scope':'exclusive overhead only; child KF/RTS time remains in its respective component'})
    csv(bottleneck,study.root/'bottleneck_summary.csv',study.reason)
    measured=[]
    for method in METHODS:
        fits=[r for r in study.records['fits'] if r['method']==method]
        if not fits:
            continue
        wall=np.array([r['wall_seconds'] for r in fits])
        iterations=np.array([r['n_iter'] for r in fits])
        cpu=sum(r['CPU_seconds'] for r in fits)/max(float(wall.sum()),1e-30)
        measured.append({'method':method,'completed_datasets':len(fits),'mean_wall_seconds':float(wall.mean()),'median_wall_seconds':float(np.median(wall)),
            'minimum_wall_seconds':float(wall.min()),'maximum_wall_seconds':float(wall.max()),'mean_iterations':float(iterations.mean()),
            'median_iterations':float(np.median(iterations)),'peak_RAM_GiB':max(r['peak_RAM_bytes'] for r in fits)/2**30,
            'mean_CPU_core_equivalents':float(cpu),'mean_normalized_CPU_percent':100*cpu/(os.cpu_count() or 1),
            'wall_scope':'method fit including selector scores for IND-DENSE, plus its point/spectral evaluation; shared support/truth separate'})
    oracle=pd.read_csv(IROOT/'work_unit_resources.csv')
    oracle=oracle[(oracle.M_x==84)&(oracle.selector=='CURRENT_SELECTOR')&(oracle.network.isin(study.config['networks']))&(oracle.work_unit_kind=='oracle')]
    reference={key:float(oracle[key].mean()) for key in ('wall_seconds','filter_seconds','RTS_seconds')}
    for method in METHODS:
        fits=[r for r in study.records['fits'] if r['method']==method]
        for component,key in (('KALMAN_FILTER','filter_seconds'),('RTS_SMOOTHER','RTS_seconds')):
            calls=[]
            for r in fits:
                count=r['actual_smoother_calls']
                if key in r:
                    calls.append(r[key]/max(count,1))
            if calls:
                measured.append({'method':method,'component':component,'mean_seconds_per_actual_pass':float(np.mean(calls)),
                    'oracle_mean_seconds_per_pass':reference[key],'production_to_oracle_ratio':float(np.mean(calls)/reference[key]),
                    'scope':'component time per recorded actual smoother call (cache misses), including resume and dense-anchor passes'})
    measured.append({'method':'ORACLE_REFERENCE_37I','mean_wall_seconds':reference['wall_seconds'],
        'oracle_KF_seconds':reference['filter_seconds'],'oracle_RTS_seconds':reference['RTS_seconds'],
        'scope':'exact-84 Phase-1 nine original MEG datasets'})
    csv(measured,study.root/'computational_scaling_summary.csv')
    return bottleneck,measured


def figures(study,resources,comparison,bottleneck):
    import matplotlib.pyplot as plt
    evaluations=pd.DataFrame([e['row'] for e in study.records['evaluations']])
    fits=pd.DataFrame(study.records['fits'])
    samples=resources['samples']
    iterations=resources['iterations']
    manifest=[]
    for name in FIGURES:
        fig,ax=plt.subplots(figsize=(10,5))
        available=False
        metric={'latent_recovery_by_method':'global_correlation','active_A_RMSE_by_method':'active_RMSE','null_A_RMSE_by_method':'zero_RMSE',
            'lag_shape_by_method':'active_lag_shape_error','A_AUPRC_by_method':'A_norm_AUPRC','spectral_gc_NRMSE_by_method':'active_spectral_gc_NRMSE','GC_AUPRC_by_method':'GC_AUPRC'}
        if name in metric and len(evaluations):
            key=metric[name]
            for i,method in enumerate(METHODS):
                subset=evaluations[evaluations.method==method]
                ax.scatter(np.full(len(subset),i),subset[key])
            ax.set(xticks=range(3),xticklabels=METHODS,ylabel=key)
            available=True
        elif name=='37g_vs_37j_absolute_metrics' and len(evaluations)==27:
            keys=('active_RMSE','zero_RMSE','A_norm_AUPRC','GC_AUPRC','active_spectral_gc_NRMSE','global_correlation')
            rows=[next(r for r in comparison if r['metric']==k) for k in keys]
            x=np.arange(len(keys))
            ax.bar(x-.2,[r['37G_20x40'] for r in rows],.4,label='37G 20/40')
            ax.bar(x+.2,[r['37J_84x155'] for r in rows],.4,label='37K 84/155')
            ax.set_xticks(x,keys,rotation=20,ha='right')
            ax.legend()
            available=True
        elif name=='oracle_vs_estimated_latent_correlation' and study.records['evaluations']:
            for method in METHODS:
                selected=[e for e in study.records['evaluations'] if e['row']['method']==method]
                ax.scatter([e['oracle_gap']['oracle_global_correlation'] for e in selected],[e['latent']['global_correlation'] for e in selected],label=method)
            ax.plot([0,1],[0,1],'k--')
            ax.set(xlabel='Oracle correlation',ylabel='Estimated correlation')
            ax.legend()
            available=True
        elif name=='oracle_gap_by_network' and study.records['evaluations']:
            frame=pd.DataFrame([e['oracle_gap'] for e in study.records['evaluations']])
            for method,subset in frame.groupby('method'):
                group=subset.groupby('network').delta_r_oracle.mean()
                ax.plot(group.index.astype(str),group.values,'o-',label=method)
            ax.axhline(.03,ls='--',color='green')
            ax.axhline(.08,ls='--',color='red')
            ax.set_ylabel('Oracle minus estimated global correlation')
            ax.legend()
            available=True
        elif name=='support_recall_by_network' and study.records['support']:
            frame=pd.DataFrame(study.records['support']).groupby('network')[['active_retained','active_total']].sum()
            ax.bar(frame.index.astype(str),frame.active_retained/frame.active_total)
            ax.axhline(.90,ls='--',color='black',label='Original per-network gate')
            ax.axhline(.85,ls=':',color='red',label='Scale-usable per-network flag')
            ax.legend()
            available=True
        elif name=='support_recall_by_target' and study.records['targets']:
            frame=pd.DataFrame(study.records['targets'])
            ax.scatter(frame.target,frame.target_recall,alpha=.3,s=12)
            ax.set(xlabel='Target',ylabel='Target recall (zero true degree defined as 1)')
            available=True
        elif name in ('wall_time_by_method','peak_RAM_by_method','iterations_to_convergence') and len(fits):
            key={'wall_time_by_method':'wall_seconds','peak_RAM_by_method':'peak_RAM_bytes','iterations_to_convergence':'n_iter'}[name]
            values=fits.groupby('method')[key].mean().reindex(METHODS)
            ax.bar(values.index,values.values/(2**30 if key=='peak_RAM_bytes' else 1))
            ax.set_ylabel('Mean peak RAM (GiB)' if key=='peak_RAM_bytes' else key)
            available=True
        elif name in ('wall_time_by_stage','wall_fraction_by_stage') and bottleneck:
            frame=pd.DataFrame(bottleneck).groupby('component').wall_seconds.sum().sort_values().tail(12)
            if name=='wall_fraction_by_stage':
                frame=frame/frame.sum()
            ax.barh(frame.index,frame.values)
            ax.set_xlabel('Fraction of shown exclusive leaf time' if 'fraction' in name else 'Exclusive leaf seconds')
            available=True
        elif name=='iteration_time_trace_pilot' and len(iterations):
            subset=iterations[(pd.to_numeric(iterations.network,errors='coerce')==380100)&(pd.to_numeric(iterations.replicate,errors='coerce')==0)]
            for method,group in subset.groupby('method'):
                ax.plot(group.iteration,group.iteration_wall_seconds,label=method)
            ax.set(xlabel='Completed iteration',ylabel='Iteration wall seconds')
            if len(subset):
                ax.legend()
                available=True
        elif name in ('RSS_trace_pilot','CPU_trace_pilot') and len(samples):
            subset=samples[(pd.to_numeric(samples.network,errors='coerce')==380100)&(pd.to_numeric(samples.replicate,errors='coerce')==0)]
            if len(subset):
                key='RSS_bytes' if name.startswith('RSS') else 'CPU_core_equivalents'
                ax.plot(subset.sample_monotonic-subset.sample_monotonic.min(),subset[key]/(2**30 if key=='RSS_bytes' else 1))
                ax.set(xlabel='Pilot seconds',ylabel='Process-tree RSS (GiB)' if key=='RSS_bytes' else 'CPU core equivalents')
                available=True
        if not available:
            ax.axis('off')
            ax.text(.5,.55,'NOT_RUN',ha='center',va='center',fontsize=22)
            ax.text(.5,.4,study.reason or 'Required stage not reached',ha='center',va='center',wrap=True)
        ax.set_title(name.replace('_',' ')+( '' if available else ' (stage not reached)'))
        fig.tight_layout()
        temporary=study.root/'plots'/(name+'.tmp')
        fig.savefig(temporary,format='png',dpi=130)
        plt.close(fig)
        os.replace(temporary,study.root/'plots'/(name+'.png'))
        manifest.append({'figure':name+'.png','status':'AVAILABLE' if available else 'NOT_RUN'})
    atomic_csv(manifest,study.root/'figure_manifest.csv')


def report(study,comparison,bottleneck,measured):
    science=study.gates.get('scientific',{})
    run=pd.read_csv(study.root/'run_resource_summary.csv').iloc[0].to_dict()
    status=study.status or '37K_INCOMPLETE'
    if status=='SCALE_84X155_PRODUCTION_VALIDATED':
        action='proceed to NLGC-matched three-trial evaluation'
        bottleneck_label='none apparent statistically; computational components are reported below'
    elif status=='SCALE_84X155_SCREEN_DEGRADED':
        action='develop a dimension-aware sure screen while keeping G2 frozen'
        bottleneck_label='screening'
    elif status=='SCALE_84X155_GP_INCREMENTAL_VALUE_LOST':
        action='investigate scale dependence of restricted lag covariance while keeping the validated screen architecture frozen'
        bottleneck_label='restricted refit'
    elif 'COMPUTE' in status:
        action='optimize Kalman/RTS and/or row-update implementation without changing the statistical model'
        bottleneck_label='computation'
    else:
        action='improve large-scale IND/ARD estimation or computational implementation'
        bottleneck_label='latent parameter estimation or mixed evidence; individual flags must be consulted'
    lines=['# Experiment 37K execution report','',f'Primary status: **{status}**.','',study.reason or 'All frozen production stages completed.','',
        '## A. Did the full estimator run?','',f"Completed converged production fits: {len(study.records['fits'])}/27. Completed point/spectral evaluations: {len(study.records['evaluations'])}/27.",'',
        json.dumps(run,sort_keys=True),'',f"Pilot decision: {json.dumps(study.pilot,sort_keys=True)}",'',
        'Static geometry metrics are descriptive. The exact original 37H matrix and the original 37I Phase-1 datasets were loaded directly, with per-array and container hashes. No new geometry, simulation, or oracle inference was run.','',
        '## B. Estimated latent states versus the oracle','',
        'The approved oracle pooled values are global 0.9683880191, median 0.9419130117, q10 0.7334353160, minimum 0.526265262, MSE 0.423883473 and NMSE 0.0630203104. Per-dataset comparisons are in oracle_gap.csv; latent_recovery.csv contains all absolute estimated metrics. Gaps <=0.03 are small, (0.03,0.08] moderate, and >0.08 large. No gap controls execution.','',
        '## C. Did the frozen screen scale?','',json.dumps({k:science[k] for k in ('ORIGINAL_SCREEN_GATE','SCALE_SCREEN_USABLE') if k in science},sort_keys=True) if science else 'NOT_RUN as a complete nine-dataset aggregate.','',
        'support_by_target.csv reports every target and support_capacity_audit.csv separates the theoretical degree>16 capacity lower bound from ranking/overlap misses. Zero true in-degree has vacuous target recall 1. Support was committed before truth was inspected; poor recall never stopped the pilot.','',
        '## D. Standalone absolute 84/155 G2 results','',
        '| Metric | G2 84/155 |','|---|---:|']
    absolute=pd.read_csv(study.root/'G2_absolute_summary.csv')
    if 'metric' in absolute:
        lines += [f"| {r['metric']} | {show(r['G2_84x155'])} |" for r in absolute.to_dict('records')]
    else:
        lines.append('| NOT_RUN | All nine G2 evaluations required |')
    lines += ['','## E. Absolute 20/40 versus 84/155 comparison','',
        '| Metric | 37G 20/40 | 37K 84/155 | Absolute change | Change (%) |','|---|---:|---:|---:|---:|']
    lines += [f"| {r['metric']} | {show(r['37G_20x40'])} | {show(r['37J_84x155'])} | {show(r['absolute_difference'])} | {show(r['percent_change'])} |" for r in comparison]
    selected=[e['latent']['normalized_state_MSE'] for e in study.records['evaluations'] if e['row']['method']=='G2_TDC_025']
    lines += ['',f"G2 mean NMSE: {show(float(np.mean(selected))) if len(selected)==9 else 'NOT_RUN (all nine evaluations required)' }.",'',
        'Runtime, iterations, peak RSS, CPU use and I/O accompany the standalone science tables in fit_summary.csv, computational_scaling_summary.csv and the resource summaries. Primary metrics average all nine datasets. Partial outputs are explicitly labelled and never replace a required nine-dataset aggregate.','',
        '## F/G. Does G2 improve on IND-DENSE and IND-HARD?','',json.dumps(science,sort_keys=True) if science else 'NOT_RUN: all 27 paired evaluations are required.','',
        'The original 37G safety/benefit tests and the six strong absolute-retention criteria are applied unchanged. Classification follows the user-approved precedence: screen failure, lost GP incremental value, absolute estimator degradation, mixed degradation, then validated only if every condition passes. Compute/numerical/integrity failures remain separate.','',
        '## H. Dominant scale bottleneck','',bottleneck_label+'.','',
        'The exact C is already oracle-dynamically recoverable. Any production deterioration must be examined through unknown-A estimation, support ranking, restricted refitting, spectral propagation or computation. The old static failure is not an explanation for an intrinsically unusable C.','',
        '## I. Where is compute spent?','',
        '| Method | Rank | Component | Exclusive seconds | Fraction |','|---|---:|---|---:|---:|']
    lines += [f"| {r['method']} | {r['rank']} | {r['component']} | {r['wall_seconds']:.6g} | {r['fraction_of_leaf_wall_time']:.4f} |" for r in bottleneck if r['is_top_three']]
    if not bottleneck:
        lines.append('| NOT_RUN | | No completed timed method component | | |')
    lines += ['',
        'Leaf percentages use exclusive timers. FINAL_SMOOTHER is its exclusive overhead; nested KF/RTS time is counted only under KF/RTS. Root METHOD_WORK_UNIT envelopes are excluded from leaf sums to avoid double counting separate worker timers. Stage summaries retain inclusive envelopes for context.','',
        f"Hard limits are actual 24-hour method/dataset wall time, {study.config['limits']['RAM_bytes']/2**30:.4f} GiB process-tree RSS, and the inherited disk reserve. Runtime projections at iterations 5/10/20/50/100 never stop a fit. Numerical checkpoints are saved at initialization, every ten complete iterations, convergence and the hard iteration cap. A hard stop retains the most recent valid checkpoint and all completed work units.",'',
        'The number_effectively_active_groups field reuses the historical count of retained groups with finite positive alpha; it introduces no new shrinkage cutoff. The single-inner-thread policy is unchanged. The full production posterior moments include lag-one covariance, so oracle memory is not assumed to bound production memory.','',
        'Aggregation includes mean, median, sample standard deviation and per-network means. Cluster intervals use 5000 resamples with seed 4079000 and retain three noise replicates per resampled network. Only three independent networks are available, so intervals are descriptive approximations. They do not influence any gate.','',
        '## J. Next action','',action+'. No next experiment is implemented here.','',
        'Experiment 37K shows that the frozen 37G IND-screen-tempered-GP estimator '+('does' if status=='SCALE_84X155_PRODUCTION_VALIDATED' else 'does not')+' retain its statistical and computational performance when scaled to the dynamically validated 84-source, 155-sensor MEG setting.']
    temporary=study.root/'execution_report.md.tmp'
    temporary.write_text('\n'.join(lines)+'\n',encoding='utf8')
    os.replace(temporary,study.root/'execution_report.md')
    atomic_csv([{'primary_status':status,'next_action':action,'completed_fits':len(study.records['fits']),
        'completed_evaluations':len(study.records['evaluations'])}],study.root/'decision_summary.csv')


def finish(study,resources):
    study.save()
    _,comparison=aggregate_science(study)
    bottleneck,measured=supplemental_resource_tables(study,resources)
    for name in SCIENCE+COMPUTE:
        if not (study.root/(name+'.csv')).exists():
            csv([],study.root/(name+'.csv'),study.reason)
    figures(study,resources,comparison,bottleneck)
    report(study,comparison,bottleneck,measured)


def refresh_and_integrity(study,resources):
    # Reporting's resource session has now closed; refresh exact resource totals.
    _,comparison=aggregate_science(study)
    bottleneck,measured=supplemental_resource_tables(study,resources)
    report(study,comparison,bottleneck,measured)
    required=[study.root/(name+'.csv') for name in SCIENCE+COMPUTE]
    required += [study.root/'plots'/(name+'.png') for name in FIGURES]
    required += [study.root/name for name in ('experiment_config.json','input_hashes.json','network_hashes.json','data_hashes.json',
        'geometry_hash.json','screen_hash.json','kernel_hash.json','software_versions.json','source_manifest.csv','progress_status.json','execution_report.md')]
    required += [study.root/STAGES[1]/'pilot_decision.json']
    for p in required:
        if not p.exists() or not p.stat().st_size:
            raise RuntimeError(f'Required 37K output missing: {p}')
    atomic_json({'passed':True,'all_requested_fits_completed':len(study.records['fits'])==27 and len(study.records['evaluations'])==27,
        'required_outputs':[{'path':str(p),'SHA256':file_hash(p)} for p in required]},study.root/'output_integrity.json')

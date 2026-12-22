"""Stage gates and regenerable tables for the 41N chronological experiment."""
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41i.report import text_file
from src.stats import adaptive41n as s
from src.utils.qshrink38_io import atomic_csv, atomic_json

KEY=['seed','rho','scenario','window_end']


def false_alarm_summary(rows,path):
    summary=[]
    for detector,group in pd.DataFrame(rows).groupby('detector'):
        n=len(group)
        alarms=int(group.alarms.gt(0).sum())
        interval=binomtest(alarms,n).proportion_ci(method='exact')
        summary.append(dict(detector=detector,streams=n,per_window_rate=group.alarms.sum()/group.horizon.sum(),
                            stream_rate=alarms/n,stream_rate_CI_low=interval.low,stream_rate_CI_high=interval.high,
                            restricted_mean_run_length=group.run_length.mean()))
    atomic_csv(summary,path)


def gate(table):
    data=table[~table.overlap].copy()
    result=[]
    for method in s.PRACTICAL:
        checks={}
        evidence={}
        for scenario in ('N0','N1-SUBSTANTIAL','N2-04','N2-08'):
            rows=data[data.scenario==scenario].set_index(KEY+['method'])
            cand=rows.xs(method,level='method')
            fixed=rows.xs('CONTEXT-FIXED-K5',level='method')
            local=rows.xs('LOCAL-MAG',level='method')
            delta=(cand[['TP','AUPRC','emerging','obsolete','obsolete_relief','persistent']]
                   -fixed[['TP','AUPRC','emerging','obsolete','obsolete_relief','persistent']])
            case=delta.groupby(level=['seed','rho']).median()
            usable=len(case)==6
            if scenario=='N0':
                checks['retention']=bool(usable and case.TP.median()>=-1 and case.AUPRC.median()>=-.03 and
                                         case.groupby(level='rho').TP.median().min()>=-1)
                evidence['stationary_TP_delta']=case.TP.median()
                evidence['stationary_AP_delta']=case.AUPRC.median()
            elif scenario=='N1-SUBSTANTIAL':
                checks['strength']=bool(usable and case.persistent.median()>=-1)
                evidence['strength_persistent_delta']=case.persistent.median()
            else:
                emergent=(cand.emerging-local.emerging).groupby(level=['seed','rho']).median().median()
                local_gain=(cand.TP-local.TP).groupby(level=['seed','rho']).median().median()
                matched=case.emerging.median()>0 and case.obsolete_relief.median()<0 and case.persistent.median()>=-1
                checks[scenario]=bool(usable and matched and (emergent>=0 if scenario=='N2-04' else local_gain>=0))
                evidence[scenario+'_emerging_delta']=case.emerging.median()
                evidence[scenario+'_obsolete_relief_delta']=case.obsolete_relief.median()
        controls=data[data.scenario.isin(('N0',*s.SCENARIOS[8:]))].set_index(KEY+['method'])
        candidate=controls.xs(method,level='method')
        reference=controls.xs('RESERVE-C10-L10',level='method')
        false_add=(candidate.false_add-reference.false_add).groupby(level=['seed','rho','scenario']).median().median()
        checks['false_replacement']=bool(false_add<=0 and candidate.turnover.median()<=reference.turnover.median())
        checks['budget']=bool(np.allclose(data[data.method==method].D,6000.,atol=1e-7,rtol=0))
        result.append(dict(method=method,passes=all(checks.values()),false_add_delta=false_add,**checks,**evidence))
    selected=[r for r in result if r['passes']]
    selected.sort(key=lambda r:(-r['stationary_TP_delta'],-r['N2-04_emerging_delta'],r['N2-04_obsolete_relief_delta'],
                                 -r['N2-08_emerging_delta'],s.PRACTICAL.index(r['method'])))
    return result,[r['method'] for r in selected[:2]]


def delays(assignments,diagnostics):
    rows=[]
    pure=assignments[(~assignments.overlap)&assignments.scenario.str.startswith(('N2','N3','N4'))]
    for keys,group in pure.groupby(['seed','rho','scenario','method','edge_class','target','source']):
        if keys[4] not in ('emerging','obsolete'):
            continue
        start=6000 if keys[2]=='N3-GRADUAL' else 5000
        end=8000 if keys[2]=='N4-RETURN' else 11000
        protected=set(group.loc[group.precision.lt(600.),'window_end'])
        times=list(range(start+1000,end+1,1000))
        success=[t for t in times if (t in protected)==(keys[4]=='emerging')]
        sustained=next((t+1000 for t in success if t+1000 in success),None)
        rows.append(dict(zip(['seed','rho','scenario','method','edge_class','target','source'],keys),
                         reference_time=start,first_event=success[0] if success else None,
                         delay=success[0]-start if success else None,
                         beyond_first_pure=success[0]-(start+1000) if success else None,
                         sustained_delay=sustained-start if sustained else None,right_censored=not success))
    monitoring=diagnostics[diagnostics.alarm.notna() & (~diagnostics.overlap) & diagnostics.scenario.ne('N0')]
    for key,group in monitoring.groupby(
            ['seed','rho','scenario','detector']):
        event=group.loc[group.alarm.eq(True),'window_end'].min()
        rows.append(dict(zip(['seed','rho','scenario','method'],key),edge_class='global alarm',
                         first_event=event,delay=event-5000,right_censored=pd.isna(event)))
    return rows


def structure(root,records):
    names=('structure','diagnostics','edges','events','assignments','window_rows','diagnostics_spectral','hashes')
    tables={name:pd.DataFrame([r for x in records for r in x[name]]) for name in names}
    scores=tables['structure']
    end=tables['diagnostics']
    assign=tables['assignments']
    controls=end[end.scenario.isin(('N0',*s.SCENARIOS[8:]))]
    for name,data in (
        ('dataset_manifest',[x['network'] for x in records]),('dynamic_scenario_manifest',[x['network'] for x in records]),
        ('temporal_window_manifest',tables['window_rows']),('observation_dependency_manifest',tables['hashes']),
        ('spectral_estimation_diagnostics',tables['diagnostics_spectral']),('spectral_discrepancy_results',end),
        ('innovation_discrepancy_results',end[end.detector.isin(('SPEC-INNOV','energy'))]),
        ('edge_compatibility_results',tables['edges']),('change_detection_results',end),
        ('false_alarm_results',controls),('nuisance_change_controls',controls[controls.scenario!='N0']),
        ('structural_relevance_trajectories',tables['edges']),('historical_memory_trajectories',tables['events']),
        ('edge_forgetting_factors',tables['events']),('support_addition_deletion',assign[assign.added|assign.removed]),
        ('adaptive_rescue_budget',tables['events'].groupby(KEY+['method']).rescued.sum().reset_index()),
        ('precision_assignment_table',assign),('precision_budget_manifest',scores[KEY+['method','overlap','D']]),
        ('structural_recovery_results',scores),('persistent_edge_recovery',scores[KEY+['method','persistent']]),
        ('emerging_edge_recovery',scores[KEY+['method','emerging','emerging_relief']]),
        ('obsolete_edge_removal',scores[KEY+['method','obsolete','obsolete_relief']]),
        ('structural_adaptation_delay',delays(assign,end))):
        atomic_csv(data,root/f'{name}.csv')
    rows,qualified=gate(scores)
    atomic_csv(rows,root/'structural_gate_results.csv')
    atomic_json(qualified,root/'structural_selection.json')
    stationary=scores.query("scenario=='N0' and not overlap").set_index(KEY+['method'])
    reference=stationary.xs('CONTEXT-FIXED-K5',level='method')
    dynamic=scores.query("scenario in ['N2-04','N2-08'] and not overlap")
    ranking=[]
    for candidate in ('EWMA-095','EWMA-080','EWMA-050'):
        value=stationary.xs(candidate,level='method')
        losses=(value[['TP','AUPRC']]-reference[['TP','AUPRC']]).groupby(level=['seed','rho']).median()
        changes=dynamic[dynamic.method==candidate].groupby(['seed','rho','scenario'])[['emerging','obsolete','TP']].median()
        retention=bool(losses.TP.median()>=-1 and losses.AUPRC.median()>=-.03 and
                       losses.groupby(level='rho').TP.median().min()>=-1)
        ranking.append(dict(method=candidate,stationary_qualified=retention,emerging=changes.emerging.median(),
                            obsolete=changes.obsolete.median(),TP=changes.TP.median()))
    winner=max(ranking,key=lambda row:(row['stationary_qualified'],row['emerging'],-row['obsolete'],row['TP']))
    atomic_json(dict(selected=winner['method'],candidates=ranking),root/'fixed_forgetting_selection.json')


def downstream(root,digest,records,selected,*,pilot=False,confirmation=False):
    folder=root/'pilot' if pilot else root/'confirmation' if confirmation else root
    table=pd.DataFrame([r['terminal'] for r in records])
    details={key:[] for key in ('fixed','checkpoint','class_metrics','uncertainty','runtime','truth_comparisons','tracking')}
    for record in records:
        meta=record['meta']
        out=s.j.i41.required(root,digest,record['artifact'])
        details['fixed'].append(dict(out['fixed'],**meta))
        for field in ('checkpoint','class_metrics','uncertainty','runtime','truth_comparisons'):
            details[field].extend(dict(row,**meta) for row in out.get(field,[]))
        gc=out['arrays']['GC']
        if gc is not None:
            truth=out['arrays']['truth_GC']
            for label,mask in out['arrays']['edge_class_masks'].items():
                pairs=np.argwhere(mask)
                if not len(pairs):
                    continue
                target,source=pairs[0]
                details['tracking'].extend(dict(meta,frequency=f,edge_class=label,target=target,source=source,
                                                GC=value,endpoint_GC=reference)
                                           for f,(value,reference) in enumerate(zip(gc[:,target,source],
                                                                                    truth[:,target,source])))
    for key,name in [('fixed','fixed_posterior_recovery'),('checkpoint','checkpoint_recovery'),
                     ('class_metrics','adaptive_edge_class_recovery'),('uncertainty','posterior_uncertainty'),
                     ('runtime','runtime_convergence'),('tracking','spectral_GC_tracking_results'),
                     ('truth_comparisons','mixed_window_ground_truth_comparisons')]:
        atomic_csv(details[key],folder/f'{name}.csv')
    atomic_csv(table,folder/'terminal_recovery.csv')
    comparisons=[]
    adaptive=pd.DataFrame(details['class_metrics'])
    fixed_forgetting=json.loads((root/'fixed_forgetting_selection.json').read_text())['selected']
    for method in selected:
        current=table[table.method==method]
        for control in ('UNIFORM-300','UNIFORM-600','LOCAL-MAG','CONTEXT-FIXED-K5','RESERVE-C10-L10',fixed_forgetting,
                        'MEAN-'+method,'SHUFFLED-'+method+'-1'):
            other=table[table.method==control]
            matched=current.merge(other,on=KEY,suffixes=('_fit','_ref'),validate='one_to_one')
            for row in matched.to_dict('records'):
                comparisons.append(dict({key:row[key] for key in KEY},method=method,control=control,
                                        converged=row['termination_fit']==row['termination_ref']=='CONVERGED',
                                        **{key:row[f'{key}_fit']-row[f'{key}_ref']
                                           for key in ('active_A_RMSE','true_GC_RMSE','inactive_GC_energy','GC_AUPRC')},
                                        **{key+'_pct':100*(row[f'{key}_fit']-row[f'{key}_ref'])/max(abs(row[f'{key}_ref']),1e-30)
                                           for key in ('active_A_RMSE','true_GC_RMSE','inactive_GC_energy')}))
    frame=pd.DataFrame(comparisons)
    atomic_csv(frame,folder/'paired_recovery_comparisons.csv')
    gates=[]
    for method in selected:
        rows=frame[(frame.method==method)&frame.converged]
        stationary=rows[(rows.scenario=='N0')&(rows.control=='CONTEXT-FIXED-K5')]
        base=stationary.groupby(['seed','rho']).median(numeric_only=True)
        retention=(len(base)==6 and base.GC_AUPRC.median()>=-.02 and base.active_A_RMSE_pct.median()<=2
                   and base.true_GC_RMSE_pct.median()<=2 and base.inactive_GC_energy_pct.median()<=10)
        controls=[]
        for comparator in ('LOCAL-MAG','MEAN-'+method,'SHUFFLED-'+method+'-1'):
            group=rows[(rows.scenario=='N0')&(rows.control==comparator)].groupby(['seed','rho']).median(numeric_only=True)
            controls.append(len(group)==6 and group.active_A_RMSE_pct.median()<=2 and group.true_GC_RMSE_pct.median()<=2
                            and group.GC_AUPRC.median()>=-.02 and group.inactive_GC_energy_pct.median()<=10)
        tests={}
        for scenario in ('N2-04','N2-08'):
            effects={}
            for label,metric in [('emerging','A_RMSE'),('emerging','GC_RMSE'),('obsolete','GC_energy'),
                                 ('persistent','A_RMSE')]:
                cell=adaptive[(adaptive.scenario==scenario)&(adaptive.group==label)&(adaptive.window_end>5000)]
                a=cell[cell.method==method]
                b=cell[cell.method=='CONTEXT-FIXED-K5']
                pairs=a.merge(b,on=KEY,suffixes=('_fit','_ref'),validate='one_to_one')
                eligible=rows[(rows.scenario==scenario)&(rows.control=='CONTEXT-FIXED-K5')][KEY]
                pairs=pairs.merge(eligible,on=KEY,validate='one_to_one')
                delta=(pairs[metric+'_fit']-pairs[metric+'_ref']) / pairs[metric+'_ref'].abs().clip(lower=1e-30)
                effects[label+'_'+metric]=pairs.assign(effect=delta).groupby(['seed','rho']).effect.median().median()
            protective=rows[(rows.scenario==scenario)&(rows.control=='CONTEXT-FIXED-K5')].groupby(['seed','rho']).median(numeric_only=True)
            tests[scenario]=bool(len(protective)==6 and all(np.isfinite(i) for i in effects.values()) and
                                 effects['emerging_A_RMSE']<0 and effects['emerging_GC_RMSE']<0 and
                                 effects['obsolete_GC_energy']<0 and effects['persistent_A_RMSE']<=.02 and
                                 protective.inactive_GC_energy_pct.median()<=10)
            gates.append(dict(method=method,scenario=scenario,passes=tests[scenario],**effects))
        gates.append(dict(method=method,scenario='all',stationary_retention=bool(retention),matched_controls=all(controls),
                          passes=bool(retention and all(tests.values()) and all(controls))))
    atomic_csv(gates,folder/'downstream_gate_results.csv')
    if confirmation:
        atomic_csv(table,root/'confirmation_results.csv')
        atomic_csv(gates,root/'confirmation_gate_results.csv')
    elif not pilot:
        passing={r['method'] for r in gates if r['scenario']=='all' and r['passes']}
        atomic_json([method for method in selected if method in passing][:1],root/'confirmation_selection.json')


def heatmaps(root,edges,events,assign,fitted):
    import matplotlib.pyplot as plt

    def panel(name,matrices,axes_labels):
        fig,axes=plt.subplots(1,len(matrices),figsize=(4*len(matrices),4),layout='constrained')
        for ax,(title,frame,limits) in zip(np.atleast_1d(axes),matrices):
            image=ax.imshow(frame.to_numpy(),origin='lower',aspect='auto',vmin=limits[0],vmax=limits[1])
            ax.set_xticks(range(len(frame.columns)),frame.columns,rotation=45)
            ax.set(xlabel='Window end',ylabel=axes_labels,title=title)
            fig.colorbar(image,ax=ax,shrink=.75)
        fig.savefig(root/'figures'/f'{name}.png',dpi=220)
        plt.close(fig)

    key="seed==370121 and rho==0.95 and scenario=='N2-04' and not overlap"
    view=edges.query(key).copy()
    if not view.empty:
        view['edge']=view.target*20+view.source
        ordered=view.sort_values(['window_end','edge_class','edge']).edge.unique()
        def align(data,value,fill=None):
            data=data.assign(edge=data.target*20+data.source)
            result=data.pivot(index='edge',columns='window_end',values=value).reindex(ordered)
            return result if fill is None else result.fillna(fill)
        method=" and method=='SPEC-EDGE-ADAPT-RESERVE'"
        selected=assign.query(key+method)
        truth=view.assign(active=view.edge_class.isin(('persistent','emerging')).astype(float))
        panel('edgewise_memory',[
            ('Local relevance',align(view,'local_rank'),(0,1)),
            ('Forgetting factor',align(events.query(key+method),'retention'),(.5,.95)),
            ('Group precision',align(selected,'precision',600.),(300,600)),
            ('True support',align(truth,'active'),(0,1))],'Directed edge')
    if not fitted.empty:
        chosen=fitted.query("seed==370121 and rho==0.95 and scenario=='N2-04' and window_end>=6000")
        for label,rows in chosen.groupby('edge_class'):
            fixed=rows[rows.method=='CONTEXT-FIXED-K5']
            current=rows[rows.method.isin(s.PRACTICAL)]
            if fixed.empty or current.empty:
                continue
            method=current.method.iloc[0]
            current=current[current.method==method]
            end=(0,rows[['GC','endpoint_GC']].max().max())
            panel(f'time_frequency_{label}',[(title,x.pivot(index='frequency',columns='window_end',values=field),end)
                  for title,x,field in [('Truth',fixed,'endpoint_GC'),('Fixed context',fixed,'GC'),(method,current,'GC')]],
                  'Frequency bin')


def finish(root):
    selected=json.loads((root/'structural_selection.json').read_text())
    nomination=root/'confirmation_selection.json'
    candidates=json.loads(nomination.read_text()) if nomination.exists() else []
    completed=root/'confirmation_gate_results.csv'
    status=('ADAPTIVE-RECOVERY-SUPPORTED' if completed.exists() and
            pd.read_csv(completed).query("scenario=='all'").passes.any()
            else 'STRUCTURAL-GATE-PASSED' if selected else 'OBSERVABLE-COMPATIBILITY-INSUFFICIENT')
    atomic_json(dict(diagnosis=status,structural_selection=selected,confirmation_selection=candidates,
                     confirmation_completed=completed.exists()),root/'decision_details.json')
    atomic_csv([dict(diagnosis=status)],root/'decision_summary.csv')
    structural=pd.read_csv(root/'structural_gate_results.csv')
    lines=['# Experiment 41N scientific report','',status+'.','',
           '| Method | Stationary TP change | N2-04 emerging gain | N2-08 emerging gain | Structural gate |',
           '|---|---:|---:|---:|---|']
    for row in structural.to_dict('records'):
        lines.append(f'| {row["method"]} | {row["stationary_TP_delta"]:+.2f} | '
                     f'{row["N2-04_emerging_delta"]:+.2f} | {row["N2-08_emerging_delta"]:+.2f} | {row["passes"]} |')
    lines+=['','Stage behavior reflects chronological windows ending at the available observation timestamp. '
            'The baseline reproduction table contains the separate independent-window evidence from 41M.','',
            '## Downstream and independent confirmation','']
    if not selected:
        lines.append('The structural gate stayed closed. Full VB recovery and independent confirmation remain unassessed.')
    elif not candidates:
        lines.append('The downstream gate kept independent confirmation closed. The recovery tables provide matched terminal and edge-class effects.')
    else:
        lines.append('The frozen confirmation recipes were evaluated on three new seeds and both stimulus conditions.')
    data=pd.read_csv(root/'structural_recovery_results.csv')
    spec=pd.read_csv(root/'change_detection_results.csv')
    edges=pd.read_csv(root/'edge_compatibility_results.csv')
    dynamic=data.query("scenario in ['N2-04','N2-08'] and not overlap")
    med=dynamic.groupby('method')[['emerging','obsolete','TP']].median()
    margins=edges.query("scenario in ['N2-04','N2-08'] and not overlap").groupby('edge_class').rank_delta.median()
    alarms=spec[spec.alarm.notna() & ~spec.overlap].groupby(['scenario','detector']).alarm.mean()
    fit_path=root/'downstream_gate_results.csv'
    downstream_gates=pd.read_csv(fit_path).query("scenario=='all'") if fit_path.exists() else pd.DataFrame()
    lines+=['','## Scientific questions','',
            f'1. Fixed context protected a median of {med.loc["CONTEXT-FIXED-K5","obsolete"]:g} obsolete groups. '
            f'Local-only relevance protected {med.loc["LOCAL-MAG","emerging"]:g} emerging groups, versus '
            f'{med.loc["ORACLE-TARGET-B20","emerging"]:g} for the target-support oracle.',
            '2. Median local minus historical ranks by true edge class were '+', '.join(
                f'{name} {value:+.3f}' for name,value in margins.items())+'.',
            f'3. Median emerging groups protected by spectral, rank and energy assistance were '
            f'{med.loc["SPEC-EDGE-ADAPT-RESERVE","emerging"]:g}, {med.loc["RANK-ASSISTED","emerging"]:g} and '
            f'{med.loc["ENERGY-ASSISTED","emerging"]:g}. See the paired trajectories for timing.',
            '4. Innovation-spectrum alarm fractions by scenario were '+', '.join(
                f'{scenario} {value:.1%}' for (scenario,detector),value in alarms.items() if detector=='SPEC-INNOV')+'.',
            f'5. Adaptive forgetting and rolling context protected median totals of '
            f'{med.loc["EDGE-ADAPT","TP"]:g} and {med.loc["CONTEXT-ROLLING-K5","TP"]:g} true groups.',
            f'6. Explicit rescue and forgetting alone protected medians of '
            f'{med.loc["EDGE-ADAPT-RESERVE","emerging"]:g} and {med.loc["EDGE-ADAPT","emerging"]:g} emerging groups.',
            f'7. {int(downstream_gates.passes.sum())} tested recipes passed the downstream gate.'
                if len(downstream_gates) else '7. Converged downstream recovery was unassessed.',
            f'8. {int(downstream_gates.stationary_retention.sum())} tested recipes met stationary A and GC retention limits.'
                if len(downstream_gates) else '8. Stationary downstream recovery and excess GC were unassessed.',
            '9. The detector calibration, false-alarm and censored delay tables give the operating characteristics on this finite horizon.',
            '10. Structural ablations compare the individual components. Downstream matched controls isolate map placement and the fixed-posterior '
            'comparisons help distinguish immediate effects from iterative feedback. Downstream ablation attribution remains unassessed.']
    text_file(root/'scientific_report.md',lines)
    text_file(root/'methodology.md',[
        '# Experiment 41N methodology','',
        'Continuous latent states preserve lag history through changes. Independent 41M windows are retained as archived benchmarks. '
        'Nuisance controls and half-window overlap are restricted to the predeclared pilot. Changes are simulated with common random innovations.',
        'Each window has an independent ten-sweep 40H probe. Separate early ranks initialize chronological memory. '
        'Chronological pooled initialization, Wilson factorization, and matched warm starts are deferred. '
        'The inherited 41M pooled results remain available in the independent-window audit.',
        'The forward innovation model is frozen from the first completed window. Windows two through five set the reference spectra. '
        'Twenty-four stationary streams calibrate the spectral and innovation measures. Six of these streams also calibrate posterior rank evidence. '
        'The empirical 95th percentile of stream maxima sets thresholds with CUSUM drift 0.5.',
        'The edge rules use 5th and 95th percentiles in four historical rank bands. The spectral-assisted provisional birth rule uses the 99th percentile. '
        'Obsolete edges require two disjoint blocks. Overlap updates memory only at the nonoverlapping endpoints.',
        'Full VB uses the target window alone, the archived solver, a frozen map and at most 1,500 sweeps. '
        'Mixed-window metrics use endpoint frozen dynamics plus explicit pre/post comparison rows. '
        'Structural delays are available at each window and coefficient recovery at the registered estimation checkpoints.',
        'The final pre-change checkpoint uses four completed history blocks. This preserves chronological isolation of that target.'])
    for scenario in s.CORE:
        focus=data.query("scenario==@scenario and not overlap and method in ['LOCAL-MAG','CONTEXT-FIXED-K5',"
                         "'RESERVE-C10-L10','EDGE-ADAPT','EDGE-ADAPT-RESERVE','SPEC-EDGE-ADAPT-RESERVE']")
        plot(root,f'{scenario}_support_tracking',focus,'method',['TP','emerging','obsolete','turnover'],'window_end')
    plot(root,'spectral_and_innovation_change',spec.query("detector=='SPEC-INNOV' and not overlap"),'scenario',
         ['statistic','CUSUM','threshold'],'window_end')
    plot(root,'detector_failure_modes',spec[spec.alarm.notna() & ~spec.overlap].assign(
        alarm_rate=lambda x:x.alarm.astype(float)),'scenario',['alarm_rate'])
    plot(root,'stationary_relevance',edges.query("scenario=='N0' and not overlap"),'edge_class',
         ['local_rank','historical_rank'],'window_end')
    plot(root,'algorithm_ablation',dynamic,'method',['persistent','emerging','obsolete'],'window_end')
    delay=pd.read_csv(root/'structural_adaptation_delay.csv')
    plot(root,'adaptation_tradeoff',delay[delay.edge_class.isin(('emerging','obsolete'))],'method',['delay'])
    if nomination.exists():
        fit=pd.read_csv(root/'terminal_recovery.csv')
        plot(root,'local_Full_VB_recovery',fit,'method',
             ['active_A_RMSE','inactive_A_RMSE','true_GC_RMSE','GC_AUPRC','inactive_GC_energy'],'window_end')
        checks=pd.read_csv(root/'checkpoint_recovery.csv')
        plot(root,'full_VB_convergence',checks.query("scenario in ['N0','N2-04']"),'method',
             ['A_AUPRC','GC_AUPRC','active_A_RMSE','inactive_A_RMSE','ELBO','observed_likelihood','g_active'],'iteration')
    heatmaps(root,edges,pd.read_csv(root/'edge_forgetting_factors.csv'),
             pd.read_csv(root/'precision_assignment_table.csv'),
             pd.read_csv(root/'spectral_GC_tracking_results.csv') if nomination.exists() else pd.DataFrame())

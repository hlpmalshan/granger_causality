"""Matched analyses and reports for the independently staged 41O runs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41i.report import text_file
from experiments.experiment_41o import structure as st
from src.stats import weighted_relevance41o as s
from src.utils.qshrink38_io import atomic_csv, atomic_json

KEY=['seed','rho','scenario','window_end']
MATCH={'POOL-FIXED-K5':'RANK-FIXED-K5','POOL-ROLLING-K5':'RANK-ROLLING-K5',
       **{f'POOL-EWMA-{i:03d}':f'RANK-EWMA-{i:03d}' for i in s.FACTORS}}
RECOVERY_METRICS=('GC_AUPRC','GC_NRMSE','true_GC_RMSE','inactive_GC_energy','RelErr_A',
                  'active_A_RMSE','Q_relative_error','spectral_radius')


def paired(data,left,right,metrics,convergence=None):
    a,b=(data[data.method==method] for method in (left,right))
    joined=a.merge(b,on=KEY,suffixes=('_left','_right'),validate='one_to_one')
    output=joined[KEY].assign(method=left,comparator=right)
    if 'target_y_sha256_left' in joined:
        check=['target_y_sha256','initial_A_sha256','B_sha256','Q_sha256','target_samples']
        for key in check:
            if key+'_left' in joined and not joined[key+'_left'].equals(joined[key+'_right']):
                raise ValueError(f'Mismatched {key} across paired methods')
    if convergence:
        output['converged']=joined[convergence+'_left'].eq(True)&joined[convergence+'_right'].eq(True)
    if 'spectral_radius_left' in joined:
        output['stable']=joined.spectral_radius_left.lt(1)&joined.spectral_radius_right.lt(1)
    for metric in metrics:
        a,b=joined[metric+'_left'],joined[metric+'_right']
        output[metric]=a-b
        if metric.endswith(('RMSE','NRMSE','RelErr_A','energy','seconds')):
            output[metric+'_relative']=(a-b)/b.abs().clip(lower=1e-30)
    return output


def delay(rows):
    if not len(rows):
        return []
    result=[]
    for keys,group in rows.groupby(['seed','rho','scenario','method','edge','edge_class']):
        scenario,label=keys[2],keys[-1]
        start=5000
        if scenario=='N3-GRADUAL':
            start=6000
        if scenario=='N4-RETURN':
            phases=[(5000,8000),(8000,11000)]
        else:
            phases=[(start,11000)]
        for start,end in phases:
            monitoring=group[(group.window_end>start)&(group.window_end<=end)]
            if monitoring.empty:
                continue
            success=set(monitoring.loc[monitoring.protected==(label=='emerging'),'window_end'])
            first=min(success) if success else None
            sustained=min((t+1000 for t in success if t+1000 in success),default=None)
            result.append(dict(zip(['seed','rho','scenario','method','edge','edge_class'],keys),transition=start,
                               first_delay=first-start if first else None,sustained_delay=sustained-start if sustained else None,
                               past_first_pure_window=first-start-1000 if first else None,right_censored=first is None,
                               sustained_right_censored=sustained is None))
    return result


def structural_selection(data,limits):
    ranking=[]
    for method in s.POOL:
        comparator=MATCH[method]
        pair=paired(data,method,comparator,['TP','AUPRC','persistent','emerging','obsolete','turnover','false_add'],
                    'pool_converged')
        good=pair[pair.converged & pair.window_end.gt(5000)]
        per=good.groupby(['seed','rho','scenario']).median(numeric_only=True)
        per=per.reset_index()
        still=per[per.scenario.isin(('N0','N1-SUBSTANTIAL'))]
        dynamic=per[per.scenario.isin(('N2-04','N2-08'))]
        moderate=per[per.scenario=='N2-04']
        retained=bool(len(still)==12 and still.TP.median()>=-limits['stationary_TP_loss']
                      and still.AUPRC.median()>=-limits['stationary_AP_loss'])
        rank=dict(method=method,converged_pair_fraction=good.shape[0]/max(1,pair.window_end.gt(5000).sum()),
                  stationary_retention=retained,stationary_AP_gain=still.AUPRC.median(),
                  stationarity_TP_gain=still.TP.median(),dynamic_AP_gain=dynamic.AUPRC.median(),
                  persistent_gain=dynamic.persistent.median(),emerging_gain=dynamic.emerging.median(),
                  obsolete_change=dynamic.obsolete.median(),moderate_emerging_gain=moderate.emerging.median(),
                  false_add_change=dynamic.false_add.median(),turnover_change=dynamic.turnover.median())
        ranking.append(rank)
    def order(row):
        fields=('moderate_emerging_gain','persistent_gain','emerging_gain','obsolete_change','dynamic_AP_gain','turnover_change')
        numbers=[row[key]*sign if np.isfinite(row[key]) else -np.inf
                 for key,sign in zip(fields,(1,1,1,-1,1,-1))]
        return (row['stationary_retention'],row['converged_pair_fraction']>=.9,*numbers)
    best=max(ranking,key=order)
    return dict(selected=best['method'],candidates=ranking)


def structure(root,digest,config,tasks,confirmation=False):
    out=root/'confirmation' if confirmation else root
    collections={key:[] for key in ('scores','edges','weights','geometry','memory','cancellation','runtime','windows')}
    for item,scenarios in tasks:
        for scenario in scenarios:
            tag=f'{s.g.label(item)}_{scenario}_STRUCTURE'
            record=s.j.i41.required(root,digest,tag)
            for key in collections:
                if key=='edges':
                    continue
                collections[key].extend(record[key])
            collections['edges'].extend(delay(pd.DataFrame(record['edges'])))
    data=pd.DataFrame(collections['scores'])
    if not confirmation:
        previous=pd.read_csv(Path(config['source_n'])/'structural_recovery_results.csv')
        adaptive=previous.query("not overlap and method in ['EDGE-ADAPT','EDGE-ADAPT-RESERVE','SPEC-EDGE-ADAPT-RESERVE']")
        atomic_csv(adaptive,out/'historical_adaptive_benchmarks.csv')
        rename={legacy:method for method,legacy in s.BASELINES.items()}
        reference=previous[(~previous.overlap)&previous.method.isin(rename)].replace({'method':rename})
        replay=data.merge(reference,on=[*KEY,'method'],suffixes=('_41o','_41n'),validate='one_to_one')
        if len(replay)!=len(reference) or not np.array_equal(replay.TP_41o,replay.TP_41n):
            raise ValueError('Archived 41N baseline reconstruction differs on the full panel')
        np.testing.assert_allclose(replay.AUPRC_41o,replay.AUPRC_41n,rtol=0,atol=1e-13)
        selection=structural_selection(data,config['thresholds'])
        atomic_json(selection,out/'structural_selection.json')
    for key,name in [('scores','structural_recovery_results'),('edges','structural_adaptation_delay'),
                     ('weights','temporal_weight_manifest'),('geometry','information_geometry_diagnostics'),
                     ('memory','effective_memory_diagnostics'),('cancellation','coefficient_cancellation_diagnostics'),
                     ('runtime','structural_computational_complexity'),('windows','temporal_window_manifest')]:
        atomic_csv(collections[key],out/f'{name}.csv')
    delays=pd.DataFrame(collections['edges'])
    if len(delays):
        summary=delays.groupby(['seed','rho','scenario','method','edge_class','transition']).agg(
            detection_fraction=('right_censored',lambda v:1-v.mean()),
            sustained_fraction=('sustained_right_censored',lambda v:1-v.mean()),
            conditional_median_delay=('first_delay','median')).reset_index()
        atomic_csv(summary,out/'adaptation_delay_summary.csv')
    columns=[col for col in data if col.startswith(('persistent','emerging','obsolete','inactive'))]
    atomic_csv(data[[*KEY,'method',*columns]],out/'edge_class_recovery.csv')
    atomic_csv(data[[*KEY,'method','D','protected_count','precision_sha256']],out/'precision_budget_manifest.csv')
    atomic_csv(data[data.scenario.isin(s.n.SCENARIOS[8:])],out/'nuisance_change_controls.csv')
    comparisons=pd.concat([paired(data,a,b,['TP','AUPRC','persistent','emerging','obsolete','turnover','false_add'],
                         'pool_converged') for a,b in MATCH.items()],ignore_index=True)
    atomic_csv(comparisons,out/'paired_structural_comparisons.csv')
    return data


def collect(root,digest,stage,assignments,artifacts):
    out=root/stage
    tables={key:[] for key in ('recovery','trajectory','runtime','classes','decomposition')}
    indexed={}
    for row in assignments:
        indexed.setdefault(artifacts[row['key']],[]).append(row)
    for name,aliases in indexed.items():
        record=s.j.i41.required(root,digest,name)
        for row in aliases:
            meta={key:value for key,value in row.items() if key!='key'}
            meta.update(record['checks'],artifact=name,scope=stage)
            for key in tables:
                tables[key].extend(dict(entry,**meta) for entry in record[key])
    terminal=pd.DataFrame(tables['recovery'])
    for metric in RECOVERY_METRICS:
        if metric not in terminal:
            terminal[metric]=np.nan
    terminal['converged']=terminal.termination.eq('CONVERGED')
    checks=['target_y_sha256','initial_A_sha256','B_sha256','Q_sha256','target_samples']
    if terminal.groupby(KEY)[checks].nunique().to_numpy().max()!=1:
        raise ValueError('Whole-target initialization or nuisance mismatch across Full VB methods')
    for key,name in [('recovery','downstream_parameter_recovery'),('trajectory','downstream_sweep_trajectories'),
                     ('runtime','downstream_runtime'),('classes','downstream_edge_class_recovery'),
                     ('decomposition','gc_error_decomposition')]:
        atomic_csv(terminal if key=='recovery' else tables[key],out/f'{name}.csv')
    gc_columns=[field for field in terminal if 'GC' in field or field in ('iteration','termination','converged')]
    atomic_csv(terminal[[*KEY,'method',*gc_columns]],out/'downstream_gc_recovery.csv')
    comparisons=[]
    candidates=[name for name in ('RANK-EWMA-050','RANK-EWMA-080',*s.POOL) if name in terminal.method.unique()]
    for method in candidates:
        for comparator in dict.fromkeys(('UNIFORM-600','LOCAL-MAG','POOL-FIXED-K5',MATCH.get(method))):
            if comparator is None or comparator==method or comparator not in terminal.method.unique():
                continue
            comparisons.append(paired(terminal,method,comparator,RECOVERY_METRICS,'converged'))
    pairs=pd.concat(comparisons,ignore_index=True)
    atomic_csv(pairs,out/'paired_method_comparisons.csv')
    return terminal,pairs


def evaluate_recovery(pairs,method,limits):
    comparator={'POOL-ROLLING-K5':'RANK-EWMA-050',**{k:v for k,v in MATCH.items() if k!='POOL-ROLLING-K5'}}[method]
    clean=pairs.query('method==@method and comparator==@comparator and converged and stable')
    summaries=[]
    for scenario,group in clean.groupby('scenario'):
        by=group.groupby(['seed','rho']).median(numeric_only=True)
        checks=dict(GC_AUPRC_improved=by.GC_AUPRC.median()>=limits['GC_AUPRC_gain'],
                    GC_NRMSE_retained=by.GC_NRMSE_relative.median()<=limits['GC_NRMSE_relative_loss'],
                    A_retained=by.RelErr_A_relative.median()<=limits['A_relative_loss'],
                    Q_retained=by.Q_relative_error.median()<=limits['Q_relative_error_increase'])
        summaries.append(dict(scenario=scenario,configurations=len(by),network_seeds=len(by.index.get_level_values('seed').unique()),
                              **{key:float(by[key].median()) for key in ('GC_AUPRC','GC_NRMSE_relative',
                               'RelErr_A_relative','Q_relative_error')},**{k:bool(v) for k,v in checks.items()},
                              meaningful=bool(all(checks.values()))))
    return summaries


def figures(root,digest,structure_table,comparisons,terminal,trajectories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for rho,block in structure_table.groupby('rho'):
        primary=block[block.method.isin(('LOCAL-MAG','RANK-EWMA-050','RANK-EWMA-080','POOL-FIXED-K5',*s.POOL))]
        for scenario in ('N0','N2-04','N2-08','N4-RETURN'):
            focus=primary[primary.scenario==scenario]
            plot(root,f'structure_{rho}_{scenario}',focus,'method',['AUPRC','TP','persistent','emerging','obsolete'],'window_end')
            plot(root,f'turnover_{rho}_{scenario}',focus,'method',['turnover','false_add'],'window_end')
        later=primary[primary.window_end>5000]
        plot(root,f'retention_adaptation_{rho}',later,'method',['AUPRC','emerging','obsolete','false_add'])
    memory=pd.read_csv(root/'effective_memory_diagnostics.csv')
    geometry=pd.read_csv(root/'information_geometry_diagnostics.csv')
    for name,table,fields in [('memory',memory,['K_eff','effective_age','pre_change_weight']),
                              ('geometry',geometry,['condition','max_regularized_condition','mutual_coherence'])]:
        plot(root,name,table.query("scenario=='N2-04'"),'method',fields,'window_end')
    for rho,rows in trajectories.groupby('rho'):
        plot(root,f'Full_VB_trajectories_{rho}',rows.query("scenario=='N2-04'"),'method',
             ['A_AUPRC','GC_AUPRC','RelErr_A','active_A_RMSE','inactive_A_RMSE','GC_NRMSE','Q_relative_error'],'iteration')
    plot(root,'converged_GC',terminal[terminal.converged],'method',['GC_AUPRC','GC_NRMSE','true_GC_RMSE'],'window_end')
    usable=comparisons[comparisons.converged].copy()
    usable['pair']=usable['seed'].astype(str)+' / '+usable['rho'].astype(str)
    plot(root,'paired_GC_improvements',usable,'pair',['GC_AUPRC','GC_NRMSE_relative','RelErr_A_relative'])
    runtime=pd.read_csv(root/'computational_complexity.csv')
    plot(root,'runtime_and_memory',runtime,'stage',['seconds','peak_RSS'])
    sample=terminal.query("scope=='pilot' and scenario=='N2-04' and seed==370121 and rho==0 and window_end==6000")
    graphs=[]
    for method in ('UNIFORM-600','RANK-EWMA-050','POOL-EWMA-050'):
        hit=sample[sample.method==method]
        if not len(hit):
            continue
        payload=s.j.i41.required(root,digest,hit.artifact.iloc[0])['arrays']
        if payload['GC'] is None:
            continue
        if not graphs:
            graphs.append(('Endpoint truth',np.trapezoid(payload['truth_GC'],axis=0)))
        graphs.append((method,np.trapezoid(payload['GC'],axis=0)))
    if graphs:
        fig,axs=plt.subplots(1,len(graphs),figsize=(3.6*len(graphs),4),layout='constrained')
        high=max(np.max(mat[s.OFF]) for _,mat in graphs)
        for ax,(label,mat) in zip(axs,graphs):
            image=ax.imshow(np.where(s.OFF,mat,np.nan),vmin=0,vmax=high)
            ax.set(title=label,xlabel='Source',ylabel='Target')
        fig.colorbar(image,ax=axs,shrink=.8,label='Integrated spectral GC')
        fig.savefig(root/'figures'/'representative_GC_networks.png',dpi=220)
        plt.close(fig)


def finish(root,digest,config):
    scopes=[scope for scope in ('pilot','replication','confirmation') if (root/scope/'downstream_parameter_recovery.csv').exists()]
    structure_table=pd.read_csv(root/'structural_recovery_results.csv')
    selection=json.loads((root/'structural_selection.json').read_text())
    choice=selection['selected']
    chosen=next(row for row in selection['candidates'] if row['method']==choice)
    fresh=json.loads((root/'confirmation'/'status.json').read_text())
    evidence=json.loads((root/'confirmation_plan.json').read_text())['criteria']
    tables={}
    for name in ('downstream_parameter_recovery','downstream_gc_recovery','downstream_sweep_trajectories',
                 'downstream_runtime','gc_error_decomposition','paired_method_comparisons'):
        fragments=[pd.read_csv(root/scope/f'{name}.csv').assign(scope=scope) for scope in scopes]
        frame=pd.concat(fragments,ignore_index=True)
        tables[name]=frame
        if name!='downstream_runtime':
            atomic_csv(frame,root/f'{name}.csv')
    structural_runtime=pd.read_csv(root/'structural_computational_complexity.csv')
    numeric_runtime=tables['downstream_runtime'].assign(stage='target Full VB')
    atomic_csv(pd.concat([structural_runtime,numeric_runtime],ignore_index=True),root/'computational_complexity.csv')
    terminal=tables['downstream_parameter_recovery']
    comparisons=tables['paired_method_comparisons']
    historical=comparisons.query("scope!='confirmation' and converged")
    summary=historical.groupby(['method','comparator','scenario','seed','rho']).median(numeric_only=True).reset_index()
    atomic_csv(summary,root/'paired_stream_medians.csv')
    clustered=summary.groupby(['method','comparator','scenario','seed']).median(numeric_only=True).reset_index()
    clustered=clustered.drop(columns=['rho','window_end'],errors='ignore')
    atomic_csv(clustered,root/'paired_seed_medians.csv')
    confirmed=any(row['meaningful'] and row['network_seeds']>=3 for row in fresh.get('criteria',[])
                  if row['scenario'].startswith('N2'))
    structurally_better=(chosen['stationary_retention'] and chosen['moderate_emerging_gain']>0 and
                        chosen['persistent_gain']>=0 and chosen['obsolete_change']<=0)
    downstream_better=any(row['meaningful'] for row in evidence if row['scenario'].startswith('N2'))
    diagnoses=[]
    if structurally_better and confirmed:
        diagnoses.append('POOLED-FORGETTING-VALIDATED' if choice!='POOL-ROLLING-K5' else 'ROLLING-POOLING-PREFERRED')
    elif structurally_better and not downstream_better:
        diagnoses.append('POOLED-FORGETTING-STRUCTURAL-GAIN-ONLY')
    elif downstream_better and not structurally_better:
        diagnoses.append('POOLED-FORGETTING-DOWNSTREAM-GAIN-ONLY')
    elif not structurally_better:
        diagnoses.append('INSUFFICIENT-STRUCTURAL-IDENTIFICATION')
    if not confirmed:
        diagnoses.append('INDEPENDENT-CONFIRMATION-INCOMPLETE')
    if not chosen['stationary_retention'] and chosen['emerging_gain']>0:
        diagnoses.append('RETENTION-ADAPTATION-TRADEOFF')
    if (not downstream_better and evidence and
            any(row['GC_AUPRC']<=-config['thresholds']['GC_AUPRC_loss'] for row in evidence
                if row['scenario'].startswith('N2'))):
        diagnoses.append('RANK-FORGETTING-PREFERRED')
    cost=numeric_runtime.groupby('method').seconds.median()
    if cost.get(choice,0)>config['thresholds']['cost_multiplier']*cost.get('RANK-EWMA-050',np.inf):
        diagnoses.append('COMPUTATIONAL-COST-LIMITED')
    atomic_json(dict(diagnoses=diagnoses,selected=choice,archived_effects=evidence,confirmation=fresh,
                     converged_comparison_rows=len(historical),empirically_confirmed=confirmed),root/'decision_details.json')
    if 'confirmation' not in scopes:
        atomic_csv([dict(scope='confirmation',status=fresh['status'])],root/'independent_confirmation_results.csv')
    manifests=[pd.read_csv(path).assign(stage=path.parent.name) for path in root.glob('*/run_manifest.csv')]
    atomic_csv(pd.concat(manifests,ignore_index=True),root/'run_manifest.csv')
    structural_pairs=pd.read_csv(root/'paired_structural_comparisons.csv')
    rho=structural_pairs.query("method==@choice and scenario=='N2-04'").groupby(['rho','seed']).AUPRC.median().groupby('rho').median()
    rank=historical.query("method=='RANK-EWMA-050' and comparator=='UNIFORM-600' and scenario in ['N2-04','N2-08']")
    rank_effect=rank.groupby(['seed','rho']).GC_AUPRC.median().median()
    cancellation=pd.read_csv(root/'coefficient_cancellation_diagnostics.csv')
    canc=cancellation.query("method==@choice and edge_class=='persistent'").cancellation.median()
    oracle=structure_table.query("scenario=='N2-04' and method in ['ORACLE-TARGET-B20','ORACLE-COMPATIBLE-POOL',@choice]")
    oracle=oracle.groupby('method').emerging.median()
    lines=['# Experiment 41O scientific report','',f'Selected by the preregistered structural ordering: {choice}.',
           'Research diagnoses: '+', '.join(diagnoses)+'.','',
           f'1. The selected method changed median dynamic AUPRC by {chosen["dynamic_AP_gain"]:+.3f} against its matched rank comparator.',
           f'2. Stationary and strength retention criterion: {chosen["stationary_retention"]}. '
           f'Median AUPRC difference across the two regimes was {chosen["stationary_AP_gain"]:+.3f}.',
           f'3. Under four replacements, the corresponding median gain was {chosen["moderate_emerging_gain"]:+.2f} emerging groups.',
           f'4. The dynamic median persistent-edge difference was {chosen["persistent_gain"]:+.2f} groups.',
           f'5. The dynamic median obsolete-edge difference was {chosen["obsolete_change"]:+.2f} groups.',
           '6. The forgetting-factor comparisons are tabulated in the structural selection and paired structural results.',
           f'7. The rolling-pool dynamic median AUPRC difference versus rolling ranks was '
           f'{next(row for row in selection["candidates"] if row["method"]=="POOL-ROLLING-K5")["dynamic_AP_gain"]:+.3f}.',
           f'8. Median diagnostic lag-vector cancellation for persistent groups was {canc:.3f}. '
           'The per-edge table gives the weighted window estimates and pooled magnitude for comparison.',
           '9. The paired moderate-change AUPRC differences by rho were '+', '.join(f'{r:g}: {v:+.3f}' for r,v in rho.items())+'.',
           f'10. The exploratory median converged GC AUPRC difference for rank EWMA-0.50 versus Uniform-600 was {rank_effect:+.3f}.',
           f'11. The archived practical A and GC criteria were met in {sum(r["meaningful"] for r in evidence)} scenario summaries.',
           '12. Q-error differences are included in each archived and independent decision row. Q was fixed at the common target initializer.',
           f'13. The archived comparisons contain {len(historical)} paired converged checkpoint results. '
           'Intermediate best-sweep metrics and terminal differences are reported separately in the numeric columns.',
           '14. At a fixed set of latent posteriors the weighted sufficient-statistic recursion agrees with the batch calculation. '
           'The full estimator resmooths observations each sweep.',
           '15. Median emerging groups protected under N2-04 were '+', '.join(f'{key}: {value:g}' for key,value in oracle.items())+'.',
           '',f'Independent confirmation status: {fresh["status"]}. Practical independent support: {confirmed}.']
    text_file(root/'scientific_report.md',lines)
    figures(root,digest,structure_table,comparisons,terminal,tables['downstream_sweep_trajectories'])

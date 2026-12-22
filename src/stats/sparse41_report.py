"""Publication figures and paired summaries for experiment 41A."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.stats import sparse41_study as study
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

REPS = ('ORACLE-X','ORACLE-POST','EST-MEAN','EST-POST')
COLORS = dict(zip(REPS,('#4D4D4D','#0072B2','#E69F00','#CC79A7')))
FWL = ('RAW','EXOG','SELF','BOTH')
RECOVERY = ('A_AUPRC','GC_AUPRC','RelErr_A','active_A_RMSE','inactive_A_RMSE',
            'Q_relative_error','state_NRMSE','observed_loglik','GC_NRMSE')
GEOMETRY = ('scalar_p95','active_inactive_coherence','true_min_eigenvalue','true_condition',
            'score_AUROC','score_margin','true_score','active_energy','cross_energy')


def measure(rep):
    t = rep['tables']
    parts = []
    for mode in FWL:
        scalar = t['scalar'].query('fwl==@mode')
        block = t['blocks'].query("fwl==@mode and category=='active-inactive'")
        rest = t['restricted'].query("fwl==@mode and support=='true'")
        pres = t['pressure'].query("fwl==@mode")
        raw = pres.query("reference=='CURRENT'")
        finite_condition = rest['condition'].where(np.isfinite(rest['condition']))
        part = dict(fwl=mode,scalar_p95=scalar.p95.median(),
            active_inactive_coherence=block['median'].median(),
            true_min_eigenvalue=rest.min_eigenvalue.median(),true_condition=finite_condition.median(),
            true_rank_deficient_fraction=(rest['rank']<rest['size']*rest['p']).mean(),
            score_AUROC=raw.drop_duplicates('target').score_AUROC.median(),
            score_margin=raw.drop_duplicates('target').score_margin.median(),
            true_score=pres.query("reference=='TRUE'").score.median(),
            active_energy=raw[raw.active].energy_retained.median(),
            cross_energy=raw.energy_retained.median())
        part.update(scalar.iloc[0][['job','seed','kind','rho','Mx','My','T','p','sweep','representation']].to_dict())
        parts.append(part)
    return parts


def observations(arr):
    return pd.concat(arr,ignore_index=True) if arr else pd.DataFrame()


def summary(frame, keys, metrics):
    if frame.empty:
        return frame
    stats = frame.groupby(keys,sort=False)[list(metrics)]
    return pd.concat({'median':stats.median(),'q25':stats.quantile(.25),'q75':stats.quantile(.75),
                      'n':stats.count()},axis=1).stack(level=1).reset_index().rename(columns={'level_'+str(len(keys)):'metric'})


def association(a,b):
    ok = np.isfinite(a)&np.isfinite(b)
    if ok.sum()<3 or np.ptp(a[ok])==0 or np.ptp(b[ok])==0:
        return np.nan,int(ok.sum())
    return float(spearmanr(a[ok],b[ok]).statistic),int(ok.sum())


def figures(dst,gram,blocks,restricted,geometry,recovery,info,merged):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','axes.spines.top':False,
                         'axes.spines.right':False,'font.size':10,'savefig.dpi':200})
    dst.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.savefig(dst/f'{name}.png',bbox_inches='tight')
        plt.close(fig)
    fig,ax = plt.subplots(1,4,figsize=(12,3),layout='constrained')
    n, p = gram[0]['tables']['scalar'].iloc[0][['Mx','p']].astype(int)
    # Reorder by source for visible SELF/cross/exogenous blocks in target 0.
    order = np.r_[np.arange(n*p).reshape(p,n).T.ravel(),np.arange(n*p,len(gram[0]['normalized']))]
    for a,rep,label in zip(ax,gram,REPS):
        im = a.imshow(rep['normalized'][np.ix_(order,order)],vmin=-1,vmax=1,cmap='coolwarm')
        a.axhline(p-.5,color='black',lw=.45); a.axvline(p-.5,color='black',lw=.45)
        a.axhline(n*p-.5,color='black',lw=.45); a.axvline(n*p-.5,color='black',lw=.45)
        a.set(title=label,xlabel='Predictor',ylabel='Predictor')
    fig.colorbar(im,ax=ax,shrink=.76,label='Normalized Gram entry')
    save(fig,'01_normalized_gram')

    final = geometry.groupby('job').sweep.max()
    blocks = blocks[(blocks.sweep==-1)|(blocks.sweep==blocks.job.map(final))]
    fig,axes = plt.subplots(1,3,figsize=(11,3),layout='constrained')
    for a,cat in zip(axes,('active-active','active-inactive','inactive-inactive')):
        for name in REPS:
            v = blocks[(blocks.representation==name)&(blocks.category==cat)]
            hist = np.sum(v.histogram.tolist(),axis=0) if len(v) else np.zeros(50)
            if hist.sum():
                a.stairs(hist/hist.sum(),np.linspace(0,1+1e-7,51),color=COLORS[name],label=name)
        a.set(title=cat,xlim=(0,1),xlabel='Block coherence',ylabel='Pair fraction')
    handles,labels = axes[0].get_legend_handles_labels()
    if handles: axes[0].legend(handles,labels,fontsize=7)
    save(fig,'02_block_coherence')

    fig,axes = plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    groups = ('true','estimated','union','random','coherent_pair')
    for a,field,label in zip(axes,('normalized_min_eigenvalue','normalized_condition'),
                             ('Minimum normalized eigenvalue','Normalized condition number')):
        data = [restricted.loc[restricted.support.str.startswith(g),field].to_numpy() for g in groups]
        data = [x[np.isfinite(x)] for x in data]
        a.boxplot(data,tick_labels=groups,showfliers=False)
        a.tick_params(axis='x',labelrotation=23); a.set_ylabel(label)
        if field.endswith('condition'): a.set_yscale('log')
    save(fig,'03_restricted_conditioning')

    fig,axes = plt.subplots(1,3,figsize=(10,3.3),layout='constrained')
    ep = geometry.query("representation=='EST-POST'").copy()
    ep = ep[ep.sweep==ep.job.map(final)]
    for a,field,label in zip(axes,('active_inactive_coherence','active_energy','score_AUROC'),
        ('Active–inactive coherence','Active energy retained','Score AUROC')):
        a.boxplot([ep.loc[ep.fwl==level,field].dropna() for level in FWL],tick_labels=FWL)
        a.set_ylabel(label)
    save(fig,'04_fwl_effects')

    def trajectories(frame,fields,name):
        fig,axes = plt.subplots(1,len(fields),figsize=(3.05*len(fields),3.2),layout='constrained',squeeze=False)
        for a,field in zip(axes.ravel(),fields):
            for (kind,rho),v in frame.groupby(['kind','rho']):
                grouped = v.groupby('sweep')[field]
                med = grouped.median()
                color = '#0072B2' if rho==0 else '#D55E00'
                a.plot(med.index,med,marker='o',ls='-' if kind=='archived' else '--',color=color,
                       label=f'{kind}, ρ={rho:g}')
                a.fill_between(med.index,grouped.quantile(.25),grouped.quantile(.75),color=color,alpha=.10)
            a.set(xlabel='Outer sweep',ylabel=field.replace('_',' '))
        axes[0,0].legend(fontsize=7)
        save(fig,name)
    trajectories(geometry.query("representation=='EST-POST' and fwl=='RAW'"),
                 ('active_inactive_coherence','true_min_eigenvalue','score_AUROC'),'05_geometry_across_sweeps')
    trajectories(recovery,('A_AUPRC','GC_AUPRC','RelErr_A','Q_relative_error','state_NRMSE'),
                 '06_recovery_across_sweeps')

    fig,axes = plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
    for a,att in zip(axes,('A_AUPRC','GC_AUPRC')):
        for rho,z in merged.groupby('rho'):
            a.scatter(z.active_inactive_coherence,z[att],s=15,alpha=.65,label=f'ρ={rho:g}')
        a.set(xlabel='Active–inactive block coherence',ylabel=att.replace('_',' '))
    axes[0].legend()
    save(fig,'07_geometry_recovery')
    if not info.empty:
        fig,ax = plt.subplots(figsize=(5.4,3.8),layout='constrained')
        for label,v in info[info.reliable].groupby('subspace'):
            ax.scatter(v.complete_min,v.observed_min,label=label,alpha=.7)
        ax.axhline(0,color='.6',lw=.8)
        ax.set(xlabel='Complete information, weakest direction',ylabel='Smallest observed-information eigenvalue')
        if ax.has_data() and ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8)
        save(fig,'08_observed_information')


def report(root,digest,cfg,stage,costs,wall,workers):
    dst = root/stage
    records, recoveries, infos, assoc, support = [],[],[],[],[]
    plot_case,plot_blocks,plot_rest = None,[],[]
    for item in study.jobs(cfg,stage):
        job = study.key(item)
        reps = unit(root,digest,job+'_ORACLE')
        stages = cfg['archive_sweeps'] if item['kind']=='archived' else cfg['generated_sweeps']
        base_support = last = None
        base_strength = last_strength = None
        for s in stages:
            sweep = unit(root,digest,f'{job}_S{s:03d}')
            current = sweep['estimate'][-1]
            recoveries.append(sweep['recovery'])
            infos.extend(sweep['information'])
            now = current['support']
            rep = current['tables']['pressure']
            v = rep.query("fwl=='RAW' and reference=='CURRENT'")
            strength = v.estimated_strength.to_numpy()
            if base_support is None:
                base_support,last = now,now
                base_strength,last_strength = strength,strength
            def similarity(other):
                union = np.sum(now|other)
                return float(np.sum(now&other)/union) if union else np.nan
            support.append(dict(**item,job=job,sweep=s,estimated_edges=int(now.sum()),
                jaccard_initial=similarity(base_support),jaccard_previous=similarity(last),
                rank_initial=association(strength,base_strength)[0],
                rank_previous=association(strength,last_strength)[0],
                changed_from_previous=int((now!=last).sum())))
            last,last_strength = now,strength
            for mode,edge in rep.query("reference=='CURRENT' and not active").groupby('fwl'):
                corr,n = association(edge.max_active_coherence.to_numpy(),edge.estimated_strength.to_numpy())
                assoc.append(dict(job=job,sweep=s,fwl=mode,spearman=corr,n=n))
            # Export one sweep at a time. The large-case pressure and rank rows
            # are deliberately never retained across all Monte Carlo cases.
            for this in sweep['estimate']:
                save_rep(dst,job,this)
                records.extend(measure(this))
            if s==stages[-1]:
                if plot_case is None: plot_case = reps+sweep['estimate']
                for this in reps+sweep['estimate']:
                    plot_blocks.append(this['tables']['blocks'].query("fwl=='RAW'"))
                plot_rest.append(current['tables']['restricted'].query("fwl=='RAW'"))
        for this in reps:
            save_rep(dst,job,this)
            records.extend(measure(this))
    geometry = pd.DataFrame(records)
    recovery = pd.DataFrame(recoveries)
    info = pd.DataFrame(infos)
    tables = dict(geometry_per_realization=geometry,recovery_per_sweep=recovery,
        conditional_information=info,support_evolution=support,edge_coherence_false_strength=assoc,
        geometry_summary=summary(geometry,['kind','rho','representation','fwl','sweep'],GEOMETRY),
        recovery_summary=summary(recovery,['kind','rho','sweep'],RECOVERY))
    ep = geometry.query("representation=='EST-POST' and fwl=='RAW'")
    paired = ep.merge(recovery,on=['job','sweep','kind','rho'],validate='one_to_one')
    comparisons = []
    for (case,kind,rho),df in paired.groupby(['job','kind','rho']):
        for g in GEOMETRY:
            for m in RECOVERY:
                v,n = association(df[g].to_numpy(),df[m].to_numpy())
                comparisons.append(dict(job=case,kind=kind,rho=rho,metric=g,recovery=m,spearman=v,n=n))
    tables['within_trajectory_associations'] = comparisons
    raw = geometry.query("fwl=='RAW'").set_index(['job','representation','sweep'])
    both = geometry.query("fwl=='BOTH'").set_index(raw.index.names)
    tables['paired_FWL_BOTH_minus_RAW'] = (both[list(GEOMETRY)]-raw[list(GEOMETRY)]).reset_index()
    estimated = recovery.sort_values('sweep')
    delta = (estimated.groupby('job')[list(RECOVERY)].last()-
             estimated.groupby('job')[list(RECOVERY)].first()).reset_index()
    tables['paired_final_minus_initial_recovery'] = delta
    for name,value in tables.items():
        atomic_csv(value,dst/f'{name}.csv')
    figures(dst/'figures',plot_case,observations(plot_blocks),observations(plot_rest),geometry,recovery,info,paired)
    atomic_csv([dict((k,v) for k,v in row.items() if k!='manifest') for row in costs],dst/'runtime.csv')
    atomic_json(costs,dst/'realization_manifest.json')
    if stage=='pilot':
        counts = pd.Series([j['kind'] for j in study.jobs(cfg,'confirmation')]).value_counts()
        groups = pd.DataFrame(costs).groupby('kind').wall_seconds.median()
        predicted = sum(groups[k]*np.ceil(n/(1 if k=='large' else workers)) for k,n in counts.items())
        atomic_json(dict(pilot_execution_seconds=wall,projected_confirmation_compute_seconds=predicted,
             ordinary_workers=workers,large_workers=1,excludes_reporting_and_cache_contention=True),
             dst/'runtime_projection.json')
        print(f'41A pilot projects {predicted/60:.1f} minutes of confirmation computation, plus reporting.')
    reliable = int(info.reliable.sum()) if not info.empty else 0
    text = (
        f'# 41A {stage.title()} validation\n\n'
        f'{len(costs)} completed realizations and {len(recovery)} estimated sweep checkpoints. '
        f'Execution and resume scan took {wall:.1f} seconds in this invocation. '
        'The archived posterior means, explicit oracle moments, and posterior covariance contributions passed numerical checks.\n\n'
        f'{reliable} of {len(info)} conditional information subspaces passed the two-step agreement check. '
        'The signed observed eigenvalues are retained. The largest case omits the observed-Hessian diagnostic.\n\n'
        'Cross-edge supports use diagnostic per-target top degree with deterministic ties. '
        'Sampled restricted eigenvalues describe the tested supports. '
        'The oracle tables use a fixed endpoint coefficient reference and are invariant across sweeps.\n\n'
        'The default grid varies input persistence within seed. Dimension, sample length, geometry and order '
        'differ jointly across tiers, so those contrasts do not isolate an individual factor.\n'
    )
    (dst/'validation_report.md').write_text(text,encoding='utf8')


def save_rep(dst,job,rep):
    tables = rep['tables']
    row = tables['scalar'].iloc[0]
    prefix = dst/'raw'/job/f"{row.representation}_{int(row.sweep):03d}"
    for k,table in tables.items():
        atomic_csv(table,prefix/f'{k}.csv')

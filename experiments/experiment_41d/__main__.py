"""Run 41D validation, archived pilot, 84-source feasibility and confirmation."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
import sys
from time import monotonic

from src.stats import marginal41_study as study
from src.stats.marginal41_checks import validate
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import unit, atomic_csv, atomic_json
import numpy as np
import pandas as pd
import psutil


STAGES = ('archived-pilot','pilot','confirmation')
METRICS = ['GC_AUPRC','GC_NRMSE','A_AUPRC','RelErr_A','cross_relative_error','active_A_RMSE',
           'inactive_A_RMSE','update_alignment','Q_relative_error','false_SSE']
IDENTITY = ['stage','kind','seed','rho','sweep']
DESIGN = ['component','posterior','correction','posterior_timing','support','budget','method','alpha','self_mode','Q_condition']


def jobs(parent,stage):
    scope = 'confirmation' if stage=='confirmation' else 'pilot'
    for item in study.A.jobs(parent,scope):
        large = item['kind']=='large'
        if (stage=='archived-pilot' and large) or (stage=='pilot' and not large):
            continue
        sweeps = ((3,20) if stage=='confirmation' else (3,)) if large else (10,50)
        for sweep in sweeps:
            yield item,sweep


def phase(root,digest,config,parent,stage,workers):
    cases = list(jobs(parent,stage))
    started = monotonic()
    count = 0
    pending = iter(cases)
    # Two compact live covariance histories, plus the sensitivities, per worker.
    available = psutil.virtual_memory().available/2**30
    large_limit = max(1,int((available-1.5)//1.75))
    if stage!='archived-pilot':
        workers = min(workers,large_limit,2)
    with ProcessPoolExecutor(max_workers=min(workers,len(cases))) as pool:
        running = {}
        def submit(next_case):
            if next_case is not None:
                item,sweep = next_case
                running[pool.submit(study.execute,root,digest,config,parent,item,sweep)] = (item,sweep)
        for _ in range(workers):
            submit(next(pending,None))
        try:
            while running:
                item,sweep = next(iter(running.values()))
                line = f"41D {stage} {count}/{len(cases)} | {len(running)} workers | {monotonic()-started:.0f}s | {study.A.key(item)} sweep {sweep}"
                sys.stderr.write('\r'+line.ljust(116))
                sys.stderr.flush()
                done,_ = wait(running,timeout=2,return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                    del running[future]
                    count += 1
                    submit(next(pending,None))
            print(f'\r41D {stage} {count}/{len(cases)}'.ljust(116),file=sys.stderr)
        finally:
            sys.stderr.write('\n')
    records = [unit(root,digest,f'{study.A.key(item)}_S{sweep:03d}') for item,sweep in cases]
    directory = root/stage
    report(directory,records)
    atomic_json(dict(digest=digest,cases=len(records),wall_seconds=monotonic()-started),directory/'_COMPLETED.json')


def differences(left,right,keys,fields):
    present = [c for c in fields if c in left and c in right]
    joined = left.merge(right[keys+present],on=keys,suffixes=('','_reference'),validate='many_to_one')
    for name in present:
        joined['delta_'+name] = joined[name]-joined[name+'_reference']
    return joined


def report(dst,records):
    table = {k:pd.DataFrame([row for item in records for row in item[k]])
             for k in ('recovery','moments','B','information','calibration','support','cost','failures')}
    rec,support = table['recovery'],table['support']
    methods = ['support','budget','method','alpha','self_mode','Q_condition']
    frozen_keys = IDENTITY+['correction']+methods
    frozen = differences(rec[rec.posterior_timing=='refreshed'],rec[rec.posterior_timing=='frozen'],frozen_keys,METRICS)
    score_keys = IDENTITY+['correction','selector','budget']
    frozen_scores = differences(support[support.posterior_timing=='refreshed'],
        support[support.posterior_timing=='frozen'],score_keys,['score_AUPRC','score_AUROC','precision','recall','enrichment'])
    marginal = differences(rec[rec.posterior=='BAYES-B-MARG'],rec[rec.posterior=='BAYES-B-MEAN'],
                           IDENTITY+methods,METRICS)
    positive = rec[rec.Q_condition=='A-PLUS-Q']
    qdiff = differences(positive,rec[rec.Q_condition=='A-ONLY'],
                        IDENTITY+[k for k in DESIGN if k!='Q_condition'],METRICS)
    base = rec[(rec.posterior=='BASE-POST')&(rec.posterior_timing=='direct')]
    paired = differences(rec,base,IDENTITY+['component']+[c for c in methods if c!='self_mode'],METRICS)
    grouping = ['kind','rho','sweep']+DESIGN
    # Every row group contains at most one value per independent seed.
    paired['GC_AUPRC_improved'] = (paired.delta_GC_AUPRC>0).astype(float)
    paired['GC_NRMSE_improved'] = (paired.delta_GC_NRMSE<0).astype(float)
    group = paired.groupby(grouping,dropna=False)
    selected = ['delta_'+k for k in METRICS]+['GC_AUPRC_improved','GC_NRMSE_improved']
    summary = group[selected].agg(['median','count',lambda s:s.quantile(.25),lambda s:s.quantile(.75)])
    summary.columns = [f"{k}_{ {'<lambda_0>':'q25','<lambda_1>':'q75'}.get(s,s) }" for k,s in summary.columns]
    files = dict(posterior_construction_recovery=rec,frozen_vs_refreshed_comparisons=frozen,
        frozen_vs_refreshed_scores=frozen_scores,posterior_moment_diagnostics=table['moments'],
        observed_B_estimation=table['B'],B_information_diagnostics=table['information'].drop(columns='eigenvalues'),
        B_marginalization_comparisons=marginal,support_identification=support.drop(columns=['active_scores','inactive_scores']),
        update_alignment=rec[IDENTITY+DESIGN+['update_norm','update_alignment','active_sign_accuracy']],
        Q_update_comparisons=qdiff,posterior_calibration=table['calibration'],computational_cost=table['cost'],
        paired_method_comparisons=paired,summary_statistics=summary.reset_index(),numerical_failures=table['failures'])
    files['B_information_spectrum'] = pd.DataFrame([dict({key:row[key] for key in IDENTITY},
        prior_alpha=row['prior_alpha'],order=i,eigenvalue=v) for _,row in table['information'].iterrows()
        for i,v in enumerate(row.eigenvalues)])
    for filename,df in files.items():
        atomic_csv(df,dst/f'{filename}.csv')
    figures(dst,table,files)
    lines = [f'# 41D {dst.name} results','',
        f"{len(records)} completed cases, {len(rec)} recovery comparisons, and {len(table['failures'])} infeasible evaluations.",
        'BASE-POST was checked against its archived likelihood and moments where available. The listed GC, error and coverage comparisons are descriptive.',
        'The default prior has zero mean and precision 0.01 times the mean observed B-information diagonal. Prior strength is fixed across cohorts.',
        '', '## Matched correction and refitting', '',
        'Each table entry is a median paired change using fixed MAG support, anchored refitting and the checkpoint self dynamics when restoration was required.', '',
        '| System | Persistence | Sweep | Correction | Δ GC-AUPRC | Δ GC-NRMSE | Δ cross A error |',
        '|---|---:|---:|---|---:|---:|---:|']
    subset = frozen[(frozen.support=='FIXED-MAG')&(frozen.method=='ANCHORED-REFIT')&
                    ((frozen.correction=='B')&(frozen.self_mode=='arm')|(frozen.self_mode=='checkpoint'))]
    for key,rows in subset.groupby(['kind','rho','sweep','correction']):
        values = rows[['delta_GC_AUPRC','delta_GC_NRMSE','delta_cross_relative_error']].median()
        lines.append('| '+' | '.join(map(str,key))+' | '+' | '.join(f'{v:+.5f}' for v in values)+' |')
    lines += ['', '## Point estimation and marginalization','',
              '| System | Persistence | Sweep | B improvement from mean fit | Δ GC-AUPRC from marginalization | Δ GC-NRMSE from marginalization |',
              '|---|---:|---:|---:|---:|---:|']
    m = marginal[(marginal.support=='FIXED-MAG')&(marginal.method=='ANCHORED-REFIT')&(marginal.Q_condition=='A-ONLY')]
    b = table['B']
    b = b[(b.component=='II')&b.posterior.isin(['BASE-POST','BAYES-B-MEAN'])]
    b_delta = b.pivot(index=IDENTITY,columns='posterior',values='B_relative_error')
    b_delta['improvement'] = b_delta['BASE-POST']-b_delta['BAYES-B-MEAN']
    for key,rows in m.groupby(['kind','rho','sweep']):
        sel = b_delta.reset_index()
        for field,value in zip(('kind','rho','sweep'),key):
            sel = sel[sel[field]==value]
        values = [sel.improvement.median(),rows.delta_GC_AUPRC.median(),rows.delta_GC_NRMSE.median()]
        lines.append('| '+' | '.join(map(str,key))+' | '+' | '.join(f'{v:+.5f}' for v in values)+' |')
    lines += ['', 'Direction and lag diagnostics, interval calibration, score precision, the penalized EM gap and the incremental Q update are in the companion CSVs.',
        'Fixed-support recovery uses the middle predefined budget. Support-score sensitivity uses all predefined budgets.']
    (dst/'results_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def figures(dst,table,files):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = dst/'figures'
    out.mkdir(exist_ok=True)
    base = table['recovery']
    base = base[(base.support=='FIXED-MAG')&(base.method=='ANCHORED-REFIT')&(base.self_mode=='arm')]
    frozen = files['frozen_vs_refreshed_comparisons']
    frozen = frozen[(frozen.support=='FIXED-MAG')&(frozen.method=='ANCHORED-REFIT')&
                    ((frozen.correction=='B')&(frozen.self_mode=='arm')|(frozen.self_mode=='checkpoint'))]
    scores = files['frozen_vs_refreshed_scores'].loc[lambda df:df.selector=='EXOG']
    main = [
        ('01_frozen_refreshed',frozen,'correction',['delta_cross_relative_error','delta_GC_AUPRC','delta_GC_NRMSE']),
        ('01_score_frozen_refreshed',scores,'correction',['delta_score_AUPRC','delta_precision']),
        ('02_moments',table['moments'].query("reference=='ORACLE-POST' and moment=='xz' and edge_class=='all' and component=='I' and posterior_timing!='frozen'"),'posterior',['error']),
        ('02_alignment',base.query("component=='I' and posterior_timing!='frozen'"),'posterior',['update_alignment']),
        ('03_B',table['B'].query("component=='II'"),'posterior',['B_relative_error']),
        ('04_marginalization',files['B_marginalization_comparisons'].query("support=='FIXED-MAG' and method=='ANCHORED-REFIT' and Q_condition=='A-ONLY'"),
         'rho',['delta_update_alignment','delta_GC_AUPRC','delta_GC_NRMSE','delta_cross_relative_error']),
        ('06_Q_update',files['Q_update_comparisons'].query("support=='FIXED-MAG' and method=='ANCHORED-REFIT'"),'posterior',['delta_GC_AUPRC','delta_GC_NRMSE','delta_Q_relative_error']),
    ]
    for name,frame,label,fields in main:
        fig,axes = plt.subplots(1,len(fields),figsize=(4.1*len(fields),4),squeeze=False,layout='constrained')
        for field,ax in zip(fields,axes[0]):
            groups = list(frame.groupby(label))
            for i,(_,data) in enumerate(groups):
                for j,(kind,part) in enumerate(data.groupby('kind')):
                    ax.scatter(np.full(len(part),i+.13*j),part[field],s=14,alpha=.55,label=kind if i==0 else None)
            ax.set_xticks(range(len(groups)),[str(v) for v,_ in groups],rotation=30,ha='right')
            ax.set_ylabel(field.replace('_',' '))
            if groups:
                ax.legend(fontsize=7)
        fig.savefig(out/f'{name}.png',dpi=170)
        plt.close(fig)
    fig,ax = plt.subplots(figsize=(6,4),layout='constrained')
    for (rho,sweep),group in files['B_information_spectrum'].query('prior_alpha==0.01').groupby(['rho','sweep']):
        eig = group.groupby('order').eigenvalue.median().clip(lower=1e-14)
        ax.plot(eig.index,eig,label=f'ρ={rho:g}, sweep {sweep}')
    ax.set(xlabel='Ordered information direction',ylabel='Observed B information',yscale='log')
    ax.legend(fontsize=8)
    fig.savefig(out/'03_B_information.png',dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    scores = table['support'].query("selector=='EXOG' and component=='II'")
    for arm,color in [('BASE-POST','#555555'),('BAYES-B-MEAN','#0072B2'),('BAYES-B-MARG','#CC79A7')]:
        for ax,field in zip(axes,('active_scores','inactive_scores')):
            series = scores.loc[scores.posterior==arm,field].dropna()
            if len(series):
                ax.hist(np.concatenate(series.to_list()),bins=35,density=True,histtype='step',label=arm,color=color)
            ax.set(xlabel='Posterior score',title=field.replace('_',' '))
            ax.legend(fontsize=7)
    fig.savefig(out/'05_score_distributions.png',dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout='constrained')
    calibration = table['calibration'].query("parameter=='state' and component=='II'")
    for (kind,label),g in calibration.groupby(['kind','posterior']):
        med = g.groupby('nominal')[['coverage','width']].median()
        for ax,field in zip(axes,('coverage','width')):
            ax.plot(med.index,med[field],marker='.',label=f'{kind} {label}')
            ax.set(xlabel='Nominal coverage',ylabel=field)
    axes[0].plot([.5,.95],[.5,.95],ls=':',color='.6')
    axes[1].legend(fontsize=7)
    fig.savefig(out/'07_calibration.png',dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=('validation',*STAGES),default='confirmation')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=Path('results/experiment_41d_nuisance_bayesian_posterior'))
    args = parser.parse_args()
    root = args.results_dir.resolve()
    sources = (study.A.ROOT,study.previous.SOURCE,study.SOURCE)
    if any(root==s.resolve() or s.resolve() in root.parents for s in sources):
        parser.error('Use a results directory outside the previous experiments.')
    parent,b,c = (json.loads((r/f).read_text()) for r,f in zip(sources,
        ('experiment_config.json','experiment_manifest.json','experiment_manifest.json')))
    da,db,dc = map(study.A.configuration_digest,(parent,b,c))
    status = json.loads((study.SOURCE/'terminal_status.json').read_text())
    if c['parent_a']!=da or c['parent_b']!=db or status['digest']!=dc or status['stage']!='confirmation' or status['status']!='COMPLETED':
        raise ValueError('41C confirmation source lineage is incomplete or inconsistent')
    files = ('src/ssm/marginal41.py','src/stats/marginal41_study.py','src/stats/marginal41_checks.py','experiments/experiment_41d/__main__.py')
    config = dict(parent_a=da,parent_b=db,parent_c=dc,budgets=c['budgets'],n_frequencies=c['n_frequencies'],
        alpha=.01,prior_grid=[.001,.01,.1],large_observation_dimension=60,
        code={p:study.A.file_hash(Path(p)) for p in files})
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest = root/'experiment_manifest.json'
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            launcher = 'experiments/experiment_41d/__main__.py'
            initial_report = '6cd3af31c5b12cd6a402129a66a66eddfdcd3f4de94542b1886e230809e1c4a8'
            if saved['code'].get(launcher)==initial_report:
                # Preserve the completed case keys across the histogram repair.
                config['code'][launcher] = initial_report
            if saved!=config or not args.resume:
                parser.error('Resume requires --resume and the same saved configuration.')
        else:
            atomic_json(config,manifest)
        digest = study.A.configuration_digest(config)
        try:
            checks = validate()
            atomic_csv([dict(check=check,status='PASS') for check in checks],root/'numerical_validation.csv')
            stages = () if args.through_stage=='validation' else STAGES[:STAGES.index(args.through_stage)+1]
            workers = min(max(args.workers,1),psutil.cpu_count(logical=False) or 1)
            for stage in stages:
                done = root/stage/'_COMPLETED.json'
                if done.exists():
                    if json.loads(done.read_text())['digest']!=digest:
                        raise ValueError(f'Completion digest mismatch: {stage}')
                    continue
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                phase(root,digest,config,parent,stage,workers)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
        except BaseException as error:
            atomic_json(dict(status='FAILED',error=repr(error),digest=digest),root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()

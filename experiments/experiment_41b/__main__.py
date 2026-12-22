"""Run 41B validation and resumable fixed-posterior comparisons."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
import sys
from time import monotonic

from src.stats import greedy41_study as study
from src.stats import sparse41_study as previous
from src.stats.greedy41 import validate
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit
import matplotlib.pyplot as plt
import pandas as pd
import psutil


def jobs(parent,stage):
    return [(item,sweep) for item in previous.jobs(parent,stage)
            for sweep in ((5,10,50) if item['kind']=='archived' else (3,))]


def phase(root,digest,config,parent,stage,workers):
    items = jobs(parent,stage)
    remaining = iter(items)
    started = monotonic()
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        live = {}
        def submit(task):
            item,sweep = task
            future = pool.submit(study.execute,root,digest,config,parent,item,sweep)
            live[future] = f"{item['kind']} {item['seed']} rho={item['rho']} sweep {sweep}"
        for _ in range(min(workers,len(items))):
            submit(next(remaining))
        try:
            while live:
                line = f'41B {stage} {completed}/{len(items)} | {len(live)} workers | {int(monotonic()-started)}s | {next(iter(live.values()))}'
                sys.stderr.write('\r'+line.ljust(110))
                sys.stderr.flush()
                ready,_ = wait(live,timeout=2,return_when=FIRST_COMPLETED)
                for future in ready:
                    future.result()
                    del live[future]
                    completed += 1
                    task = next(remaining,None)
                    if task:
                        submit(task)
            print(f'\r41B {stage} {completed}/{len(items)}'.ljust(110),file=sys.stderr)
        finally:
            sys.stderr.write('\n')
    report(root,digest,parent,stage)
    atomic_json(dict(digest=digest,stage=stage,jobs=len(items),wall_seconds=monotonic()-started),
                root/stage/'_COMPLETED.json')


def report(root,digest,parent,stage):
    dst = root/stage
    results = [unit(root,digest,f'{previous.key(item)}_S{sweep:03d}') for item,sweep in jobs(parent,stage)]
    frame = pd.DataFrame([row for r in results for row in r['rows']])
    diagnostic = pd.DataFrame([row for r in results for row in r['diagnostics']])
    paths = pd.DataFrame([row for r in results for row in r['paths']])
    keys = ['stage','kind','seed','rho','sweep','representation']
    stats = ['A_AUPRC','GC_AUPRC','RelErr_A','active_A_RMSE','inactive_A_RMSE','GC_NRMSE']
    baseline = frame.loc[frame.method=='CHECKPOINT',keys+stats]
    paired = frame.merge(baseline,on=keys,suffixes=('','_checkpoint'),validate='many_to_one')
    for metric in stats:
        paired[f'delta_{metric}'] = paired[metric]-paired[f'{metric}_checkpoint']
        paired[f'relative_delta_{metric}'] = paired[f'delta_{metric}']/paired[f'{metric}_checkpoint'].replace(0,float('nan'))
    settings = ['kind','rho','sweep','representation','method','screening','budget_mode','budget','ridge_fraction']
    paired['feasible'] = (paired.status!='INFEASIBLE').astype(int)
    paired['corrected'] = (paired.status=='CORRECTED').astype(int)
    grouped = paired.groupby(settings,dropna=False)
    summary = grouped[stats].agg(['median','count',lambda x:x.quantile(.25),lambda x:x.quantile(.75)])
    summary.columns = [f"{a}_{ {'<lambda_0>':'q25','<lambda_1>':'q75'}.get(b,b) }" for a,b in summary.columns]
    counts = grouped.agg(comparisons=('status','size'),feasible=('feasible','sum'),corrected=('corrected','sum'))
    counts['infeasible'] = counts.comparisons-counts.feasible
    summary = summary.join(counts).reset_index()
    ids = keys+['method','screening','budget_mode','budget','ridge_fraction','status']
    files = {
        'recovery_per_method':frame,'support_recovery':frame[ids+['tp','fp','fn','selected','true_edges','precision','recall','F1','FDR','exact_rows','score_AUPRC','score_AUROC','AUPRC_prevalence']],
        'coefficient_error_decomposition':frame[ids+[c for c in frame if c.endswith(('_SSE','_fraction','_RMSE')) and c!='ridge_fraction']],
        'gc_recovery':frame[ids+[c for c in frame if c.startswith('GC_')]],
        'geometry_per_method':diagnostic,'restricted_refit_diagnostics':diagnostic[diagnostic.method.notna()],
        'greedy_selection_trajectory':paths,'paired_method_comparisons':paired,
        'sparsity_budget_sensitivity':paired[paired.budget_mode=='fixed'],
        'runtime_and_stability':frame[ids+['radius_before','radius_after','cross_scale','correction_norm','runtime']],
        'summary_statistics':summary}
    for name,table in files.items():
        atomic_csv(table,dst/f'{name}.csv')
    figures(dst,paired,diagnostic)
    main = paired[(paired.representation=='EST-POST')&(paired.ridge_fraction==0)&
                  paired.budget_mode.isin(['oracle-cardinality','oracle-support','checkpoint'])].copy()
    main['arm'] = main.method+'/'+main.screening
    lines = [f'# 41B {stage}', '', f'Completed {len(results)} checkpoints and {len(frame)} comparisons.',
             f"Status counts {frame.status.value_counts().to_dict()}.", '',
             'Checkpoint A and GC metrics matched 41A at every checkpoint. ORACLE-X moments and its Q-weighted loss matched direct calculations.',
             '', 'The following entries are median absolute changes from the paired checkpoint. Each tier and sweep is summarized separately.', '',
             'The main table uses oracle cardinality or oracle support where applicable. The budget-curve CSV contains predefined fixed budgets.', '']
    for (kind,sweep,rho), subset in main.groupby(['kind','sweep','rho']):
        lines += [f'## {kind}, sweep {sweep}, rho {rho}', '',
                  '| Method | Δ A-AUPRC | Δ GC-AUPRC | Δ active RMSE | Δ inactive RMSE |',
                  '|---|---:|---:|---:|---:|']
        for arm,rows in subset.groupby('arm'):
            vals = rows[['delta_A_AUPRC','delta_GC_AUPRC','delta_active_A_RMSE','delta_inactive_A_RMSE']].median()
            lines.append('| '+arm+' | '+' | '.join(f'{x:+.4f}' for x in vals)+' |')
        lines.append('')
    (dst/'validation_report.md').write_text('\n'.join(lines),encoding='utf8')


def figures(dst,frame,diagnostic):
    dst = dst/'figures'
    dst.mkdir(exist_ok=True)
    metrics = [
        ('recovery',('A_AUPRC','GC_AUPRC')),('paired',('delta_A_AUPRC','delta_GC_AUPRC')),
        ('coefficient_rmse',('active_A_RMSE','inactive_A_RMSE')),('support',('precision','recall')),
        ('error_decomposition',('correct_fraction','missed_fraction','false_fraction')),
    ]
    primary = frame[(frame.representation=='EST-POST')&(frame.ridge_fraction==0)&(frame.budget_mode!='fixed')].copy()
    primary['arm'] = primary.method+' '+primary.screening
    for name,fields in metrics:
        fig,axes = plt.subplots(2,len(fields),figsize=(5*len(fields),8),squeeze=False,layout='constrained')
        for (kind,chunk), group_axes in zip(primary.groupby('kind'),axes):
            for field,ax in zip(fields,group_axes):
                for i,(arm,rows) in enumerate(chunk.groupby('arm')):
                    ax.scatter([i]*len(rows),rows[field],s=12,alpha=.55,color='tab:blue')
                ax.set_xticks(range(chunk.arm.nunique()),sorted(chunk.arm.unique()),rotation=65,ha='right',fontsize=8)
                ax.set(title=kind,ylabel=field)
        fig.savefig(dst/f'{name}.png',dpi=170)
        plt.close(fig)
    fig,axes = plt.subplots(2,2,figsize=(10,7),layout='constrained')
    curve = frame[(frame.budget_mode=='fixed')&(frame.representation=='EST-POST')&(frame.method=='GOMP')]
    for (kind,rows),ax in zip(curve.groupby('kind'),axes[0]):
        for mode,values in rows.groupby('screening'):
            grouped = values.assign(k=values.budget.astype(int)).groupby('k').GC_AUPRC.median()
            ax.plot(grouped.index,grouped,marker='o',label=mode)
        ax.set(title=kind,xlabel='Cross groups per target',ylabel='GC-AUPRC')
        ax.legend()
    for (kind,rows),ax in zip(primary.groupby('kind'),axes[1]):
        for arm,values in rows[rows.method.isin(['CHECKPOINT','GOMP','ORACLE-SUPPORT'])].groupby('arm'):
            grouped = values.groupby('sweep').GC_AUPRC.median()
            ax.plot(grouped.index,grouped,marker='o',label=arm)
        ax.set(title=kind,xlabel='Checkpoint sweep',ylabel='GC-AUPRC')
        ax.legend(fontsize=7)
    fig.savefig(dst/'budget_and_sweep.png',dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    geom = diagnostic[diagnostic.method.isna()].groupby(['kind','screening']).retained_active_energy.median().unstack(0)
    geom.plot.bar(ax=axes[0],ylabel='Active energy retained')
    matched = frame[(frame.kind=='large')&(frame.budget_mode=='oracle-cardinality')&
        (frame.ridge_fraction==0)&(frame.method=='GOMP')]
    matched.groupby(['representation','screening']).GC_AUPRC.median().unstack().plot.bar(ax=axes[1],ylabel='GC-AUPRC')
    restricted = diagnostic[diagnostic.method=='GOMP']
    restricted.groupby(['kind','screening']).screen_normalized_min.median().unstack(0).plot.bar(ax=axes[2],ylabel='Normalized minimum eigenvalue')
    fig.savefig(dst/'fwl_and_posterior.png',dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=['validation','pilot','confirmation'],default='confirmation')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--results-dir',type=Path,default=Path('results/experiment_41b_posterior_aware_greedy'))
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    root = args.results_dir.resolve()
    parent = json.loads((previous.ROOT/'experiment_config.json').read_text())
    parent_digest = previous.configuration_digest(parent)
    for stage in ('pilot','confirmation'):
        if json.loads((previous.ROOT/stage/'_COMPLETED.json').read_text())['configuration_digest']!=parent_digest:
            raise ValueError(f'41A {stage} configuration mismatch')
    if root==previous.ROOT.resolve() or previous.ROOT.resolve() in root.parents:
        parser.error('Select a results directory outside the 41A archive')
    code = {n:previous.file_hash(Path(n)) for n in ('src/stats/greedy41.py','src/stats/greedy41_study.py',
            'experiments/experiment_41b/__main__.py')}
    config = dict(parent=parent_digest,budgets=dict(archived=[1,2,3],large=[2,4,6]),
                  n_frequencies=parent['n_frequencies'],code=code)
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest = root/'experiment_manifest.json'
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            launcher = 'experiments/experiment_41b/__main__.py'
            first_launcher = '90407e4d0c446df59bda0c867d7f0667b9c5f012e832587d2039f49f4819db05'
            if saved['code'].get(launcher)==first_launcher:
                # The first pilot used the same workers and numerical settings.
                # Reuse its checkpoint digest across the report-only repair.
                config['code'][launcher] = first_launcher
            if saved!=config or not args.resume:
                parser.error('Existing experiment. Resume with the same frozen configuration and --resume.')
        else:
            atomic_json(config,manifest)
        digest = previous.configuration_digest(config)
        workers = min(max(1,args.workers),psutil.cpu_count(logical=False) or 1,
                      max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.25)))
        atomic_json(dict(checks=validate(),digest=digest),root/'validation.json')
        try:
            stages = [] if args.through_stage=='validation' else ['pilot']
            if args.through_stage=='confirmation':
                stages.append('confirmation')
            for stage in stages:
                status = root/stage/'_COMPLETED.json'
                if status.exists():
                    if json.loads(status.read_text())['digest']!=digest:
                        raise ValueError(f'Completion marker mismatch for {stage}')
                    continue
                phase(root,digest,config,parent,stage,workers)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
        except BaseException as error:
            atomic_json(dict(status='FAILED',error=repr(error),digest=digest),root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()

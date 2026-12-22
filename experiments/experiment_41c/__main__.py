"""Resumable 41C runner for anchored refinement, nuisance profiling and maturation."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
import sys
from time import monotonic

from src.stats import anchored41_study as study, sparse41_study as previous
from src.stats.anchored41 import validate
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit
import pandas as pd
import psutil

COMPONENTS = ('primary','nuisance','maturation')
KEYS = ['stage','kind','seed','rho','sweep','representation','support_method','budget_mode','budget','method','nuisance','alpha','eta']
METRICS = ['A_AUPRC','GC_AUPRC','GC_NRMSE','RelErr_A','active_A_RMSE','inactive_A_RMSE','false_SSE','realized_update_norm']


def tasks(parent,stage,component):
    for item in previous.jobs(parent,stage):
        if component=='maturation':
            if item['kind']=='large':
                yield item,3
        else:
            sweeps = (3,) if item['kind']=='large' else (5,10,50) if component=='primary' else (10,50)
            for sweep in sweeps:
                yield item,sweep


def phase(root,digest,config,parent,stage,component,workers):
    job_list = list(tasks(parent,stage,component))
    queue = iter(job_list)
    live,walls = {},[]
    started = monotonic()
    with ProcessPoolExecutor(max_workers=min(workers,len(job_list))) as pool:
        def submit(task):
            if task:
                item,sweep = task
                live[pool.submit(study.execute,root,digest,config,parent,item,sweep,component)] = (item,sweep)
        for _ in range(workers):
            submit(next(queue,None))
        try:
            while live:
                case,sweep = next(iter(live.values()))
                line = f"41C {stage} {component} {len(walls)}/{len(job_list)} | {len(live)} workers | {monotonic()-started:.0f}s | {previous.key(case)} sweep {sweep}"
                sys.stderr.write('\r'+line.ljust(119))
                sys.stderr.flush()
                ready,_ = wait(live,timeout=2,return_when=FIRST_COMPLETED)
                for future in ready:
                    walls.append(future.result())
                    del live[future]
                    submit(next(queue,None))
            print(f'\r41C {stage} {component} {len(walls)}/{len(job_list)}'.ljust(119),file=sys.stderr)
        finally:
            sys.stderr.write('\n')
    results = [unit(root,digest,f'{previous.key(item)}_{component}_S{sweep:03d}') for item,sweep in job_list]
    elapsed = monotonic()-started
    destination = root/stage/component
    export(destination,results,component)
    extra = {}
    if stage=='pilot':
        extra['confirmation_cpu_projection_seconds'] = 2*sum(walls)
    atomic_json(dict(digest=digest,cases=len(results),execution_seconds=elapsed,
        sum_case_seconds=sum(walls),**extra),destination/'_COMPLETED.json')


def export(dst,results,component):
    frame = pd.DataFrame([row for result in results for row in result['rows']])
    diagnostics = pd.DataFrame([row for result in results for row in result['diagnostics']])
    trajectory = pd.DataFrame([row for result in results for row in result.get('trajectory',[])])
    files = dict(recovery_per_method=frame,
        support_recovery=frame[KEYS+['precision','recall','F1','FDR','selected','true_edges','A_AUPRC','A_AUROC','exact_rows']],
        coefficient_error_decomposition=frame[KEYS+[c for c in frame if c.endswith(('_SSE','_fraction'))]],
        gc_recovery=frame[KEYS+[c for c in frame if c.startswith('GC_')]],
        runtime_and_stability=frame[KEYS+['runtime','status','radius_before','radius_after','cross_scale','correction_norm']])
    pairing = KEYS[:9]+['nuisance']
    if component=='nuisance':
        files.update(nuisance_mismatch_diagnostics=diagnostics,nuisance_profile_recovery=frame)
        pairing = KEYS[:9]
        reference = frame[(frame.method=='FULL-REFIT')&(frame.nuisance=='FIXED-ESTIMATED')]
    else:
        files.update(regularization_sensitivity=frame[frame.alpha.notna()],
            damping_sensitivity=frame[frame.eta.notna()],anchored_directional_diagnostics=diagnostics)
        reference = frame[frame.method=='PRUNE']
        if component=='maturation':
            files.update(large_posterior_trajectory=trajectory,large_sparse_refinement=frame)
    paired = frame.merge(reference[pairing+METRICS],on=pairing,how='left',suffixes=('','_reference'),validate='many_to_one')
    for metric in METRICS:
        paired['delta_'+metric] = paired[metric]-paired[metric+'_reference']
    checkpoint_keys = KEYS[:6]
    checkpoints = frame[frame.method=='CHECKPOINT']
    for field in METRICS[:6]:
        if len(checkpoints):
            indexed = checkpoints.set_index(checkpoint_keys)[field]
            paired['delta_checkpoint_'+field] = paired[field]-pd.MultiIndex.from_frame(paired[checkpoint_keys]).map(indexed)
    group = [key for key in KEYS if key not in ('seed','eta')]+['status']
    # Preserve each fixed damping step separately. Matched eta varies by case.
    paired['fixed_eta'] = paired.eta.where(paired.method=='DAMPED-REFIT')
    grouped = paired.groupby(group+['fixed_eta'],dropna=False)
    fields = METRICS+['delta_'+metric for metric in METRICS]
    summary = grouped[fields].agg(['median','count',lambda s:s.quantile(.25),lambda s:s.quantile(.75)])
    summary.columns = [f'{field}_{ {"<lambda_0>":"q25","<lambda_1>":"q75"}.get(stat,stat) }' for field,stat in summary.columns]
    summary = summary.reset_index()
    files.update(paired_method_comparisons=paired,summary_statistics=summary)
    if component!='nuisance':
        match = pairing+['alpha']
        matched = paired[paired.method=='MATCHED-DAMPED'].merge(
            paired.loc[paired.method=='ANCHORED-REFIT',match+METRICS+['raw_update_norm']],
            on=match,validate='one_to_one',suffixes=('_damped','_anchored'))
        files['matched_update_comparisons'] = matched
        files['sparsity_budget_sensitivity'] = paired[paired.budget_mode=='fixed']
    for filename,table in files.items():
        atomic_csv(table,dst/f'{filename}.csv')
    plots(dst,paired,diagnostics,trajectory,component)
    lines = [f'# 41C {component} validation and results','',
        f'{len(results)} completed checkpoint cases and {len(frame)} fitted comparisons.',
        f'Candidate stability counts {frame.status.value_counts().to_dict()}.','']
    if component=='primary':
        lines += ['The checkpoint and unrestricted restricted fits reproduced the saved 41B coefficients, raw transition losses and spectral GC metrics.',
                  'Support, checkpoint self dynamics and nuisance variables were shared across the primary coefficient comparisons.','']
    lines += ['The tables below summarize all prespecified strengths. Each median is descriptive over the indicated group.','',
        '| Tier | Method | GC-AUPRC | GC-NRMSE | Relative A error | Δ GC-AUPRC from matched reference |',
        '|---|---|---:|---:|---:|---:|']
    for (kind,method),section in paired.groupby(['kind','method']):
        vals = section[['GC_AUPRC','GC_NRMSE','RelErr_A','delta_GC_AUPRC']].median()
        lines.append(f'| {kind} | {method} | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
    (dst/'validation_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def plots(dst,frame,diagnostics,trajectory,component):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = dst/'figures'
    out.mkdir(exist_ok=True)
    fields = ['GC_AUPRC','GC_NRMSE','RelErr_A']
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout='constrained',squeeze=False)
    for (kind,part),panels in zip(frame.groupby('kind'),axes):
        for field,ax in zip(fields,panels):
            if component=='nuisance':
                for j,(label,group) in enumerate(part.groupby('nuisance')):
                    ax.scatter([j]*len(group),group[field],s=8,alpha=.35)
                ax.set_xticks(range(part.nuisance.nunique()),sorted(part.nuisance.unique()),rotation=30,ha='right')
            else:
                sub = part[(part.budget_mode=='oracle-cardinality')&(part.alpha>0)]
                for (support,method),group in sub.groupby(['support_method','method']):
                    values = group.groupby('alpha')[field].median()
                    ax.plot(values.index,values,marker='.',label=f'{support} {method}',alpha=.8)
                ax.set_xscale('log')
                ax.set_xlabel('Curvature multiplier α')
            ax.set_title(kind)
            ax.set_ylabel(field)
        if panels[0].get_legend_handles_labels()[0]:
            panels[0].legend(fontsize=6)
    fig.savefig(out/'recovery.png',dpi=160,facecolor='white')
    plt.close(fig)
    if 'attenuation' in diagnostics:
        fig,axes = plt.subplots(1,3,figsize=(12,4),layout='constrained')
        for band,group in diagnostics.dropna(subset=['attenuation']).groupby('band'):
            values = group.groupby('alpha').attenuation.median()
            axes[0].plot(values.index,values,marker='o',label=f'Curvature band {band:.0f}')
        axes[0].set(xscale='log',xlabel='α',ylabel='Median attenuation')
        axes[0].legend(fontsize=8)
        for j,field in enumerate(('false_SSE','inactive_A_RMSE'),start=1):
            subset = frame[(frame.budget_mode=='oracle-cardinality')&frame.method.isin(['PRUNE','FULL-REFIT','ANCHORED-REFIT'])]
            for (kind,method),group in subset.groupby(['kind','method']):
                axes[j].scatter([method]*len(group),group[field],s=11,alpha=.35,label=kind)
            axes[j].tick_params(axis='x',labelrotation=25)
            axes[j].set_ylabel(field)
        fig.savefig(out/'attenuation_and_error.png',dpi=160,facecolor='white')
        plt.close(fig)
    if len(trajectory):
        fig,axes = plt.subplots(1,3,figsize=(12,4),layout='constrained')
        for field,ax in zip(('score_AUPRC','score_AUROC','GC_AUPRC'),axes):
            for (mode,rho),group in trajectory.groupby(['screening','rho']):
                v = group.groupby('sweep')[field].median()
                ax.plot(v.index,v,marker='o',label=f'{mode} ρ={rho:g}')
            ax.set(xlabel='Outer sweep',ylabel=field)
        axes[0].legend(fontsize=7)
        fig.savefig(out/'posterior_maturation.png',dpi=160,facecolor='white')
        plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--through-stage',choices=('validation','pilot','confirmation'),default='confirmation')
    cli.add_argument('--component',choices=('all',*COMPONENTS),default='all')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--results-dir',type=Path,default=Path('results/experiment_41c_anchored_sparse_refinement'))
    args = cli.parse_args()
    root = args.results_dir.resolve()
    if any(root==p.resolve() or p.resolve() in root.parents for p in (previous.ROOT,study.SOURCE)):
        cli.error('Choose a results directory outside the historical archives.')
    parent = json.loads((previous.ROOT/'experiment_config.json').read_text())
    previous_b = json.loads((study.SOURCE/'experiment_manifest.json').read_text())
    da,db = map(previous.configuration_digest,(parent,previous_b))
    if previous_b['parent']!=da:
        raise ValueError('41A and 41B source configs disagree')
    for stage in ('pilot','confirmation'):
        if json.loads((study.SOURCE/stage/'_COMPLETED.json').read_text())['digest']!=db:
            raise ValueError(f'41B {stage} completion digest mismatch')
    code = {str(p):previous.file_hash(Path(p)) for p in ('src/stats/anchored41.py','src/stats/anchored41_study.py',
        'experiments/experiment_41c/__main__.py','src/stats/greedy41.py','src/stats/greedy41_study.py')}
    config = dict(parent_a=da,parent_b=db,budgets=previous_b['budgets'],
                  n_frequencies=previous_b['n_frequencies'],code=code)
    digest = previous.configuration_digest(config)
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest = root/'experiment_manifest.json'
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())!=config:
                cli.error('Resume requires --resume and the matching frozen 41C configuration.')
        else:
            atomic_json(config,manifest)
        workers = min(max(args.workers,1),psutil.cpu_count(logical=False) or 1,
                      max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.25)))
        selected = COMPONENTS if args.component=='all' else (args.component,)
        stages = {'validation':(), 'pilot':('pilot',), 'confirmation':('pilot','confirmation')}[args.through_stage]
        try:
            atomic_json(dict(checks=validate(),digest=digest),root/'validation.json')
            for component in selected:
                for stage in stages:
                    status = root/stage/component/'_COMPLETED.json'
                    if status.exists():
                        if json.loads(status.read_text())['digest']!=digest:
                            raise ValueError(f'Completion digest mismatch for {component} {stage}')
                        continue
                    atomic_json(dict(status='RUNNING',stage=stage,component=component,digest=digest),root/'terminal_status.json')
                    phase(root,digest,config,parent,stage,component,min(workers,2) if component=='maturation' else workers)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,components=selected,digest=digest),root/'terminal_status.json')
        except BaseException as error:
            atomic_json(dict(status='FAILED',error=repr(error),digest=digest),root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()

"""41H information-normalized Full-VB factorial comparison."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from multiprocessing import Manager
from pathlib import Path
from queue import Empty
import sys
from time import monotonic
from traceback import format_exc
import uuid

from src.stats import regularization41h as study
from src.ssm import variational41 as vb
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit
from experiments.experiment_41e.__main__ import plot
import numpy as np
import pandas as pd
import psutil

ROOT = Path('results/experiment_41h_information_normalized_regularization')
STAGES = ('validation','smoke','joint','factorial-k3','factorial-k6')
TABLES = ('recovery','trajectory','uncertainty','geometry','state','spectral','lag','predictive','runtime')
FILES = ('terminal_recovery','optimization_trajectories','posterior_uncertainty','information_geometry',
         'trial_state_diagnostics','spectral_error','lag_recovery','heldout_predictive_evaluation','runtime_convergence')
FIELDS = ('A_AUPRC','GC_AUPRC','GC_NRMSE','RelErr_A','active_A_RMSE','inactive_A_RMSE','self_RMSE','state_NRMSE',
          'trial_1_NRMSE','heldout_loglik_per_T','inactive_cross_energy_fraction','degradation_GC_AUPRC','iteration')
IDS = ['seed','rho','nuisance','K']


def cohorts(parent):
    return [i for phase in ('pilot','confirmation') for i in study.g.A.jobs(parent,phase) if i['kind']=='archived']


def validation(root,config,parent,workers):
    rows = []
    rng = np.random.default_rng(4108)
    a = rng.normal(size=(3,6))
    base = study.precision(a,1,'P1-FIXED',config)
    mask = np.tile(np.eye(3,dtype=bool),(1,2))
    z = [rng.normal(size=(18,6)) for _ in range(3)]
    response = [rng.normal(size=(18,3)) for _ in range(3)]
    gram = sum(x.T@x for x in z)
    cross = sum(y.T@x for x,y in zip(z,response))
    q = np.array([.4,.5,.7])
    def check(name,found,expected):
        np.testing.assert_allclose(found,expected,atol=1e-10,rtol=1e-10,err_msg=name)
        rows.append(dict(check=name,max_error=np.max(abs(np.asarray(found)-np.asarray(expected))),atol=1e-10,rtol=1e-10,status='PASS'))
    for method in study.METHODS:
        check(f'{method} K=1 prior equivalence',study.precision(a,1,method,config),base)
        prior = study.precision(a,3,method,config)
        self_scale = 3 if method in ('P3-SELF','P2-JOINT') else 1
        cross_scale = 3 if method in ('P4-CROSS','P2-JOINT') else 1
        check(f'{method} independent scaling',prior,base*np.where(mask,self_scale,cross_scale))
        mu,cov,_ = vb.coefficient(gram,cross,q,prior)
        check(f'{method} pooled likelihood and precisely one prior',gram,np.vstack(z).T@np.vstack(z))
        for j in range(len(q)):
            raw = gram/q[j]+np.diag(prior[j])
            check(f'{method} row {j} mean',mu[j],np.linalg.solve(raw,cross[j]/q[j]))
            check(f'{method} row {j} covariance',cov[j],np.linalg.solve(raw,np.eye(len(gram))))
            check(f'{method} row {j} symmetry',cov[j],cov[j].T)
            np.linalg.cholesky(cov[j])
        delta = vb.correction(cov,q)
        y,phi = rng.normal(size=(14,4)),rng.normal(size=(14,4))
        b,C,R = rng.normal(size=(3,4)),rng.normal(size=(4,3)),np.eye(4)
        latent = vb.smooth(y,phi,b,mu,q,C,R,delta=delta)
        v = np.diagonal(cov,axis1=1,axis2=2)
        check(f'{method} prior-dependent ELBO difference',
            vb.elbo(latent,mu,cov,b,q,prior)-vb.elbo(latent,mu,cov,b,q,base),
            .5*(np.log(prior/base).sum()-np.sum((prior-base)*(mu*mu+v))))
    all_items = cohorts(parent)
    item = all_items[0]
    source = study.bundle(config,item)
    assert len({entry['manifest']['y_sha256'] for entry in source['trials']})==7
    method0 = study.Fit(config,source,1,'true','P1-FIXED')
    initial = method0.initial()
    step = method0.step(initial,1)
    for method in study.METHODS[1:]:
        fit = study.Fit(config,source,1,'true',method)
        new = fit.step(initial,1)
        check(f'{method} K=1 posterior mean',new['a'],step['a'])
        check(f'{method} K=1 posterior covariance',new['cov'],step['cov'])
    for item in all_items:
        existing = study.bundle(config,item)
        assert existing['trials'][6]['manifest']['role']=='heldout'
        assert all(t['manifest']['role']=='training' for t in existing['trials'][:6])
        rows.append(dict(item,check='archived dataset and isolated holdout hashes',status='PASS'))
    tasks = [(config,item,K,method) for item in all_items if item['seed']==370121
             for K in (3,6) for method in ('P1-FIXED','P2-JOINT')]
    with ProcessPoolExecutor(max_workers=min(len(tasks),workers)) as pool:
        pending = [pool.submit(study.audit,*task) for task in tasks]
        for i,future in enumerate(pending,1):
            rows.extend(future.result())
            print(f'41H validation | archived replay {i}/{len(tasks)}',flush=True)
    atomic_csv(rows,root/'numerical_validation.csv')


def tasks_for(parent,stage,config):
    all_items = cohorts(parent)
    if stage=='smoke':
        return [(all_items[0],'true',3,method,2,True) for method in ('P3-SELF','P4-CROSS')]
    sizes = (3,6) if stage=='joint' else (3,) if stage=='factorial-k3' else (6,)
    methods = ('P1-FIXED','P2-JOINT') if stage=='joint' else ('P3-SELF','P4-CROSS')
    return [(item,nuisance,K,method,config['budget'],False) for item in all_items
            for nuisance in ('true','estimated') for K in sizes for method in methods]


def run(root,digest,config,parent,stage,workers):
    tasks = tasks_for(parent,stage,config)
    statuses,running,active = [],{},{}
    token = uuid.uuid4().hex
    started = monotonic()
    pending = iter(tasks)
    destination = root/stage
    with Manager() as manager, ProcessPoolExecutor(max_workers=min(workers,len(tasks))) as pool:
        queue = manager.Queue()
        def submit(task):
            if task is not None:
                running[pool.submit(study.execute,root,digest,config,task,queue,token)] = task
        for _ in range(workers):
            submit(next(pending,None))
        try:
            while running:
                while True:
                    try:
                        session,pid,key,progress = queue.get_nowait()
                    except Empty:
                        break
                    if session==token:
                        if key is None:
                            active.pop(pid,None)
                        else:
                            active[pid] = f'{key} {progress}'
                count = len(statuses)
                message = f"41H {stage} {count}/{len(tasks)} | active workers {len(active)}/{workers} | {monotonic()-started:.0f}s | "
                print('\r'+(message+', '.join(active.values()))[:155].ljust(155),end='',flush=True,file=sys.stderr)
                done,_ = wait(running,timeout=2,return_when=FIRST_COMPLETED)
                for future in done:
                    task = running.pop(future)
                    try:
                        status = future.result()
                    except Exception as error:
                        item,nuisance,K,method,_,_ = task
                        status = dict(item,nuisance=nuisance,K=K,method=method,status='FAILED',error=repr(error))
                    statuses.append(status)
                    atomic_csv(statuses,destination/'run_manifest.csv')
                    submit(next(pending,None))
        finally:
            print(f'\r41H {stage} {len(statuses)}/{len(tasks)} | active workers 0/{workers}'.ljust(155),file=sys.stderr)
    results = []
    for item,nuisance,K,method,budget,smoke in tasks:
        saved = unit(root,digest,study.tag(item,nuisance,K,method)+('_smoke' if smoke else '_DONE'))
        if saved is not None:
            results.append(saved)
    if results:
        export(destination,results)
    failures = sum(s['status']=='FAILED' for s in statuses)
    if failures:
        raise RuntimeError(f'{stage}: {failures} failed cases. Individual failures are in run_manifest.csv.')


def export(out,results):
    for key,filename in zip(TABLES,FILES):
        table = pd.DataFrame([row for case in results for row in case[key]])
        atomic_csv(table,out/f'{filename}.csv')
        if key=='trajectory':
            atomic_csv(table[table.GC_AUPRC.notna()],out/'checkpoint_recovery.csv')
    rows = pd.DataFrame([row for case in results for row in case['recovery']])
    curves = pd.DataFrame([row for case in results for row in case['trajectory']])
    uncertainty = pd.DataFrame([row for case in results for row in case['uncertainty']])
    geometry = pd.DataFrame([row for case in results for row in case['geometry']])
    plot(out,'recovery',rows,'method',['GC_AUPRC','A_AUPRC','RelErr_A','GC_NRMSE'],'K')
    plot(out,'coefficient_RMSE',rows,'method',['active_A_RMSE','inactive_A_RMSE','self_RMSE'],'K')
    plot(out,'optimization',curves,'method',['GC_AUPRC','A_AUPRC','RelErr_A','heldout_loglik_per_T'],'iteration')
    plot(out,'convergence',curves,'method',['elbo_change_per_T','mean_change','covariance_change','state_change'],'iteration')
    plot(out,'calibration',uncertainty,'method',['coverage','mean_width'],'nominal')
    plot(out,'likelihood_vs_posterior_precision',geometry,'method',
         ['likelihood_eigenvalue','regularized_precision_eigenvalue','prior_share','projected_error_squared'],'direction')


def combine(root,digest,config,parent):
    phases = ('joint','factorial-k3','factorial-k6')
    frames = [pd.read_csv(root/stage/'terminal_recovery.csv') for stage in phases if (root/stage/'terminal_recovery.csv').exists()]
    if not frames:
        return
    all_rows = pd.concat(frames,ignore_index=True)
    baseline = all_rows[all_rows.method=='P1-FIXED']
    comparisons = all_rows.merge(baseline[IDS+list(FIELDS)+['termination']],on=IDS,validate='many_to_one',suffixes=('','_P1'))
    for field in FIELDS:
        comparisons['delta_'+field] = comparisons[field]-comparisons[field+'_P1']
    atomic_csv(comparisons,root/'paired_recovery_comparison.csv')
    effects = []
    for key,group in all_rows.groupby(IDS):
        methods = group.set_index('method')
        if set(methods.index)!=set(study.METHODS):
            continue
        p1,p3,p4,p2 = (methods.loc[m] for m in study.METHODS)
        for field in FIELDS:
            values = {name:value for name,value in [('self',.5*((p3[field]-p1[field])+(p2[field]-p4[field]))),
                ('cross',.5*((p4[field]-p1[field])+(p2[field]-p3[field]))),
                ('interaction',p2[field]-p3[field]-p4[field]+p1[field])]}
            positive = field in ('A_AUPRC','GC_AUPRC','heldout_loglik_per_T')
            for effect,value in values.items():
                effects.append(dict(zip(IDS,key),metric=field,effect=effect,absolute=value,
                    percent_of_abs_P1=100*value/abs(p1[field]) if p1[field] else np.nan,
                    improvement_direction='higher' if positive else 'lower',improvement_signed=value if positive else -value,
                    all_converged=(methods.termination=='CONVERGED').all()))
    effect = pd.DataFrame(effects)
    atomic_csv(effect,root/'factorial_effects.csv')
    if effects:
        grouped = effect.groupby(['K','rho','nuisance','metric','effect','all_converged'])
        summary = grouped.agg(median_effect=('absolute','median'),minimum_effect=('absolute','min'),
            maximum_effect=('absolute','max'),independent_cases=('seed','nunique'),
            improved=('improvement_signed',lambda v:int((v>0).sum()))).reset_index()
        atomic_csv(summary,root/'factorial_effect_summary.csv')
        plot(root,'GC_AUPRC_factorial_effects',effect.query("metric=='GC_AUPRC'"),'effect',['absolute','percent_of_abs_P1'],'K')
    archive_reference = []
    for item in cohorts(parent):
        for nuisance in ('true','estimated'):
            for k in (1,3,6):
                archive = unit(study.SOURCE,config['parent_g'],study.tag(item,nuisance,k,'P1-FIXED')+'_DONE')
                archive_reference.extend(r for r in archive['recovery'] if r['method']!='FULL-VB' or k==1)
    atomic_csv(archive_reference,root/'oracle_and_archived_reference.csv')
    scientific(root,comparisons,effect)
    representative(root,digest,cohorts(parent)[1])


def representative(root,digest,item):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summaries = []
    for method in study.METHODS:
        record = unit(root,digest,study.tag(item,'true',6,method)+'_DONE')
        if record:
            summaries.append((method,record['arrays']))
    if not summaries:
        return
    out = root/'figures'
    out.mkdir(exist_ok=True)
    reference = summaries[0][1]
    matrices = [('Truth',np.linalg.norm(reference['truth_A'],axis=0),np.trapezoid(reference['truth_GC'],axis=0))]
    matrices += [(label,np.linalg.norm(v['a'].reshape(len(v['a']),5,len(v['a'])),axis=1),
                  np.trapezoid(v['GC'],axis=0) if v['GC'] is not None else None) for label,v in summaries]
    fig,axes = plt.subplots(2,len(matrices),figsize=(3.2*len(matrices),6),layout='constrained',squeeze=False)
    for j,key in enumerate(('AR lag norm','Integrated GC')):
        maximum = max(np.nanmax(arr[j+1]) for arr in matrices if arr[j+1] is not None)
        for i,(name,A,G) in enumerate(matrices):
            arr = A if j==0 else G
            ax = axes[j,i]
            if arr is not None:
                im = ax.imshow(arr,vmin=0,vmax=maximum,cmap='viridis')
            ax.set(title=name,xlabel='Source',ylabel=f'Target · {key}')
        fig.colorbar(im,ax=axes[j],shrink=.7)
    fig.savefig(out/'representative_networks.png',dpi=160,facecolor='white')
    plt.close(fig)
    mask = reference['mask']
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for label,indices,ax in [('Active',np.argwhere(mask),axes[0]),
                            ('Inactive',np.argwhere(~(mask|np.eye(len(mask),dtype=bool))),axes[1])]:
        i,j = indices[0]
        w = np.linspace(0,.5,len(reference['truth_GC']))
        ax.plot(w,reference['truth_GC'][:,i,j],color='black',label='Truth')
        for method,array in summaries:
            if array['GC'] is not None:
                ax.plot(w,array['GC'][:,i,j],label=method)
        ax.set(title=f'{label} edge {j} → {i}',xlabel='Cycles per sample',ylabel='Spectral GC')
        ax.legend(fontsize=8)
    fig.savefig(out/'representative_GC_spectra.png',dpi=160,facecolor='white')
    plt.close(fig)


def scientific(root,paired,effects):
    p2 = paired[paired.method=='P2-JOINT']
    lines = ['# Experiment 41H scientific results','',
             'Methods share the 41G datasets, initial coefficient distribution and likelihood. Prior-dependent ELBO values are interpreted within each fit.', '',
             'The primary contrasts below compare P2 and P1 on matched datasets. The variance and coverage exports describe correlated coefficients.', '',
             '| Nuisance | K | Persistence | Both converged | Networks | Median Δ GC-AUPRC | Δ GC-NRMSE | Δ A error | Δ inactive RMSE | Δ held-out LL | Δ GC degradation |',
             '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    p2 = p2.assign(both_converged=(p2.termination=='CONVERGED')&(p2.termination_P1=='CONVERGED'))
    for key,rows in p2.groupby(['nuisance','K','rho','both_converged']):
        values = [rows['delta_'+x].median() for x in ('GC_AUPRC','GC_NRMSE','RelErr_A','inactive_A_RMSE',
                  'heldout_loglik_per_T','degradation_GC_AUPRC')]
        lines.append('| '+' | '.join(map(str,key))+f' | {rows.seed.nunique()} | '+' | '.join(f'{v:+.5f}' for v in values)+' |')
    lines += ['', 'Positive AUPRC and held-out likelihood changes favor P2. Negative error and degradation changes favor P2. Budget-limited estimates appear separately.', '']
    if len(effects):
        lines += ['## Factorial effects among converged fits','',
                  '| K | Nuisance | Persistence | Metric | Self | Cross | Interaction |',
                  '|---:|---|---:|---|---:|---:|---:|']
        selected = effects[effects.all_converged & effects.metric.isin(['GC_AUPRC','inactive_A_RMSE','self_RMSE','state_NRMSE'])]
        for key,group in selected.groupby(['K','nuisance','rho','metric']):
            med=group.groupby('effect').absolute.median()
            lines.append('| '+' | '.join(map(str,key))+' | '+' | '.join(f'{med[e]:+.5f}' for e in ('self','cross','interaction'))+' |')
    else:
        lines += ['Factorial comparisons remain pending.']
    (root/'scientific_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='factorial-k6')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    args = parser.parse_args()
    root = args.results_dir.resolve()
    if any(root==p.resolve() or p.resolve() in root.parents for p in (study.SOURCE,study.g.A.ROOT)):
        parser.error('Choose a results directory outside the historical archives.')
    root = study.g.A.native(root)
    old,parent = (json.loads((p/'experiment_config.json').read_text()) for p in (study.SOURCE,study.g.A.ROOT))
    digest_g,digest_a = map(study.g.A.configuration_digest,(old,parent))
    if old['parent_a']!=digest_a or json.loads((study.SOURCE/'controls'/'_COMPLETED.json').read_text())['digest']!=digest_g:
        raise ValueError('41G source lineage or completion does not match')
    if (old['self_prior_precision'],old['cross_prior_precision'],old['block'])!=(1.,100.,10):
        raise ValueError('41G prior or checkpoint convention differs')
    files = ('src/stats/regularization41h.py','experiments/experiment_41h/__main__.py',
             'src/stats/trials41g.py','src/ssm/variational41.py')
    config = dict(parent_g=digest_g,n_frequencies=old['n_frequencies'],self_prior_precision=1.,cross_prior_precision=100.,
        budget=1500,block=10,code={p:study.g.A.file_hash(Path(p)) for p in files})
    digest = study.g.A.configuration_digest(config)
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest = root/'experiment_config.json'
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())!=config:
                parser.error('Resume requires --resume and the same frozen 41H configuration.')
        else:
            atomic_json(config,manifest)
        workers = min(max(1,args.workers),psutil.cpu_count(logical=False) or 1,
                      max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.)))
        phases = STAGES[:STAGES.index(args.through_stage)+1]
        if args.through_stage!='smoke':
            phases = tuple(s for s in phases if s!='smoke')
        try:
            for stage in phases:
                marker = root/stage/'_COMPLETED.json'
                if marker.exists():
                    if json.loads(marker.read_text())['digest']!=digest:
                        raise ValueError(f'Stage digest mismatch for {stage}')
                    continue
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                start = monotonic()
                if stage=='validation':
                    validation(root,config,parent,workers)
                else:
                    run(root,digest,config,parent,stage,workers)
                atomic_json(dict(digest=digest,wall_seconds=monotonic()-start),marker)
            consolidate_stage = args.through_stage in ('joint','factorial-k3','factorial-k6')
            if consolidate_stage:
                combine(root,digest,config,parent)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
        except BaseException as error:
            atomic_json(dict(status='FAILED',stage=stage,error=repr(error),traceback=format_exc(),digest=digest),
                        root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()

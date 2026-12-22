"""Information accumulation with independent VARX trials and one shared A."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from multiprocessing import Manager
from pathlib import Path
from queue import Empty
import sys
from time import monotonic, perf_counter
from traceback import format_exc
import uuid

from src.stats import trials41g as study
from src.ssm import variational41 as vb
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import unit, atomic_csv, atomic_json
from experiments.experiment_41e.__main__ import plot
import numpy as np
import pandas as pd
import psutil

ROOT = Path('results/experiment_41g_information_accumulation')
STAGES = ('validation','smoke','reproduction','pilot','confirmation','estimated','controls')
OUTPUT = ('trajectory','recovery','calibration','geometry','direction','state','spectral','runtime','manifests')
NAMES = ('optimization_trajectories','coefficient_and_GC_recovery','posterior_uncertainty','regression_geometry','directional_errors',
         'trial_state_diagnostics','frequency_specific_GC_error','runtime_and_termination','trial_manifest')


def cohorts(parent):
    return [i for phase in ('pilot','confirmation') for i in study.A.jobs(parent,phase) if i['kind']=='archived']


def validate(root,digest,config,parent):
    tests = []
    def check(label,a,b,tol=1e-9,rtol=1e-8):
        np.testing.assert_allclose(a,b,atol=tol,rtol=rtol,err_msg=label)
        tests.append(dict(check=label,max_error=np.max(np.abs(np.asarray(a)-np.asarray(b))),atol=tol,rtol=rtol,status='PASS'))
    def require(label,passed):
        if not passed:
            raise AssertionError(label)
        tests.append(dict(check=label,max_error=0,atol=0,rtol=0,status='PASS'))
    rng = np.random.default_rng(4107)
    p,m,T = 2,2,15
    q = np.array([.4,.7])
    C,R = rng.normal(size=(4,m)),np.eye(4)*.25
    phi = [rng.normal(size=(T,4)) for _ in range(3)]
    y = [rng.normal(size=(T,4)) for _ in range(3)]
    b,a = rng.normal(0,.3,(m,4)),rng.normal(0,.05,(m,p*m))
    prior = study.previous.prior_study.prior_for(a,config)
    cov = np.stack([.01*np.eye(p*m)]*m)
    delta = vb.correction(cov,q)
    posts = [vb.smooth(obs,x,b,a,q,C,R,delta=delta) for obs,x in zip(y,phi)]
    joint = study.joint(posts)
    kl = .5*(np.sum(prior*(a*a+np.diagonal(cov,axis1=1,axis2=2)))-a.size-np.log(prior).sum()
             -sum(np.linalg.slogdet(v)[1] for v in cov))
    true_bound = sum(vb.elbo(post,a,cov,b,q,prior) for post in posts)+(len(posts)-1)*kl
    check('ELBO sum with one shared prior and entropy',vb.elbo(joint,a,cov,b,q,prior),true_bound)
    plain = sum(vb.smooth(obs,x,b,a,q,C,R)['log_partition'] for obs,x in zip(y,phi))
    trials = [dict(observed=dict(y=obs,C=C,R=R),phi=x) for obs,x in zip(y,phi)]
    check('Independent observed likelihood accumulation',sum(study.likelihood(trials,a,p,b,q)),plain,tol=1e-6)
    coefficient = vb.update(joint,b,q,prior)
    reordered = vb.update(study.joint(posts[::-1]),b,q,prior)
    check('Trial permutation invariance mean',coefficient[0],reordered[0])
    check('Trial permutation invariance covariance',coefficient[1],reordered[1])
    for index,trial in enumerate(trials):
        trial['data'] = {'x':rng.normal(size=(T,m))+index*8}
    Z = np.vstack([study.previous.prior_study.geom.design(t['data']['x'],t['phi'],p)[:,:p*m] for t in trials])
    r = np.vstack([t['data']['x'][p:]-t['phi'][p:]@b.T for t in trials])
    for multiplier in (1,3):
        mu,V,mom,count = study.known(trials,b,q,prior*multiplier,p,m)
        check(f'P{1 if multiplier==1 else 2} trial boundary count',count,3*(T-p),0,0)
        check(f'P{1 if multiplier==1 else 2} pooled Gram vs block-stacked design',mom[0][:p*m,:p*m],Z.T@Z)
        for j in range(m):
            P = Z.T@Z/q[j]+np.diag(prior[j]*multiplier)
            check(f'P{1 if multiplier==1 else 2} direct Gaussian row {j}',mu[j],np.linalg.solve(P,Z.T@r[:,j]/q[j]))
            check(f'P{1 if multiplier==1 else 2} covariance row {j}',V[j],np.linalg.solve(P,np.eye(p*m)))
            require(f'P{1 if multiplier==1 else 2} positive definite covariance row {j}',np.linalg.eigvalsh(V[j]).min()>0)
    a1,cov1,_,_ = study.known(trials[:1],b,q,prior,p,m)
    a3,cov3,_,_ = study.known(trials,b,q,prior,p,m)
    require('Oracle covariance nonincrease in PSD ordering',np.linalg.eigvalsh(cov1-cov3).min()>-1e-10)
    item = cohorts(parent)[0]
    bundle = study.data_bundle(root,digest,config,parent,item)
    check('Archived trial data shape and active edge count',bundle['truth']['mask'].sum(),19,0,0)
    hashes = [trial['manifest']['x_sha256'] for trial in bundle['trials']]
    require('Seven independent trajectories',len(set(hashes))==7)
    start = perf_counter()
    for condition in ('true','estimated'):
        data,obs,phi_archive,param,true_gc,base,initial_cov,prior,post,q_arch,b_arch = study.previous.load(config,parent,item,condition)
        fitted = study.state_list(bundle['trials'][:1],b_arch,base,q_arch,initial_cov,True)
        first_a,first_cov,_ = vb.update(study.joint(fitted),b_arch,q_arch,prior)
        prefix = f"{study.A.key(item)}_s10_FULL-VB_{condition}_i001"
        first = unit(study.previous.VROOT,config['parent_e'],prefix)
        check(f'K=1 {condition} first sweep A',first_a,first['a'],2e-9,2e-7)
        check(f'K=1 {condition} first sweep covariance',first_cov,first['cov'],2e-9,2e-7)
        check(f'K=1 {condition} first sweep ELBO',vb.elbo(study.joint(fitted),first_a,first_cov,b_arch,q_arch,prior),
              first['row']['ELBO_after_A'],2e-6,1e-8)
        a0,V0,_,_ = study.known(bundle['trials'][:1],b_arch,q_arch,prior,5,20)
        reference = unit(study.SOURCE,config['parent_f'],f'confirmed_{study.previous.name(item,condition)}')
        check(f'K=1 {condition} oracle A',a0,reference['models']['ORACLE-STATE']['a'],2e-9,2e-7)
        check(f'K=1 {condition} oracle covariance',V0,reference['models']['ORACLE-STATE']['cov'],2e-9,2e-7)
    profile = []
    for k in (1,3,6):
        started = perf_counter()
        post = study.state_list(bundle['trials'][:k],b_arch,base,q_arch,initial_cov,True)
        moments_started = perf_counter()
        new_a,_,_ = vb.update(study.joint(post),b_arch,q_arch,prior)
        gc_started = perf_counter()
        values,_ = study.diagnostics(new_a,q_arch,bundle,config)
        require(f'K={k} finite metrics and stable warm start',np.isfinite(values['RelErr_A']) and values['spectral_radius']<1.)
        profile.append(dict(K=k,state_update_seconds=moments_started-started,accumulation_seconds=gc_started-moments_started,
            GC_seconds=perf_counter()-gc_started,peak_rss=getattr(psutil.Process().memory_info(),'peak_wset',None)))
    atomic_csv(tests,root/'numerical_validation.csv')
    atomic_csv(profile,root/'computational_profile.csv')


def cases(parent,stage):
    all_items = cohorts(parent)
    pilot = [i for i in all_items if i['stage']=='pilot']
    confirm = [i for i in all_items if i['stage']=='confirmation']
    if stage=='smoke':
        return [(pilot[0],'true',3,False),(pilot[1],'true',3,True)]
    if stage=='reproduction':
        return [(item,nuisance,1,False) for item in all_items for nuisance in ('true','estimated')]
    if stage=='pilot':
        return [(item,'true',k,False) for item in pilot for k in (1,3,6)]
    if stage=='confirmation':
        return [(item,'true',k,False) for item in confirm for k in (1,3,6)]
    if stage=='estimated':
        return [(item,'estimated',k,False) for item in all_items for k in (1,3,6)]
    return [(item,'true',k,True) for item in pilot for k in (3,6)]


def key(task,budget):
    item,nuisance,k,control = task
    return f"{study.label(item)}_{nuisance}_K{k}_P{2 if control else 1}"+('_smoke' if budget<100 else '_DONE')


def stage_run(root,digest,config,parent,stage,workers):
    tasks = cases(parent,stage)
    budget = 2 if stage=='smoke' else config['budget']
    def budget_for(task):
        item,nuisance,k,control = task
        if stage=='pilot' and item['rho']==0. and nuisance=='true' and k==3 and not control:
            return 1000
        return budget
    unique = {study.label(task[0]):task[0] for task in tasks}
    for tag,item in unique.items():
        if unit(root,digest,tag+'_DATA') is None:
            print(f'41G {stage} | active workers 0/{workers} | generating {tag}',flush=True)
            study.data_bundle(root,digest,config,parent,item)
    running = {}
    pending = iter(tasks)
    complete = 0
    tick = monotonic()
    active = {}
    token = uuid.uuid4().hex
    with Manager() as manager, ProcessPoolExecutor(max_workers=min(workers,len(tasks))) as pool:
        queue = manager.Queue()
        def submit(task):
            if task is not None:
                running[pool.submit(study.execute,root,digest,config,parent,task,budget_for(task),queue,token)] = task
        for _ in range(workers):
            submit(next(pending,None))
        try:
            while running:
                while True:
                    try:
                        run,pid,work,sweep = queue.get_nowait()
                    except Empty:
                        break
                    if run!=token:
                        continue
                    if work is None:
                        active.pop(pid,None)
                    else:
                        active[pid]=(work,sweep)
                detail = ', '.join(f'{work} {sweep}' for work,sweep in active.values())
                text = f'41G {stage} {complete}/{len(tasks)} | active workers {len(active)}/{workers} | {monotonic()-tick:.0f}s | {detail}'
                print('\r'+text[:155].ljust(155),end='',file=sys.stderr,flush=True)
                ready,_ = wait(running,timeout=2,return_when=FIRST_COMPLETED)
                for job in ready:
                    job.result()
                    del running[job]
                    complete += 1
                    submit(next(pending,None))
            print(f'\r41G {stage} {complete}/{len(tasks)} | active workers 0/{workers}'.ljust(155),file=sys.stderr)
        finally:
            print(file=sys.stderr)
    records = [unit(root,digest,key(task,budget)) for task in tasks]
    export(root/stage,records)


def export(out,records):
    for key,out_name in zip(OUTPUT,NAMES):
        frame = pd.DataFrame([row for record in records for row in record[key]])
        if key=='manifests':
            frame = frame.drop_duplicates(subset=['seed','rho','trial'])
        atomic_csv(frame,out/f'{out_name}.csv')
    frame = pd.DataFrame([row for record in records for row in record['recovery']])
    primary = frame[frame['prior']=='P1'].copy()
    fields = [k for k in ('GC_AUPRC','GC_NRMSE','RelErr_A','active_A_RMSE','inactive_A_RMSE','trial_1_NRMSE',
                          'heldout_loglik_per_T','inactive_error_energy') if k in frame]
    summary = frame.groupby(['nuisance','prior','rho','K','method'],dropna=False)[fields].agg(
        ['median','mean','std','count',lambda s:s.quantile(.25),lambda s:s.quantile(.75)])
    summary.columns = [f'{key}_{ {"<lambda_0>":"q25","<lambda_1>":"q75"}.get(stat,stat) }' for key,stat in summary.columns]
    atomic_csv(summary.reset_index(),out/'summary_statistics.csv')
    if len(primary) and (primary.K==1).any():
        ids = ['seed','rho','nuisance','method']
        ref = primary[primary.K==1][ids+fields]
        paired = primary.merge(ref,on=ids,suffixes=('','_K1'),validate='many_to_one')
        for key in fields:
            paired['delta_'+key] = paired[key]-paired[key+'_K1']
        atomic_csv(paired,out/'paired_information_budget_comparisons.csv')
    uncertain = pd.DataFrame([row for record in records for row in record['calibration']])
    plot(out,'01_network_learning_curves',frame,'method',['A_AUPRC','GC_AUPRC','GC_NRMSE'],'K')
    plot(out,'02_A_learning_curves',frame,'method',['RelErr_A','active_A_RMSE','inactive_A_RMSE','inactive_error_energy'],'K')
    plot(out,'03_optimization',pd.DataFrame([r for item in records for r in item['trajectory']]),'K',
         ['ELBO_per_T','likelihood_per_T','GC_AUPRC','GC_NRMSE'],'iteration')
    plot(out,'04_posterior_uncertainty',uncertain[uncertain.nominal==.95],'method',['median_sd','variance_trace','coverage'],'K')
    plot(out,'07_regression_geometry',pd.DataFrame([r for item in records for r in item['geometry']]),'method',
         ['condition','effective_rank','absolute_min_information'],'K')
    plot(out,'09_original_trial_feedback',frame[frame.method=='FULL-VB'],'nuisance',['trial_1_NRMSE','state_NRMSE'],'K')
    plot(out,'11_heldout_prediction',frame,'method',['heldout_loglik_per_T','GC_AUPRC'],'K')
    report(out,frame)
    return frame


def report(out,frame,filename='scientific_report.md'):
    checks = frame[frame.method=='FULL-VB']
    lines = [f'# 41G {out.name} results','',
             f'The table covers {checks.seed.nunique()} network seeds. Each row comes from one seed and persistence condition.', '',
             'The practical reference is the archived single-trial 40H fit. The common-window oracle starts at t=p. Full-VB uses all transitions available under its initial-state law.',
             'The held-out likelihood uses one independent trial excluded from estimation. Budget limits are reported separately from convergence.','',
             '| Seed | Persistence | Nuisance | K | Prior | Termination | GC-AUPRC | GC-NRMSE | Δ GC-AUPRC | Δ inactive RMSE |',
             '|---|---:|---|---:|---|---|---:|---:|---:|---:|']
    for r in checks.itertuples():
        lines.append(f'| {r.seed} | {r.rho:g} | {r.nuisance} | {r.K} | {r.prior} | {r.termination} | '
                     f'{getattr(r,"GC_AUPRC",np.nan):.4f} | {getattr(r,"GC_NRMSE",np.nan):.4f} | '
                     f'{r.delta_GC_AUPRC:+.4f} | {r.delta_inactive_RMSE:+.4f} |')
    if checks.K.nunique()>1:
        p1 = checks[checks['prior']=='P1']
        ids = ['seed','rho','nuisance']
        points = p1.pivot(index=ids,columns='K',values='GC_AUPRC')
        if 1 in points and 6 in points:
            changes = (points[6]-points[1]).dropna()
            if len(changes):
                nrmse = p1.pivot(index=ids,columns='K',values='GC_NRMSE')
                error = p1.pivot(index=ids,columns='K',values='inactive_error_energy')
                nrmse_delta = (nrmse[6]/nrmse[1]-1).dropna()
                improved = (error[6]-error[1]).dropna()<0
                lines += ['',f'The paired median gain in final GC-AUPRC from K=1 to K=6 was {changes.median():+.4f}. '
                          f'{int((changes>=.05).sum())}/{len(changes)} paired conditions met the 0.05 ranking threshold. '
                          f'The median relative GC-NRMSE change was {nrmse_delta.median():+.1%}, with a 10% reduction '
                          f'in {int((nrmse_delta<=-.1).sum())}/{len(nrmse_delta)} conditions. '
                          f'Inactive error energy decreased in {int(improved.sum())}/{len(improved)} conditions.']
    (out/filename).write_text('\n'.join(lines)+'\n',encoding='utf8')


def consolidated(root):
    records = []
    for phase in ('pilot','confirmation','estimated','controls'):
        file = root/phase/'coefficient_and_GC_recovery.csv'
        if file.exists():
            records.append(pd.read_csv(file))
    if not records:
        return
    df = pd.concat(records,ignore_index=True)
    ids = ['seed','rho','K','method']
    fields = ['GC_AUPRC','GC_NRMSE','RelErr_A','inactive_error_energy','heldout_loglik_per_T']
    truth = df.query("nuisance=='true' and prior=='P1'")
    est = df.query("nuisance=='estimated' and prior=='P1'")
    control = df.query("nuisance=='true' and prior=='P2'")
    for subset,name in [(est,'estimated_minus_true_nuisance'),(control,'P2_minus_P1')]:
        if not subset.empty:
            comparison = subset.merge(truth[ids+fields],on=ids,validate='one_to_one',suffixes=('','_reference'))
            for col in fields:
                comparison['delta_'+col] = comparison[col]-comparison[col+'_reference']
            atomic_csv(comparison,root/f'{name}.csv')
            plot(root,name,comparison,'method',[f'delta_{col}' for col in fields[:3]],'K')
    calibration = pd.concat([pd.read_csv(root/p/'posterior_uncertainty.csv')
        for p in ('pilot','confirmation','estimated','controls') if (root/p/'posterior_uncertainty.csv').exists()])
    indexes = ['seed','rho','nuisance','method','edge_class','nominal']
    baseline = calibration.query("K==1 and prior=='P1'")[indexes+['variance_trace','median_sd']]
    merged = calibration.merge(baseline,on=indexes,suffixes=('','_K1'),validate='many_to_one')
    merged['variance_trace_ratio']=merged.variance_trace/merged.variance_trace_K1
    merged['median_sd_ratio']=merged.median_sd/merged.median_sd_K1
    merged['ideal_variance_ratio']=1/merged.K
    atomic_csv(merged,root/'uncertainty_contraction.csv')
    report(root,df)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--through-stage',choices=STAGES,default='controls')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--results-dir',type=Path,default=ROOT)
    args = cli.parse_args()
    archives = (study.A.ROOT,study.previous.VROOT,study.SOURCE)
    root = args.results_dir.resolve()
    if any(p.resolve()==root or p.resolve() in root.parents for p in archives):
        cli.error('Specify a new results directory outside the archives.')
    root = study.A.native(root)
    parent,e,f = (json.loads((p/'experiment_config.json').read_text()) for p in archives)
    da,de,df = map(study.A.configuration_digest,(parent,e,f))
    if f['parent_a']!=da or f['parent_e']!=de or json.loads((study.SOURCE/'estimated'/'_COMPLETED.json').read_text())['digest']!=df:
        raise ValueError('41F estimated-nuisance completion or archive lineage is inconsistent')
    files = ('src/stats/trials41g.py','experiments/experiment_41g/__main__.py','src/ssm/variational41.py','src/stats/joint41f_study.py')
    cfg = dict(parent_a=da,parent_b=f['parent_b'],parent_c=f['parent_c'],parent_e=de,parent_f=df,trial_seed=410700,
       n_frequencies=f['n_frequencies'],self_prior_precision=f['self_prior_precision'],cross_prior_precision=f['cross_prior_precision'],
       budget=500,block=10,code={p:study.A.file_hash(Path(p)) for p in files})
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest = root/'experiment_config.json'
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            launcher = 'experiments/experiment_41g/__main__.py'
            initial_smoke = '1a7d68cbb45baeb275995de7d0e4841a5b7a1b5bfacd1b71f66abe3a51be07c1'
            if saved['code'].get(launcher)==initial_smoke:
                # The initial launcher only completed validation and smoke.
                cfg['code'][launcher] = initial_smoke
            if not args.resume or saved!=cfg:
                cli.error('Resume requires --resume and the same saved configuration.')
        else:
            atomic_json(cfg,manifest)
        digest = study.A.configuration_digest(cfg)
        workers = min(max(1,args.workers),psutil.cpu_count(logical=False) or 1,
                      max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.)))
        stages = STAGES[:STAGES.index(args.through_stage)+1]
        if args.through_stage!='smoke':
            stages = tuple(s for s in stages if s!='smoke')
        try:
            for stage in stages:
                marker = root/stage/'_COMPLETED.json'
                if marker.exists():
                    if json.loads(marker.read_text())['digest']!=digest:
                        raise ValueError(f'Completion digest mismatch for {stage}')
                    continue
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                started = monotonic()
                if stage=='validation':
                    validate(root,digest,cfg,parent)
                else:
                    stage_run(root,digest,cfg,parent,stage,workers)
                atomic_json(dict(digest=digest,wall_seconds=monotonic()-started),marker)
            consolidated(root)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
        except BaseException as exc:
            atomic_json(dict(status='FAILED',stage=stage,digest=digest,error=repr(exc),traceback=format_exc()),root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()

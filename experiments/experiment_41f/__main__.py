"""Run the 20-source 41F convergence and joint-posterior experiment."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from pathlib import Path
import sys
from time import monotonic, perf_counter
from traceback import format_exc

from src.stats import joint41f_study as study, joint41f_report as analysis
from src.stats.variational41_checks import validate as validate_41e
from src.ssm import variational41 as vb
from src.ssm.joint41f import StateDraw
from src.ssm.variational41_reference import sample_rows
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import unit, atomic_csv, atomic_json
from experiments.experiment_41e.__main__ import plot
import numpy as np
import pandas as pd
import psutil

STAGES = ('validation','smoke','pilot','confirmation','estimated')
ROOT = Path('results/experiment_41f_joint_bayesian_identifiability')


def dispatch_jobs(function,args,workers,label):
    started = monotonic()
    output = [None]*len(args)
    with ProcessPoolExecutor(max_workers=min(len(args),workers)) as pool:
        active = {pool.submit(function,*task):i for i,task in enumerate(args)}
        try:
            while active:
                line = f'{label} {len(args)-len(active)}/{len(args)} | {monotonic()-started:.0f}s'
                print('\r'+line.ljust(100),file=sys.stderr,end='',flush=True)
                done,_ = wait(active,timeout=2,return_when=FIRST_COMPLETED)
                for future in done:
                    output[active.pop(future)] = future.result()
            print(f'\r{label} {len(args)}/{len(args)}'.ljust(100),file=sys.stderr,end='',flush=True)
        finally:
            print(file=sys.stderr)
    return output


def cohort(parent,stage):
    histories = ('pilot','confirmation') if stage=='estimated' else ('pilot',) if stage in ('pilot','smoke') else ('confirmation',)
    return [j for history in histories for j in study.A.jobs(parent,history) if j['kind']=='archived']


def validate(parent,config):
    rows = validate_41e()
    rng = np.random.default_rng(4160)
    for p in (1,2,5):
        T,m = 14,2
        phi = rng.normal(size=(T,4))
        theta = rng.normal(size=(m,4))
        y,C = rng.normal(size=(T,3)),rng.normal(size=(3,m))
        q,R = np.array([.4,.7]),np.eye(3)*.35
        a = rng.normal(0,.04,size=(m,m*p))
        sampler = StateDraw(y,phi@theta.T,C,q,R,p)
        factor,center = sampler.factor(a)
        expected = vb.smooth(y,phi,theta,a,q,C,R)
        mean_error = np.max(abs(center.reshape(-1,m)[p-1:]-expected['mean']))
        assert mean_error<1e-9
        from scipy.linalg import cho_solve_banded
        full_cov = cho_solve_banded((factor,True),np.eye(len(center)))
        var_error = np.max(abs(full_cov.diagonal().reshape(-1,m)[p-1:]-expected['var']))
        assert var_error<1e-9
        i = np.arange((p-1)*m,len(center))
        for t in range(1,T):
            index = i[t*m:(t+1)*m]
            prev = index[0]-m-np.arange(p)*m
            previous = (prev[:,None]+np.arange(m)).ravel()
            np.testing.assert_allclose(full_cov[np.ix_(index,previous)],expected['lag'][t],atol=1e-9)
        samples = np.stack([sampler.draw(a,rng)[p-1:] for _ in range(1000)])
        mc = np.max(abs(samples.mean(axis=0)-expected['mean'])/np.sqrt(expected['var']))
        assert mc<.14
        rows += [dict(p=p,check=label,error=value,tolerance=tol,status='PASS')
                 for label,value,tol in [('banded mean vs RTS',mean_error,1e-9),('banded variance vs RTS',var_error,1e-9),
                                         ('banded trajectory Monte Carlo mean',mc,.14)]]
    q = np.eye(2)
    a = np.zeros((5,2,2))
    a[0,0,1]=.4
    gx = study.A.spectra(dict(A=a,Q=q),config)
    assert gx[:,0,1].min()>0 and np.max(gx[:,1,0])<1e-12
    rows.append(dict(p=5,check='production GC direction and frequency count',error=abs(len(gx)-config['n_frequencies']),
                     tolerance=0,status='PASS'))
    return rows


def profile(parent,config):
    item = cohort(parent,'pilot')[0]
    data,obs,phi,param,gc,a,cov,prior,post,q,b = study.load(config,parent,item,'true')
    p,m,_ = data['A'].shape
    sampler = StateDraw(obs['y'],phi@b.T,obs['C'],q,obs['R'],p)
    sampler.factor(a)
    start = perf_counter()
    rng = np.random.default_rng(4106)
    for _ in range(5):
        path = sampler.draw(a,rng)
    elapsed = (perf_counter()-start)/5
    z,x = sampler.transitions(path)
    start = perf_counter()
    sample_rows(z.T@z,(x-phi[1:]@b.T).T@z,q,prior,rng.normal(size=a.shape))
    row_seconds = perf_counter()-start
    out = [dict(operation='banded trajectory draw',seconds=elapsed),
           dict(operation='Gaussian coefficient sample',seconds=row_seconds)]
    for method in study.METHODS:
        start = perf_counter()
        smooth,_ = study.prior_study.state(obs,phi,b,a,q,cov,method)
        vb.update(smooth,b,q,prior)
        out.append(dict(operation=method+' one sweep',seconds=perf_counter()-start))
    return out


def aggregate_case(root,digest,config,parent,item,nuisance,chains,qualification,diagnostics,smoke):
    data,obs,phi,param,gc,_,_,prior,_,q,b = study.load(config,parent,item,nuisance)
    meta = study.identity(item,nuisance)
    models = {}
    rows,terminations,initializations = [],[],[]
    for method in study.METHODS:
        tag = '_smoke' if smoke else ''
        saved = unit(root,digest,f"end_{study.name(item,nuisance)}_{method}_archive{tag}")
        s = saved['post']['window']
        n = s['N_eff']
        products = (s['S_XX']/n,s['S_Xx'].T/n,(s['S_Xx'].T-b@s['S_XU'].T)/n,s['S_xx']/n)
        models[method] = dict(a=saved['a'],cov=saved['cov'],moments=products,
            posterior_state_mean=saved['post']['mean'],posterior_state_variance=saved['post']['var'],
            state_NRMSE=np.linalg.norm(saved['post']['mean']-data['x'])/np.linalg.norm(data['x']-data['x'].mean(axis=0)))
        rows.extend(saved['rows'])
        terminal = dict(saved['rows'][-1],termination=saved['termination'],peak_rss=saved['peak_rss'])
        terminal['best_GC_checkpoint_diagnostic'] = max(saved['rows'],key=lambda row:row.get('GC_AUPRC',-np.inf))['iteration']
        terminations.append(terminal)
        alt = unit(root,digest,f"end_{study.name(item,nuisance)}_{method}_half")
        if alt is not None:
            rows.extend(alt['rows'])
            terminations.append(dict(alt['rows'][-1],termination=alt['termination'],peak_rss=alt['peak_rss']))
    aa,cc,moments = analysis.oracle(data,phi,b,q,prior)
    models['ORACLE-STATE'] = dict(a=aa,cov=cc,moments=moments,state_NRMSE=0.,
                                 posterior_state_mean=data['x'],posterior_state_variance=np.zeros_like(data['x']))
    flat = np.concatenate([c['draws'] for c in chains])
    diag = np.concatenate([c['diagnostics'] for c in chains])
    sums = tuple(sum(c['sums'][i] for c in chains)/len(flat) for i in range(8))
    a = flat.mean(axis=0)
    cov = np.stack([np.cov(flat[:,i],rowvar=False) for i in range(len(q))])
    xmean,x2 = sums[6:8]
    models['GIBBS'] = dict(a=a,cov=cov,moments=sums[:4],AZZ=sums[4],Ar=sums[5],draws=flat,diagnostics=diag,
        reference_status=qualification['status'],posterior_state_mean=xmean,posterior_state_variance=x2-xmean*xmean,
        state_NRMSE=np.linalg.norm(xmean-data['x'])/np.linalg.norm(data['x']-data['x'].mean(axis=0)))
    out = analysis.run_metrics(meta,data,phi,q,b,gc,models,config)
    for label,model in models.items():
        xmean,xvar = model['posterior_state_mean'],model['posterior_state_variance']
        out['posterior_moments'].append(dict(meta,method=label,comparison='latent',
            state_mean_Gibbs_error=study.relative(xmean,models['GIBBS']['posterior_state_mean']),
            state_variance_Gibbs_error=study.relative(xvar,models['GIBBS']['posterior_state_variance'])))
    trace = []
    for chain,c in enumerate(chains):
        timing = {key:c[key] for key in ('wall','state_seconds','coefficient_seconds')}
        initializations.append(dict(meta,chain=chain,initialization=c['initialization'],initial_radius=c['initial_radius'],**timing))
        index = np.linspace(0,len(c['diagnostics'])-1,min(300,len(c['diagnostics'])),dtype=int)
        d = c['diagnostics']
        for j in index:
            trace.append(dict(meta,chain=chain,retained=j+1,radius=d[j,0],
                running_radius=d[:j+1,0].mean(),lag_moment_norm=d[j,5],
                running_lag_moment_norm=d[:j+1,5].mean(),representative_GC=d[j,7]))
    out.update(trajectories=rows,termination=terminations,qualification=[qualification],diagnostics=diagnostics,
               runtime=initializations,trace=trace)
    out['nuisance_manifest'] = [dict(meta,B_relative_error=study.relative(b,data['Theta_true'].reshape(len(q),-1)),
        Q_relative_error=study.relative(np.diag(q),data['Q']),R_relative_error=study.relative(obs['R'],data['R']),
        source='generative truth' if nuisance=='true' else '41E archived sweep 10')]
    out['models'] = {name:{k:v for k,v in model.items() if k not in ('draws','diagnostics')} for name,model in models.items()}
    return out


def execute(root,digest,config,parent,stage,workers):
    nuisance = 'estimated' if stage=='estimated' else 'true'
    smoke = stage=='smoke'
    items = cohort(parent,stage)
    if smoke:
        items = items[:1]
    vb_tasks = [(root,digest,config,parent,item,nuisance,m,False,11 if smoke else None)
                for item in items for m in study.METHODS]
    if stage=='pilot':
        vb_tasks += [(root,digest,config,parent,items[0],nuisance,m,True,None) for m in study.METHODS]
    dispatch_jobs(study.fit_vb,vb_tasks,workers,f'41F {stage} VB')
    results = []
    for item in items:
        def calculate():
            burn = 4 if smoke else config['gibbs_burn']
            # Keep smoke chains apart from scientific sample checkpoints.
            storage = root/'smoke' if smoke else root
            retained = 12 if smoke else config['gibbs_retained']
            _,trial,_,_ = study.prior_study.history.previous.sources(config,parent,item,10)
            meta = study.identity(item,nuisance)
            while True:
                args = [(storage,digest,config,parent,item,nuisance,i,burn+retained,burn) for i in range(4)]
                runs = dispatch_jobs(study.gibbs,args,workers,f"41F Gibbs {item['seed']} rho={item['rho']:g} retained {retained}")
                qual,d = analysis.qualification(runs,trial['data'],meta,config)
                if smoke:
                    qual['status']='SMOKE_ONLY'
                if smoke or qual['status']=='QUALIFIED' or retained>=config['gibbs_max_retained']:
                    break
                retained += config['gibbs_extension']
            effective = dict(config,spectral_samples=min(config['spectral_samples'],4*retained))
            return aggregate_case(root,digest,effective,parent,item,nuisance,runs,qual,d,smoke)
        key = f"{'smoke' if smoke else 'confirmed'}_{study.name(item,nuisance)}"
        results.append(unit(root,digest,key,calculate))
    export(root/stage,results)
    if stage=='estimated':
        estimated = pd.read_csv(root/stage/'coefficient_recovery.csv')
        truth = pd.concat([pd.read_csv(root/old/'coefficient_recovery.csv') for old in ('pilot','confirmation')])
        keys = ['seed','rho','method']
        fields = [k for k in ('GC_AUPRC','GC_NRMSE','RelErr_A','inactive_energy','reference_status') if k in truth and k in estimated]
        comparison = estimated.merge(truth[keys+fields],on=keys,validate='one_to_one',suffixes=('','_true_nuisance'))
        for field in fields:
            if field!='reference_status':
                comparison['delta_'+field] = comparison[field]-comparison[field+'_true_nuisance']
        atomic_csv(comparison,root/stage/'estimated_minus_true_nuisance.csv')
        plot(root/stage,'10_nuisance_effect',comparison,'method',['delta_GC_AUPRC','delta_GC_NRMSE','delta_RelErr_A'])


def export(path,results):
    tables = {k:pd.DataFrame([v for result in results for v in result[k]]) for k in (
        'trajectories','termination','qualification','diagnostics','runtime','trace','recovery','calibration','GC',
        'GC_curves','posterior_moments','edge_scores','fidelity','factorization','nuisance_manifest')}
    names = ('vb_optimization_trajectories','vb_convergence','gibbs_qualification','gibbs_diagnostics','runtime_summary',
             'gibbs_chain_trace','coefficient_recovery','posterior_calibration','spectral_GC_recovery','GC_posterior_curves',
             'posterior_moment_summary','edge_discrimination','posterior_fidelity','posterior_dependence','nuisance_manifest')
    for filename,frame in zip(names,tables.values()):
        atomic_csv(frame,path/f'{filename}.csv')
    reco = tables['recovery']
    fields = ['GC_AUPRC','GC_NRMSE','RelErr_A','active_A_RMSE','inactive_A_RMSE','inactive_energy']
    base = reco[reco.method=='FULL-VB'].set_index(['seed','rho','nuisance'])
    paired = reco.copy()
    for key in fields:
        if key in reco:
            paired[f'delta_{key}'] = paired[key]-pd.MultiIndex.from_frame(paired[['seed','rho','nuisance']]).map(base[key])
    atomic_csv(paired,path/'paired_method_comparisons.csv')
    table = paired.groupby(['rho','nuisance','method','reference_status'],dropna=False)[[k for k in paired if k.startswith('delta_')]]
    summary = table.agg(['mean','median','std','count',lambda s:(s.dropna()>0).mean(),lambda s:(s.dropna()<0).mean()])
    summary.columns = [f"{k}_{ {'<lambda_0>':'positive_fraction','<lambda_1>':'negative_fraction'}.get(stat,stat) }" for k,stat in summary.columns]
    atomic_csv(summary.reset_index(),path/'summary_statistics.csv')
    for filename,frame,key,fields,axis in [
        ('01_VB_trajectories',tables['trajectories'],'method',['ELBO','observed_likelihood','cross_relative_error','GC_AUPRC','GC_NRMSE'],'iteration'),
        ('02_Gibbs_convergence',tables['diagnostics'],'category',['rhat','bulk','tail','MCSE_over_SD'],None),
        ('02_Gibbs_trace',tables['trace'],'chain',['radius','running_lag_moment_norm'],'retained'),
        ('03_posterior_fidelity',tables['fidelity'],'method',['mean_standardized_RMSE','variance_ratio','covariance_error'],None),
        ('04_A_recovery',reco,'method',['RelErr_A','active_A_RMSE','inactive_A_RMSE','inactive_energy'],None),
        ('05_calibration',tables['calibration'],'method',['coverage','mean_width'],'nominal'),
        ('06_GC_recovery',tables['GC'].query("summary=='GC_OF_MEAN'"),'method',['GC_AUPRC','GC_AUROC','GC_NRMSE'],None),
        ('07_GC_averaging',tables['GC'],'summary',['GC_AUPRC','false_positive_GC_energy'],None),
        ('08_posterior_moments',tables['posterior_moments'],'method',['Szz_error','Szr_error','condition'],None),
        ('09_posterior_dependence',tables['factorization'],'group',['AZZ_relative_gap','max_A_lag_summary_correlation'],None),
    ]:
        plot(path,filename,frame,key,fields,axis)
    report(path,tables,paired)
    return tables


def report(path,tables,paired):
    rows = ['# Experiment 41F results', '',
            f"{paired.seed.nunique()} independent network seeds and {paired[['seed','rho']].drop_duplicates().shape[0]} dataset conditions.", '',
            'The comparison uses the same A prior and fixed nuisance parameters within each dataset. The oracle-state comparison uses the observed latent window with all five lags available.', '',
            '## Termination and reference qualification','',
            '| Seed | Persistence | Nuisance | Gibbs status | Retained per chain | Edge groups passing |',
            '|---|---:|---|---|---:|---:|']
    for r in tables['qualification'].itertuples():
        rows.append(f'| {r.seed} | {r.rho:g} | {r.nuisance} | {r.status} | {r.retained_per_chain} | {r.group_pass_fraction:.3f} |')
    limited = (tables['termination'].termination=='BUDGET_LIMIT').sum()
    rows += ['',f'{limited} VB fits reached their sweep budget before satisfying the convergence rule.', '',
             '## Paired posterior-mean recovery','',
             '| Seed | Persistence | Method | Reference status | Δ GC-AUPRC vs Full-VB | Δ GC-NRMSE | Δ relative A error |',
             '|---|---:|---|---|---:|---:|---:|']
    for r in paired.itertuples():
        rows.append(f'| {r.seed} | {r.rho:g} | {r.method} | {r.reference_status} | {getattr(r,"delta_GC_AUPRC",np.nan):+.5f} | '
                    f'{getattr(r,"delta_GC_NRMSE",np.nan):+.5f} | {r.delta_RelErr_A:+.5f} |')
    rows += ['', 'Gibbs recovery and fidelity comparisons are inconclusive for nonqualified cases. The separate sample spectrum table records stable draw counts and labels conditional spectral expectations.',
             'Inspect the early and terminal VB trajectories, oracle-state gaps, and posterior expected GC tables before interpreting a potential benefit of joint inference.']
    (path/'scientific_report.md').write_text('\n'.join(rows)+'\n',encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='estimated')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--results-dir',type=Path,default=ROOT)
    args = parser.parse_args()
    root = args.results_dir.resolve()
    archives = (study.A.ROOT,study.prior_study.history.previous.SOURCE,study.prior_study.history.SOURCE,study.VROOT)
    if any(root==p.resolve() or p.resolve() in root.parents for p in archives):
        parser.error('Choose a results directory outside the source archives.')
    root = study.A.native(root)
    manifests = ('experiment_config.json','experiment_manifest.json','experiment_manifest.json','experiment_config.json')
    parent,b,c,e = (json.loads((p/n).read_text()) for p,n in zip(archives,manifests))
    da,db,dc,de = map(study.A.configuration_digest,(parent,b,c,e))
    prior = {k:e[k] for k in ('self_prior_precision','cross_prior_precision')}
    if prior!={'self_prior_precision':1.,'cross_prior_precision':100.} or any(e[k]!=v for k,v in zip(
        ('parent_a','parent_b','parent_c'),(da,db,dc))):
        raise ValueError('41E archive parent or Gaussian prior mismatch')
    completion = json.loads((study.VROOT/'confirmation'/'_COMPLETED.json').read_text())
    if completion['digest']!=de:
        raise ValueError('41E confirmation digest mismatch')
    files = ['src/ssm/joint41f.py','src/stats/joint41f_study.py','src/stats/joint41f_report.py',
        'experiments/experiment_41f/__main__.py','src/ssm/variational41.py','src/ssm/variational41_reference.py']
    config = dict(parent_a=da,parent_b=db,parent_c=dc,parent_e=de,n_frequencies=e['n_frequencies'],**prior,
        vb_max=500,vb_extension=1000,vb_block=10,gibbs_burn=1000,gibbs_retained=2000,gibbs_chunk=100,
        gibbs_extension=1000,gibbs_max_retained=5000,spectral_samples=160,group_effect=.1,GC_effect=.01,
        code={p:study.A.file_hash(Path(p)) for p in files})
    digest = study.A.configuration_digest(config)
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        manifest = root/'experiment_config.json'
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text())!=config:
                parser.error('Resume requires --resume and matching frozen configuration.')
        else:
            atomic_json(config,manifest)
        workers = min(max(1,args.workers),psutil.cpu_count(logical=False) or 1,
                      max(1,int((psutil.virtual_memory().available/2**30-1.5)//1.)))
        stages = STAGES[:STAGES.index(args.through_stage)+1]
        if args.through_stage not in ('validation','smoke'):
            stages = tuple(stage for stage in stages if stage!='smoke')
        try:
            for stage in stages:
                dest = root/stage/'_COMPLETED.json'
                if dest.exists():
                    if json.loads(dest.read_text())['digest']!=digest:
                        raise ValueError(f'Stage digest mismatch: {stage}')
                    continue
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                began = monotonic()
                if stage=='validation':
                    atomic_csv(validate(parent,config),root/'numerical_validation.csv')
                    atomic_csv(profile(parent,config),root/'computational_profile.csv')
                else:
                    execute(root,digest,config,parent,stage,workers)
                atomic_json(dict(digest=digest,elapsed_seconds=monotonic()-began),dest)
            atomic_json(dict(status='COMPLETED',stage=args.through_stage,digest=digest),root/'terminal_status.json')
        except BaseException as error:
            atomic_json(dict(status='FAILED',stage=stage,error=repr(error),traceback=format_exc(),digest=digest),root/'terminal_status.json')
            raise


if __name__=='__main__':
    main()

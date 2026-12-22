"""Preflight replay, optional proximal qualification and scale engineering pilots."""
import time
import numpy as np
import psutil
from src.stats.structured40h_data import BASE,engine,archived,key,trials,unit
from src.stats.structured40h_work import obs,read
from src.stats.anchor40f_workflow import initial,refit
from src.ssm.structured40h_update import masks,update,METRICS,metric_candidate
from src.ssm.pm40_moments import smooth
from src.ssm.ov40_innovations import features
from src.ssm import trajectory40_diagnostics as dx
from src.stats.trajectory40_fit import spectra


def preflight(root,cfg,digest,guard,progress,smoke=False):
    item=dict(seed=370115,rho=.95,start=0,scope='DEV',penalty=.012)
    train,val=obs(root,cfg,digest,item,guard);p=initial(root,digest,item)
    post=smooth(train,p,guard)
    mask=masks(p['A'])
    assert mask.sum()==p['A'].shape[0]*p['A'].shape[1] and mask[4,3,3] and not mask[4,3,2]
    rng=np.random.default_rng(400808)
    trial=rng.normal(size=p['A'].shape)
    np.testing.assert_array_equal(trial*mask+trial*(~mask),trial)
    checks=[]
    for name,pair,block in [('FREEZE_SELF',(0.,.25),mask),('FREEZE_CROSS',(.25,0.),~mask)]:
        q,_,_,meta,_=update(train,p,post,pair,cfg,guard)
        assert meta['accepted'] and meta['surrogate_improvement']>=-1e-12
        np.testing.assert_array_equal(q['A'][block],p['A'][block])
        checks.append(dict(check=name,passed=True,**meta))
    initial_state=read(root,cfg,digest,item,BASE,0)
    for k in p: np.testing.assert_array_equal(p[k],initial_state['param'][k])
    h=1 if smoke else 50;rows=[];elapsed=time.perf_counter()
    reference,ref_post=p,post
    for r in range(1,h+1):
        p,post,_,meta,_=update(train,p,post,(.25,.25),cfg,guard)
        reference,ref_post,_,_=engine.full_sweep(train,reference,ref_post,'FWL',cfg['numerical'],guard)
        for k in p: np.testing.assert_array_equal(p[k],reference[k])
        archive=read(root,cfg,digest,item,BASE,r)
        diff={k:dx.relative(v,archive['param'][k]) for k,v in p.items()}
        if max(diff.values())>=1e-10:
            raise ValueError(f'40H archive replay diverged at sweep {r}: {diff}')
        rows.append(dict(sweep=r,exact_scalar_wrapper=True,**{k+'_relative_diff':v for k,v in diff.items()}))
        progress(f'Scalar replay {r}/{h}')
    elapsed=time.perf_counter()-elapsed
    actual=spectra(p,cfg);expected=spectra(archive['param'],cfg)
    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-12)
    st=read(root,cfg,digest,item,BASE,10)
    start=time.perf_counter()
    pilot_cfg=dict(cfg,nuisance_limit=1) if smoke else cfg
    phi=[features(v) for v in val];name='PILOT_NUISANCE_SMOKE' if smoke else 'PILOT_NUISANCE_100'
    out=refit(root,pilot_cfg,digest,name,dict(param=st['param'],anchor=10),train,val,phi,guard,progress)
    nuisance_time=time.perf_counter()-start
    resumed=refit(root,pilot_cfg,digest,name,dict(param=st['param'],anchor=10),train,val,phi,guard,progress)
    for k in out['param']: np.testing.assert_array_equal(out['param'][k],resumed['param'][k])
    np.testing.assert_array_equal(out['param']['A'],st['param']['A'])
    try:
        trials(root,cfg,digest,item,'test',guard)
    except ValueError as e:
        assert 'test data require' in str(e)
    else:
        raise AssertionError('Test data access guard failed')
    timer=time.perf_counter()
    scalar_score=[dx.validation(v,p,f,guard) for v,f in zip(val,phi)]
    diagnostics_seconds=(time.perf_counter()-timer)*4/3
    rss=psutil.Process().memory_info()
    return dict(passed=True,smoke=smoke,scalar=rows,checks=checks,refit_sweeps=out['refit_sweeps'],
        nuisance_seconds=nuisance_time,scalar_sweep_seconds=elapsed/(2*h),
        per_sweep_predictive_seconds=diagnostics_seconds,peak_worker_RSS=getattr(rss,'peak_wset',rss.rss),
        resume_verified=True,test_gate_verified=True,frozen_A_verified=True,spectral_GC_verified=True,
        archive_tolerance=1e-10,wrapper_bitwise=True)


def metric_qualification(root,cfg,digest,item,guard,progress):
    train,_=obs(root,cfg,digest,item,guard)
    p=initial(root,digest,item);post=smooth(train,p,guard)
    moments=post['moments']
    from src.ssm.fwl40_moments import profile
    f=profile(moments)
    reg=dict(moments,S_XX=f['gram'],S_Xx=f['cross'],S_XU=np.zeros_like(moments['S_XU']))
    a=engine.candidate(p,reg,'C',cfg['numerical'],guard)
    b=metric_candidate(p,reg,'C',cfg['numerical'],guard,lambda _:None,(1.,1.))
    np.testing.assert_array_equal(a,b)
    result=[]
    for arm,ratio in METRICS.items():
        q,_,_,d,_=update(train,p,post,(.25,.25),cfg,guard,ratio)
        assert d['solver_residual']<1e-6 and d['surrogate_improvement']>=-1e-12
        result.append(dict(arm=arm,passed=True,**d))
    return result


def scale_probe(cfg,m,guard):
    """Matched 0 dB synthetic VAR engineering sample without exogenous residualization."""
    from src.ssm.restart38_kalman import drive_smoother
    from src.ssm.bq38_moments import posterior_moments,residual_covariance
    from src.ssm.qshrink38_covariance import diagonal_shrinkage
    from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
    from src.ssm.pm40_iteration import stable_step
    from src.ssm.structured40h_update import radius
    rng=np.random.default_rng(400800+m);my=155 if m==84 else 2*m
    truth=np.zeros((5,m,m));truth[0]=.35*np.eye(m)+rng.normal(0,.04/np.sqrt(m),(m,m))
    q=np.eye(m);q[8:,8:]*=8*(1-.9)/(.9*(m-8))
    C=rng.normal(size=(my,m))/np.sqrt(m);u=np.zeros((1300,1));B=np.zeros((1,m,1))
    z=generate_ssm_varx_p_data(truth,B,u,q,np.eye(my),C=C,burn_in=300,random_seed=400800+m)
    power=float(np.mean((z['x']@C.T)**2));R=power*np.eye(my)
    y=z['x']@C.T+np.sqrt(power)*rng.normal(size=(1000,my))
    A=np.zeros_like(truth);A[0]=.35*np.eye(m)
    timing={};t=time.perf_counter()
    raw=drive_smoother(y,np.zeros((1000,m)),A,C,q,R,guard=guard)
    timing['E_step_seconds']=time.perf_counter()-t;t=time.perf_counter()
    moments=posterior_moments(raw,np.zeros((len(y),1)),1,m);del raw
    timing['posterior_moments_seconds']=time.perf_counter()-t
    param=dict(A=A,Theta=np.zeros((m,1)),Q=q);t=time.perf_counter()
    proposal=engine.candidate(param,moments,'C',cfg['numerical'],guard)
    timing['solver_seconds']=time.perf_counter()-t;t=time.perf_counter()
    mask=masks(A);delta=proposal-A
    after,_=stable_step(A,A+np.where(mask,.5,.25)*delta,1.,cfg['numerical']['minimum_relative_step'])
    fitted=diagonal_shrinkage(residual_covariance(moments,np.hstack(after),param['Theta']),moments['N_eff'],'Q_FIX_010')['Q']
    timing['nuisance_seconds']=time.perf_counter()-t;t=time.perf_counter()
    g=spectra(dict(A=after,Q=fitted),cfg);timing['spectral_GC_seconds']=time.perf_counter()-t
    rss=psutil.Process().memory_info()
    return dict(sources=m,sensors=my,sweeps=1,stable=radius(after)<.995,finite_GC=bool(np.isfinite(g).all()),
        spectral_radius=float(radius(after)),nominal_SNR_dB=0.,recurrent_storage_bytes=after.nbytes,
        peak_worker_RSS=getattr(rss,'peak_wset',rss.rss),benchmark_equivalence='UNASSESSED',**timing)

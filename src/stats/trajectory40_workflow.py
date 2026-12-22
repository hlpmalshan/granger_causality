"""Stage boundaries and evaluation for 40E."""
import time
import numpy as np
from src.stats.trajectory40_data import DEV, STARTS, trials, historical
from src.stats.trajectory40_fit import fit, refine, fixed_A_update, token, label, spectra, checkpoint_grid
from src.stats.trajectory40_selection import select, SAVED, DENSE
from src.ssm.pm40_initialization import for_stage
from src.ssm.pm40_moments import smooth
from src.ssm.ov40_innovations import features
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm import trajectory40_diagnostics as dx
from src.utils.qshrink38_io import unit

RECOVERY=('A_AUPRC','GC_AUPRC','RelErr_A','active_A_RMSE','inactive_A_RMSE','GC_NRMSE')


def items(seeds,scope):
    return [dict(seed=s,rho=r,start=i,arm=a,scope=scope,penalty=.012)
            for s in seeds for r in (0.,.95) for i in range(len(STARTS)) for a in ('C','FWL')]


def observed(root,cfg,digest,item,guard):
    s,r=item['seed'],item['rho']
    train=trials(root,cfg,digest,s,r,'train',guard)[0]['observed']
    val=[v['observed'] for v in trials(root,cfg,digest,s,r,'validation',guard)]
    return train,val


def init(root,digest,item):
    return for_stage(unit(root,digest,'STARTS')['starts'],'II',item['start'])


def evaluate(param,state,gc,truth,true_gc):
    off=~np.eye(len(param['Q']),dtype=bool); active=truth['mask']&off
    err=param['A']-truth['A']
    igc=np.trapezoid(gc[:,off],axis=0)
    def ap(values):
        # Same stable tied-score ordering as the established 40D readout.
        labels=active[off][np.argsort(-values,kind='mergesort')]
        return float(np.sum(np.cumsum(labels)/np.arange(1,len(labels)+1)*labels)/max(labels.sum(),1))
    return dict(A_AUPRC=ap(dx.edge_scores(param['A'])),GC_AUPRC=ap(igc),
        RelErr_A=dx.relative(param['A'],truth['A'],dx.EPS),
        active_A_RMSE=float(np.sqrt(np.mean(err[:,active]**2))),
        inactive_A_RMSE=float(np.sqrt(np.mean(err[:,off&~active]**2))),
        GC_NRMSE=dx.relative(gc[:,off],true_gc[:,off],dx.EPS),
        state_NMSE=dx.norm(state-truth['x'])**2/max(dx.norm(truth['x']-truth['x'].mean(axis=0))**2,dx.EPS),
        Theta_relative_error=dx.relative(param['Theta'],truth['Theta_true'],dx.EPS),
        Q_relative_error=dx.relative(param['Q'],truth['Q'],dx.EPS),
        spectral_radius=float(var_companion_spectral_radius(param['A'])))


def assess(root,digest,cfg,item,guard,progress):
    key=token(item)
    result=unit(root,digest,'FIT_'+key)
    confirm=item['scope']=='CONF'
    freeze=unit(root,digest,'CONFIRMATION_FREEZE')
    if confirm and (not freeze or len(freeze['choices'])!=18):
        raise ValueError('Confirmation recovery requires the global checkpoint freeze')
    if not confirm and unit(root,digest,'DEVELOPMENT_OBSERVABLE_FREEZE') is None:
        raise ValueError('Development recovery requires saved observable selections')
    s,r=item['seed'],item['rho']
    truth=trials(root,cfg,digest,s,r,'train',guard)[0]['data']
    true_gc=spectra(truth,cfg)
    test=trials(root,cfg,digest,s,r,'test',guard) if confirm else []
    test_phi=[features(t['observed']) for t in test]
    points={}; readouts=[]
    cfg_choice=freeze['choices'].get(key) if confirm else None
    if confirm:
        methods={'C-VAL':result['baseline']} if item['arm']=='C' else {
            'FWL-VAL':result['baseline'],'FWL-FIXED10':10,'FWL-SELECTED':cfg_choice['anchor'],'FWL-FINAL':result['final']}
    else:
        methods={'C-VAL':result['baseline']} if item['arm']=='C' else {k:v['sweep'] for k,v in result['rules'].items()}
    dense=sorted({p['sweep'] for p in result['saved']}|set(methods.values()))
    for sweep in dense:
        guard()
        cp=unit(root,digest,label(key,sweep))
        points[sweep]=dict(item,sweep=sweep,**evaluate(cp['param'],cp['state_mean'],cp['gc'],truth,true_gc),
                           validation_likelihood=cp['observable']['likelihood_mean'],
                           validation_SE=cp['observable']['likelihood_se'])
    if confirm:
        selected={r:unit(root,digest,label(key,r)) for r in set(methods.values())}
        heldout_by_sweep={}
        for method,r in methods.items():
            cp=selected[r]
            if r not in heldout_by_sweep:
                heldout_by_sweep[r]=heldout(cp,points[r],method,test,test_phi,guard)
            readouts.append(dict(heldout_by_sweep[r],method=method))
        if item['arm']=='FWL':
            r=cfg_choice['refinement']
            cp=unit(root,digest,f'{key}_REFINE_{r:03d}')
            anchor=selected[cfg_choice['anchor']]['param']['A']
            np.testing.assert_array_equal(cp['param']['A'],anchor)
            val=unit(root,digest,f'{key}_REFINE_VAL_{r:03d}')
            row=dict(item,sweep=cfg_choice['anchor'],refinement_sweep=r,A_unchanged=True,
                validation_likelihood=val['likelihood_mean'],validation_SE=val['likelihood_se'],
                **evaluate(cp['param'],cp['post']['state_mean'],spectra(cp['param'],cfg),truth,true_gc))
            readouts.append(heldout(cp,row,'FWL-SELECTED-NUISANCE-REFIT',test,test_phi,guard))
    else:
        readouts=[dict(points[r],method=k,**{name:value for name,value in result['rules'].get(k,{}).items() if name!='sweep'})
                  for k,r in methods.items()]
    regret=[]
    if item['arm']=='FWL':
        grid={p['sweep'] for p in result['saved']}
        for metric in RECOVERY[:3]:
            sign=-1 if metric=='RelErr_A' else 1
            oracle=max((points[r] for r in grid),key=lambda p:(sign*p[metric],-p['sweep']))
            for row in readouts:
                if row['method']=='FWL-SELECTED-NUISANCE-REFIT':
                    continue
                regret.append(dict(item,method=row['method'],metric=metric,selected_sweep=row['sweep'],
                    oracle_sweep=oracle['sweep'],absolute_sweep_difference=abs(row['sweep']-oracle['sweep']),
                    regret=sign*(oracle[metric]-row[metric])))
    return dict(points=list(points.values()),readouts=readouts,regret=regret)


def heldout(cp,row,method,test,phi,guard):
    errors=[];scores=[]
    for t,f in zip(test,phi):
        score,latent=dx.validation(t['observed'],cp['param'],f,guard,horizons=(),return_latent=True)
        scores.append(score)
        x=t['data']['x']
        errors.append(dx.norm(latent-x)**2/max(dx.norm(x-x.mean(axis=0))**2,dx.EPS))
    ll=np.array([s['likelihood_per_time'] for s in scores])
    calibration=[s['innovation_covariance_calibration'] for s in scores]
    return dict(row,method=method,train_state_NMSE=row['state_NMSE'],state_NMSE=float(np.mean(errors)),
        test_likelihood=float(ll.mean()),test_likelihood_SE=float(ll.std(ddof=1)/np.sqrt(len(ll))),
        test_likelihood_trials=ll.tolist(),test_innovation_calibration=float(np.mean(calibration)))


def preflight(root,digest,cfg,guard,progress):
    costs={}
    for arm in ('C','FWL'):
        item=dict(seed=DEV[0],rho=.95,start=0,arm=arm,scope='DEV',penalty=.012)
        train,val=observed(root,cfg,digest,item,guard)
        start=time.perf_counter()
        result=fit(root,digest,cfg,item,train,val,init(root,digest,item),guard,progress,pilot=True)
        costs[arm]=dict(wall_seconds=time.perf_counter()-start,sweeps=10,
            checkpoints=len(result['saved']),fit_seconds=result['fit_seconds'],
            steady_sweep_seconds=float(np.median([r['update_wall_seconds'] for r in result['history'][1:]])))
    train,val=observed(root,cfg,digest,item,guard)
    p=init(root,digest,item);post=smooth(train,p,guard)
    start=time.perf_counter()
    new,refreshed=fixed_A_update(train,p,post,guard)
    nuisance_seconds=time.perf_counter()-start
    np.testing.assert_array_equal(p['A'],new['A'])
    altered=dict(val[0],y=val[0]['y'].copy())
    altered['y'][500:]+=10.
    # Filtered predictions from a prefix must equal those from the full data.
    from src.ssm.restart38_kalman import companion
    from src.ssm.trfb38_basis import trf_drive
    g=trf_drive(p['Theta'],features(val[0]))
    def forecasts(data):
        f,*_=dx.filter_predictions(data['y'],g,p['A'],data['C'],p['Q'],data['R'],guard)
        return {h:dx.forecast_means(f['x_filt'],companion(p['A']),g,data['C'],h)[:500] for h in dx.HORIZONS}
    left,right=forecasts(val[0]),forecasts(altered)
    for h in left:
        np.testing.assert_array_equal(left[h],right[h])
    rng=np.random.default_rng(400505)
    z=rng.normal(size=(30,4));u=rng.normal(size=(30,3))
    A=rng.normal(size=(1,2,4));B=rng.normal(size=(2,1,3))
    cov=.1*np.eye(4)
    c=dx.compensation(A,B,dict(S_XX=z.T@z+len(z)*cov,S_UU=u.T@u,S_XU=z.T@u))
    direct=dx.norm(z@A[0].T+u@B[:,0].T)**2+len(z)*np.trace(A[0]@cov@A[0].T)
    np.testing.assert_allclose(c['combined_prediction_change_energy'],direct)
    fake=[dict(result['saved'][min(i,3)],sweep=r,likelihood_mean=-10+r/100)
          for i,r in enumerate(list(range(31))+[32,34,40,50,60,70,80,90,100])]
    dense=[dict(sweep=r,cumulative_A_path_length=float(r),A_step_norm=.1,weak_movement_fraction=.9 if 34<=r<=36 else .2,
                dimension_adjusted_weak_movement=2.,dimension_adjusted_strong_movement=1.) for r in range(1,101)]
    one=select(fake,dense,cfg['whiteness_tie'])
    assert one==select(fake,dense,cfg['whiteness_tie'])
    assert one[0]['S4']['sweep']==33 and one[0]['S4']['trigger_sweep']==36 and one[0]['S3']['sweep']==90
    try:
        select([dict(fake[0],A_AUPRC=1.)],dense,cfg['whiteness_tie'])
    except ValueError:
        pass
    else:
        raise ValueError('Selector accepted a truth column')
    fresh=unit(root,digest,'NETWORKS')['seeds']
    assert len(set(fresh))==3 and not set(fresh)&set(DEV)
    try:
        trials(root,cfg,digest,fresh[0],.95,'test',guard)
    except ValueError as error:
        assert 'test access' in str(error)
    else:
        raise ValueError('Premature test access')
    per_sweep={a:v['steady_sweep_seconds'] for a,v in costs.items()}
    per_saved={a:max(0.,v['wall_seconds']-v['fit_seconds'])/v['checkpoints'] for a,v in costs.items()}
    # Pilot checkpoint cost includes independent legacy-score cross-checks.
    estimate={str(n):36*sum(n*per_sweep[a]+sum(1 for r in range(n+1) if checkpoint_grid(r))*per_saved[a]
                    for a in costs)/3600 for n in (300,500)}
    nuisance_hours=18*100*(nuisance_seconds+per_saved['FWL']/5)/3600
    return dict(passed=True,pilot=costs,projected_trajectory_hours=estimate,
        projected_maximum_refinement_hours=nuisance_hours,
        projected_total_fit_hours={k:v+nuisance_hours for k,v in estimate.items()},
        exact_archive_replay_sweeps=[0,10],dense_recording_equivalence=True,gram_decomposition=True,
        directional_energy=True,compensation_identity=True,causal_forecasts=True,selector_schema_and_determinism=True,
        fixed_A_unchanged=True,disjoint_seeds=fresh,test_gate=True,production_started=False)


def dispatch(kind,root,digest,cfg,item,guard,progress):
    if kind=='PREFLIGHT':
        return preflight(root,digest,cfg,guard,progress)
    if kind=='EVAL':
        return assess(root,digest,cfg,item,guard,progress)
    train,val=observed(root,cfg,digest,item,guard)
    if kind=='FIT':
        return fit(root,digest,cfg,item,train,val,init(root,digest,item),guard,progress)
    key=token(item)
    return refine(root,digest,cfg,key,unit(root,digest,label(key,item['anchor'])),train,val,guard,progress)

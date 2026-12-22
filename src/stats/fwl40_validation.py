"""Numerical equivalence checks and read-only production-data probes."""
import json
import numpy as np
from scipy.linalg import solve
from src.stats.fwl40_support import ROOT,PC,unit,atomic_json,verify_parents,name
from src.stats.fwl40_data import parent,trials,generated,historical_parameters
from src.stats.fwl40_jobs import full_sweep,baseline,fit,evaluate_fit
from src.stats.fwl40_execution import Executor
from src.ssm.fwl40_moments import profile,theta_at,geometry
from src.ssm.pm40_group import standardized
from src.ssm.pm40_moments import smooth
from src.ssm.ov40_group import _iterate
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.edge_uq_experiment_support import configuration_digest

def equivalence(moments,tol):
    z,p,h= [moments[k] for k in ('S_XX','S_XU','S_UU')]
    cross=np.vstack((moments['S_Xx'],moments['S_Ux']))
    joint=np.block([[z,p],[p.T,h]])
    coefficient=solve(joint,cross,assume_a='pos')
    pf=profile(moments,tol)
    a=solve(pf['gram'],pf['cross'],assume_a='pos').T
    theta=theta_at(a,pf)
    profiled=np.vstack((a.T,theta.T))
    def objective(beta):
        return float(np.trace(moments['S_xx'] + beta.T@joint@beta - 2*beta.T@cross))
    zdim=len(z)
    error_a=float(np.linalg.norm(a-coefficient[:zdim].T)/(1+np.linalg.norm(coefficient[:zdim])))
    error_theta=float(np.linalg.norm(theta-coefficient[zdim:].T)/(1+np.linalg.norm(coefficient[zdim:])))
    error_objective=abs(objective(profiled)-objective(coefficient))/(1+abs(objective(coefficient)))
    if not (error_a<1e-8 and error_theta<1e-8 and error_objective<1e-10):
        raise ValueError('FWL and joint optimum differ')
    return dict(A_error=error_a,Theta_error=error_theta,objective_error=error_objective),geometry(moments,pf,tol)

def native(root,cfg,digest,guard=None,progress=None):
    tol=cfg['relative_eigen_tolerance']
    rng=np.random.default_rng(400401)
    features=rng.normal(size=(163,4))
    exogenous=rng.normal(size=(4,2))
    recurrent=np.vstack((.35*np.eye(2),-.10*np.eye(2),.04*np.eye(2)))
    states=np.zeros((163,2))
    for t in range(3,len(states)):
        lagged=states[t-3:t][::-1].ravel()
        states[t]=lagged@recurrent+features[t]@exogenous+.2*rng.normal(size=2)
    psi=features[3:]
    z=np.column_stack((states[2:-1],states[1:-2],states[:-3]))
    x=states[3:]
    observed_m=dict(S_XX=z.T@z,S_XU=z.T@psi,S_UU=psi.T@psi,S_Xx=z.T@x,S_Ux=psi.T@x,S_xx=x.T@x)
    observed_result,observed_geometry=equivalence(observed_m,tol)
    singular=dict(observed_m,S_XU=np.column_stack((z.T@psi,z.T@psi[:,0])),S_Ux=np.vstack((psi.T@x,psi[:,0]@x)))
    redundant=np.column_stack((psi,psi[:,0]))
    singular['S_UU']=redundant.T@redundant
    rank_profile=profile(singular,tol)
    assert rank_profile['psi_rank']==4
    np.testing.assert_allclose(rank_profile['gram'],profile(observed_m,tol)['gram'],atol=1e-10)
    key='DEV_370100_r095_C_s0_l03'
    from src.stats.ov40_support import LEGACY_DIGEST
    frozen=load_model(PC/'checkpoints'/f'{key}.pkl',LEGACY_DIGEST)
    train=parent(cfg,'TRIAL_370100_r095_train')[0]
    observed=train['observed']
    assert set(observed)=={'y','u','C','R','input_prehistory'}
    assert frozen.post['moments']['N_eff']==999
    assert frozen.post['moments']['S_XX'].shape==(100,100)
    # Replay the exact posterior, including the covariance-based blocks.
    post=smooth(observed,frozen.param,guard)
    for field,expected in frozen.post['moments'].items():
        np.testing.assert_array_equal(post['moments'][field],expected)
    latent_result,latent_geometry=equivalence(post['moments'],tol)
    numeric=cfg['numerical']
    assert numeric['lambda_fraction']==.012
    expected,epost,ecalls,erej=baseline(observed,frozen.param,post,'C',numeric,guard)
    got,gpost,gcalls,grej=full_sweep(observed,frozen.param,post,'C',numeric,guard)
    assert (ecalls,erej)==(gcalls,grej)
    for k in expected:
        np.testing.assert_array_equal(got[k],expected[k])
    np.testing.assert_array_equal(gpost['state_mean'],epost['state_mean'])
    np.testing.assert_equal(gpost['observed_loglik'],epost['observed_loglik'])
    calls=[]
    fwl,fpost,_,rej=full_sweep(observed,frozen.param,post,'FWL',numeric,guard,calls.append)
    assert not rej and all(r['converged'] and r['pg_residual']<1e-6 for r in calls)
    pf=profile(post['moments'],tol)
    np.testing.assert_array_equal(fwl['Theta'].reshape(20,4),theta_at(np.hstack(fwl['A']),pf))
    gram=pf['gram']/999
    _,_,scale=standardized(gram,pf['cross'][:,0]/999,.012)
    np.testing.assert_array_equal(scale,np.sqrt(np.maximum(np.diag(gram),1e-12)))
    # The same generator recipe must reproduce the known historical model.
    old=historical_parameters(cfg,370102)
    recreated,_=generated(370102,old)
    for k in ('A','mask','B','Theta_true','Q','C','R'):
        np.testing.assert_array_equal(recreated[k],old[k])
    network=unit(root,digest,'NETWORKS')['seeds'][0]
    try:
        trials(root,cfg,digest,network,0.,'test')
    except ValueError:
        pass
    else:
        raise ValueError('Prospective test gate opened early')
    prospective=trials(root,cfg,digest,network,.95,'train',guard)+trials(root,cfg,digest,network,.95,'validation',guard)
    assert len({r['manifest']['y_SHA256'] for r in prospective})==4
    assert len({r['manifest']['A_SHA256'] for r in prospective})==1
    assert not list((root/'artifacts').glob('*_test.pkl'))
    pilot=dict(cfg,sweeps=1,extension=2,stride=1)
    items=[dict(scope='RET',seed=370102,rho=0.,arm=arm,start=0,penalty=.012) for arm in ('C','FWL','TRUEB')]
    values=[]
    for item in items:
        key=name(item)
        values.append(unit(root,digest,key,lambda:fit(root,digest,pilot,item,guard,progress)))
    assert values[2]['selected']['sweep']==values[0]['selected']['sweep']
    # A retrospective-only fixture cannot unlock prospective test access.
    unit(root,digest,'CONFIRMATION_FREEZE',lambda:dict(selections={},fixture=True))
    for item in items:
        value=unit(root,digest,'EVAL_'+name(item),lambda:evaluate_fit(root,digest,pilot,item,guard,progress))
        assert set(value['readouts'])=={'VAL','FINAL'} and not value['test']
    c_ref=unit(root,digest,name(items[0]))
    assert fit(root,digest,pilot,items[0],guard)['summaries']==c_ref['summaries']
    cache=getattr(_iterate,'_cache',None)
    from pathlib import Path
    if cache is not None and not Path(cache.cache_path).resolve().is_relative_to((ROOT/'_cache/numba').resolve()):
        raise ValueError(f'40D solver cache escaped dedicated folder: {cache.cache_path}')
    return dict(passed=True,observed=observed_result,posterior=latent_result,orthogonality=dict(
        observed=observed_geometry,posterior=latent_geometry,rank_deficient_psi=rank_profile['orthogonality']),
        exact_40C_baseline=True,exact_rescued_solver_reused=True,pseudoinverse_verified=True,
        full_posterior_replay=True,prospective_test_gate=True,retrospective_fit_resume_and_readout_probe=True,production_started=False)

def validate(root,cfg,digest,progress):
    path=root/'preflight_validation.json'
    if path.exists():
        record=json.loads(path.read_text())
        if record['configuration_digest']!=digest or not record['passed']:
            raise ValueError('40D preflight does not match frozen configuration')
        return record
    draft=root/'_checks'/digest[:12]
    for folder in ('artifacts','checkpoints','logs','resources','_cache/logs','_cache/resources'):
        (draft/folder).mkdir(parents=True,exist_ok=True)
    pilot=configuration_digest(dict(parent=digest,purpose='40D_MATHEMATICAL_PREFLIGHT'))
    for key in ('STARTS','NETWORKS'):
        unit(draft,pilot,key,lambda:unit(root,digest,key))
    executor=Executor(draft,draft/'_cache',cfg,pilot,'PREFLIGHT',1,progress)
    try:
        record,_=executor.run('NATIVE_PREFLIGHT',dict(kind='PREFLIGHT',meta={}))
    finally:
        executor.close()
    verify_parents(root)
    for key,value in [('observed_state_fwl_equivalence',record['observed']),
                      ('posterior_moment_fwl_equivalence',record['posterior']),
                      ('orthogonality_validation',record['orthogonality'])]:
        atomic_json(value,root/(key+'.json'))
    atomic_json(dict(record,configuration_digest=digest,historical_inputs_unchanged=True),path)
    return record

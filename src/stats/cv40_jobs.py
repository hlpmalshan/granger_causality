"""40B continuation and evaluation of the unchanged 40A optimizer."""
import copy
import re
import time
import numpy as np
from src.stats.cv40_support import P40, unit, name, MILESTONES
from src.utils.cv40_environment import configure
configure()
# Bind Numba's cache locator before pm40_group imports its historical solver.
from src.ssm.em_varx_p_known_c_group_lasso_posterior_moments import _group_proximal_gradient_core
from src.ssm.pm40_group import candidate, groups, standardized
from src.ssm.pm40_iteration import iterate
from src.ssm.pm40_moments import smooth, nuisance_update, recurrent_statistics
from src.ssm.pm40_initialization import for_stage
from src.ssm.bq38_moments import residual_diagonal
from src.stats.pm40_metrics import evaluate
from src.utils.gp_nonvar_model_checkpoint import load_model, save_model
configure()

def checkpoint(root,key):
    return root/'checkpoints'/(key+'.pkl')

def load(path,digest):
    try:
        return load_model(path,digest)
    except FileNotFoundError:
        if path.exists() or path.with_suffix(path.suffix+'.model.json').exists():
            raise
        return None

def replay(root,digest,cfg,item,guard=None):
    key = name(item)
    original = load(checkpoint(P40,key),cfg['parent_digest'])
    if original is None:
        if unit(P40,cfg['parent_digest'],key+'_ESTIMATE') is not None:
            raise ValueError(f'Missing continuation state for completed 40A estimate {key}')
        return None,dict(**item,status='NO_40A_CHECKPOINT')
    expected = dict(spec=item,numerical=cfg['parent_numerical'])
    if original.identity != expected or original.phase != 'BEGIN' or not original.finished:
        raise ValueError(f'40A checkpoint identity or endpoint mismatch: {key}')
    estimate = unit(P40,cfg['parent_digest'],key+'_ESTIMATE')
    if estimate is None or original.history_ != estimate['history'] or original.updates != estimate['updates']:
        raise ValueError(f'40A trajectory mismatch: {key}')
    for field in original.param:
        np.testing.assert_array_equal(original.param[field],estimate['param'][field])
    posterior = smooth(unit(root,digest,'OBSERVED'),original.param,guard)
    for field in posterior['moments']:
        np.testing.assert_array_equal(posterior['moments'][field],original.posterior['moments'][field])
    np.testing.assert_array_equal(posterior['state_mean'],original.posterior['state_mean'])
    np.testing.assert_equal(posterior['observed_loglik'],original.posterior['observed_loglik'])
    return original,dict(**item,status='EXACT',sweep=original.sweep,likelihood_error=0.,all_moments_exact=True)

def penalized(state,numeric):
    param=state.param
    A=np.hstack(param['A'])
    theta=param['Theta'].reshape(len(A),-1)
    moments=state.posterior['moments']
    N=moments['N_eff']
    q=np.diag(param['Q'])
    energy=residual_diagonal(moments,A,theta)
    value=.5*N*np.sum(np.log(2*np.pi*q)+energy/q)
    S,H=recurrent_statistics(moments,param['Theta'])
    for i,row in enumerate(A):
        _,h,scale=standardized(S/N,H[i]/N,numeric['lambda_fraction'])
        edge_groups=groups(len(param['A']),len(A),i)
        weights=numeric['lambda_fraction']*max(np.linalg.norm(h[g]) for g in edge_groups)
        scaled=row*scale
        penalty=.5*numeric['ridge_A']*(scaled@scaled)+weights*sum(np.linalg.norm(scaled[g]) for g in edge_groups)
        value+=N/q[i]*penalty
    return float(value)

def initial_param(root,digest,item):
    starts=unit(root,digest,'STARTS')['starts']
    oracle=unit(root,digest,'ORACLE_NUISANCE') if item['stage']=='I' else None
    return for_stage(starts,item['stage'],item['start'],oracle)

def run_optimizer(root,digest,item,numeric,path,callback=None,guard=None):
    core={k:item[k] for k in ('stage','arm','start')}
    initial=initial_param(root,digest,core)
    def solve(param,moments,target,arm,guard):
        return candidate(param,moments,target,arm,numeric,guard)
    return iterate(unit(root,digest,'OBSERVED'),initial,core,numeric,path,digest,solve,smooth,nuisance_update,guard,callback)

def fit(root,digest,cfg,item,guard=None,progress=None):
    key=name(item)
    core={k:item[k] for k in ('stage','arm','start')}
    numeric=copy.deepcopy(cfg['numerical'])
    sensitivity='eta' in item
    if sensitivity:
        numeric['maximum_sweeps']['I']=300
        numeric['eta']['C']=item['eta']
        numeric['gamma_fraction']=item['gamma']
    path=checkpoint(root,key)
    data=unit(root,digest,'DATA')['data']
    ref=unit(root,digest,'EVALUATION_REFERENCE')
    milestones=set(MILESTONES)
    def record(state,origin,force=False):
        if state is None or state.phase!='BEGIN' or (state.sweep not in milestones and not state.finished and not force):
            return
        def calculate():
            if guard:
                guard()
            value=dict(param=state.param,posterior=state.posterior,history=[],updates=state.updates,
                summary=dict(sweep=state.sweep,converged=state.converged,smoother_calls=state.smoother_calls))
            scored=evaluate(value,data,ref,dict(item,run=key,origin=origin))
            scored['row']['penalized_objective']=penalized(state,numeric)
            return scored
        return unit(root,digest,f'{key}_TRAJ_{state.sweep:04d}',calculate)
    def callbacks(filepath,origin):
        def advance(message):
            if progress:
                progress(message.replace('40A','40B',1))
            sweep=int(re.search(r'sweep (\d+)',message)[1])
            if sweep in milestones or sweep==numeric['maximum_sweeps'][core['stage']]:
                record(load(filepath,digest),origin)
        return advance
    started=time.perf_counter()
    existing=load(path,digest)
    replay_row=None
    if core['stage']=='I' and not sensitivity:
        original=unit(root,digest,key+'_IMPORTED')
        if original is not None:
            state,replay_row=original
            if existing is None:
                if state is not None:
                    # Recreate retired sweep 25 for evaluation only. Continuation
                    # always starts from the exact saved endpoint.
                    prefix=copy.deepcopy(cfg['parent_numerical'])
                    prefix['maximum_sweeps']['I']=min(25,state.sweep)
                    prefix_path=checkpoint(root,key+'_PREFIX')
                    record(load(prefix_path,digest),'RECONSTRUCTED_40A_PREFIX')
                    rebuilt=run_optimizer(root,digest,core,prefix,prefix_path,callbacks(prefix_path,'RECONSTRUCTED_40A_PREFIX'),guard)
                    n=rebuilt.sweep
                    if rebuilt.history_!=state.history_[:n] or rebuilt.updates!=state.updates[:n]:
                        raise ValueError(f'Exact early trajectory replay failed: {key}')
                    record(rebuilt,'RECONSTRUCTED_40A_PREFIX',True)
                    record(state,'IMPORTED_40A_ENDPOINT',True)
                    state.identity=dict(spec=core,numerical=numeric)
                    state.finished=state.converged
                    save_model(state,path,digest)
                existing=load(path,digest)
    record(existing,'40B_CHECKPOINT')
    final=run_optimizer(root,digest,core,numeric,path,callbacks(path,'40B'),guard)
    final_value=record(final,'40B_FINAL',True)
    rows=[]
    for file in (root/'artifacts').glob(f'{key}_TRAJ_*.pkl'):
        rows.append(unit(root,digest,file.stem)['row'])
    return dict(completed=True,final=final_value,trajectory=sorted(rows,key=lambda r:r['sweep']),
        history=final.history_,nuisance=final.nuisance_trace,replay=replay_row,
        runtime=dict(run=key,sweeps=final.sweep,smoother_calls=final.smoother_calls,total_fit_seconds=final.fit_wall_seconds_,
            current_invocation_seconds=time.perf_counter()-started,inherited_sweeps=replay_row.get('sweep',0) if replay_row else 0))

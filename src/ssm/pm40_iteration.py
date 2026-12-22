"""Resumable schedule for simultaneous and posterior-refreshed row updates.

Candidate, smoother and nuisance callbacks are explicit; numerical conventions
are supplied by the frozen experiment configuration rather than this scheduler.
"""
import copy
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.trfb38_basis import reconstruct_B,gaussian_basis
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model


def stable_step(current,candidate,nominal,minimum_relative):
    for exponent in range(64):
        relative=2.**-exponent
        if relative<minimum_relative:break
        fraction=nominal*relative;trial=current+fraction*(candidate-current)
        radius=float(var_companion_spectral_radius(trial))
        if np.isfinite(radius) and radius<.995:
            return trial,dict(accepted=True,eta=fraction,relative_fraction=relative,backtracks=exponent,spectral_radius=radius,status='ACCEPTED')
    return current.copy(),dict(accepted=False,eta=0.,relative_fraction=0.,backtracks=exponent,
        spectral_radius=float(var_companion_spectral_radius(current)),status='STABILITY_REJECTION')


def changes(before,after,oldll,newll):
    change=lambda a,b:float(np.linalg.norm(a-b)/(1+np.linalg.norm(a)))
    return dict(d_A=change(before['A'],after['A']),d_B=change(reconstruct_B(before['Theta'],gaussian_basis()),reconstruct_B(after['Theta'],gaussian_basis())),
        d_Q=change(before['Q'],after['Q']),relative_loglik_change=abs(newll-oldll)/(1+abs(oldll)))


def iterate(observed,initial,spec,cfg,path,digest,candidate,smoother,nuisance,guard=None,progress=None):
    """Commit after each refreshed A update and nuisance update, including cursor."""
    path=Path(path);identity=dict(spec=spec,numerical=cfg)
    try:state=load_model(path,digest)
    except FileNotFoundError:
        if path.exists() or path.with_suffix(path.suffix+'.model.json').exists():raise
        state=None
    wall=time.perf_counter();cpu=time.process_time()
    def commit():
        nonlocal wall,cpu
        state.fit_wall_seconds_+=time.perf_counter()-wall;state.fit_CPU_seconds_+=time.process_time()-cpu
        save_model(state,path,digest);wall=time.perf_counter();cpu=time.process_time()
        if progress:progress(f"40A {spec['stage']}/{spec['arm']}/start{spec['start']} sweep {state.sweep} row {state.cursor}")
        if guard:guard()
    if state is None:
        post=smoother(observed,initial,guard)
        state=SimpleNamespace(identity=identity,param=copy.deepcopy(initial),posterior=post,sweep=0,cursor=0,phase='BEGIN',
            history_=[],updates=[],nuisance_trace=[],consecutive=0,converged=False,finished=False,smoother_calls=1,
            accepted_A=0,fit_wall_seconds_=0.,fit_CPU_seconds_=0.)
        commit()
    elif state.identity!=identity:raise ValueError('Resumed schedule/configuration differs')
    arm,stage=spec['arm'],spec['stage'];m=state.param['A'].shape[1];estimated=stage=='II'
    maximum=cfg['maximum_sweeps'][stage]
    while not state.finished and state.sweep<maximum:
        if guard:guard()
        if state.phase=='BEGIN':
            state.sweep_start=copy.deepcopy(state.param);state.sweep_start_ll=state.posterior['observed_loglik']
            state.accepted_before=state.accepted_A;state.update_start=len(state.updates);state.cursor=0;state.phase='A'
        if state.phase=='A':
            total=m if arm=='D' else 1
            while state.cursor<total:
                target=state.cursor if arm=='D' else None
                proposed,diagnostics=candidate(state.param,state.posterior['moments'],target,arm,guard)
                A,acceptance=stable_step(state.param['A'],proposed,cfg['eta'][arm],cfg['minimum_relative_step'])
                row=dict(sweep=state.sweep+1,target=target,posterior_call_before=state.smoother_calls,**acceptance,solver=diagnostics)
                if acceptance['accepted']:
                    newparam=dict(state.param,A=A)
                    post=smoother(observed,newparam,guard)
                    state.param=newparam;state.posterior=post;state.smoother_calls+=1;state.accepted_A+=1
                row['posterior_call_after']=state.smoother_calls
                state.updates.append(row);state.cursor+=1
                if state.cursor==total:state.phase='NUISANCE'
                commit()
        if state.phase=='NUISANCE':
            due=estimated and (arm=='D' or (state.accepted_A>state.accepted_before and state.accepted_A%cfg['nuisance_period'][arm]==0))
            state.nuisance_updated=False
            if due:
                newparam,diagnostics=nuisance(state.posterior['moments'],state.param)
                if not np.array_equal(newparam['A'],state.param['A']):raise ValueError('Nuisance step changed A')
                post=smoother(observed,newparam,guard)
                state.param=newparam;state.posterior=post;state.smoother_calls+=1;state.nuisance_updated=True
                state.nuisance_trace.append(dict(sweep=state.sweep+1,after_rows=state.cursor,**diagnostics))
            state.phase='FINISH';commit()
        if state.phase=='FINISH':
            delta=changes(state.sweep_start,state.param,state.sweep_start_ll,state.posterior['observed_loglik'])
            rejected=any(not r['accepted'] for r in state.updates[state.update_start:])
            passed=delta['d_A']<1e-5 and delta['relative_loglik_change']<1e-8 and not rejected
            if estimated:passed=passed and state.nuisance_updated and delta['d_B']<1e-5 and delta['d_Q']<1e-5
            state.consecutive=state.consecutive+1 if passed else 0;state.sweep+=1
            state.converged=state.consecutive>=3;state.finished=state.converged or state.sweep>=maximum
            state.history_.append(dict(sweep=state.sweep,**delta,passed=passed,consecutive=state.consecutive,
                observed_loglik=state.posterior['observed_loglik'],smoother_calls=state.smoother_calls,
                stability_rejections=sum(not r['accepted'] for r in state.updates),nuisance_updated=state.nuisance_updated))
            state.phase='BEGIN';commit()
    return state

"""38N: unchanged 38M constrained EM, instrumented from saved iteration 100."""
import copy
import time
import numpy as np
from src.ssm.plik38_profile import propose,nuisance_vector
from src.ssm.plik38_likelihood import features,expectation,innovations
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.stats.ridge38_metrics import movement,row_from_history,from_history,classify
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model
from src.utils.qshrink38_io import unit
from src.stats.gp_moment_meg_support import filesystem_path


CONFIRMED='LIKELIHOOD_PLATEAU_CONFIRMED_PARAMETER_NONIDENTIFIED'


def continue_fit(data,seed,item,cfg,checkpoint,digest,identity,guard=None,progress=None,step_limit=None):
    """Only diagnostic instrumentation/termination differs from plik38.optimize.

    The original A/Theta/Q proposal, gamma sequence, likelihood allowance,
    stability, consecutive likelihood counter and max-block parameter rule
    below are deliberately copied verbatim in substance from 38M.
    """
    path=filesystem_path(checkpoint); path.parent.mkdir(parents=True,exist_ok=True)
    state=load_model(path,digest); target,source=item['target'],item['source']
    if state is None:
        if len(seed.history_)!=100:
            raise ValueError('Continuation requires the exact saved iteration-100 state')
        state=copy.deepcopy(seed)
        state.historical_identity=copy.deepcopy(seed.identity); state.identity=identity
        state.origin_param=copy.deepcopy(seed.param); state.origin_ll=seed.observed_loglik
        state.finished=bool(seed.converged); state.status='CONVERGED_LOCAL_PROFILE' if seed.converged else None
        state.diagnostic_history=from_history(seed.history_)
        state.recent_params=[(100,copy.deepcopy(seed.param))]
        state.confirmation_streak=0
        state.fit_wall_seconds_=0.; state.fit_CPU_seconds_=0.
        save_model(state,path,digest)
    if state.identity!=identity:
        raise ValueError('38N continuation checkpoint identity changed')
    fixed=np.array(state.origin_param['A'][:,target,source],copy=True)
    phi=features(data); m=len(state.param['Q'])
    # Verify the actual saved current likelihood, never best_accepted_loglik.
    replay=innovations(data,state.param,phi,guard)
    replay_error=abs(replay-state.observed_loglik)
    if replay_error>1e-7:
        raise FloatingPointError('Iteration checkpoint likelihood fails exact 38M replay')
    trace=path.parent/'parameter_trace'
    unit(trace,digest,'ITER_0100',lambda:copy.deepcopy(state.origin_param))
    start=time.perf_counter(); cpu=time.process_time(); accepted_steps=0
    while not state.finished and len(state.history_)<cfg['max_total_iterations']:
        if step_limit is not None and accepted_steps>=step_limit:
            break
        if guard:
            guard()
        iteration=len(state.history_)+1
        if progress:
            progress(f'{item["edge_kind"]} alpha={item["alpha"]:g} {item["start_label"]}: {iteration}/{cfg["max_total_iterations"]}')
        try:
            stats=expectation(data,state.param,phi,guard)
            if abs(stats['observed_loglik']-state.observed_loglik)>1e-7:
                raise FloatingPointError('Forward-only likelihood does not replay E-step likelihood')
            proposed=propose(stats,state.param,target,source,fixed,3)
        except np.linalg.LinAlgError as error:
            state.status='PROFILE_NUMERICAL_FAILURE'; state.numerical_failure=repr(error)
            state.finished=True; save_model(state,path,digest); break
        accepted=None; first_radius=float(var_companion_spectral_radius(proposed['A'])); failed_stability=False
        for power in range(13):
            gamma=2.**(-power)
            candidate={name:state.param[name]+gamma*(proposed[name]-state.param[name]) for name in ('A','Theta','Q')}
            candidate['A'][:,target,source]=fixed
            radius=float(var_companion_spectral_radius(candidate['A']))
            if radius>=.995:
                failed_stability=True; continue
            try:
                likelihood=innovations(data,candidate,phi,guard)
            except (np.linalg.LinAlgError,FloatingPointError):
                continue
            allowance=1e-8*max(1.,abs(state.observed_loglik))
            if likelihood>=state.observed_loglik-allowance:
                accepted=(candidate,likelihood,gamma,radius); break
        if accepted is None:
            state.status='STABLE_PROFILE_STEP_FAILURE' if failed_stability else 'ROW_PROFILE_MONOTONICITY_FAILURE'
            state.finished=True; save_model(state,path,digest); break
        candidate,ll,gamma,radius=accepted
        old=nuisance_vector(state.param,target,source,3); new=nuisance_vector(candidate,target,source,3)
        change=max(float(np.linalg.norm(new[:-m]-old[:-m])/(1+np.linalg.norm(old[:-m]))),
                   float(np.linalg.norm(new[-m:]-old[-m:])/(1+np.linalg.norm(old[-m:]))))
        ll_change=abs(ll-state.observed_loglik)/(1+abs(state.observed_loglik))
        state.consecutive=state.consecutive+1 if ll_change<1e-7 else 0
        constraint=float(np.max(abs(candidate['A'][:,target,source]-fixed)))
        if constraint>=1e-12:
            raise FloatingPointError('TESTED_EDGE_CONSTRAINT_FAILURE')
        h=dict(iteration=iteration,observed_loglik=ll,previous_observed_loglik=state.observed_loglik,
            relative_likelihood_change=ll_change,nuisance_relative_change=change,gamma=gamma,spectral_radius=radius,
            unconstrained_Mstep_spectral_radius=first_radius,tested_edge_constraint_error=constraint,
            target_Q=float(candidate['Q'][target,target]),Q_floor_activated=bool(proposed['Q'][target,target]<=1e-8))
        block=movement(state.param,candidate,target,source)
        diagnostic=row_from_history(h,state.diagnostic_history,state.consecutive,block)
        state.history_.append(h); state.diagnostic_history.append(diagnostic)
        state.param,state.observed_loglik=candidate,ll
        if ll>state.best_ll:
            state.best_ll=ll; state.best_param=copy.deepcopy(candidate)
        state.converged=bool(state.consecutive>=3 and change<1e-6)
        state.finished=state.converged
        state.status='CONVERGED_LOCAL_PROFILE' if state.converged else None
        drift=classify(state.diagnostic_history,cfg)['PERSISTENT_PARAMETER_DRIFT']
        confirming=bool(diagnostic['diagnostic_plateau_met'] and diagnostic['R_loglik_30']<1e-7 and drift)
        state.confirmation_streak=state.confirmation_streak+1 if confirming else 0
        if not state.finished and iteration>=150 and state.confirmation_streak>=30:
            state.finished=True; state.status=CONFIRMED
        if not state.finished and iteration>=cfg['max_total_iterations']:
            state.finished=True; state.status='MAX_TOTAL_ITERATIONS_REACHED'
        state.recent_params.append((iteration,copy.deepcopy(candidate)))
        state.recent_params=state.recent_params[-11:]
        # Parameter traces commit before the state pointer. An orphan trace
        # from interruption is reused only if its deterministic arrays agree.
        committed=unit(trace,digest,f'ITER_{iteration:04d}',lambda:copy.deepcopy(candidate))
        if any(not np.array_equal(committed[k],candidate[k]) for k in candidate):
            raise ValueError('Resumed parameter trace is nondeterministic')
        state.fit_wall_seconds_+=time.perf_counter()-start; state.fit_CPU_seconds_+=time.process_time()-cpu
        start,cpu=time.perf_counter(),time.process_time()
        save_model(state,path,digest); accepted_steps+=1
    return dict(completed=state.finished,state=state,replay_absolute_error=replay_error,
                actual_final_loglik=float(state.observed_loglik),status=state.status,
                strict_converged=state.converged,n_iterations=len(state.history_),
                new_iterations=len(state.history_)-100,diagnostic_history=state.diagnostic_history)

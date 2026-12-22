"""Unpenalized constrained local EM, with observed-likelihood safeguards."""
import copy
import time
from types import SimpleNamespace
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.trfb38_joint_mstep import observed_moments,joint_statistics
from src.ssm.plik38_likelihood import features,expectation,innovations,B
from src.ssm.hybrid_gp_refit import array_hash
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model
from src.stats.gp_moment_meg_support import filesystem_path


def packed(param):
    return np.hstack((np.hstack(param['A']),param['Theta'].reshape(len(param['Q']),-1)))


def unpack(coefficients,Q,p,m):
    return dict(A=np.stack([coefficients[:,k*m:(k+1)*m] for k in range(p)]),
        Theta=coefficients[:,p*m:].reshape(m,-1,4),Q=np.array(Q,copy=True))


def edge_columns(source,p,m):
    return np.arange(p)*m+source


def constrained_row(G,h,fixed_columns,fixed_values):
    free=np.setdiff1d(np.arange(len(G)),fixed_columns)
    row=np.empty(len(G)); row[fixed_columns]=fixed_values
    row[free]=cho_solve(cho_factor(G[np.ix_(free,free)],lower=True),h[free]-G[np.ix_(free,fixed_columns)]@fixed_values)
    return row


def residual_energy(stats,coefficients):
    return stats['s']-2*np.sum(coefficients*stats['H'].T,axis=1)+np.sum((coefficients@stats['G'])*coefficients,axis=1)


def diagonal(Q):
    return bool(np.allclose(Q,np.diag(np.diag(Q)),rtol=0,atol=1e-12*max(1.,np.linalg.norm(Q))))


def propose(stats,param,target,source,fixed,level):
    p,m,_=param['A'].shape; columns=edge_columns(source,p,m); beta=packed(param)
    if level==3:
        beta=cho_solve(cho_factor(stats['G'],lower=True),stats['H']).T
    beta[target]=constrained_row(stats['G'],stats['H'][:,target],columns,fixed)
    Q=param['Q'].copy(); energy=residual_energy(stats,beta)
    if level>=2:
        if not diagonal(Q):
            raise ValueError('Q_STRUCTURE_REQUIRES_REDERIVATION')
        rows=range(m) if level==3 else [target]
        for i in rows:
            Q[i,i]=max(1e-8,float(energy[i]))
    return unpack(beta,Q,p,m)


def nuisance_vector(param,target,source,level):
    beta=packed(param); p,m,_=param['A'].shape; mask=np.ones(beta.shape,bool)
    if level<3:
        mask[:]=False; mask[target]=True
    mask[target,edge_columns(source,p,m)]=False
    values=beta[mask]
    if level>=2:
        values=np.r_[values,np.diag(param['Q']) if level==3 else param['Q'][target,target]]
    return values


def optimize(data,initial,target,source,fixed,level,cfg,checkpoint,digest,identity,guard=None,progress=None):
    start=time.perf_counter(); cpu=time.process_time(); path=filesystem_path(checkpoint); path.parent.mkdir(parents=True,exist_ok=True)
    state=load_model(path,digest); p,m,_=initial['A'].shape; phi=features(data)
    if state is None:
        param=copy.deepcopy(initial); param['A'][:,target,source]=fixed
        radius=float(var_companion_spectral_radius(param['A']))
        if radius>=.995:
            return dict(completed=True,converged=False,param=param,history=[],n_iterations=0,
                observed_loglik=np.nan,spectral_radius=radius,profile_status='START_OUTSIDE_STABLE_PARAMETER_SPACE')
        if level>=2 and not diagonal(param['Q']):
            return dict(completed=True,converged=False,param=param,history=[],n_iterations=0,
                observed_loglik=np.nan,spectral_radius=radius,profile_status='Q_STRUCTURE_REQUIRES_REDERIVATION')
        ll=innovations(data,param,phi,guard)
        state=SimpleNamespace(identity=identity,param=param,observed_loglik=ll,best_param=copy.deepcopy(param),best_ll=ll,
            history_=[],fit_wall_seconds_=0.,fit_CPU_seconds_=0.,consecutive=0,finished=False,converged=False,status=None)
        save_model(state,path,digest)
    if state.identity!=identity:
        raise ValueError('Constrained-profile checkpoint identity changed')
    while not state.finished and len(state.history_)<cfg['profile_max_iterations']:
        if guard:
            guard()
        iteration=len(state.history_)+1
        if progress:
            progress(f'constrained EM {iteration}/{cfg["profile_max_iterations"]}')
        try:
            stats=expectation(data,state.param,phi,guard)
            if abs(stats['observed_loglik']-state.observed_loglik)>1e-7:
                raise FloatingPointError('Forward-only likelihood does not replay E-step likelihood')
            proposed=propose(stats,state.param,target,source,fixed,level)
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
        old=nuisance_vector(state.param,target,source,level); new=nuisance_vector(candidate,target,source,level)
        change=float(np.linalg.norm(new-old)/(1+np.linalg.norm(old)))
        if level>=2:
            nq=m if level==3 else 1
            change=max(float(np.linalg.norm(new[:-nq]-old[:-nq])/(1+np.linalg.norm(old[:-nq]))),
                float(np.linalg.norm(new[-nq:]-old[-nq:])/(1+np.linalg.norm(old[-nq:]))))
        ll_change=abs(ll-state.observed_loglik)/(1+abs(state.observed_loglik))
        state.consecutive=state.consecutive+1 if ll_change<1e-7 else 0
        constraint=float(np.max(abs(candidate['A'][:,target,source]-fixed)))
        if constraint>=1e-12:
            raise FloatingPointError('Tested edge constraint changed during profile optimization')
        state.history_.append(dict(iteration=iteration,observed_loglik=ll,previous_observed_loglik=state.observed_loglik,
            relative_likelihood_change=ll_change,nuisance_relative_change=change,gamma=gamma,spectral_radius=radius,
            unconstrained_Mstep_spectral_radius=first_radius,tested_edge_constraint_error=constraint,target_Q=float(candidate['Q'][target,target]),
            Q_floor_activated=bool(proposed['Q'][target,target]<=1e-8) if level>=2 else False))
        state.param,state.observed_loglik=candidate,ll
        if ll>state.best_ll:
            state.best_ll=ll; state.best_param=copy.deepcopy(candidate)
        state.converged=bool(state.consecutive>=3 and change<1e-6)
        state.finished=state.converged
        state.status='CONVERGED_LOCAL_PROFILE' if state.converged else None
        state.fit_wall_seconds_+=time.perf_counter()-start; state.fit_CPU_seconds_+=time.process_time()-cpu
        start,cpu=time.perf_counter(),time.process_time()
        save_model(state,path,digest)
    if not state.finished:
        state.finished=True; state.status='L1_MAXITER_REACHED' if level==1 else f'L{level}_MAXITER_REACHED'
        save_model(state,path,digest)
    chosen=state.param if state.converged else state.best_param; ll=state.observed_loglik if state.converged else state.best_ll
    return dict(completed=True,converged=state.converged,param=chosen,history=state.history_,n_iterations=len(state.history_),
        observed_loglik=float(ll),spectral_radius=float(var_companion_spectral_radius(chosen['A'])),profile_status=state.status,
        nuisance_vector=nuisance_vector(chosen,target,source,level),best_accepted_loglik=float(state.best_ll))


def complete_profile(data,target,source,fixed):
    p=len(data['A']); m=len(data['Q']); moments=observed_moments(data['x'],features(data),p)
    N=moments['N_eff']; gram,cross=joint_statistics(moments); G,H=gram/N,cross/N
    beta=cho_solve(cho_factor(G,lower=True),H).T
    beta[target]=constrained_row(G,H[:,target],edge_columns(source,p,m),fixed)
    design=np.hstack((moments['X_rows'],features(data)[p:])); residual=moments['x_rows']-design@beta.T
    q=np.sum(residual**2,axis=0)/N
    if np.any(q<=0):
        raise FloatingPointError('Complete-data likelihood is unbounded at zero residual variance')
    ll=float(-.5*N*np.sum(np.log(2*np.pi*q)+1.))
    param=unpack(beta,np.diag(q),p,m)
    return dict(completed=True,converged=True,param=param,history=[],n_iterations=0,observed_loglik=ll,
        spectral_radius=float(var_companion_spectral_radius(param['A'])),profile_status='EXACT_CONDITIONAL_COMPLETE_DATA_PROFILE',
        complete_data_N_eff=N,complete_data_conditions_on_initial_states=p,stability_constraint_enforced=False)

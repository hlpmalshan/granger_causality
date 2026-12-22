"""38A conditional equations with separate, safeguarded optimization drivers."""
import copy
import time
import numpy as np
from src.ssm.bq38_model import relative_change
from src.ssm.bq38_moments import centered_statistics
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed

STATE_FIELDS=('_beta_means_','A_mean_matrices_','A_row_covariances_','alpha_mean_','alpha_shape_',
    'alpha_rate_','B_matrices','Q')


def parameter_state(model):
    return {k:copy.deepcopy(getattr(model,k)) for k in STATE_FIELDS if hasattr(model,k)}


def restore(model,state):
    for key in STATE_FIELDS:
        if key not in state:
            model.__dict__.pop(key,None)
    for key,value in state.items():
        setattr(model,key,copy.deepcopy(value))


def changes(model,state):
    finite=np.isfinite(model.alpha_mean_)&np.isfinite(state['alpha_mean_'])
    return dict(A_relative_change=relative_change(model._beta_means_,state['_beta_means_']),
        alpha_relative_change=relative_change(model.alpha_mean_[finite],state['alpha_mean_'][finite]),
        B_relative_change=relative_change(np.hstack(model.B_matrices),np.hstack(state['B_matrices'])),
        Q_relative_change=relative_change(model.Q,state['Q']))


def objective(model,raw):
    return model.regression_elbo(centered_statistics(raw,np.hstack(model.B_matrices)))


def acceptable(new,old,tolerance):
    return bool(np.isfinite(new) and new>=old-tolerance*max(1.,abs(old)))


def squarem_A_alpha(model,stats,tolerance):
    """Norm-ratio SQUAREM in log-alpha, B/Q fixed throughout the proposal.

    The formula follows Du/Varadhan, https://arxiv.org/html/1810.11163.
    Rejection restores the exact ordinary A/alpha update, not an extrapolate.
    """
    before=parameter_state(model)
    raw=stats['raw_moments']
    mask=np.isfinite(model.alpha_mean_)&(model.alpha_mean_>0)
    eta0=np.log(model.alpha_mean_[mask])
    base_objective=objective(model,raw)
    model._update_q_A(stats)
    model._update_q_alpha()
    ordinary=parameter_state(model)
    eta1=np.log(model.alpha_mean_[mask])
    model._update_q_A(stats)
    model._update_q_alpha()
    eta2=np.log(model.alpha_mean_[mask])
    r=eta1-eta0
    v=eta2-2*eta1+eta0
    result=dict(squarem_proposed=1,squarem_accepted=0,squarem_rejected=0,fallback_count=0)
    try:
        nv=float(np.linalg.norm(v))
        if nv==0 or not np.isfinite(nv):
            raise FloatingPointError('Degenerate SQUAREM second difference')
        step=-max(1.,float(np.linalg.norm(r))/nv)
        eta=eta0-2*step*r+step*step*v
        with np.errstate(over='raise',invalid='raise',under='raise'):
            alpha=np.exp(eta)
        if not np.all(np.isfinite(alpha)&(alpha>0)):
            raise FloatingPointError('Invalid SQUAREM precision')
        restore(model,before)
        model.alpha_mean_[mask]=alpha
        model.alpha_rate_[mask]=model.alpha_shape_[mask]/alpha
        model._update_q_A(stats)
        radius=var_companion_spectral_radius(model.A_mean_matrices_)
        if radius>=.98:
            model.A_mean_matrices_,_,_=stabilize_A_matrices_if_needed(model.A_mean_matrices_,target_radius=.90)
            model._beta_means_=model._pack_A()
        if not np.all(np.isfinite(model._beta_means_)) or not acceptable(objective(model,raw),base_objective,tolerance):
            raise FloatingPointError('SQUAREM conditional objective safeguard')
        result.update(squarem_accepted=1,squarem_step=float(step),squarem_projected=bool(radius>=.98))
    except (FloatingPointError,np.linalg.LinAlgError,ValueError):
        restore(model,ordinary)
        result.update(squarem_rejected=1,fallback_count=1)
    return result


def conditional_cycle(model,stats,use_squarem=False,tolerance=1e-10):
    if not use_squarem or not hasattr(model,'A_row_covariances_'):
        return model.regression_step(stats),{}
    # Reuse the original complete B/Q/stability update while substituting only
    # its A/alpha block with the already safeguarded conditional proposal.
    before=parameter_state(model)
    result=squarem_A_alpha(model,stats,tolerance)
    old_A_update,old_alpha_update=model._update_q_A,model._update_q_alpha
    model._update_q_A=lambda unused:None
    model._update_q_alpha=lambda:None
    try:
        row=model.regression_step(stats)
    finally:
        model._update_q_A=old_A_update
        model._update_q_alpha=old_alpha_update
        # Do not serialize instance-level bound method overrides.
        del model.__dict__['_update_q_A']
        del model.__dict__['_update_q_alpha']
    row.update(changes(model,before))
    return row,result


def converged(row,model,tau_alpha,likelihood_tolerance=1e-6,patience=False):
    primary=(row['A_relative_change']<1e-4 and
        (not model.estimate_B_ or row['B_relative_change']<1e-4) and
        (not model.estimate_Q_ or row['Q_relative_change']<1e-4) and
        row['observed_log_likelihood_relative_change']<likelihood_tolerance)
    alpha=bool(getattr(model,'opt38_rank_patience_',0)>=20) if patience and model.active_sources is None else bool(row['alpha_relative_change']<tau_alpha)
    return bool(primary and alpha)


def fit_optimized(model,y,u,inner,tau_alpha,additional_budget,callback,objective_tolerance=1e-10,
                  use_squarem=False,patience=False):
    if not hasattr(model,'history_'):
        model.initialize_regression()
        model.A_mean_matrices_=model._unpack_A(model._beta_means_)
        model.fit_wall_seconds_,model.fit_CPU_seconds_,model.n_iter_=0.,0.,0
        callback(model)
    state=model._opt38_state
    origin=state['origin_iteration']
    model.converged_=False
    while len(model.history_)-origin<additional_budget:
        if model._pipeline_guard:
            model._pipeline_guard()
        start,cpu=time.perf_counter(),time.process_time()
        old=parameter_state(model)
        previous_likelihood=model.history_[-1].get('observed_log_likelihood') if model.history_ else None
        model.monitor_iteration_=len(model.history_)+1
        smooth=model.smooth(y,u,model.A_mean_matrices_)
        raw=smooth['sufficient_statistics']['raw_moments']
        # Historical initialization does not define q(A)'s covariance until
        # the first ordinary update. Its first finite objective initializes
        # the safeguard; every subsequent cycle has a comparable predecessor.
        base_objective=objective(model,raw) if hasattr(model,'A_row_covariances_') else None
        cycle_rows=[]
        accepted_cycles=0
        for index in range(inner):
            prior=parameter_state(model)
            qevents=len(model.Q_floor_activations_)
            bdiag=len(model.B_solve_diagnostics_)
            # Recenter the same frozen raw moments with the CURRENT B.
            stats=smooth['sufficient_statistics'] if index==0 else centered_statistics(raw,np.hstack(model.B_matrices))
            row,squarem=conditional_cycle(model,stats,use_squarem,objective_tolerance)
            model.history_.pop()
            event=dict(row,**squarem,outer_iteration=len(model.history_)-origin+1,inner_iteration=index+1)
            # INNER1 retains the original complete M-step. SQUAREM's A/alpha
            # block has its own pre-B/Q safeguard and exact ordinary fallback.
            accepted=((inner==1) or
                (base_objective is None and np.isfinite(row['ELBO'])) or
                (base_objective is not None and acceptable(row['ELBO'],base_objective,objective_tolerance)))
            event.update(conditional_objective_before=base_objective,inner_cycle_accepted=bool(accepted))
            state['inner_trace'].append(event)
            state['total_inner_cycles']+=1
            for key in ('squarem_proposed','squarem_accepted','squarem_rejected','fallback_count'):
                state[key]=state.get(key,0)+squarem.get(key,0)
            if not accepted:
                restore(model,prior)
                del model.Q_floor_activations_[qevents:]
                del model.B_solve_diagnostics_[bdiag:]
                state['inner_rejections']+=1
                break
            accepted_cycles+=1
            cycle_rows.append(event)
            base_objective=row['ELBO']
            if all(row[k]<1e-5 for k in ('A_relative_change','alpha_relative_change')) and (
                not model.estimate_B_ or row['B_relative_change']<1e-5) and (
                not model.estimate_Q_ or row['Q_relative_change']<1e-5):
                break
        if not accepted_cycles:
            model.opt38_failure_='CONDITIONAL_OBJECTIVE_SAFEGUARD_STALL'
            model.fit_wall_seconds_+=time.perf_counter()-start
            model.fit_CPU_seconds_+=time.process_time()-cpu
            return model
        final=model.smooth(y,u,model.A_mean_matrices_)
        likelihood=float(final['log_likelihood'])
        row=dict(cycle_rows[-1],**changes(model,old),iteration=len(model.history_)+1,
            observed_log_likelihood=likelihood,
            observed_log_likelihood_relative_change=abs(likelihood-previous_likelihood)/max(abs(previous_likelihood),1.)
                if previous_likelihood is not None else float('inf'),
            inner_cycles_accepted=accepted_cycles,objective_kind='historical conditional objective; fixed raw posterior moments')
        model.history_.append(row)
        model.n_iter_=len(model.history_)
        model.smoothed_state_mean_=final['smoother']['x_smooth'][:,:model.n_states].copy()
        model.filtered_state_mean_=final['filter']['x_filt'][:,:model.n_states].copy()
        if model.active_sources is None:
            alpha=model.alpha_mean_.copy()
            np.fill_diagonal(alpha,np.inf)
            ranking=np.argsort(np.log(alpha),axis=1,kind='stable')[:,:8]
            previous=getattr(model,'opt38_last_rank_',None)
            model.opt38_rank_patience_=getattr(model,'opt38_rank_patience_',0)+1 if (
                previous is not None and np.array_equal(np.sort(ranking),np.sort(previous))) else 1
            model.opt38_last_rank_=ranking
            row['alpha_rank_membership_patience']=model.opt38_rank_patience_
        model.converged_=converged(row,model,tau_alpha,patience=patience)
        model.fit_wall_seconds_+=time.perf_counter()-start
        model.fit_CPU_seconds_+=time.process_time()-cpu
        callback(model)
        if model.converged_:
            break
    return model

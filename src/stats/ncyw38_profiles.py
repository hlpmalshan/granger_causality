"""Gated fixed-nuisance scalar profiles; no EM, p-values or stability projection."""
import time
import numpy as np
from scipy.optimize import minimize_scalar
from src.ssm.ncyw38_likelihood import observed_loglikelihood
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model


class ProfileState:
    def __init__(self,values,identity):
        self.values,self.identity=values,identity
        self.history_=list(values); self.fit_wall_seconds_=self.fit_CPU_seconds_=0.


def likelihood_cache(path,digest,identity,on_evaluation=None):
    saved=load_model(path,digest)
    if saved is not None and saved.identity!=identity:
        raise ValueError('Profile checkpoint parameter/data identity changed')
    values={} if saved is None else saved.values
    def cached(amplitude,calculate):
        token=float(amplitude).hex()
        if token not in values:
            values[token]=calculate(); save_model(ProfileState(values,identity),path,digest)
        if on_evaluation:
            on_evaluation(amplitude)
        return values[token]
    return cached


def profile_direction(y,drive,anchor_A,C,Q,R,target,source,direction,options,null_loglik=None,guard=None,cache=None,likelihood=observed_loglikelihood):
    started=time.perf_counter(); anchor_A=np.asarray(anchor_A).copy(); direction=np.asarray(direction,dtype=float)
    norm=float(np.linalg.norm(direction)); evaluations=[]
    if not np.isfinite(norm) or norm==0:
        return dict(profile_status='NA_NO_FINITE_NC_DIRECTION',profile_c_hat=np.nan,profile_delta_loglik=np.nan,
            profile_loglik_null=null_loglik,profile_loglik_best=np.nan,profile_optimizer_success=False,profile_runtime=time.perf_counter()-started)
    unit=direction/norm
    def evaluate(c):
        c=float(c)
        def calculate():
            if guard:
                guard()
            A=anchor_A.copy(); A[:,target,source]+=c*unit
            radius=float(var_companion_spectral_radius(A))
            if radius>=1:
                return dict(c=c,radius=radius,loglik=np.nan,status='REJECTED_UNSTABLE')
            try:
                ll=float(null_loglik) if c==0 and null_loglik is not None else likelihood(y,drive,A,C,Q,R,guard)
                return dict(c=c,radius=radius,loglik=ll,status='VALID')
            except (np.linalg.LinAlgError,FloatingPointError) as error:
                return dict(c=c,radius=radius,loglik=np.nan,status='NUMERICAL_FAILURE: '+str(error))
        result=calculate() if cache is None else cache(c,calculate)
        evaluations.append(result)
        return result
    null=evaluate(0.)
    if not np.isfinite(null['loglik']):
        raise FloatingPointError('Historical fixed-nuisance null likelihood is unavailable')
    upper=2*max(norm,.05); expansions=0; optimization=[]
    while True:
        # Explicit endpoints are essential: bounded optimizers do not normally
        # return a boundary exactly. The fixed interior checks also retain a
        # finite feasible point if other amplitudes are rejected for stability.
        for c in (upper,min(norm,upper),min(.05,upper)):
            evaluate(c)
        def objective(c):
            value=evaluate(c)['loglik']
            # scipy's parabolic interpolation needs finite arithmetic. Every
            # rejected point is strictly worse than the always-feasible null,
            # and is still excluded from the final best-likelihood comparison.
            return -value if np.isfinite(value) else -null['loglik']+max(1.,abs(null['loglik']))
        result=minimize_scalar(objective,bounds=(0.,upper),method='bounded',options=dict(xatol=options['xatol'],maxiter=options['maxiter']))
        point=next((r for r in reversed(evaluations) if r['c']==float(result.x)),None)
        point=evaluate(result.x) if point is None else point
        optimization.append(dict(success=bool(result.success and np.isfinite(point['loglik'])),x=float(result.x),fun=float(result.fun),nfev=int(result.nfev),upper=upper))
        finite=[r for r in evaluations if np.isfinite(r['loglik'])]
        best=max(finite,key=lambda r:(r['loglik'],-r['c']))
        if best['c']==upper and expansions<options['maximum_upper_expansions']:
            upper*=2; expansions+=1
        else:
            break
    tolerance=options['flat_relative_likelihood_tolerance']*max(1.,abs(null['loglik']))
    best=max((r for r in evaluations if np.isfinite(r['loglik'])),key=lambda r:(r['loglik'],-r['c']))
    success=bool(any(r['success'] and np.isfinite(r['fun']) for r in optimization))
    return dict(profile_status='PROFILE_DIAGNOSTIC_ONLY',profile_c_hat=best['c'],profile_loglik_null=null['loglik'],
        profile_loglik_best=best['loglik'],profile_delta_loglik=best['loglik']-null['loglik'],profile_spectral_radius_best=best['radius'],
        profile_evidence_tolerance=tolerance,profile_gain_beyond_numerical_tolerance=bool(best['loglik']-null['loglik']>tolerance),
        profile_optimizer_success=success,profile_upper_final=upper,profile_upper_expansions=expansions,
        profile_boundary_limited=best['c']==upper,profile_evaluations=len(evaluations),
        profile_unstable_evaluations=sum(r['status']=='REJECTED_UNSTABLE' for r in evaluations),
        profile_runtime=time.perf_counter()-started,profile_lag_shape=unit.tolist(),profile_optimization=optimization,evaluations=evaluations)

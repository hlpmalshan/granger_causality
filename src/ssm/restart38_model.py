"""Unchanged 38A M-steps with a gated exact E-step and bounded continuation."""
import copy
import time
import numpy as np
from src.ssm.bq38_model import DenseBQ,RefitBQ,NuisanceMixin,make_model as original_model
from src.ssm.compact84_model import moment_key
from src.ssm.vb_ard_varx_ssm import HybridVBARDVARXSSMFixedBKnownC
from src.ssm.bq38_moments import posterior_moments
from src.ssm.restart38_drive import lagged_input_features,compute_exogenous_drive
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.hybrid_gp_refit import array_hash


class ConvergenceFailure(RuntimeError):
    pass


def strict_converged(row,estimate_B,estimate_Q):
    return bool(row['A_relative_change']<1e-4 and row['alpha_relative_change']<1e-4 and
        (not estimate_B or row.get('B_relative_change',float('inf'))<1e-4) and
        (not estimate_Q or row.get('Q_relative_change',float('inf'))<1e-4) and
        row.get('observed_log_likelihood_relative_change',float('inf'))<1e-6)


def extension_gate(history,estimate_B,estimate_Q):
    row=history[-1]
    delta=float(row['alpha_relative_change'])
    primary=bool(row['A_relative_change']<1e-4 and
        (not estimate_B or row.get('B_relative_change',float('inf'))<1e-4) and
        (not estimate_Q or row.get('Q_relative_change',float('inf'))<1e-4) and
        row.get('observed_log_likelihood_relative_change',float('inf'))<1e-6)
    result=dict(iteration=len(history),alpha_change=delta,primary_quantities_converged=primary,
        alpha_in_extension_band=bool(1e-4<delta<=2e-4),history_sufficient=len(history)>=51)
    if len(history)>=51:
        values=np.asarray([r['alpha_relative_change'] for r in history[-50:]],dtype=float)
        finite=bool(np.all(np.isfinite(values)&(values>0)))
        x=np.arange(50,dtype=float)-24.5
        logs=np.log(values) if finite else None
        slope=float(x@(logs-logs.mean())/(x@x)) if finite else float('nan')
        progress_A=bool(delta<=.95*history[-51]['alpha_relative_change'])
        progress_B=bool(np.isfinite(slope) and slope<0)
        median=float(np.median(values))
        maximum=float(np.max(values[-20:]))
        result.update(alpha_change_50_back=float(history[-51]['alpha_relative_change']),
            alpha_log_trend_slope=slope,endpoint_progress_at_least_5pct=progress_A,negative_log_slope=progress_B,
            median_previous_50=median,max_final_20=maximum,no_major_upward_excursion=bool(maximum<=1.25*median))
    else:
        result.update(endpoint_progress_at_least_5pct=False,negative_log_slope=False,no_major_upward_excursion=False)
    result['extension_granted']=bool(primary and result['alpha_in_extension_band'] and
        result['history_sufficient'] and result['no_major_upward_excursion'] and
        (result['endpoint_progress_at_least_5pct'] or result['negative_log_slope']))
    return result


def sufficient_statistics(model,raw,u):
    stats=HybridVBARDVARXSSMFixedBKnownC._compute_posterior_sufficient_statistics(model,raw,u)
    stats['raw_moments']=posterior_moments(raw,u,model.nb,model.n_states)
    return stats


class RestartMixin:
    def __getstate__(self):
        return {k:v for k,v in super().__getstate__().items() if not k.startswith('_restart38_cache')}

    def smooth(self,y,u,A_matrices):
        if self.restart38_solver_=='DENSE_HISTORICAL':
            return NuisanceMixin.smooth(self,y,u,A_matrices)
        key=moment_key(self,y,u,A_matrices)
        if getattr(self,'_bq38_cache_key',None)==key and getattr(self,'_bq38_cache_result',None) is not None:
            self.smoother_cache_hits_=getattr(self,'smoother_cache_hits_',0)+1
            return self._bq38_cache_result
        self._bq38_cache_result=None
        self._refresh_companion(A_matrices)
        u_key=array_hash(np.asarray(u))
        if getattr(self,'_restart38_cache_u_key',None)!=u_key:
            self._restart38_cache_u_key=u_key
            self._restart38_cache_design=lagged_input_features(u,self.nb)
            self._restart38_cache_drive=None
        drive=getattr(self,'_restart38_cache_drive',None)
        B_key=array_hash(np.asarray(self.B_matrices))
        if self.estimate_B_ or drive is None or getattr(self,'_restart38_cache_B_key',None)!=B_key:
            drive=compute_exogenous_drive(self.B_matrices,self._restart38_cache_design)
            if not self.estimate_B_:
                self._restart38_cache_drive=drive
                self._restart38_cache_B_key=B_key
        raw=drive_smoother(y,drive,A_matrices,self.C,self.Q,self.R,self.restart38_solver_,False,
            self._pipeline_monitor,self._pipeline_prefix,getattr(self,'monitor_iteration_',0),self._pipeline_guard)
        start=time.perf_counter()
        stats=sufficient_statistics(self,raw,u)
        seconds=time.perf_counter()-start
        self._add_time('sufficient_statistics_seconds',seconds)
        profile={**raw.get('profile',{}),'sufficient_statistics_seconds':seconds}
        profile['total_E_step_seconds']=profile.get('total_E_step_seconds',sum(raw['timing'].values()))+seconds
        self.restart38_E_profiles_.append(profile)
        result={k:raw[k] for k in ('log_likelihood','timing','SPD_Cholesky_fallback_count')}
        result.update(filter={'x_filt':raw['filter']['x_filt']},smoother={'x_smooth':raw['smoother']['x_smooth']},
            sufficient_statistics=stats)
        self._bq38_cache_key,self._bq38_cache_result=key,result
        self.actual_smoother_calls_=getattr(self,'actual_smoother_calls_',0)+1
        if raw.get('runtime_fallback'):
            self.restart38_solver_fallbacks_.append(dict(iteration=getattr(self,'monitor_iteration_',0),
                reason=raw.get('fallback_reason')))
        for name,seconds in raw['timing'].items():
            self._add_time(name,seconds)
        return result

    def fit_latent(self,y,u,checkpoint=None,step_limit=None):
        if not hasattr(self,'history_'):
            self.initialize_regression()
            self.A_mean_matrices_=self._unpack_A(self._beta_means_)
            self.fit_wall_seconds_,self.fit_CPU_seconds_,self.n_iter_=0.,0.,0
            if checkpoint:
                checkpoint(self)
        self.converged_=bool(self.history_ and strict_converged(self.history_[-1],self.estimate_B_,self.estimate_Q_))
        origin=len(self.history_)
        while not self.converged_:
            if step_limit is not None and len(self.history_)-origin>=step_limit:
                break
            if len(self.history_)>=1200 and not self.restart38_extension_granted_:
                if checkpoint:
                    checkpoint(self)
                gate=extension_gate(self.history_,self.estimate_B_,self.estimate_Q_)
                self.restart38_extension_log_.append(gate)
                self.restart38_extension_granted_=gate['extension_granted']
                if checkpoint:
                    checkpoint(self)
                if not gate['extension_granted']:
                    raise ConvergenceFailure('38A_R_TRUE_CONVERGENCE_FAILURE: extension denied at iteration 1200')
            if len(self.history_)>=1600:
                if checkpoint:
                    checkpoint(self)
                raise ConvergenceFailure('38A_R_TRUE_CONVERGENCE_FAILURE: iteration 1600 reached')
            if self._pipeline_guard:
                self._pipeline_guard()
            self.monitor_iteration_=len(self.history_)+1
            wall,cpu=time.perf_counter(),time.process_time()
            smooth=self.smooth(y,u,self.A_mean_matrices_)
            stats=self._compute_posterior_sufficient_statistics(smooth,u)
            previous=self.history_[-1].get('observed_log_likelihood') if self.history_ else None
            row=self.regression_step(stats)
            final=self.smooth(y,u,self.A_mean_matrices_)
            likelihood=float(final['log_likelihood'])
            change=abs(likelihood-previous)/max(abs(previous),1.) if previous is not None else float('inf')
            row.update(observed_log_likelihood=likelihood,observed_log_likelihood_relative_change=float(change),
                objective_kind='conditional regression ELBO; observed likelihood governs convergence')
            self.smoothed_state_mean_=final['smoother']['x_smooth'][:,:self.n_states].copy()
            self.filtered_state_mean_=final['filter']['x_filt'][:,:self.n_states].copy()
            self.converged_=strict_converged(row,self.estimate_B_,self.estimate_Q_)
            self.n_iter_=len(self.history_)
            self.fit_wall_seconds_+=time.perf_counter()-wall
            self.fit_CPU_seconds_+=time.process_time()-cpu
            if checkpoint:
                checkpoint(self)
        return self


class RestartDense(RestartMixin,DenseBQ):
    pass


class RestartRefit(RestartMixin,RefitBQ):
    pass


def convert_model(parent,solver,monitor,guard=None):
    cls=RestartDense if parent.active_sources is None else RestartRefit
    model=cls.__new__(cls)
    state=copy.deepcopy(parent.__getstate__())
    if hasattr(model,'__setstate__'):
        model.__setstate__(state)
    else:
        model.__dict__.update(state)
    model.restart38_solver_=solver
    model.restart38_extension_granted_=getattr(model,'restart38_extension_granted_',False)
    model.restart38_extension_log_=getattr(model,'restart38_extension_log_',[])
    model.restart38_solver_fallbacks_=getattr(model,'restart38_solver_fallbacks_',[])
    model.restart38_E_profiles_=getattr(model,'restart38_E_profiles_',[])
    model.tol_objective=1e-6
    model.max_iter=1600
    model.attach_monitor(monitor,'38A_R',guard)
    return model


def make_model(data,method,cell,config,solver,monitor,support=None,guard=None,q_start=.5):
    parent=original_model(data,method,cell,config,monitor,support,guard,q_start)
    return convert_model(parent,solver,monitor,guard)

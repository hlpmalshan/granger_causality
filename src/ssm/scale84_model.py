"""Instrumentation around validated 37G inference; numerical updates are inherited."""
from contextlib import contextmanager
import time
import numpy as np
from src.ssm.gp_moment_meg import MomentMEG
from src.ssm.multiscore_refit import MultiscoreGPRefit
from src.ssm.scale84_smoother import monitored_smoother


@contextmanager
def stability_timers(monitor,prefix):
    import src.ssm.gp_group_ard as group
    import src.ssm.gp_moment_meg as moment
    saved=[]
    for module in (group,moment):
        for attribute,label in (("var_companion_spectral_radius","STABILITY_CHECK"),("stabilize_A_matrices_if_needed","STABILITY_PROJECTION")):
            original=getattr(module,attribute)
            def timed(*args,_original=original,_label=label,**kwargs):
                with monitor.timer(prefix+"/"+_label):
                    return _original(*args,**kwargs)
            saved.append((module,attribute,original))
            setattr(module,attribute,timed)
    try:
        yield
    finally:
        for module,attribute,original in saved:
            setattr(module,attribute,original)


class MonitoringMixin:
    def attach_monitor(self,monitor,prefix,guard=None):
        self._pipeline_monitor=monitor
        self._pipeline_prefix=prefix
        self._pipeline_guard=guard

    def __getstate__(self):
        return {key:value for key,value in super().__getstate__().items() if not key.startswith("_pipeline_")}

    def _timed(self,name):
        return self._pipeline_monitor.timer(self._pipeline_prefix+"/"+name,iteration=getattr(self,"monitor_iteration_",0))

    def initialize_regression(self):
        with self._timed("INITIALIZATION"):
            return super().initialize_regression()

    def _compute_posterior_sufficient_statistics(self,smooth_result,u):
        with self._timed("SUFFICIENT_STATISTICS"):
            return super()._compute_posterior_sufficient_statistics(smooth_result,u)

    def _update_q_A(self,stats):
        with self._timed("A_ROW_UPDATES"):
            return super()._update_q_A(stats)

    def _update_q_alpha(self):
        with self._timed("ALPHA_UPDATE"):
            return super()._update_q_alpha()

    def regression_elbo(self,stats):
        with self._timed("ELBO_OR_OBJECTIVE"):
            return super().regression_elbo(stats)

    def smooth(self,y,u,A_matrices):
        A=np.asarray(A_matrices)
        result=getattr(self,"_smooth_cache_result",None)
        same=getattr(self,"_smooth_cache_y",None) is y and getattr(self,"_smooth_cache_u",None) is u
        if result is not None and same and np.array_equal(A,self._smooth_cache_A):
            self.smoother_cache_hits_=getattr(self,"smoother_cache_hits_",0)+1
            return result
        self._smooth_cache_result=None
        del result
        self._refresh_companion(A_matrices)
        result=monitored_smoother(y,u,self.F,self.G,self.Q_aug,self.R,self.C_aug,self.nb,
            self._pipeline_monitor,self._pipeline_prefix,getattr(self,"monitor_iteration_",0),self._pipeline_guard)
        self._smooth_cache_A,self._smooth_cache_y,self._smooth_cache_u=A.copy(),y,u
        self._smooth_cache_result=result
        self.actual_smoother_calls_=getattr(self,"actual_smoother_calls_",0)+1
        self.smoother_Cholesky_fallbacks_=getattr(self,"smoother_Cholesky_fallbacks_",0)+result["SPD_Cholesky_fallback_count"]
        for key,value in result["timing"].items():
            self._add_time(key,value)
        return result

    def fit_latent(self,y,u,checkpoint=None):
        # Same arithmetic and operation order as GPGroupARDLatent.fit_latent;
        # only contexts, guard checks and diagnostic rows have been added.
        if not hasattr(self,"history_"):
            self.initialize_regression()
            self.A_mean_matrices_=self._unpack_A(self._beta_means_)
            self.fit_wall_seconds_,self.fit_CPU_seconds_=0.,0.
            self.n_iter_=0
            if checkpoint:
                checkpoint(self)  # Valid initialization if the first smoother hits a hard cap.
        with stability_timers(self._pipeline_monitor,self._pipeline_prefix):
            while len(self.history_)<self.max_iter and not self.converged_:
                self.monitor_iteration_=len(self.history_)+1
                if self._pipeline_guard:
                    self._pipeline_guard()
                wall,cpu=time.perf_counter(),time.process_time()
                sm_start=time.perf_counter()
                smooth=self.smooth(y,u,self.A_mean_matrices_)
                stats=self._compute_posterior_sufficient_statistics(smooth,u)
                smoother_seconds=time.perf_counter()-sm_start
                del smooth
                row=self.regression_step(stats)
                sm_start=time.perf_counter()
                with self._timed("FINAL_SMOOTHER"):
                    smooth=self.smooth(y,u,self.A_mean_matrices_)
                smoother_seconds+=time.perf_counter()-sm_start
                with self._timed("CONVERGENCE_CHECK"):
                    objective=float(smooth["log_likelihood"])
                    old=self.history_[-2]["observed_log_likelihood"] if len(self.history_)>1 else None
                    relative=abs(objective-old)/max(abs(old),1.) if old is not None else np.inf
                    self.converged_=bool(row["A_relative_change"]<self.tol_A_change and
                        row["alpha_relative_change"]<self.tol_alpha_change and relative<self.tol_objective)
                    row.update(observed_log_likelihood=objective,observed_log_likelihood_relative_change=float(relative),
                        objective_kind="conditional regression ELBO, not an observed-data ELBO",Kalman_RTS_seconds=smoother_seconds,smoother_calls=2)
                    self.smoothed_state_mean_=smooth["smoother"]["x_smooth"][:,:self.n_states].copy()
                    self.filtered_state_mean_=smooth["filter"]["x_filt"][:,:self.n_states].copy()
                    del smooth
                self.fit_wall_seconds_+=time.perf_counter()-wall
                self.fit_CPU_seconds_+=time.process_time()-cpu
                self.n_iter_=len(self.history_)
                if checkpoint:
                    checkpoint(self)
                latest=self._pipeline_monitor.latest
                self._pipeline_monitor.iteration(iteration=self.n_iter_,iteration_wall_seconds=time.perf_counter()-wall,
                    cumulative_wall_seconds=self.fit_wall_seconds_,objective=row["ELBO"],relative_parameter_change=row["A_relative_change"],
                    spectral_radius=row["spectral_radius_before_projection"],number_active_groups=int(np.sum(np.isfinite(self.alpha_mean_))),
                    RSS_GiB=latest.get("RSS_bytes",0)/2**30,process_CPU_core_equivalents=latest.get("CPU_core_equivalents",0))
        self._smooth_cache_result=None
        return self


class Scale84Dense(MonitoringMixin,MomentMEG):
    pass


class Scale84Refit(MonitoringMixin,MultiscoreGPRefit):
    pass


def make_model(data,method,config,monitor,support=None,guard=None):
    kwargs={"na":5,"nb":3,"C":data["C"],"B_matrices":data["B"],"Q":data["Q"],"R":data["R"],
        "max_iter":config["maximum_iterations"],"tol_A_change":1e-4,"tol_alpha_change":1e-4,"tol_objective":1e-4,
        "a0":.001,"b0":.001,"diagonal_prior_precision":1e-4,"posterior_jitter":1e-8}
    if method=="IND-DENSE":
        model=Scale84Dense(kernel=None,**kwargs)
    elif method in ("IND-HARD-REFIT","G2_TDC_025") and support is not None:
        model=Scale84Refit(support=support,kernel=None if method=="IND-HARD-REFIT" else np.asarray(config["kernel_matrix"]),**kwargs)
    else:
        raise ValueError("37H allows only IND-DENSE, IND-HARD-REFIT and the frozen G2_TDC_025")
    prefix={"IND-DENSE":"IND_DENSE","IND-HARD-REFIT":"IND_HARD_REFIT","G2_TDC_025":"G2_TDC_025_REFIT"}[method]
    model.attach_monitor(monitor,prefix,guard)
    return model

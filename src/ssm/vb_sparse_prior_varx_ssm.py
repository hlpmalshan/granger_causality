"""Level-1 Hybrid Kalman VB VARX with a pluggable sparse A prior."""
from __future__ import annotations

import time
import numpy as np

from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.vb_ard_varx_ssm_bq_controls import HybridVBARDVARXSSMKnownCWithBQControls
from src.ssm.sparse_a_priors import SparseAPrior


class HybridVBSparsePriorVARXSSMKnownC(HybridVBARDVARXSSMKnownCWithBQControls):
    """Keep the practical B/Q/smoother pipeline fixed and replace only q(A)'s prior."""

    def __init__(self, *args, sparse_prior: SparseAPrior, tol_prior_change=None, **kwargs):
        if not isinstance(sparse_prior, SparseAPrior):
            raise TypeError("sparse_prior must implement SparseAPrior.")
        self.sparse_prior = sparse_prior
        super().__init__(*args, **kwargs)
        self.tol_prior_change = (self.tol_alpha_change if tol_prior_change is None
                                 else float(tol_prior_change))

    def _update_sparse_prior(self):
        result = self.sparse_prior.update(self._beta_means_, self.A_row_covariances_)
        means,covariances=self.sparse_prior.unconditional_A_moments(
            self._beta_means_,self.A_row_covariances_)
        if means.shape!=self._beta_means_.shape or len(covariances)!=self.n_states:
            raise ValueError("Sparse prior returned incompatible unconditional A moments.")
        if not np.all(np.isfinite(means)) or not all(np.all(np.isfinite(value)) for value in covariances):
            raise FloatingPointError("Sparse prior returned non-finite unconditional A moments.")
        self._beta_means_=means;self.A_row_covariances_=covariances
        self.A_mean_matrices_=self._unpack_A(means)
        self.alpha_mean_ = self.sparse_prior.prior_precision_blocks()
        self.prior_precision_matrix_ = self.alpha_mean_.copy()
        self.alpha_shape_ = np.full_like(self.alpha_mean_, np.nan)
        self.alpha_rate_ = np.full_like(self.alpha_mean_, np.nan)
        self.alpha_log_mean_ = np.log(self.alpha_mean_)
        return result

    def get_edge_scores(self):
        rows=[]
        for target in range(self.n_states):
            for source in range(self.n_states):
                if source==target: continue
                cols=self._source_columns(source);mean=self._beta_means_[target,cols]
                cov=self.A_row_covariances_[target][np.ix_(cols,cols)]
                row={"target":target,"source":source,
                    "posterior_mean_group_norm":float(np.linalg.norm(mean)),
                    "posterior_second_moment_group_norm":float(mean@mean+np.trace(cov)),
                    "group_posterior_covariance_trace":float(np.trace(cov)),
                    "group_snr_score":float(np.sqrt(max(mean@np.linalg.pinv(cov)@mean,0.)))}
                row.update(self.sparse_prior.edge_score(target,source));rows.append(row)
        return rows

    def fit(self,y,u,resume_state=None):
        y,u=np.asarray(y,float),np.asarray(u,float);u=u[:,None] if u.ndim==1 else u
        if resume_state is None:
            self.B_matrices=self._initialize_B(y,u);self.B_initial_matrices_=[B.copy() for B in self.B_matrices]
            A=self._initial_A()
            if self.initial_Q is not None:
                self.Q=np.diag(np.diag(self.initial_Q));self.Q_initialization_mode_="warm_start_previous_window"
            elif self.estimate_Q:
                self.Q=self._proxy_residual_Q(y,u,A,self.B_matrices);self.Q_initialization_mode_="pinv_proxy_transition_residual_diag"
            else:self.Q_initialization_mode_="fixed_true_Q"
            self.Q_initial_=self.Q.copy();previous_objective=None;iteration_offset=0
        else:
            A=[np.asarray(value,float).copy() for value in resume_state["A_mean_matrices"]]
            self.B_matrices=[np.asarray(value,float).copy() for value in resume_state["B_matrices"]]
            self.B_initial_matrices_=[value.copy() for value in self.B_matrices]
            self.Q=np.asarray(resume_state["Q"],float).copy();self.Q_initial_=self.Q.copy()
            self.B_initialization_mode_="resumed_checkpoint";self.Q_initialization_mode_="resumed_checkpoint"
            previous_objective=resume_state.get("objective");iteration_offset=int(resume_state.get("total_iterations",0))
        self.sparse_prior.initialize(self.n_states,self.na,self.random_state)
        if resume_state is not None:self.sparse_prior.load_state_dict(resume_state["sparse_prior_state"])
        self.alpha_mean_=self.sparse_prior.prior_precision_blocks()
        self.prior_precision_matrix_=self.alpha_mean_.copy()
        names=("objective_history_","A_change_history_","B_change_history_","Q_change_history_",
          "alpha_change_history_","prior_change_history_","A_absolute_change_history_",
          "B_absolute_change_history_","Q_absolute_change_history_","alpha_absolute_change_history_",
          "loglike_absolute_change_history_","loglike_relative_change_history_","A_mean_history_",
          "B_matrices_history_","Q_candidate_history_","Q_history_","alpha_mean_history_",
          "spectral_radius_history_","expected_transition_sse_history_","rescaling_history_",
          "spectral_radius_before_rescaling_history_","spectral_radius_after_rescaling_history_",
          "rescaling_factor_history_","prior_objective_history_","prior_inner_iterations_history_",
          "kalman_runtime_history_","A_update_runtime_history_","prior_update_runtime_history_",
          "B_update_runtime_history_","Q_update_runtime_history_","scale_trajectory_history_")
        for name in names:setattr(self,name,[])
        self.converged_=False;offdiag=~np.eye(self.n_states,dtype=bool);previous_Szz=(None if resume_state is None or "last_Szz" not in resume_state else np.asarray(resume_state["last_Szz"],float).copy())
        for iteration in range(self.max_iter):
            started=time.perf_counter();smooth=self.smooth(y,u,A);stats=self._compute_posterior_sufficient_statistics(smooth,u)
            self.kalman_runtime_history_.append(time.perf_counter()-started)
            smoother_statistic_change=(np.nan if previous_Szz is None else float(np.linalg.norm(stats["S_zz"]-previous_Szz)/max(np.linalg.norm(previous_Szz),1e-12)))
            previous_Szz=stats["S_zz"].copy();self._last_Szz_=previous_Szz.copy()
            old_beta=self._pack_A(A);old_B=np.asarray(self.B_matrices).copy();old_Q=self.Q.copy()
            old_prior=self.sparse_prior.posterior_state().copy();old_precision=self.alpha_mean_.copy()
            started=time.perf_counter();self._update_q_A(stats);self.A_update_runtime_history_.append(time.perf_counter()-started)
            radius_before=var_companion_spectral_radius(self.A_mean_matrices_);rescaled=radius_before>=.98
            radius_after,scale=radius_before,1.
            if rescaled:
                self.A_mean_matrices_,radius_after,scale=stabilize_A_matrices_if_needed(self.A_mean_matrices_,target_radius=.90)
                self._beta_means_=self._pack_A(self.A_mean_matrices_)
            started=time.perf_counter();prior_result=self._update_sparse_prior();self.prior_update_runtime_history_.append(time.perf_counter()-started)
            prior_components=self.sparse_prior.change_diagnostics(old_prior)
            started=time.perf_counter();self._update_B(smooth,u);self.B_update_runtime_history_.append(time.perf_counter()-started)
            started=time.perf_counter();candidate,Q_after=self._update_Q(smooth,u);self.Q_update_runtime_history_.append(time.perf_counter()-started)
            A=[matrix.copy() for matrix in self.A_mean_matrices_]
            started=time.perf_counter();self.smooth_result_=self.smooth(y,u,A);self.kalman_runtime_history_[-1]+=time.perf_counter()-started
            objective=float(self.smooth_result_["log_likelihood"])
            A_abs=float(np.linalg.norm(self._beta_means_-old_beta));B_abs=float(np.linalg.norm(np.asarray(self.B_matrices)-old_B));Q_abs=float(np.linalg.norm(self.Q-old_Q))
            prior_state=self.sparse_prior.posterior_state();prior_abs=float(np.linalg.norm(prior_state-old_prior))
            precision_abs=float(np.linalg.norm(self.alpha_mean_[offdiag]-old_precision[offdiag]))
            changes=(A_abs/max(np.linalg.norm(old_beta),1e-12),B_abs/max(np.linalg.norm(old_B),1e-12),
                     Q_abs/max(np.linalg.norm(old_Q),1e-12),prior_abs/max(np.linalg.norm(old_prior),1e-12))
            ll_abs=np.inf if previous_objective is None else abs(objective-previous_objective);ll_rel=np.inf if previous_objective is None else ll_abs/max(abs(previous_objective),1.)
            self.objective_history_.append(objective)
            for name,value in zip(("A_change_history_","B_change_history_","Q_change_history_","alpha_change_history_"),changes):getattr(self,name).append(float(value))
            self.prior_change_history_.append(float(changes[3]))
            for name,value in zip(("A_absolute_change_history_","B_absolute_change_history_","Q_absolute_change_history_","alpha_absolute_change_history_"),(A_abs,B_abs,Q_abs,precision_abs)):getattr(self,name).append(value)
            self.loglike_absolute_change_history_.append(ll_abs);self.loglike_relative_change_history_.append(ll_rel)
            self.A_mean_history_.append(np.asarray(A).copy());self.B_matrices_history_.append(np.asarray(self.B_matrices).copy())
            self.Q_candidate_history_.append(candidate.copy());self.Q_history_.append(Q_after.copy());self.alpha_mean_history_.append(self.alpha_mean_.copy())
            self.spectral_radius_history_.append(var_companion_spectral_radius(A));self.rescaling_history_.append(bool(rescaled))
            self.spectral_radius_before_rescaling_history_.append(float(radius_before));self.spectral_radius_after_rescaling_history_.append(float(radius_after));self.rescaling_factor_history_.append(float(scale))
            self.expected_transition_sse_history_.append(self._expected_transition_sse(stats));self.prior_objective_history_.append(float(prior_result["objective"]));self.prior_inner_iterations_history_.append(int(prior_result["inner_iterations"]))
            Q_ok=True if not self.estimate_Q else changes[2]<self.tol_Q_change
            flags={"converged_A_component":changes[0]<self.tol_A_change,"converged_B_component":changes[1]<self.tol_B_change,
                "converged_Q_component":Q_ok,"converged_sparse_prior_component":changes[3]<self.tol_prior_change,
                "converged_loglike_component":ll_rel<self.tol_objective,"kalman_smoother_statistic_change":smoother_statistic_change}
            self.scale_trajectory_history_.append({**self.sparse_prior.diagnostics(),**prior_components,**flags})
            if all(flags[key] for key in ("converged_A_component","converged_B_component","converged_Q_component","converged_sparse_prior_component","converged_loglike_component")):
                self.converged_=True;break
            previous_objective=objective
        self.n_iter_=iteration+1;self.total_iterations_=iteration_offset+self.n_iter_;self.filtered_state_mean_=self.smooth_result_["filter"]["x_filt"][:,:self.n_states];self.smoothed_state_mean_=self.smooth_result_["smoother"]["x_smooth"][:,:self.n_states]
        self._refresh_derived();self.diagnostics_=self.get_diagnostics();return self

    def get_fit_state(self):
        """Serializable state for scientifically exact segmented continuation."""
        return {"A_mean_matrices":np.asarray(self.A_mean_matrices_).copy(),"B_matrices":np.asarray(self.B_matrices).copy(),
            "Q":self.Q.copy(),"sparse_prior_state":self.sparse_prior.state_dict(),"objective":float(self.objective_history_[-1]),
            "total_iterations":int(self.total_iterations_),"beta_means":self._beta_means_.copy(),
            "A_row_covariances":np.asarray(self.A_row_covariances_).copy(),"last_Szz":self._last_Szz_.copy(),"converged":bool(self.converged_)}

    def load_fit_state_for_diagnostics(self,state,y,u):
        """Load a saved state without taking another variational iteration."""
        self.B_matrices=[np.asarray(value,float).copy() for value in state["B_matrices"]];self.Q=np.asarray(state["Q"],float).copy()
        self.sparse_prior.initialize(self.n_states,self.na,self.random_state).load_state_dict(state["sparse_prior_state"])
        self.alpha_mean_=self.sparse_prior.prior_precision_blocks();self.prior_precision_matrix_=self.alpha_mean_.copy()
        self._beta_means_=np.asarray(state["beta_means"],float).copy();self.A_row_covariances_=[np.asarray(value,float).copy() for value in state["A_row_covariances"]]
        self.A_mean_matrices_=[np.asarray(value,float).copy() for value in state["A_mean_matrices"]]
        self.smooth_result_=self.smooth(y,u,self.A_mean_matrices_);self.filtered_state_mean_=self.smooth_result_["filter"]["x_filt"][:,:self.n_states];self.smoothed_state_mean_=self.smooth_result_["smoother"]["x_smooth"][:,:self.n_states]
        self.n_iter_=0;self.total_iterations_=int(state.get("total_iterations",0));self.converged_=bool(state.get("converged",False));self._refresh_derived();return self

    def get_diagnostics(self):
        prior=self.sparse_prior.diagnostics()
        return {"method":f"hybrid_vb_{self.sparse_prior.name}","level":1,
            "is_full_structured_vi":False,"converged":bool(self.converged_),"n_iter":int(self.n_iter_),
            "kalman_log_likelihood":float(self.objective_history_[-1]),"spectral_radius":var_companion_spectral_radius(self.A_mean_matrices_),
            "n_rescalings":int(sum(self.rescaling_history_)),"all_finite":bool(np.all(np.isfinite(self._beta_means_)) and prior.get("all_scales_finite",True)),**prior}


__all__=["HybridVBSparsePriorVARXSSMKnownC"]

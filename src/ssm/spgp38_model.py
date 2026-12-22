"""Hard support and deterministic staged release around the inherited TRF solver."""
import copy
import time
import numpy as np
from src.ssm.trfb38_model import TRFDense,make_model as historical_model
from src.ssm.trfb38_joint_mstep import solve_target,conditional_theta
from src.ssm.bq38_moments import centered_statistics,residual_covariance
from src.ssm.trfb38_basis import reconstruct_B
from src.ssm.qshrink38_covariance import diagonal_shrinkage
from src.ssm.bq38_model import relative_change
from src.ssm.gp_group_ard import GPGroupARD
from src.ssm.tempered_kernels import kernel_definitions,METHODS
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed
from src.stats.latent_checkpoint_audit import parameter_changes

STAGES=('A_ONLY','A_B','A_B_Q')
ETAS=(0.,.25,.5,.75,1.)


def kernel(eta):
    if eta not in ETAS:
        raise ValueError('Unregistered tempering candidate')
    return np.asarray(kernel_definitions()[METHODS[ETAS.index(eta)+1]]['core_kernel'])


def install_kernel(model,K):
    qualified=GPGroupARD(na=5,nb=21,C=model.C,B_matrices=model.B_matrices,Q=model.Q,R=model.R,
        kernel=K,a0=model.a0,b0=model.b0,diagonal_prior_precision=model.diagonal_prior_precision,
        posterior_jitter=model.posterior_jitter)
    for name in ('kernel','kernel_chol','kernel_precision','kernel_logdet','independent'):
        setattr(model,name,getattr(qualified,name))


class SparseStaged(TRFDense):
    def __setstate__(self,state):
        self.__dict__.update(state)
        for row in self.active_sources:
            row.setflags(write=False)
        self.retained_.setflags(write=False)

    def regression_step(self,stats):
        raw=stats['raw_moments']; m=self.n_states; d=5*m
        release_B=self.stage_index_>=1; release_Q=self.stage_index_>=2
        old_A=np.asarray(self.A_mean_matrices_).copy(); old_B=np.asarray(self.B_matrices).copy()
        old_Q=self.Q.copy(); old_alpha=self.alpha_mean_.copy(); old_theta=self.Theta_.copy()
        iteration=len(self.history_)+1
        means=np.zeros((m,d)); covariances=[]; theta=self.Theta_.copy()
        stats_A=centered_statistics(raw,self.Theta_.reshape(m,-1))
        for target,sources in enumerate(self.active_sources):
            columns=np.array([k*m+s for k in range(5) for s in sources])
            prior=np.zeros((len(columns),len(columns)))
            for j,source in enumerate(sources):
                idx=np.arange(5)*len(sources)+j
                prior[np.ix_(idx,idx)]=self.diagonal_prior_precision*np.eye(5) if source==target else self.alpha_mean_[target,source]*self.kernel_precision
            local={**raw,'S_XX':raw['S_XX'][np.ix_(columns,columns)],'S_XU':raw['S_XU'][columns],
                'S_Xx':raw['S_Xx'][columns,target:target+1],'S_Ux':raw['S_Ux'][:,target:target+1]}
            if release_B:
                mean,cov,diagnostic=solve_target(local,old_Q[target,target],prior,self.posterior_jitter,iteration%10==0)
                theta[target]=mean[len(columns):,0].reshape(theta.shape[1:])
            else:
                from src.ssm.trfb38_joint_mstep import machine_solve
                precision=local['S_XX']/old_Q[target,target]+prior+self.posterior_jitter*np.eye(len(columns))
                mean,epsilon=machine_solve(precision,stats_A['S_zx'][columns,target:target+1]/old_Q[target,target])
                cov,cepsilon=machine_solve(precision,np.eye(len(columns)))
                cov=(cov+cov.T)/2
                diagnostic=dict(machine_ridge_used=bool(epsilon or cepsilon),machine_ridge_value=epsilon,conditional_A_machine_ridge_value=cepsilon)
            means[target,columns]=mean[:len(columns),0]
            embedded=np.zeros((d,d)); embedded[np.ix_(columns,columns)]=cov; covariances.append(embedded)
            if iteration%10==0 or diagnostic['machine_ridge_used']:
                self.joint_solver_trace_.append(dict(iteration=iteration,target=target,**diagnostic))
        self._beta_means_,self.A_row_covariances_,self.Theta_=means,covariances,theta
        self.A_mean_matrices_=self._unpack_A(means); before=np.asarray(self.A_mean_matrices_).copy()
        radius=var_companion_spectral_radius(self.A_mean_matrices_); projected=radius>=.98; factor=1.; epsilon=0.
        if projected:
            self.A_mean_matrices_,_,factor=stabilize_A_matrices_if_needed(self.A_mean_matrices_,target_radius=.90)
            self._beta_means_=self._pack_A()
        projection_change=relative_change(np.asarray(self.A_mean_matrices_),before)
        before_theta=self.Theta_.copy()
        if release_B and projection_change>64*np.finfo(float).eps:
            recentered,epsilon=conditional_theta(raw,self._beta_means_); self.Theta_=recentered.reshape(theta.shape)
        self.B_reconstructed_=reconstruct_B(self.Theta_,self.trf_basis_); self.B_matrices=list(self.B_reconstructed_)
        self._update_q_alpha()
        update=None
        if release_Q:
            update=diagonal_shrinkage(residual_covariance(raw,self._beta_means_,self.Theta_.reshape(m,-1)),raw['N_eff'],'Q_FIX_010')
            self.Q=update['Q']
            if update['floor_sources']:
                self.Q_floor_activations_.append(dict(iteration=iteration,sources=update['floor_sources']))
        if projected:
            self.projection_trace_.append(dict(iteration=iteration,A_pre_projection=before,A_post_projection=np.asarray(self.A_mean_matrices_),
                Theta_pre_recenter=before_theta,Theta_post_recenter=self.Theta_.copy(),Theta_recenter_machine_ridge=epsilon))
        if np.any(np.asarray(self.A_mean_matrices_)[:,~self.retained_]!=0):
            raise AssertionError('Hard support reactivated an excluded coefficient')
        objective=self.regression_elbo(centered_statistics(raw,self.Theta_.reshape(m,-1)))
        finite=np.isfinite(self.alpha_mean_)
        change,sources=parameter_changes(np.asarray(self.A_mean_matrices_),old_A,np.asarray(self.B_matrices),old_B,np.zeros_like(old_B))
        row=dict(iteration=iteration,stage=STAGES[self.stage_index_],stage_iteration=self.stage_iteration_+1,ELBO=objective,
            A_relative_change=relative_change(self._beta_means_,np.hstack(old_A)),alpha_relative_change=relative_change(self.alpha_mean_[finite],old_alpha[finite]),
            Theta_relative_change=relative_change(self.Theta_,old_theta),Q_relative_change=relative_change(self.Q,old_Q),
            spectral_radius_before_projection=radius,spectral_radius_after_projection=float(var_companion_spectral_radius(self.A_mean_matrices_)),
            stability_projection=bool(projected),projection_factor=float(factor),projection_relative_change=projection_change,
            Theta_recenter_relative_change=relative_change(self.Theta_,before_theta),Theta_recenter_machine_ridge=epsilon,
            Q_floor_count=0 if update is None else len(update['floor_sources']),N_eff=raw['N_eff'],**change)
        self.last_source_B_changes_=[dict(iteration=iteration,**entry) for entry in sources]
        if iteration%10==0:
            self.source_B_trace_.extend(self.last_source_B_changes_)
        q=np.diag(self.Q)
        self.qshrink_trace_.append(dict(iteration=iteration,stage=row['stage'],q_min_over_median=float(q.min()/np.median(q)),Q_relative_change=row['Q_relative_change']))
        self.history_.append(row)
        return row

    def fit_latent(self,y,u,checkpoint=None,step_limit=None):
        origin=self.n_iter_
        while not self.finished_ and self.n_iter_<self.qshrink_max_iterations_:
            if step_limit is not None and self.n_iter_-origin>=step_limit:
                break
            if self._pipeline_guard:
                self._pipeline_guard()
            self.monitor_iteration_=self.n_iter_+1; wall,cpu=time.perf_counter(),time.process_time()
            raw=self.smooth(y,u,self.A_mean_matrices_)
            if not self.history_:
                self.qshrink_initial_likelihood_=raw['log_likelihood']
                if checkpoint:
                    checkpoint(self)
            previous=self.history_[-1]['observed_log_likelihood'] if self.history_ else raw['log_likelihood']
            row=self.regression_step(raw['sufficient_statistics'])
            final=self.smooth(y,u,self.A_mean_matrices_); ll=float(final['log_likelihood'])
            row.update(observed_log_likelihood=ll,observed_log_likelihood_relative_change=abs(ll-previous)/max(abs(previous),1.))
            self.smoothed_state_mean_=final['smoother']['x_smooth'][:,:self.n_states].copy()
            self.filtered_state_mean_=final['filter']['x_filt'][:,:self.n_states].copy()
            self.n_iter_=len(self.history_); self.stage_iteration_+=1
            names=['A_relative_change','alpha_relative_change']+(['B_relative_change','Theta_relative_change'] if self.stage_index_>=1 else [])+(['Q_relative_change'] if self.stage_index_>=2 else [])
            stage_converged=all(row[k]<1e-4 for k in names) and row['observed_log_likelihood_relative_change']<1e-6
            boundary=bool(stage_converged or self.n_iter_==self.qshrink_max_iterations_ or self.stage_index_<2 and self.stage_iteration_>=self.stage_caps_[self.stage_index_])
            row.update(stage_converged=bool(stage_converged),stage_boundary=boundary)
            if boundary:
                self.stage_endpoints_.append(dict(row))
                if self.stage_index_==2 or self.n_iter_==self.qshrink_max_iterations_:
                    self.converged_=bool(stage_converged and self.stage_index_==2); self.finished_=True
                else:
                    self.stage_index_+=1; self.stage_iteration_=0
            self.fit_wall_seconds_+=time.perf_counter()-wall; self.fit_CPU_seconds_+=time.process_time()-cpu
            if checkpoint:
                checkpoint(self)
        return self


def staged_model(baseline,support,eta,config,monitor,guard=None):
    if not baseline.converged_:
        raise ValueError('Screen/refit anchor must be converged IND')
    model=SparseStaged.__new__(SparseStaged); model.__dict__.update(copy.deepcopy(baseline.__getstate__()))
    model.active_sources=tuple(np.array(row,copy=True) for row in support['sources'])
    model.retained_=np.array(support['retained'],copy=True); model.retained_.setflags(write=False)
    for row in model.active_sources:
        row.setflags(write=False)
    model.A_mean_matrices_=list(np.array(support['initial_A'],copy=True)); model._beta_means_=model._pack_A()
    model.alpha_mean_=np.array(support['initial_alpha'],copy=True)
    install_kernel(model,kernel(eta)); model.eta_=eta
    model.history_=[]; model.n_iter_=0; model.converged_=False; model.finished_=False
    model.stage_index_=0; model.stage_iteration_=0; model.stage_caps_=config.get('stage_caps',[300,300])
    model.stage_endpoints_=[]; model.checkpoint_metrics_=[]; model.qshrink_trace_=[]; model.Q_floor_activations_=[]
    model.joint_solver_trace_=[]; model.projection_trace_=[]; model.source_B_trace_=[]
    model.qshrink_initial_likelihood_=None; model.qshrink_max_iterations_=config['maximum_iterations']
    model.fit_wall_seconds_=model.fit_CPU_seconds_=0.
    model.attach_monitor(monitor,'38F',guard)
    return model

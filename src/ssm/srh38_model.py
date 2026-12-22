"""38H: dense mixed-prior rows around the frozen 38F staged TRF estimator."""
import copy
import numpy as np
from scipy.special import digamma,gammaln
from src.ssm.spgp38_model import SparseStaged,staged_model as hard_model,STAGES
from src.ssm.srh38_priors import KAPPAS,row_prior,masks,tier_names
from src.ssm.trfb38_joint_mstep import solve_target,conditional_theta,machine_solve
from src.ssm.bq38_moments import centered_statistics,residual_covariance
from src.ssm.trfb38_basis import reconstruct_B
from src.ssm.qshrink38_covariance import diagonal_shrinkage
from src.ssm.bq38_model import relative_change
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed
from src.stats.latent_checkpoint_audit import parameter_changes

Q_POLICY='FULL_CONDITIONAL_A_ROW_COVARIANCE'


def residual_with_A_uncertainty(raw,A,Theta,row_covariances):
    """Independent row posteriors: full within-row covariance enters Q_ii.

    Theta is a point estimate. Cross-target A covariance is zero, while all
    cross-predictor/core/rescue/self covariances within each row are retained.
    This explicit, user-approved addition differs from historical 38F point-A Q.
    """
    S=residual_covariance(raw,A,Theta)
    extra=np.array([np.sum(raw['S_XX']*cov.T)/raw['N_eff'] for cov in row_covariances])
    if not np.isfinite(extra).all() or np.any(extra<0):
        raise FloatingPointError('Invalid full A posterior residual contribution')
    S=S.copy(); S.flat[::len(S)+1]+=extra
    return S,extra


class SoftRescue(SparseStaged):
    def __setstate__(self,state):
        super().__setstate__(state)
        for field in ('core_retained_','core_mask_','rescue_mask_','rescue_d_','rescue_precision_'):
            getattr(self,field).setflags(write=False)

    def prior_precision(self,target):
        return row_prior(target,self.core_retained_,self.alpha_mean_,self.kernel_precision,
            self.rescue_d_,self.kappa_,self.diagonal_prior_precision)

    def _update_q_alpha(self):
        shape=np.full((self.n_states,self.n_states),np.nan); rate=shape.copy()
        for i,j in zip(*np.where(self.core_mask_)):
            g=self._source_columns(j); mean=self._beta_means_[i,g]
            cov=self.A_row_covariances_[i][np.ix_(g,g)]
            second=mean@self.kernel_precision@mean+np.sum(self.kernel_precision*cov.T)
            shape[i,j]=self.a0+self.na/2; rate[i,j]=self.b0+second/2
        self.alpha_shape_,self.alpha_rate_=shape,rate
        self.alpha_mean_=shape/rate
        if not np.isnan(self.alpha_mean_[self.rescue_mask_]).all():
            raise AssertionError('Rescue tier acquired an ARD state')

    def regression_elbo(self,stats):
        """Mixed conditional regression diagnostic, never observed evidence."""
        total=0.; p=self.na; d=p*self.n_states
        for target in range(self.n_states):
            mean,cov=self._beta_means_[target],self.A_row_covariances_[target]
            sse=stats['S_xx'][target]-2*mean@stats['S_zx'][:,target]
            sse+=mean@stats['S_zz']@mean+np.sum(stats['S_zz']*cov.T)
            q=self.Q[target,target]
            total-=.5*(stats['n_transitions']*np.log(2*np.pi*q)+sse/q)
            sign,logdet=np.linalg.slogdet(cov)
            if sign<=0:
                raise FloatingPointError('Non-PD full mixed-prior row covariance')
            total+=.5*(d*(1+np.log(2*np.pi))+logdet)
            for source in range(self.n_states):
                g=self._source_columns(source); mu=mean[g]; group=cov[np.ix_(g,g)]
                if source==target or self.rescue_mask_[target,source]:
                    precision=self.diagonal_prior_precision if source==target else self.rescue_precision_[target,source]
                    total+=.5*p*np.log(precision/(2*np.pi))-.5*precision*(mu@mu+np.trace(group))
                else:
                    a,b=self.alpha_shape_[target,source],self.alpha_rate_[target,source]
                    ea,elog=a/b,digamma(a)-np.log(b)
                    second=mu@self.kernel_precision@mu+np.sum(self.kernel_precision*group.T)
                    total+=.5*(p*elog-p*np.log(2*np.pi)-self.kernel_logdet-ea*second)
                    total+=self.a0*np.log(self.b0)-gammaln(self.a0)+(self.a0-1)*elog-self.b0*ea
                    total+=a-np.log(b)+gammaln(a)+(1-a)*digamma(a)
        return float(total)

    def regression_step(self,stats):
        raw=stats['raw_moments']; m=self.n_states; d=self.na*m
        release_B=self.stage_index_>=1; release_Q=self.stage_index_>=2
        old_A=np.asarray(self.A_mean_matrices_).copy(); old_B=np.asarray(self.B_matrices).copy()
        old_Q=self.Q.copy(); old_alpha=self.alpha_mean_.copy(); old_theta=self.Theta_.copy()
        iteration=len(self.history_)+1
        means=np.zeros((m,d)); covariances=[]; theta=self.Theta_.copy()
        stats_A=centered_statistics(raw,self.Theta_.reshape(m,-1))
        for target in range(m):
            prior=self.prior_precision(target)
            # The exact joint solve and conditional A covariance are unchanged.
            local={**raw,'S_Xx':raw['S_Xx'][:,target:target+1],
                'S_Ux':raw['S_Ux'][:,target:target+1]}
            if release_B:
                mean,cov,diagnostic=solve_target(local,old_Q[target,target],prior,self.posterior_jitter,iteration%10==0)
                theta[target]=mean[d:,0].reshape(theta.shape[1:])
            else:
                precision=local['S_XX']/old_Q[target,target]+prior+self.posterior_jitter*np.eye(d)
                mean,epsilon=machine_solve(precision,stats_A['S_zx'][:,target:target+1]/old_Q[target,target])
                cov,cepsilon=machine_solve(precision,np.eye(d)); cov=(cov+cov.T)/2
                diagnostic=dict(machine_ridge_used=bool(epsilon or cepsilon),machine_ridge_value=epsilon,conditional_A_machine_ridge_value=cepsilon)
            means[target]=mean[:d,0]; covariances.append(cov)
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
        update=None; uncertainty=np.zeros(m)
        if release_Q:
            Sw,uncertainty=residual_with_A_uncertainty(raw,self._beta_means_,self.Theta_.reshape(m,-1),self.A_row_covariances_)
            update=diagonal_shrinkage(Sw,raw['N_eff'],'Q_FIX_010'); self.Q=update['Q']
            if update['floor_sources']:
                self.Q_floor_activations_.append(dict(iteration=iteration,sources=update['floor_sources']))
        if projected:
            self.projection_trace_.append(dict(iteration=iteration,A_pre_projection=before,A_post_projection=np.asarray(self.A_mean_matrices_),
                Theta_pre_recenter=before_theta,Theta_post_recenter=self.Theta_.copy(),Theta_recenter_machine_ridge=epsilon))
        objective=self.regression_elbo(centered_statistics(raw,self.Theta_.reshape(m,-1)))
        finite=self.core_mask_
        change,sources=parameter_changes(np.asarray(self.A_mean_matrices_),old_A,np.asarray(self.B_matrices),old_B,np.zeros_like(old_B))
        row=dict(iteration=iteration,stage=STAGES[self.stage_index_],stage_iteration=self.stage_iteration_+1,ELBO=objective,
            A_relative_change=relative_change(self._beta_means_,np.hstack(old_A)),alpha_relative_change=relative_change(self.alpha_mean_[finite],old_alpha[finite]),
            Theta_relative_change=relative_change(self.Theta_,old_theta),Q_relative_change=relative_change(self.Q,old_Q),
            spectral_radius_before_projection=radius,spectral_radius_after_projection=float(var_companion_spectral_radius(self.A_mean_matrices_)),
            stability_projection=bool(projected),projection_factor=float(factor),projection_relative_change=projection_change,
            Theta_recenter_relative_change=relative_change(self.Theta_,before_theta),Theta_recenter_machine_ridge=epsilon,
            Q_floor_count=0 if update is None else len(update['floor_sources']),N_eff=raw['N_eff'],
            Q_A_uncertainty_sum=float(uncertainty.sum()),Q_A_uncertainty_min=float(uncertainty.min()),**change)
        self.last_source_B_changes_=[dict(iteration=iteration,**entry) for entry in sources]
        if iteration%10==0:
            self.source_B_trace_.extend(self.last_source_B_changes_)
        q=np.diag(self.Q)
        self.qshrink_trace_.append(dict(iteration=iteration,stage=row['stage'],q_min_over_median=float(q.min()/np.median(q)),
            Q_relative_change=row['Q_relative_change'],Q_A_uncertainty=uncertainty.tolist(),
            lambda_value=.10 if release_Q else None))
        self.history_.append(row)
        return row


def make_model(baseline,support,normalization,kappa,config,monitor,guard=None,initialization='IND_INIT_RESCUE'):
    if kappa not in KAPPAS or initialization not in ('IND_INIT_RESCUE','ZERO_INIT_RESCUE'):
        raise ValueError('Unregistered 38H candidate or initialization')
    if config['Q_moment_policy']['policy']!=Q_POLICY:
        raise ValueError('38H requires the user-approved full-row Q uncertainty policy')
    if baseline.na!=5 or baseline.nb!=21 or baseline.a0!=.001 or baseline.b0!=.001 or baseline.diagonal_prior_precision!=1e-4:
        raise ValueError('Frozen 38F lag, TRF or prior constants changed')
    np.testing.assert_array_equal(baseline.Q,normalization['Q_anchor'])
    prototype=hard_model(baseline,support,.25,config,monitor,guard)
    model=SoftRescue.__new__(SoftRescue); model.__dict__.update(prototype.__getstate__())
    m=model.n_states; own,core,rescue=masks(np.asarray(support['retained']))
    model.core_retained_=np.array(support['retained'],copy=True); model.core_mask_=core; model.rescue_mask_=rescue
    model.active_sources=tuple(np.arange(m) for _ in range(m)); model.retained_=np.ones((m,m),bool)
    model.A_mean_matrices_=list(np.asarray(baseline.A_mean_matrices_).copy())
    if initialization=='ZERO_INIT_RESCUE':
        A=np.asarray(model.A_mean_matrices_); A[:,rescue]=0.; model.A_mean_matrices_=list(A)
    model._beta_means_=model._pack_A(); model.alpha_mean_=baseline.alpha_mean_.copy()
    model.alpha_mean_[~core]=np.nan
    model.alpha_shape_=np.full((m,m),np.nan); model.alpha_rate_=np.full((m,m),np.nan)
    model.rescue_d_=np.array(normalization['d'],copy=True); model.rescue_precision_=kappa*model.rescue_d_
    model.kappa_=kappa; model.initialization_=initialization; model.prior_tiers_=tier_names(model.core_retained_)
    model.Q_moment_policy_=Q_POLICY
    for value in (*model.active_sources,model.retained_,model.core_retained_,model.core_mask_,model.rescue_mask_,model.rescue_d_,model.rescue_precision_):
        value.setflags(write=False)
    model.attach_monitor(monitor,'38H',guard)
    return model

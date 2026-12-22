"""Only the diagonal-Q M-step changes; A/ARD, B and projection order are frozen."""
import copy
import time
import numpy as np
from src.ssm.restart38_model import RestartDense,RestartRefit,strict_converged,convert_model as restart_model
from src.ssm.bq38_model import NuisanceMixin,relative_change,make_model as original_model
from src.ssm.bq38_moments import update_B,centered_statistics
from src.ssm.qshrink38_covariance import innovation_covariance,diagonal_shrinkage
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed


class QShrinkMixin:
    def regression_step(self,stats):
        if not self.estimate_Q_:
            return NuisanceMixin.regression_step(self,stats)
        old_A,old_alpha=self._beta_means_.copy(),self.alpha_mean_.copy()
        old_B,old_Q=np.hstack(self.B_matrices),self.Q.copy()
        raw=stats['raw_moments']
        started=time.perf_counter(); self._update_q_A(stats); a_seconds=time.perf_counter()-started
        started=time.perf_counter(); self._update_q_alpha(); alpha_seconds=time.perf_counter()-started
        B=old_B; condition=float(np.linalg.cond(raw['S_UU'])); epsilon=0.
        if self.estimate_B_:
            with self._timed('B_UPDATE'):
                started=time.perf_counter(); B,condition,epsilon=update_B(raw,self._beta_means_)
                self.B_matrices=list(np.split(B,self.nb,axis=1))
                self._add_time('B_update_seconds',time.perf_counter()-started)
        self.B_solve_diagnostics_.append(dict(iteration=len(self.history_)+1,condition_number_SUU=condition,epsilon_B=epsilon))
        with self._timed('Q_UPDATE'):
            started=time.perf_counter()
            S=innovation_covariance(raw,self._beta_means_,B)
            update=diagonal_shrinkage(S,raw['N_eff'],self.q_method_)
            self.Q=update['Q']
            if update['floor_sources']:
                self.Q_floor_activations_.append(dict(iteration=len(self.history_)+1,sources=update['floor_sources'],
                    raw_values=update['q_before_floor'][update['floor_sources']].tolist()))
            self._add_time('Q_update_seconds',time.perf_counter()-started)
        with self._timed('STABILITY_CHECK'):
            radius=var_companion_spectral_radius(self.A_mean_matrices_)
            projected,factor=bool(radius>=.98),1.
            if projected:
                self.A_mean_matrices_,_,factor=stabilize_A_matrices_if_needed(self.A_mean_matrices_,target_radius=.90)
                self._beta_means_=self._pack_A()
        finite=np.isfinite(self.alpha_mean_)
        objective=self.regression_elbo(centered_statistics(raw,B))
        previous=self.history_[-1]['ELBO'] if self.history_ else None
        row=dict(iteration=len(self.history_)+1,ELBO=objective,A_relative_change=relative_change(self._beta_means_,old_A),
            alpha_relative_change=relative_change(self.alpha_mean_[finite],old_alpha[finite]),B_relative_change=relative_change(B,old_B),
            Q_relative_change=relative_change(self.Q,old_Q),ELBO_relative_change=abs(objective-previous)/max(abs(previous),1.) if previous is not None else np.inf,
            spectral_radius_before_projection=radius,stability_projection=projected,projection_factor=float(factor),
            A_row_seconds=a_seconds,alpha_update_seconds=alpha_seconds,condition_number_SUU=condition,epsilon_B=epsilon,
            N_eff=raw['N_eff'],Q_floor_count=len(update['floor_sources']),min_q=float(np.diag(self.Q).min()),max_q=float(np.diag(self.Q).max()))
        q=np.diag(self.Q); median=float(np.median(q))
        trace={k:v for k,v in update.items() if k!='Q'}
        trace.update(iteration=row['iteration'],q_min=float(q.min()),q_max=float(q.max()),q_median=median,q_mean=float(q.mean()),
            CV_Q=float(q.std(ddof=0)/q.mean()),q_min_over_median=float(q.min()/median),
            Q_raw_relative_change=relative_change(update['q_raw'],self.q_raw_previous_) if self.q_raw_previous_ is not None else float('inf'),
            spectral_radius=float(var_companion_spectral_radius(self.A_mean_matrices_)),distance_to_0p98=float(.98-var_companion_spectral_radius(self.A_mean_matrices_)),
            stability_projection_count=sum(r.get('stability_projection',False) for r in self.history_)+int(projected),
            **{k:row[k] for k in ('A_relative_change','alpha_relative_change','B_relative_change','Q_relative_change')})
        self.q_raw_previous_=update['q_raw'].copy()
        self.qshrink_trace_.append(trace)
        self.history_.append(row)
        return row

    def fit_latent(self,y,u,checkpoint=None,step_limit=None):
        if not hasattr(self,'history_'):
            self.initialize_regression(); self.A_mean_matrices_=self._unpack_A(self._beta_means_)
            self.fit_wall_seconds_,self.fit_CPU_seconds_,self.n_iter_=0.,0.,0
        if self.qshrink_initial_likelihood_ is None:
            wall,cpu=time.perf_counter(),time.process_time()
            self.qshrink_initial_likelihood_=float(self.smooth(y,u,self.A_mean_matrices_)['log_likelihood'])
            self.fit_wall_seconds_+=time.perf_counter()-wall; self.fit_CPU_seconds_+=time.process_time()-cpu
        if checkpoint:
            checkpoint(self)
        self.converged_=bool(self.history_ and strict_converged(self.history_[-1],self.estimate_B_,self.estimate_Q_))
        origin=len(self.history_)
        while not self.converged_ and len(self.history_)<self.qshrink_max_iterations_:
            if step_limit is not None and len(self.history_)-origin>=step_limit:
                break
            if self._pipeline_guard:
                self._pipeline_guard()
            self.monitor_iteration_=len(self.history_)+1
            wall,cpu=time.perf_counter(),time.process_time()
            raw=self.smooth(y,u,self.A_mean_matrices_)
            previous=self.history_[-1].get('observed_log_likelihood') if self.history_ else self.qshrink_initial_likelihood_
            row=self.regression_step(self._compute_posterior_sufficient_statistics(raw,u))
            final=self.smooth(y,u,self.A_mean_matrices_)
            ll=float(final['log_likelihood']); delta=ll-previous
            row.update(observed_log_likelihood=ll,observed_log_likelihood_relative_change=abs(delta)/max(abs(previous),1.),
                objective_kind='unchanged conditional regression ELBO; shrinkage need not increase observed likelihood')
            self.smoothed_state_mean_=final['smoother']['x_smooth'][:,:self.n_states].copy()
            self.filtered_state_mean_=final['filter']['x_filt'][:,:self.n_states].copy()
            self.converged_=strict_converged(row,self.estimate_B_,self.estimate_Q_)
            self.n_iter_=len(self.history_)
            self.fit_wall_seconds_+=time.perf_counter()-wall; self.fit_CPU_seconds_+=time.process_time()-cpu
            if self.estimate_Q_:
                self.qshrink_trace_[-1].update(observed_loglik=ll,absolute_loglik_change=abs(delta),relative_loglik_change=row['observed_log_likelihood_relative_change'],
                    signed_loglik_change=delta,outer_iteration_seconds=time.perf_counter()-wall)
            if checkpoint:
                checkpoint(self)
        return self


class QDense(QShrinkMixin,RestartDense):
    pass


class QRefit(QShrinkMixin,RestartRefit):
    pass


def convert_model(parent,q_method,monitor,guard=None,maximum=1600):
    adapted=restart_model(parent,'BLOCK_FILTER_STRUCTURED_RTS',monitor,guard)
    cls=QDense if parent.active_sources is None else QRefit
    model=cls.__new__(cls); state=copy.deepcopy(adapted.__getstate__())
    if hasattr(model,'__setstate__'):
        model.__setstate__(state)
    else:
        model.__dict__.update(state)
    model.q_method_=q_method
    model.qshrink_trace_=[]; model.q_raw_previous_=np.diag(model.Q).copy()
    model.qshrink_origin_iteration_=getattr(model,'n_iter_',0)
    model.qshrink_initial_likelihood_=model.history_[-1].get('observed_log_likelihood') if getattr(model,'history_',[]) else None
    model.qshrink_max_iterations_=maximum; model.max_iter=maximum
    model.attach_monitor(monitor,q_method,guard)
    return model


def make_model(data,method,cell,config,q_method,monitor,support=None,guard=None,q_start=.5,maximum=1600):
    original=original_model(data,method,cell,config,monitor,support,guard,q_start)
    return convert_model(original,q_method,monitor,guard,maximum)

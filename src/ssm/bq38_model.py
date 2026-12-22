"""38A: frozen 37G A/ARD updates plus the explicitly requested point B/Q steps."""
import time
import numpy as np
from src.ssm.compact84_model import CompactMomentsMixin,moment_key
from src.ssm.compact84_smoother import compact_smoother
from src.ssm.gp_moment_meg import MomentMEG
from src.ssm.multiscore_refit import MultiscoreGPRefit
from src.ssm.vb_ard_varx_ssm import HybridVBARDVARXSSMFixedBKnownC
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed
from src.ssm.bq38_moments import posterior_moments,centered_statistics,update_B,residual_diagonal

CELLS = ('BKNOWN_QKNOWN','BEST_QKNOWN','BKNOWN_QEST','BEST_QEST')


def relative_change(new, old):
    return float(np.linalg.norm(np.asarray(new)-old)/max(np.linalg.norm(old),1e-12))


class NuisanceMixin(CompactMomentsMixin):
    def __getstate__(self):
        return {k:v for k,v in super().__getstate__().items() if not k.startswith('_bq38_cache_')}

    def configure_nuisance(self, cell, q_start=.5):
        if cell not in CELLS:
            raise ValueError('Unknown nuisance cell')
        self.cell_ = cell
        self.estimate_B_ = cell.startswith('BEST_')
        self.estimate_Q_ = cell.endswith('QEST')
        if self.estimate_B_:
            self.B_matrices = [np.zeros_like(B) for B in self.B_matrices]
        if self.estimate_Q_:
            self.Q = q_start*np.eye(self.n_states)
        self.B_initial_matrices_ = np.asarray(self.B_matrices).copy()
        self.Q_initial_ = self.Q.copy()
        self.Q_floor_activations_ = []
        self.B_solve_diagnostics_ = []
        self.q_start_ = q_start

    def smooth(self, y, u, A_matrices):
        key = moment_key(self,y,u,A_matrices)
        cached = getattr(self,'_bq38_cache_result',None)
        if cached is not None and key == self._bq38_cache_key:
            self.smoother_cache_hits_ = getattr(self,'smoother_cache_hits_',0)+1
            return cached
        self._bq38_cache_result = None
        del cached
        self._refresh_companion(A_matrices)
        raw = compact_smoother(y,u,self.F,self.G,self.Q_aug,self.R,self.C_aug,self.nb,
            self.n_states,self._pipeline_monitor,self._pipeline_prefix,
            getattr(self,'monitor_iteration_',0),self._pipeline_guard)
        with self._timed('POSTERIOR_MOMENTS'):
            started = time.perf_counter()
            # Keep the C00 sum/centering arithmetic bitwise historical.
            stats = HybridVBARDVARXSSMFixedBKnownC._compute_posterior_sufficient_statistics(self,raw,u)
            stats['raw_moments'] = posterior_moments(raw,u,self.nb,self.n_states)
            if any(not np.all(np.isfinite(value)) for value in stats['raw_moments'].values()):
                raise FloatingPointError('Nonfinite posterior state/input moments')
            self._add_time('sufficient_statistics_seconds',time.perf_counter()-started)
        result = {name:raw[name] for name in ('log_likelihood','timing','SPD_Cholesky_fallback_count')}
        result.update(filter={'x_filt':raw['filter']['x_filt']},
            smoother={'x_smooth':raw['smoother']['x_smooth']},sufficient_statistics=stats)
        self._bq38_cache_key,self._bq38_cache_result = key,result
        self.actual_smoother_calls_ = getattr(self,'actual_smoother_calls_',0)+1
        self.smoother_Cholesky_fallbacks_ = getattr(self,'smoother_Cholesky_fallbacks_',0)+raw['SPD_Cholesky_fallback_count']
        for name,seconds in raw['timing'].items():
            self._add_time(name,seconds)
        return result

    def _update_q_A(self, stats):
        with self._timed('A_UPDATE'):
            # Skip only MonitoringMixin's duplicate timer, retain historical
            # MomentMEG's exact dense/restricted row equations and Q_i weighting.
            return MomentMEG._update_q_A(self,stats)

    def _update_q_alpha(self):
        with self._timed('ALPHA_UPDATE'):
            return MomentMEG._update_q_alpha(self)

    def regression_elbo(self, stats):
        with self._timed('OBJECTIVE'):
            return MomentMEG.regression_elbo(self,stats)

    def regression_step(self, stats):
        if not self.estimate_B_ and not self.estimate_Q_:
            return super().regression_step(stats)
        old_A,old_alpha = self._beta_means_.copy(),self.alpha_mean_.copy()
        old_B,old_Q = np.hstack(self.B_matrices),self.Q.copy()
        raw = stats['raw_moments']
        started = time.perf_counter()
        self._update_q_A(stats)
        a_seconds = time.perf_counter()-started
        started = time.perf_counter()
        self._update_q_alpha()
        alpha_seconds = time.perf_counter()-started
        B = old_B
        condition,epsilon = float(np.linalg.cond(raw['S_UU'])),0.
        if self.estimate_B_:
            with self._timed('B_UPDATE'):
                started = time.perf_counter()
                B,condition,epsilon = update_B(raw,self._beta_means_)
                self.B_matrices = list(np.split(B,self.nb,axis=1))
                self._add_time('B_update_seconds',time.perf_counter()-started)
        self.B_solve_diagnostics_.append(dict(iteration=len(self.history_)+1,
            condition_number_SUU=condition,epsilon_B=epsilon))
        floor_count = 0
        if self.estimate_Q_:
            with self._timed('Q_UPDATE'):
                started = time.perf_counter()
                candidate = residual_diagonal(raw,self._beta_means_,B)
                if not np.all(np.isfinite(candidate)):
                    raise FloatingPointError('Nonfinite diagonal-Q candidate')
                indices = np.flatnonzero(candidate<1e-8)
                floor_count = len(indices)
                if floor_count:
                    self.Q_floor_activations_.append(dict(iteration=len(self.history_)+1,
                        sources=indices.tolist(),raw_values=candidate[indices].tolist()))
                self.Q = np.diag(np.maximum(candidate,1e-8))
                self._add_time('Q_update_seconds',time.perf_counter()-started)
        with self._timed('STABILITY_CHECK'):
            radius = var_companion_spectral_radius(self.A_mean_matrices_)
            projected,factor = bool(radius>=.98),1.
            if projected:
                self.A_mean_matrices_,_,factor = stabilize_A_matrices_if_needed(self.A_mean_matrices_,target_radius=.90)
                self._beta_means_ = self._pack_A()
        finite = np.isfinite(self.alpha_mean_)
        objective = self.regression_elbo(centered_statistics(raw,B))
        previous = self.history_[-1]['ELBO'] if self.history_ else None
        row = dict(iteration=len(self.history_)+1,ELBO=objective,
            A_relative_change=relative_change(self._beta_means_,old_A),
            alpha_relative_change=relative_change(self.alpha_mean_[finite],old_alpha[finite]),
            B_relative_change=relative_change(B,old_B),Q_relative_change=relative_change(self.Q,old_Q),
            ELBO_relative_change=abs(objective-previous)/max(abs(previous),1.) if previous is not None else np.inf,
            spectral_radius_before_projection=radius,stability_projection=projected,projection_factor=float(factor),
            A_row_seconds=a_seconds,alpha_update_seconds=alpha_seconds,
            condition_number_SUU=condition,epsilon_B=epsilon,N_eff=raw['N_eff'],Q_floor_count=floor_count,
            min_q=float(np.diag(self.Q).min()),max_q=float(np.diag(self.Q).max()))
        self.history_.append(row)
        return row

    def fit_latent(self, y, u, checkpoint=None):
        if not self.estimate_B_ and not self.estimate_Q_:
            return super().fit_latent(y,u,checkpoint)
        if not hasattr(self,'history_'):
            self.initialize_regression()
            self.A_mean_matrices_ = self._unpack_A(self._beta_means_)
            self.fit_wall_seconds_,self.fit_CPU_seconds_,self.n_iter_ = 0.,0.,0
            if checkpoint:
                checkpoint(self)
        while len(self.history_)<self.max_iter and not self.converged_:
            self.monitor_iteration_ = len(self.history_)+1
            if self._pipeline_guard:
                self._pipeline_guard()
            wall,cpu = time.perf_counter(),time.process_time()
            smooth = self.smooth(y,u,self.A_mean_matrices_)
            stats = self._compute_posterior_sufficient_statistics(smooth,u)
            del smooth
            row = self.regression_step(stats)
            with self._timed('FINAL_SMOOTHER'):
                smooth = self.smooth(y,u,self.A_mean_matrices_)
            with self._timed('CONVERGENCE_CHECK'):
                objective = float(smooth['log_likelihood'])
                old = self.history_[-2]['observed_log_likelihood'] if len(self.history_)>1 else None
                change = abs(objective-old)/max(abs(old),1.) if old is not None else np.inf
                self.converged_ = bool(row['A_relative_change']<self.tol_A_change and
                    row['alpha_relative_change']<self.tol_alpha_change and change<self.tol_objective and
                    (not self.estimate_B_ or row['B_relative_change']<1e-4) and
                    (not self.estimate_Q_ or row['Q_relative_change']<1e-4))
                row.update(observed_log_likelihood=objective,observed_log_likelihood_relative_change=float(change),
                    objective_kind='conditional regression ELBO; observed likelihood governs convergence')
                self.smoothed_state_mean_ = smooth['smoother']['x_smooth'][:,:self.n_states].copy()
                self.filtered_state_mean_ = smooth['filter']['x_filt'][:,:self.n_states].copy()
            del smooth
            self.fit_wall_seconds_ += time.perf_counter()-wall
            self.fit_CPU_seconds_ += time.process_time()-cpu
            self.n_iter_ = len(self.history_)
            if checkpoint:
                checkpoint(self)
            self._pipeline_monitor.iteration(iteration=self.n_iter_,iteration_wall_seconds=time.perf_counter()-wall,
                cumulative_wall_seconds=self.fit_wall_seconds_,objective=row['ELBO'],relative_parameter_change=row['A_relative_change'],
                spectral_radius=row['spectral_radius_before_projection'],number_active_groups=int(np.sum(np.isfinite(self.alpha_mean_))),
                B_relative_change=row['B_relative_change'],Q_relative_change=row['Q_relative_change'],
                condition_number_SUU=row['condition_number_SUU'],epsilon_B=row['epsilon_B'],Q_floor_count=row['Q_floor_count'])
        return self


class DenseBQ(NuisanceMixin,MomentMEG):
    pass


class RefitBQ(NuisanceMixin,MultiscoreGPRefit):
    pass


def make_model(data, method, cell, config, monitor, support=None, guard=None, q_start=.5):
    kwargs = dict(na=5,nb=3,C=data['C'],B_matrices=data['B'],Q=data['Q'],R=data['R'],
        max_iter=config['maximum_iterations'],tol_A_change=1e-4,tol_alpha_change=1e-4,tol_objective=1e-4,
        a0=.001,b0=.001,diagonal_prior_precision=1e-4,posterior_jitter=1e-8)
    if method=='IND-DENSE':
        model = DenseBQ(kernel=None,**kwargs)
    elif method in ('IND-HARD-REFIT','G2_TDC_025') and support is not None:
        model = RefitBQ(support=support,kernel=None if method=='IND-HARD-REFIT' else np.asarray(config['kernel_matrix']),**kwargs)
    else:
        raise ValueError('Invalid 38A method/support combination')
    model.configure_nuisance(cell,q_start)
    model.attach_monitor(monitor,{'IND-DENSE':'IND_DENSE','IND-HARD-REFIT':'IND_HARD_REFIT','G2_TDC_025':'G2_REFIT'}[method],guard)
    return model

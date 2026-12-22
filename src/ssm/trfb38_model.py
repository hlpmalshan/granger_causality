"""Isolated 38B joint A/TRF means; inherited exact smoother and Q interface."""
import copy
import time
import numpy as np
from src.ssm.qshrink38_model import QDense, QRefit, make_model as old_model
from src.ssm.trfb38_basis import gaussian_basis, reconstruct_B, trf_features, trf_drive
from src.ssm.trfb38_joint_mstep import solve_target, conditional_theta
from src.ssm.bq38_moments import centered_statistics, residual_covariance, posterior_moments
from src.ssm.compact84_model import moment_key
from src.ssm.hybrid_gp_refit import array_hash
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.qshrink38_covariance import diagonal_shrinkage
from src.ssm.bq38_model import relative_change
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed
from src.stats.latent_checkpoint_audit import parameter_changes


class TRFMixin:
    def __getstate__(self):
        return {k:v for k,v in super().__getstate__().items() if not k.startswith('_trfb_cache_')}

    def smooth(self, y, u, A_matrices):
        key = moment_key(self, y, u, A_matrices)
        if getattr(self, '_bq38_cache_key', None) == key and getattr(self, '_bq38_cache_result', None) is not None:
            return self._bq38_cache_result
        self._bq38_cache_result = None
        input_hash = array_hash(np.asarray(u))
        if getattr(self, '_trfb_cache_u_hash', None) != input_hash:
            inputs = np.asarray(u)
            if inputs.ndim == 1:
                inputs = inputs[:, None]
            extended = np.vstack((self.input_prehistory_, inputs))
            self._trfb_cache_phi = trf_features(extended, self.trf_basis_)[-len(inputs):]
            self._trfb_cache_u_hash = input_hash
        phi = self._trfb_cache_phi
        raw = drive_smoother(y, trf_drive(self.Theta_, phi), A_matrices, self.C, self.Q, self.R,
            self.restart38_solver_, False, self._pipeline_monitor, self._pipeline_prefix,
            getattr(self, 'monitor_iteration_', 0), self._pipeline_guard)
        started = time.perf_counter()
        # Existing complete RTS moments, treating prefiltered phi as observed
        # deterministic input (nb=1). This preserves all latent covariances and
        # the historical transition indices t=1,...,T-1 exactly.
        moments = posterior_moments(raw, phi, 1, self.n_states)
        stats = centered_statistics(moments, self.Theta_.reshape(self.n_states, -1))
        self._add_time('sufficient_statistics_seconds', time.perf_counter()-started)
        result = {k:raw[k] for k in ('log_likelihood', 'timing', 'SPD_Cholesky_fallback_count')}
        result.update(filter={'x_filt':raw['filter']['x_filt']},
            smoother={'x_smooth':raw['smoother']['x_smooth']}, sufficient_statistics=stats)
        self._bq38_cache_key, self._bq38_cache_result = key, result
        self.actual_smoother_calls_ = getattr(self, 'actual_smoother_calls_', 0)+1
        for name, seconds in raw['timing'].items():
            self._add_time(name, seconds)
        return result

    def regression_step(self, stats):
        raw = stats['raw_moments']
        moments = raw
        old_A, old_B, old_Q = np.asarray(self.A_mean_matrices_).copy(), np.asarray(self.B_matrices).copy(), self.Q.copy()
        old_theta, old_alpha = self.Theta_.copy(), self.alpha_mean_.copy()
        m, d = self.n_states, self.na*self.n_states
        iteration = len(self.history_)+1
        detailed = iteration % 10 == 0 or iteration == 1
        means, covariances, theta = np.zeros((m, d)), [], np.zeros_like(self.Theta_)
        for target in range(m):
            sources = range(m) if self.active_sources is None else self.active_sources[target]
            columns = np.array([k*m+s for k in range(self.na) for s in sources])
            prior = np.zeros((len(columns), len(columns)))
            for j, source in enumerate(sources):
                group = np.arange(self.na)*len(sources)+j
                block = self.diagonal_prior_precision*np.eye(self.na) if source == target else self.alpha_mean_[target, source]*self.kernel_precision
                prior[np.ix_(group, group)] = block
            local = {**moments, 'S_XX':moments['S_XX'][np.ix_(columns, columns)],
                     'S_XU':moments['S_XU'][columns], 'S_Xx':moments['S_Xx'][columns, target:target+1],
                     'S_Ux':moments['S_Ux'][:, target:target+1]}
            mean, cov, diagnostic = solve_target(local, old_Q[target, target], prior, self.posterior_jitter, detailed)
            means[target, columns] = mean[:len(columns), 0]
            theta[target] = mean[len(columns):, 0].reshape(theta.shape[1:])
            embedded = np.zeros((d, d)); embedded[np.ix_(columns, columns)] = cov
            covariances.append(embedded)
            if detailed or diagnostic['machine_ridge_used']:
                self.joint_solver_trace_.append(dict(iteration=iteration, target=target, **diagnostic))
        self._beta_means_, self.A_row_covariances_, self.Theta_ = means, covariances, theta
        self.A_mean_matrices_ = self._unpack_A(means)
        pre_A = np.asarray(self.A_mean_matrices_).copy()
        radius = var_companion_spectral_radius(self.A_mean_matrices_)
        projected = bool(radius >= .98)
        factor, epsilon = 1., 0.
        if projected:
            self.A_mean_matrices_, _, factor = stabilize_A_matrices_if_needed(self.A_mean_matrices_, target_radius=.90)
            self._beta_means_ = self._pack_A()
        projection_change = relative_change(np.asarray(self.A_mean_matrices_), pre_A)
        pre_theta = self.Theta_.copy()
        if projection_change > 64*np.finfo(float).eps:
            recentered, epsilon = conditional_theta(moments, self._beta_means_)
            self.Theta_ = recentered.reshape(self.Theta_.shape)
        self.B_reconstructed_ = reconstruct_B(self.Theta_, self.trf_basis_)
        self.B_matrices = list(self.B_reconstructed_)
        self._update_q_alpha()
        Sw = residual_covariance(moments, self._beta_means_, self.Theta_.reshape(m, -1))
        update = diagonal_shrinkage(Sw, raw['N_eff'], self.q_method_)
        self.Q = update['Q']
        if update['floor_sources']:
            self.Q_floor_activations_.append(dict(iteration=iteration, sources=update['floor_sources'],
                raw_values=update['q_before_floor'][update['floor_sources']].tolist()))
        if projected:
            self.projection_trace_.append(dict(iteration=iteration, stability_projection_triggered=True,
                A_pre_projection=pre_A, A_post_projection=np.asarray(self.A_mean_matrices_).copy(),
                projection_relative_change=projection_change, Theta_pre_recenter=pre_theta,
                Theta_post_recenter=self.Theta_.copy(), Theta_recenter_relative_change=relative_change(self.Theta_, pre_theta),
                Theta_recenter_machine_ridge=epsilon))
        finite = np.isfinite(self.alpha_mean_)
        objective = self.regression_elbo(centered_statistics(raw, self.Theta_.reshape(m, -1)))
        previous = self.history_[-1]['ELBO'] if self.history_ else None
        change, sources = parameter_changes(np.asarray(self.A_mean_matrices_), old_A,
            np.asarray(self.B_matrices), old_B, np.zeros_like(old_B))
        row = dict(iteration=iteration, ELBO=objective, A_relative_change=relative_change(self._beta_means_, np.hstack(old_A)),
            alpha_relative_change=relative_change(self.alpha_mean_[finite], old_alpha[finite]),
            Theta_relative_change=relative_change(self.Theta_, old_theta), Q_relative_change=relative_change(self.Q, old_Q),
            ELBO_relative_change=abs(objective-previous)/max(abs(previous), 1.) if previous is not None else np.inf,
            spectral_radius_before_projection=radius, stability_projection=projected, projection_factor=float(factor),
            projection_relative_change=projection_change, Theta_recenter_relative_change=relative_change(self.Theta_, pre_theta),
            Theta_recenter_machine_ridge=epsilon, Q_floor_count=len(update['floor_sources']), N_eff=raw['N_eff'],
            min_q=float(np.diag(self.Q).min()), max_q=float(np.diag(self.Q).max()), **change)
        row['largest_B_moving_source'] = max(sources, key=lambda s:s['fraction_of_B_change_SSE'])['source']
        row['largest_B_change_SSE_fraction'] = max(s['fraction_of_B_change_SSE'] for s in sources)
        self.last_source_B_changes_ = [dict(iteration=iteration, change_window='one outer iteration',
            **{k:v for k,v in s.items() if k != 'B_RMSE'}) for s in sources]
        if detailed:
            self.source_B_trace_.extend(self.last_source_B_changes_)
        trace = {k:v for k,v in update.items() if k != 'Q'}
        q = np.diag(self.Q)
        trace.update(iteration=iteration, q_min=float(q.min()), q_max=float(q.max()), q_median=float(np.median(q)),
            q_mean=float(q.mean()), q_min_over_median=float(q.min()/np.median(q)), CV_Q=float(q.std()/q.mean()),
            **{k:row[k] for k in ('A_relative_change', 'alpha_relative_change', 'B_relative_change', 'Q_relative_change')})
        self.qshrink_trace_.append(trace)
        self.history_.append(row)
        return row


class TRFDense(TRFMixin, QDense):
    pass


class TRFRefit(TRFMixin, QRefit):
    pass


def make_model(data, method, config, q_method, monitor, support=None, guard=None):
    # Construct the historical class with its old nb=3 interface, then explicitly
    # replace only the exogenous parameterization in this new isolated subclass.
    m, du = data['B'].shape[1:]
    parent = old_model({**data, 'B':np.zeros((3, m, du))}, method, 'BEST_QEST', config,
                       q_method, monitor, support, guard, maximum=config['maximum_iterations'])
    cls = TRFDense if support is None else TRFRefit
    model = cls.__new__(cls)
    model.__dict__.update(copy.deepcopy(parent.__getstate__()))
    model.nb = 21
    model.trf_basis_ = gaussian_basis()
    model.Theta_ = np.zeros((m, du, 4))
    model.B_reconstructed_ = reconstruct_B(model.Theta_, model.trf_basis_)
    model.B_matrices = list(model.B_reconstructed_)
    model.B_initial_matrices_ = model.B_reconstructed_.copy()
    model.input_prehistory_ = np.asarray(data.get('input_prehistory', np.empty((0, du)))).copy()
    model.joint_solver_trace_, model.projection_trace_, model.source_B_trace_ = [], [], []
    model.attach_monitor(monitor, '38B_TRF', guard)
    return model

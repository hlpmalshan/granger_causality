"""37A moment estimator with exact timing and optional fixed row restrictions.

The timed smoother copies 37A's equations and numerical branches verbatim.
Restricted rows solve only selected coefficients; all other groups stay zero.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import digamma, gammaln
from src.ssm.gp_ard_smoother_cache import CachedGPGroupARDLatent
from src.ssm.kalman_varx_p import _safe_logdet_spd
from src.ssm.ssm_varx_p_simulator import make_exogenous_regressor, var_companion_spectral_radius
from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed


def timed_smoother(y, u, F, G, Q_aug, R, C_aug, nb):
    y, u = np.asarray(y, float), np.asarray(u, float)
    if u.ndim == 1:
        u = u[:, None]
    T, ny = y.shape
    d = len(F)
    pred, filt = np.zeros((T, d)), np.zeros((T, d))
    pp, pf = np.zeros((T, d, d)), np.zeros((T, d, d))
    I = np.eye(d)
    previous_mean, previous_cov = np.zeros(d), 10.*I
    log_likelihood, failures = 0., 0
    started = time.perf_counter()
    for t in range(T):
        phi = make_exogenous_regressor(u, t, nb)
        if t == 0:
            mean_pred, cov_pred = previous_mean+G@phi, previous_cov+Q_aug
        else:
            mean_pred, cov_pred = F@previous_mean+G@phi, F@previous_cov@F.T+Q_aug
        cov_pred = (cov_pred+cov_pred.T)/2
        innovation = y[t]-C_aug@mean_pred
        S, logdet = _safe_logdet_spd(C_aug@cov_pred@C_aug.T+R)
        try:
            factor = cho_factor(S, lower=True, check_finite=False)
            gain = cho_solve(factor, C_aug@cov_pred, check_finite=False).T
            quad = innovation@cho_solve(factor, innovation, check_finite=False)
        except np.linalg.LinAlgError:
            failures += 1
            pinv = np.linalg.pinv(S)
            gain, quad = cov_pred@C_aug.T@pinv, innovation@pinv@innovation
        mean_filt = mean_pred+gain@innovation
        residual = I-gain@C_aug
        cov_filt = residual@cov_pred@residual.T+gain@R@gain.T
        cov_filt = (cov_filt+cov_filt.T)/2
        log_likelihood -= .5*(ny*np.log(2*np.pi)+logdet+quad)
        pred[t], pp[t], filt[t], pf[t] = mean_pred, cov_pred, mean_filt, cov_filt
        previous_mean, previous_cov = mean_filt, cov_filt
    filter_seconds = time.perf_counter()-started
    started = time.perf_counter()
    means, covs, gains = filt.copy(), pf.copy(), np.zeros((T-1, d, d))
    for t in range(T-2, -1, -1):
        try:
            gain = cho_solve(cho_factor(pp[t+1], lower=True, check_finite=False), F@pf[t], check_finite=False).T
        except np.linalg.LinAlgError:
            failures += 1
            gain = pf[t]@F.T@np.linalg.pinv(pp[t+1])
        gains[t] = gain
        means[t] = filt[t]+gain@(means[t+1]-pred[t+1])
        covs[t] = pf[t]+gain@(covs[t+1]-pp[t+1])@gain.T
        covs[t] = (covs[t]+covs[t].T)/2
    lag_covs = np.zeros_like(covs)
    for t in range(1, T):
        lag_covs[t] = covs[t]@gains[t-1].T
    return {"filter": {"x_pred": pred, "P_pred": pp, "x_filt": filt, "P_filt": pf,
                       "log_likelihood": float(log_likelihood)},
            "smoother": {"x_smooth": means, "P_smooth": covs, "P_lag_one": lag_covs, "smoother_gains": gains},
            "log_likelihood": float(log_likelihood), "SPD_Cholesky_fallback_count": failures,
            "timing": {"filter_seconds": filter_seconds, "RTS_seconds": time.perf_counter()-started}}


class MomentMEG(CachedGPGroupARDLatent):
    def __init__(self, *args, active_sources=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.active_sources = None if active_sources is None else np.asarray(active_sources, int)
        self.component_seconds_ = {}
        if self.active_sources is not None:
            if self.active_sources.ndim != 2 or len(self.active_sources) != self.n_states:
                raise ValueError("Invalid fixed source sets")
            for target, sources in enumerate(self.active_sources):
                if target not in sources or len(np.unique(sources)) != len(sources) or np.any((sources < 0)|(sources >= self.n_states)):
                    raise ValueError("Each row must contain distinct valid sources and its self group")

    def _add_time(self, key, seconds):
        self.component_seconds_[key] = self.component_seconds_.get(key, 0.)+seconds

    def smooth(self, y, u, A_matrices):
        A = np.asarray(A_matrices)
        result = getattr(self, "_smooth_cache_result", None)
        same = getattr(self, "_smooth_cache_y", None) is y and getattr(self, "_smooth_cache_u", None) is u
        if result is not None and same and np.array_equal(A, self._smooth_cache_A):
            self.smoother_cache_hits_ = getattr(self, "smoother_cache_hits_", 0)+1
            return result
        self._smooth_cache_result = None
        del result  # Release the previous T*d*d cache before allocating the next.
        self._refresh_companion(A_matrices)
        result = timed_smoother(y, u, self.F, self.G, self.Q_aug, self.R, self.C_aug, self.nb)
        self._smooth_cache_A, self._smooth_cache_y, self._smooth_cache_u = A.copy(), y, u
        self._smooth_cache_result = result
        self.actual_smoother_calls_ = getattr(self, "actual_smoother_calls_", 0)+1
        self.smoother_Cholesky_fallbacks_ = getattr(self, "smoother_Cholesky_fallbacks_", 0)+result["SPD_Cholesky_fallback_count"]
        for key, value in result["timing"].items():
            self._add_time(key, value)
        return result

    def _compute_posterior_sufficient_statistics(self, smooth_result, u):
        started = time.perf_counter()
        value = super()._compute_posterior_sufficient_statistics(smooth_result, u)
        self._add_time("sufficient_statistics_seconds", time.perf_counter()-started)
        return value

    def _columns(self, target):
        return np.sort(np.concatenate([self._source_columns(s) for s in self.active_sources[target]]))

    def _update_q_A(self, stats):
        started = time.perf_counter()
        if self.active_sources is None:
            super()._update_q_A(stats)
        else:
            m, d = self.n_states, self.n_states*self.na
            self._beta_means_ = np.zeros((m, d))
            self.A_row_covariances_ = []
            for target, sources in enumerate(self.active_sources):
                cols = self._columns(target)
                precision = stats["S_zz"][np.ix_(cols, cols)].copy()/self.Q[target, target]
                for source in sources:
                    index = np.searchsorted(cols, self._source_columns(source))
                    prior = self.diagonal_prior_precision*np.eye(self.na) if source == target else self.alpha_mean_[target, source]*self.kernel_precision
                    precision[np.ix_(index, index)] += prior
                precision.flat[::len(cols)+1] += self.posterior_jitter
                try:
                    factor = cho_factor((precision+precision.T)/2, lower=True)
                except np.linalg.LinAlgError:
                    self.cholesky_failures_ += 1
                    raise
                self._beta_means_[target, cols] = cho_solve(factor, stats["S_zx"][cols, target]/self.Q[target, target])
                small = cho_solve(factor, np.eye(len(cols)))
                full = np.zeros((d, d))
                full[np.ix_(cols, cols)] = (small+small.T)/2
                self.A_row_covariances_.append(full)
            self.A_mean_matrices_ = self._unpack_A(self._beta_means_)
        self._add_time("A_row_update_seconds", time.perf_counter()-started)

    def _update_q_alpha(self):
        started = time.perf_counter()
        if self.active_sources is None:
            super()._update_q_alpha()
        else:
            shape = np.full((self.n_states, self.n_states), np.nan)
            rate = shape.copy()
            for target, sources in enumerate(self.active_sources):
                for source in sources:
                    if source == target:
                        continue
                    cols = self._source_columns(source)
                    mean = self._beta_means_[target, cols]
                    cov = self.A_row_covariances_[target][np.ix_(cols, cols)]
                    shape[target, source] = self.a0+self.na/2
                    rate[target, source] = self.b0+.5*(mean@self.kernel_precision@mean+np.sum(self.kernel_precision*cov.T))
            self.alpha_shape_, self.alpha_rate_, self.alpha_mean_ = shape, rate, shape/rate
        self._add_time("alpha_update_seconds", time.perf_counter()-started)

    def regression_elbo(self, stats):
        if self.active_sources is None:
            return super().regression_elbo(stats)
        total = 0.
        for target, sources in enumerate(self.active_sources):
            cols = self._columns(target)
            mean = self._beta_means_[target, cols]
            cov = self.A_row_covariances_[target][np.ix_(cols, cols)]
            gram = stats["S_zz"][np.ix_(cols, cols)]
            sse = stats["S_xx"][target]-2*mean@stats["S_zx"][cols, target]+mean@gram@mean+np.sum(gram*cov.T)
            q = self.Q[target, target]
            total -= .5*(stats["n_transitions"]*np.log(2*np.pi*q)+sse/q)
            sign, logdet = np.linalg.slogdet(cov)
            if sign <= 0:
                raise FloatingPointError("Non-PD selected row posterior")
            total += .5*(len(cols)*(1+np.log(2*np.pi))+logdet)
            for source in sources:
                index = np.searchsorted(cols, self._source_columns(source))
                mu, group = mean[index], cov[np.ix_(index, index)]
                if source == target:
                    precision = self.diagonal_prior_precision
                    total += .5*self.na*np.log(precision/(2*np.pi))-.5*precision*(mu@mu+np.trace(group))
                    continue
                a, b = self.alpha_shape_[target, source], self.alpha_rate_[target, source]
                ea, elog = a/b, digamma(a)-np.log(b)
                second = mu@self.kernel_precision@mu+np.sum(self.kernel_precision*group.T)
                total += .5*(self.na*elog-self.na*np.log(2*np.pi)-self.kernel_logdet-ea*second)
                total += self.a0*np.log(self.b0)-gammaln(self.a0)+(self.a0-1)*elog-self.b0*ea
                total += a-np.log(b)+gammaln(a)+(1-a)*digamma(a)
        return float(total)

    def regression_step(self, stats):
        if self.active_sources is None:
            return super().regression_step(stats)
        old_mean, old_alpha = self._beta_means_.copy(), self.alpha_mean_.copy()
        started = time.perf_counter()
        self._update_q_A(stats)
        row_seconds = time.perf_counter()-started
        radius = var_companion_spectral_radius(self.A_mean_matrices_)
        projected, factor = radius >= .98, 1.
        if projected:
            self.A_mean_matrices_, _, factor = stabilize_A_matrices_if_needed(self.A_mean_matrices_, target_radius=.90)
            self._beta_means_ = self._pack_A()
        started = time.perf_counter()
        self._update_q_alpha()
        alpha_seconds = time.perf_counter()-started
        mask = np.isfinite(self.alpha_mean_)
        objective = self.regression_elbo(stats)
        old = self.history_[-1]["ELBO"] if self.history_ else None
        row = {"iteration": len(self.history_)+1, "ELBO": objective,
            "A_relative_change": float(np.linalg.norm(self._beta_means_-old_mean)/max(np.linalg.norm(old_mean), 1e-12)),
            "alpha_relative_change": float(np.linalg.norm(self.alpha_mean_[mask]-old_alpha[mask])/max(np.linalg.norm(old_alpha[mask]), 1e-12)),
            "ELBO_relative_change": float(abs(objective-old)/max(abs(old), 1.)) if old is not None else np.inf,
            "spectral_radius_before_projection": radius, "stability_projection": projected, "projection_factor": float(factor),
            "A_row_seconds": row_seconds, "alpha_seconds": alpha_seconds, "numerical_branch": "restricted_IND" if self.independent else "restricted_GP",
            "cholesky_failures": self.cholesky_failures_}
        self.history_.append(row)
        return row

"""Conjugate group-ARD with a GP covariance *within* each edge's lag vector.

The IND case delegates to the historical row/alpha updates, unchanged.  There
is no covariance prior between edges and self-history retains precision 1e-4.
All coefficient vectors use the historical lag-major ordering.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import digamma, gammaln

from src.ssm.vb_ard_varx_ssm import HybridVBARDVARXSSMFixedBKnownC
from src.ssm.ssm_varx_p_simulator import make_exogenous_regressor, var_companion_spectral_radius
from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed


KERNEL_GRID = tuple((ell, rho) for ell in (.5, 1., 2., 4.) for rho in (.6, .8, 1.))


def lag_kernel(p, ell, rho, jitter=1e-8):
    if p < 1 or ell <= 0 or not 0 < rho <= 1 or jitter < 0:
        raise ValueError("Invalid GP kernel parameters")
    lag = np.arange(p)
    kernel = rho ** ((lag[:, None] + lag[None, :]) / 2)
    kernel *= np.exp(-abs(lag[:, None] - lag[None, :]) / ell)
    kernel *= p / np.trace(kernel)
    kernel += jitter * np.eye(p)
    np.linalg.cholesky(kernel)  # Reject non-PD candidates; no adaptive repair.
    return kernel


def group_columns(source, m, p):
    return np.arange(p) * m + source


def oracle_statistics(x, u, B, p):
    """Condition on the first p observed states; use exactly T-p transitions."""
    x, u = np.asarray(x, float), np.asarray(u, float)
    if u.ndim == 1:
        u = u[:, None]
    if len(x) != len(u) or len(x) <= p:
        raise ValueError("Incompatible or insufficient state/input observations")
    z = np.hstack([x[p-k:len(x)-k] for k in range(1, p+1)])
    offsets = np.array([np.hstack(B) @ make_exogenous_regressor(u, t, len(B))
                        for t in range(p, len(x))])
    residual = x[p:] - offsets
    return {"S_zz": z.T @ z, "S_zx": z.T @ residual,
            "S_xx": np.sum(residual**2, axis=0), "n_transitions": len(z)}


class GPGroupARD(HybridVBARDVARXSSMFixedBKnownC):
    """Fixed-known-B/Q regression; ``kernel=None`` is historical IND-ARD."""

    def __init__(self, *args, kernel=None, tol_alpha_change=1e-4, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel = np.eye(self.na) if kernel is None else np.asarray(kernel, float)
        if self.kernel.shape != (self.na, self.na) or not np.allclose(self.kernel, self.kernel.T):
            raise ValueError("Lag kernel must be symmetric with shape (p,p)")
        self.kernel_chol = cho_factor(self.kernel, lower=True)
        self.kernel_precision = cho_solve(self.kernel_chol, np.eye(self.na))
        self.kernel_logdet = float(2*np.log(np.diag(self.kernel_chol[0])).sum())
        self.independent = bool(np.array_equal(self.kernel, np.eye(self.na)))
        self.tol_alpha_change = float(tol_alpha_change)

    def initialize_regression(self):
        self.alpha_mean_ = np.full((self.n_states, self.n_states), self.a0/self.b0)
        np.fill_diagonal(self.alpha_mean_, np.nan)
        self.history_ = []
        self.converged_ = False
        self.cholesky_failures_ = 0
        self._beta_means_ = self._pack_A(self._initial_A())

    def _update_q_A(self, stats):
        if self.independent:
            # Preserve the baseline implementation, including its numerical jitter.
            return super()._update_q_A(stats)
        d, m = self.na*self.n_states, self.n_states
        means = np.zeros((m, d))
        covariances = []
        for target in range(m):
            precision = stats["S_zz"].copy() / self.Q[target, target]
            for source in range(m):
                cols = self._source_columns(source)
                prior = (self.diagonal_prior_precision*np.eye(self.na) if source == target
                         else self.alpha_mean_[target, source]*self.kernel_precision)
                precision[np.ix_(cols, cols)] += prior
            precision.flat[::d+1] += self.posterior_jitter
            try:
                chol = cho_factor((precision+precision.T)/2, lower=True)
            except np.linalg.LinAlgError:
                self.cholesky_failures_ += 1
                raise  # Do not silently repair a failed posterior precision.
            means[target] = cho_solve(chol, stats["S_zx"][:, target]/self.Q[target, target])
            covariance = cho_solve(chol, np.eye(d))
            covariances.append((covariance+covariance.T)/2)
        self._beta_means_, self.A_row_covariances_ = means, covariances
        self.A_mean_matrices_ = self._unpack_A(means)

    def _update_q_alpha(self):
        if self.independent:
            return super()._update_q_alpha()
        shape = np.full((self.n_states, self.n_states), np.nan)
        rate = shape.copy()
        for target in range(self.n_states):
            for source in range(self.n_states):
                if source == target:
                    continue
                cols = self._source_columns(source)
                mean = self._beta_means_[target, cols]
                covariance = self.A_row_covariances_[target][np.ix_(cols, cols)]
                second = mean @ self.kernel_precision @ mean + np.sum(self.kernel_precision*covariance.T)
                shape[target, source] = self.a0+self.na/2
                rate[target, source] = self.b0+second/2
        self.alpha_shape_, self.alpha_rate_ = shape, rate
        self.alpha_mean_ = shape/rate

    def regression_elbo(self, stats):
        """Full E log p(r,A,alpha)-E log q(A,alpha), including log|K|.

        Proper Gaussian fixed self prior; Gamma distributions use shape/rate.
        The oracle likelihood is conditional on the first p states. For latent
        moments this is a conditional regression objective, not observed ELBO.
        """
        total = 0.
        d = self.na*self.n_states
        for target in range(self.n_states):
            mean, cov = self._beta_means_[target], self.A_row_covariances_[target]
            sse = stats["S_xx"][target]-2*mean@stats["S_zx"][:, target]
            sse += mean@stats["S_zz"]@mean+np.sum(stats["S_zz"]*cov.T)
            q = self.Q[target, target]
            total -= .5*(stats["n_transitions"]*np.log(2*np.pi*q)+sse/q)
            sign, logdet = np.linalg.slogdet(cov)
            if sign <= 0:
                raise FloatingPointError("Non-PD row posterior")
            total += .5*(d*(1+np.log(2*np.pi))+logdet)
            for source in range(self.n_states):
                cols = self._source_columns(source)
                mu, group = mean[cols], cov[np.ix_(cols, cols)]
                if target == source:
                    precision = self.diagonal_prior_precision
                    total += .5*self.na*np.log(precision/(2*np.pi))
                    total -= .5*precision*(mu@mu+np.trace(group))
                    continue
                a, b = self.alpha_shape_[target, source], self.alpha_rate_[target, source]
                ea, elog = a/b, digamma(a)-np.log(b)
                second = mu@self.kernel_precision@mu+np.sum(self.kernel_precision*group.T)
                total += .5*(self.na*elog-self.na*np.log(2*np.pi)-self.kernel_logdet-ea*second)
                total += self.a0*np.log(self.b0)-gammaln(self.a0)+(self.a0-1)*elog-self.b0*ea
                total += a-np.log(b)+gammaln(a)+(1-a)*digamma(a)
        return float(total)

    def regression_step(self, stats):
        old_mean, old_alpha = self._beta_means_.copy(), self.alpha_mean_.copy()
        started = time.perf_counter()
        self._update_q_A(stats)
        row_seconds = time.perf_counter()-started
        radius = var_companion_spectral_radius(self.A_mean_matrices_)
        projected = radius >= .98
        factor = 1.
        if projected:
            self.A_mean_matrices_, _, factor = stabilize_A_matrices_if_needed(
                self.A_mean_matrices_, target_radius=.90)
            self._beta_means_ = self._pack_A()
        started = time.perf_counter()
        self._update_q_alpha()
        alpha_seconds = time.perf_counter()-started
        mask = ~np.eye(self.n_states, dtype=bool)
        objective = self.regression_elbo(stats)
        old_objective = self.history_[-1]["ELBO"] if self.history_ else None
        row = {"iteration": len(self.history_)+1, "ELBO": objective,
               "A_relative_change": float(np.linalg.norm(self._beta_means_-old_mean)/max(np.linalg.norm(old_mean), 1e-12)),
               "alpha_relative_change": float(np.linalg.norm(self.alpha_mean_[mask]-old_alpha[mask])/max(np.linalg.norm(old_alpha[mask]), 1e-12)),
               "ELBO_relative_change": float(abs(objective-old_objective)/max(abs(old_objective), 1.)) if old_objective is not None else np.inf,
               "spectral_radius_before_projection": radius, "stability_projection": projected,
               "projection_factor": float(factor), "A_row_seconds": row_seconds,
               "alpha_seconds": alpha_seconds, "numerical_branch": "historical_IND" if self.independent else "Cholesky_GP",
               "cholesky_failures": self.cholesky_failures_}
        self.history_.append(row)
        self.converged_ = bool(row["A_relative_change"] < self.tol_A_change and
                               row["alpha_relative_change"] < self.tol_alpha_change and
                               row["ELBO_relative_change"] < self.tol_objective)
        return row

    def fit_statistics(self, stats):
        self.initialize_regression()
        for _ in range(self.max_iter):
            self.regression_step(stats)
            if self.converged_:
                break
        self.n_iter_ = len(self.history_)
        return self


def kernel_mixture(models, log_evidence):
    """Row-block mixture moments; never allocate a global network covariance."""
    from scipy.special import softmax
    weights = softmax(np.asarray(log_evidence))
    means = np.array([model._beta_means_ for model in models])
    mean = np.einsum("k,kij->ij", weights, means)
    covariances = []
    for target in range(mean.shape[0]):
        delta = means[:, target]-mean[target]
        covariance = sum(w*(model.A_row_covariances_[target]+np.outer(dm, dm))
                         for w, model, dm in zip(weights, models, delta))
        covariances.append(covariance)
    return weights, mean, covariances

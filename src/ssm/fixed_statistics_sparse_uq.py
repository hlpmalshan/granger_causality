"""Fixed-sufficient-statistic sparse VAR uncertainty helpers.

This module supports oracle diagnostic experiments.  It deliberately does
not run a Kalman smoother: callers supply the sufficient statistics and may
therefore hold them fixed while iterating q(A) and a sparse-prior factor.
"""
from __future__ import annotations

import copy
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from src.ssm.sparse_a_priors import SparseAPrior, RegularizedGroupHorseshoePrior


def direct_varx_sufficient_statistics(x, u, B_matrices, na=2, nb=3):
    """Sufficient statistics for directly observed VARX states.

    Coefficients use lag-major ordering ``[A1 row, ..., Ap row]``.  The first
    usable transition is ``max(na, nb-1)`` so no unobserved pre-sample state
    or input is silently imputed.
    """
    x, u = np.asarray(x, float), np.asarray(u, float)
    if u.ndim == 1:
        u = u[:, None]
    B = np.asarray(B_matrices, float)
    if len(x) != len(u) or B.shape[0] != nb:
        raise ValueError("Incompatible x, u, or B dimensions.")
    start = max(int(na), int(nb)-1)
    Z, residual = [], []
    for t in range(start, len(x)):
        Z.append(np.concatenate([x[t-lag] for lag in range(1, na+1)]))
        offset = sum(B[lag] @ u[t-lag] for lag in range(nb))
        residual.append(x[t]-offset)
    Z, residual = np.asarray(Z), np.asarray(residual)
    return {"S_zz": Z.T@Z, "S_zx": Z.T@residual,
            "S_xx": np.sum(residual*residual, axis=0),
            "n_transitions": len(Z), "start_index": start}


def gaussian_A_update(stats, q_diagonal, prior_precision, na=2,
                      diagonal_prior_precision=1e-4,
                      posterior_jitter=1e-8):
    """Rowwise Gaussian q(A) update in lag-major coefficient ordering."""
    G, H = np.asarray(stats["S_zz"], float), np.asarray(stats["S_zx"], float)
    q = np.asarray(q_diagonal, float); prior_precision = np.asarray(prior_precision, float)
    M, d = len(q), G.shape[0]
    if d != na*M or H.shape != (d, M):
        raise ValueError("Sufficient statistics do not match M and na.")
    means, covariances = np.zeros((M, d)), []
    eye = np.eye(d)
    for target in range(M):
        diagonal = np.empty(d)
        for source in range(M):
            columns = [lag*M+source for lag in range(na)]
            diagonal[columns] = (diagonal_prior_precision if source == target
                                 else prior_precision[target, source])
        precision = G/q[target] + np.diag(diagonal) + posterior_jitter*eye
        precision = .5*(precision+precision.T)
        try:
            factor = cho_factor(precision, lower=True, check_finite=False)
            covariance = cho_solve(factor, eye, check_finite=False)
        except np.linalg.LinAlgError:
            covariance = np.linalg.pinv(precision)
        covariance = .5*(covariance+covariance.T)
        if (not np.all(np.isfinite(covariance)) or
                np.any(np.diag(covariance) <= 0)):
            raise FloatingPointError("Invalid fixed-statistic q(A) covariance.")
        means[target] = covariance @ (H[:, target]/q[target])
        covariances.append(covariance)
    return means, np.asarray(covariances)


def fit_fixed_statistics(stats, Q, sparse_prior: SparseAPrior, na=2,
                         diagonal_prior_precision=1e-4,
                         posterior_jitter=1e-8, max_iter=500,
                         tol_A_change=1e-4, tol_prior_change=1e-4,
                         consecutive_required=3, random_state=None,
                         resume_state=None, checkpoint_callback=None,
                         checkpoint_interval=25):
    """Iterate q(A) <-> sparse-prior scales with statistics held fixed."""
    Q = np.asarray(Q, float); M = Q.shape[0]
    if resume_state is None:
        prior = sparse_prior.clone().initialize(M, na, random_state)
        means = np.zeros((M, na*M)); covariances = None
        start, streak, trace = 0, 0, []
    else:
        prior = sparse_prior.clone().initialize(M, na, random_state)
        prior.load_state_dict(resume_state["prior_state"])
        means = np.asarray(resume_state["beta_means"], float).copy()
        covariances = np.asarray(resume_state["row_covariances"], float).copy()
        start = int(resume_state["iteration"])
        streak = int(resume_state.get("convergence_streak", 0))
        trace = list(resume_state.get("trace", []))
        if resume_state.get("converged", False):
            state = copy.deepcopy(resume_state)
            state["prior_precision"] = prior.prior_precision_blocks()
            state["prior_diagnostics"] = prior.diagnostics()
            return state
    converged = False; iteration = start
    for iteration in range(start+1, int(max_iter)+1):
        old_means, old_prior = means.copy(), prior.posterior_state().copy()
        means, covariances = gaussian_A_update(
            stats, np.diag(Q), prior.prior_precision_blocks(), na,
            diagonal_prior_precision, posterior_jitter)
        update = prior.update(means, covariances)
        new_prior = prior.posterior_state()
        A_change = float(np.linalg.norm(means-old_means)/max(np.linalg.norm(old_means), 1e-12))
        prior_change = float(np.linalg.norm(new_prior-old_prior)/max(np.linalg.norm(old_prior), 1e-12))
        criterion = A_change <= tol_A_change and prior_change <= tol_prior_change
        streak = streak+1 if criterion else 0
        trace.append({"iteration":iteration, "relative_A_change":A_change,
                      "relative_prior_change":prior_change,
                      "scale_objective":float(update.get("objective", np.nan)),
                      "scale_optimizer_success":bool(update.get("success", True)),
                      "convergence_criterion":bool(criterion),
                      "convergence_streak":streak})
        state = {"iteration":iteration, "beta_means":means.copy(),
                 "row_covariances":covariances.copy(),
                 "prior_state":prior.state_dict(), "trace":trace,
                 "convergence_streak":streak}
        if checkpoint_callback is not None and iteration % checkpoint_interval == 0:
            checkpoint_callback(state)
        if streak >= consecutive_required:
            converged = True
            break
    state.update({"converged":converged, "n_iter":iteration,
                  "prior_precision":prior.prior_precision_blocks(),
                  "prior_diagnostics":prior.diagnostics()})
    if checkpoint_callback is not None:
        checkpoint_callback(state)
    return state


def _sample_horseshoe_precisions(prior, rng, n_samples):
    if not isinstance(prior, RegularizedGroupHorseshoePrior):
        raise TypeError("Scale-mixture sampling requires a regularized horseshoe prior.")
    tau = rng.normal(prior.mu_tau_, np.exp(prior.rho_tau_), n_samples)
    local = rng.normal(prior.mu_local_[None, :], np.exp(prior.rho_local_)[None, :],
                       size=(n_samples, len(prior.groups_)))
    log_scale = tau[:, None]+local
    return np.exp(np.clip(-2*log_scale, -700, 700))+prior.slab_scale**-2


def horseshoe_scale_mixture(stats, Q, prior, na=2,
                            diagonal_prior_precision=1e-4,
                            posterior_jitter=1e-8, n_samples=1000,
                            random_state=None, nested_counts=(100, 250, 500, 1000)):
    """Sample the fixed-statistic variational horseshoe scale mixture.

    One coefficient vector is drawn per scale draw.  The returned total
    covariance is the law-of-total-variance covariance, while quantiles use
    the actual coefficient samples and are therefore not Gaussianized.
    """
    rng = np.random.default_rng(random_state); M = np.asarray(Q).shape[0]; d = na*M
    precisions = _sample_horseshoe_precisions(prior, rng, int(n_samples))
    coefficient_samples = np.empty((n_samples, M, d))
    conditional_means = np.empty_like(coefficient_samples)
    conditional_covariance_sum = np.zeros((M, d, d))
    template = np.full((M, M), np.nan)
    groups = prior.groups_
    nested = {int(x) for x in nested_counts if int(x) <= n_samples}
    snapshots = {}
    for sample in range(n_samples):
        block = template.copy()
        for index, (target, source) in enumerate(groups):
            block[target, source] = precisions[sample, index]
        means, covariances = gaussian_A_update(
            stats, np.diag(Q), block, na, diagonal_prior_precision, posterior_jitter)
        conditional_means[sample] = means
        conditional_covariance_sum += covariances
        for target in range(M):
            coefficient_samples[sample, target] = rng.multivariate_normal(
                means[target], covariances[target], check_valid="ignore")
        count = sample+1
        if count in nested:
            avg = conditional_covariance_sum/count
            between = np.empty_like(avg)
            for target in range(M):
                between[target] = np.cov(conditional_means[:count, target], rowvar=False,
                                         ddof=0)
            snapshots[count] = avg+between
    mean_conditional_covariance = conditional_covariance_sum/n_samples
    between = np.empty_like(mean_conditional_covariance)
    for target in range(M):
        between[target] = np.cov(conditional_means[:, target], rowvar=False, ddof=0)
    total = mean_conditional_covariance+between
    return {"coefficient_samples":coefficient_samples,
            "conditional_mean_samples":conditional_means,
            "total_covariance":total,
            "mean_conditional_covariance":mean_conditional_covariance,
            "between_scale_covariance":between,
            "nested_total_covariances":snapshots,
            "quantiles":np.quantile(coefficient_samples, [.025, .5, .975], axis=0)}


def restore_prior(prior_template, state, M, na, random_state=None):
    """Restore a sparse prior from a fixed-statistic fit state."""
    prior = copy.deepcopy(prior_template).initialize(M, na, random_state)
    prior.load_state_dict(state["prior_state"])
    return prior


__all__ = ["direct_varx_sufficient_statistics", "gaussian_A_update",
           "fit_fixed_statistics", "horseshoe_scale_mixture", "restore_prior"]

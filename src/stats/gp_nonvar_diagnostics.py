"""37B posterior fidelity and rank-normalized MCMC qualification."""
from __future__ import annotations

import numpy as np
from arviz_stats.base import array_stats
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius


def mcmc_diagnostics(draws, active, energies=None, num_steps=None, diverging=None):
    """draws[chain,draw,target,row_column]; bulk ESS is rank-normalized."""
    rhat = array_stats.rhat(draws, chain_axis=0, draw_axis=1, method="rank")
    bulk = array_stats.ess(draws, chain_axis=0, draw_axis=1, method="bulk")
    tail = array_stats.ess(draws, chain_axis=0, draw_axis=1, method="tail", prob=(.05, .95))
    row = {"max_active_Rhat": float(np.max(rhat[active])), "min_active_bulk_ESS": float(np.min(bulk[active])),
           "min_active_tail_ESS": float(np.min(tail[active])), "max_all_Rhat": float(np.max(rhat)),
           "retained_per_chain": draws.shape[1], "chains": draws.shape[0]}
    if energies is not None:
        # Energy array can contain target-row blocks as a final axis.
        e = np.asarray(energies)
        bfmi = np.mean(np.diff(e, axis=1)**2, axis=1)/np.var(e, axis=1, ddof=1)
        row.update(E_BFMI_min=float(np.min(bfmi)), E_BFMI_by_chain=np.min(bfmi.reshape(len(bfmi), -1), axis=1).tolist())
    if num_steps is not None:
        row["maximum_tree_depth_fraction"] = float(np.mean(np.asarray(num_steps) >= 2**9))
    if diverging is not None:
        row["divergence_fraction"] = float(np.mean(diverging))
    row["convergence_passed"] = bool(row["max_active_Rhat"] < 1.05 and row["min_active_bulk_ESS"] > 200)
    if energies is not None:
        row["convergence_passed"] &= bool(row["E_BFMI_min"] >= .30 and row["divergence_fraction"] <= .005
                                           and row["maximum_tree_depth_fraction"] <= .01)
    return row, rhat, bulk, tail


def active_columns(mask, p):
    m = len(mask)
    return np.tile(mask, (1, p))


def posterior_moments(draws):
    flat = np.asarray(draws).reshape(-1, *draws.shape[2:])
    return np.mean(flat, axis=0), [np.cov(flat[:, target], rowvar=False) for target in range(flat.shape[1])]


def exact_gaussian_fidelity(mean, covariance, reference_mean, reference_covariance, mask, p):
    numerator = np.linalg.norm(mean-reference_mean)
    denominator = np.sqrt(sum(np.trace(v) for v in reference_covariance))
    ratios = np.concatenate([np.diag(a)/np.diag(b) for a, b in zip(covariance, reference_covariance)])
    errors = []
    m = len(mask)
    for target, source in zip(*np.where(mask)):
        idx = np.arange(p)*m+source
        a, b = covariance[target][np.ix_(idx, idx)], reference_covariance[target][np.ix_(idx, idx)]
        errors.append(float(np.linalg.norm(a-b)/np.linalg.norm(b)))
    row = {"mean_norm_over_sqrt_trace": float(numerator/denominator), "median_marginal_variance_ratio": float(np.median(ratios)),
           "median_active_group_covariance_error": float(np.median(errors))}
    row["analytic_fidelity_passed"] = bool(row["mean_norm_over_sqrt_trace"] <= .10 and
        .90 <= row["median_marginal_variance_ratio"] <= 1.10 and row["median_active_group_covariance_error"] <= .10)
    return row


def posterior_fidelity(mean, covariance, reference_mean, reference_covariance, mask, p):
    rows = []
    m = len(mask)
    for target, source in zip(*np.where(mask)):
        idx = np.arange(p)*m+source
        a, b = covariance[target][np.ix_(idx, idx)], reference_covariance[target][np.ix_(idx, idx)]
        delta = mean[target, idx]-reference_mean[target, idx]
        row = {"target": target, "source": source,
            "mean_standardized_RMSE": float(np.sqrt(np.mean(delta**2/np.diag(b)))),
            "median_variance_ratio": float(np.median(np.diag(a)/np.diag(b))),
            "group_relative_covariance_error": float(np.linalg.norm(a-b)/np.linalg.norm(b))}
        row["passed"] = bool(row["mean_standardized_RMSE"] <= .5 and
            .5 <= row["median_variance_ratio"] <= 2 and row["group_relative_covariance_error"] <= .5)
        rows.append(row)
    return rows


def stability(draws, mean, p):
    m = len(mean)
    flat = draws.reshape(-1, m, p*m)
    # Batched eigensolves bound memory while checking every retained draw.
    unstable = 0
    for start in range(0, len(flat), 128):
        beta = flat[start:start+128]
        F = np.zeros((len(beta), p*m, p*m))
        F[:, :m] = beta
        F[:, m:, :m*(p-1)] = np.eye(m*(p-1))
        radius = np.max(abs(np.linalg.eigvals(F)), axis=1)
        unstable += int(np.sum(radius >= 1.))
    mean_radius = var_companion_spectral_radius(mean.reshape(m, p, m).transpose(1, 0, 2))
    fraction = unstable/len(flat)
    return {"posterior_unstable_draw_fraction": fraction, "posterior_mean_spectral_radius": mean_radius,
            "posterior_stability_qualified": bool(fraction <= .05 and mean_radius < 1.)}

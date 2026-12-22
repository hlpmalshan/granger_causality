"""37B physical coefficient coordinates and the unchanged 37A group priors."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import gammaln, softmax
from src.ssm.gp_group_ard import KERNEL_GRID, lag_kernel, oracle_statistics
from src.ssm.gp_group_ard_reference import (
    input_offsets, trajectory_posterior, sample_trajectory, trajectory_statistics)


A0 = B0 = .001
SELF_PRECISION = 1e-4


def kernel_bank(prior, p=5):
    if prior == "IND":
        return np.eye(p)[None]
    if prior == "GP-FIXED":
        return lag_kernel(p, 4., .6)[None]
    if prior == "GP-THETA":
        return np.array([lag_kernel(p, *pair) for pair in KERNEL_GRID])
    raise ValueError(prior)


def initial_beta(m, p):
    beta = np.zeros((m, p*m))
    beta[np.arange(m), np.arange(m)] = .35
    if p > 1:
        beta[np.arange(m), m+np.arange(m)] = -.05
    return beta


def groups(beta, p):
    """[target,lag,source] -> [target,source,lag]; no contiguous-lag mistake."""
    m = beta.shape[0]
    return np.asarray(beta).reshape(m, p, m).transpose(0, 2, 1)


def from_groups(value):
    m, _, p = value.shape
    return np.asarray(value).transpose(0, 2, 1).reshape(m, p*m)


def physical_from_white(z, alpha, kernel):
    m, p = alpha.shape[0], kernel.shape[0]
    zg = groups(z, p)
    values = np.einsum("ab,ijb->ija", np.linalg.cholesky(kernel), zg)/np.sqrt(alpha[:, :, None])
    values[np.arange(m), np.arange(m)] = zg[np.arange(m), np.arange(m)]/np.sqrt(SELF_PRECISION)
    return from_groups(values)


def white_from_physical(beta, alpha, kernel):
    m, p = alpha.shape[0], kernel.shape[0]
    values = groups(beta, p)
    white = solve_triangular(np.linalg.cholesky(kernel),
        (values*np.sqrt(alpha[:, :, None])).reshape(-1, p).T, lower=True).T.reshape(m, m, p)
    white[np.arange(m), np.arange(m)] = values[np.arange(m), np.arange(m)]*np.sqrt(SELF_PRECISION)
    return from_groups(white)


def update_alpha(beta, kernel, rng):
    m, p = beta.shape[0], kernel.shape[0]
    values = groups(beta, p)
    white = solve_triangular(np.linalg.cholesky(kernel), values.reshape(-1, p).T, lower=True).T
    rate = B0+.5*np.sum(white.reshape(m, m, p)**2, axis=-1)
    alpha = rng.gamma(A0+p/2, 1/rate)
    np.fill_diagonal(alpha, 1.)
    return alpha


def theta_log_probabilities(beta, alpha, kernels):
    m, p = beta.shape[0], kernels.shape[-1]
    value = groups(beta, p)
    mask = ~np.eye(m, dtype=bool)
    scores = []
    for kernel in kernels:
        chol = np.linalg.cholesky(kernel)
        white = solve_triangular(chol, value[mask].T, lower=True).T
        scores.append(-m*(m-1)*np.log(np.diag(chol)).sum()
                      -.5*np.sum(alpha[mask]*np.sum(white**2, axis=1)))
    return np.asarray(scores)


def row_precision(alpha, target, kernel_precision, p):
    m = len(alpha)
    prior = np.zeros((m*p, m*p))
    for source in range(m):
        columns = np.arange(p)*m+source
        block = SELF_PRECISION*np.eye(p) if source == target else alpha[target, source]*kernel_precision
        prior[np.ix_(columns, columns)] = block
    return prior


def gaussian_rows(stats, alpha, kernel, qdiag, rng=None):
    """Exact conditional rows. A sample uses a precision triangular solve."""
    m, p = len(alpha), len(kernel)
    ki = cho_solve(cho_factor(kernel, lower=True), np.eye(p))
    means, covariances, samples = [], [], []
    for target in range(m):
        precision = stats["S_zz"]/qdiag[target]+row_precision(alpha, target, ki, p)
        chol = cho_factor((precision+precision.T)/2, lower=True)
        mean = cho_solve(chol, stats["S_zx"][:, target]/qdiag[target])
        means.append(mean)
        if rng is None:
            covariances.append(cho_solve(chol, np.eye(m*p)))
        else:
            samples.append(mean+solve_triangular(chol[0].T, rng.standard_normal(m*p), lower=False))
    return (np.asarray(means), covariances) if rng is None else np.asarray(samples)


def collapsed_log_prior(beta, kernel):
    m, p = beta.shape[0], len(kernel)
    value = groups(beta, p)
    mask = ~np.eye(m, dtype=bool)
    chol = np.linalg.cholesky(kernel)
    white = solve_triangular(chol, value[mask].T, lower=True).T
    constant = gammaln(A0+p/2)-gammaln(A0)+A0*np.log(B0)-p/2*np.log(2*np.pi)-np.log(np.diag(chol)).sum()
    total = np.sum(constant-(A0+p/2)*np.log(B0+.5*np.sum(white**2, axis=1)))
    self_values = value[np.arange(m), np.arange(m)]
    total += .5*m*p*np.log(SELF_PRECISION/(2*np.pi))-.5*SELF_PRECISION*np.sum(self_values**2)
    return float(total)


def gibbs_transition(beta, alpha, index, kernels, data, rng, oracle_stats=None, offsets=None):
    if oracle_stats is None:
        m, p = len(alpha), len(kernels[0])
        A = beta.reshape(m, p, m).transpose(1, 0, 2)
        chol, mean = trajectory_posterior(A, data["Q"], data["C"], data["R"], data["y"], offsets)
        stats = trajectory_statistics(sample_trajectory(chol, mean, rng)[0], offsets, p)
    else:
        stats = oracle_stats
    beta = gaussian_rows(stats, alpha, kernels[index], np.diag(data["Q"]), rng)
    alpha = update_alpha(beta, kernels[index], rng)
    if len(kernels) > 1:
        index = int(rng.choice(len(kernels), p=softmax(theta_log_probabilities(beta, alpha, kernels))))
    return beta, alpha, index

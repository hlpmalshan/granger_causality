"""37B oracle blocked Gibbs: exact Gaussian rows and Gamma edge precisions."""
import numpy as np
from numba import njit


@njit(cache=True)
def _solve_lower(chol, rhs):
    out = rhs.copy()
    for i in range(len(out)):
        out[i] = (out[i]-np.dot(chol[i, :i], out[:i]))/chol[i, i]
    return out


@njit(cache=True)
def _solve_upper_from_lower(chol, rhs):
    out = rhs.copy()
    for i in range(len(out)-1, -1, -1):
        out[i] = (out[i]-np.dot(chol[i+1:, i], out[i+1:]))/chol[i, i]
    return out


@njit(cache=True)
def oracle_gibbs_chunk(beta, alpha, kernel_chol, kernel_precision, gram, rhs, qdiag, count, rng):
    chains, m, d = beta.shape
    p = kernel_chol.shape[0]
    draws = np.empty((count, chains, m, d))
    alpha_draws = np.empty((count, chains, m, m))
    for iteration in range(count):
        for chain in range(chains):
            for target in range(m):
                precision = gram/qdiag[target]
                for source in range(m):
                    for lag in range(p):
                        if source == target:
                            precision[lag*m+source, lag*m+source] += 1e-4
                        else:
                            for other in range(p):
                                precision[lag*m+source, other*m+source] += alpha[chain, target, source]*kernel_precision[lag, other]
                chol = np.linalg.cholesky(precision)
                mean = _solve_upper_from_lower(chol, _solve_lower(chol, rhs[:, target]/qdiag[target]))
                beta[chain, target] = mean+_solve_upper_from_lower(chol, rng.standard_normal(d))
                for source in range(m):
                    if source == target:
                        continue
                    value = np.empty(p)
                    for lag in range(p):
                        value[lag] = beta[chain, target, lag*m+source]
                    white = _solve_lower(kernel_chol, value)
                    alpha[chain, target, source] = rng.gamma(.001+p/2, 1/(.001+.5*np.dot(white, white)))
            draws[iteration, chain] = beta[chain]
            alpha_draws[iteration, chain] = alpha[chain]
    return beta, alpha, draws, alpha_draws

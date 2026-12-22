"""Exact blocked elliptical slice updates for the 37B Gaussian edge prior.

Known-state regression uses sufficient statistics and two independent-prior
blocks per row (self history; all off-diagonal coefficients). No slice-step
size is introduced. A complete sweep is one retained sampler transition.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def oracle_ess_chunk(beta, alpha, kernel_chol, gram, rhs, qdiag, count, infer_alpha, rng):
    chains, m, d = beta.shape
    p = kernel_chol.shape[0]
    draws = np.empty((count, chains, m, d))
    alpha_draws = np.empty((count, chains, m, m))
    evaluations = np.zeros((count, chains), dtype=np.int64)
    shrinks = np.zeros_like(evaluations)
    for iteration in range(count):
        for chain in range(chains):
            for target in range(m):
                for self_block in (True, False):
                    columns = np.empty(p if self_block else p*(m-1), dtype=np.int64)
                    position = 0
                    for lag in range(p):
                        for source in range(m):
                            if (source == target) == self_block:
                                columns[position] = lag*m+source
                                position += 1
                    old = beta[chain, target, columns].copy()
                    nu_full = np.zeros(d)
                    for source in range(m):
                        if (source == target) != self_block:
                            continue
                        normal = rng.standard_normal(p)
                        value = 100.*normal if self_block else kernel_chol@normal/np.sqrt(alpha[chain, target, source])
                        for lag in range(p):
                            nu_full[lag*m+source] = value[lag]
                    nu = nu_full[columns]
                    score = (rhs[:, target]-gram@beta[chain, target])/qdiag[target]
                    subgram = gram[columns][:, columns]/qdiag[target]
                    angle = rng.uniform(0., 2*np.pi)
                    lower, upper = angle-2*np.pi, angle
                    threshold = np.log(rng.uniform())
                    while True:
                        proposed = old*np.cos(angle)+nu*np.sin(angle)
                        delta = proposed-old
                        change = delta@score[columns]-.5*delta@subgram@delta
                        evaluations[iteration, chain] += 1
                        if change >= threshold:
                            beta[chain, target, columns] = proposed
                            break
                        shrinks[iteration, chain] += 1
                        if angle < 0.:
                            lower = angle
                        else:
                            upper = angle
                        angle = rng.uniform(lower, upper)
                if infer_alpha:
                    for source in range(m):
                        if source == target:
                            continue
                        value = np.empty(p)
                        for lag in range(p):
                            value[lag] = beta[chain, target, lag*m+source]
                        white = np.linalg.solve(kernel_chol, value)
                        rate = .001+.5*np.dot(white, white)
                        alpha[chain, target, source] = rng.gamma(.001+p/2, 1/rate)
            draws[iteration, chain] = beta[chain]
            alpha_draws[iteration, chain] = alpha[chain]
    return beta, alpha, draws, alpha_draws, evaluations, shrinks


def elliptical_slice(current, prior_draw, log_likelihood, current_loglik, rng):
    """Generic physical-coordinate ESS block, with an exact Gaussian prior draw."""
    threshold = current_loglik+np.log(rng.uniform())
    angle = rng.uniform(0, 2*np.pi)
    lower, upper = angle-2*np.pi, angle
    evaluations, shrinks = 0, 0
    while True:
        proposed = current*np.cos(angle)+prior_draw*np.sin(angle)
        likelihood = float(log_likelihood(proposed))
        evaluations += 1
        if np.isfinite(likelihood) and likelihood >= threshold:
            return proposed, likelihood, evaluations, shrinks
        shrinks += 1
        if angle < 0:
            lower = angle
        else:
            upper = angle
        angle = rng.uniform(lower, upper)

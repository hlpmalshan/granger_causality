"""Exact banded Gaussian simulation smoother and reduced GP-ARD Gibbs.

The banded precision is the same linear Gaussian model as the production
companion Kalman filter, including its N(0,10 I) prehistory and special t=0
initial density. It is a trajectory precision, never a covariance across A.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, solve_banded, cho_factor, cho_solve
from scipy.special import softmax
from src.ssm.gp_group_ard import GPGroupARD, KERNEL_GRID, lag_kernel
from src.ssm.ssm_varx_p_simulator import make_exogenous_regressor


def input_offsets(u, B):
    return np.array([np.hstack(B)@make_exogenous_regressor(u, t, len(B)) for t in range(len(u))])


def trajectory_posterior(A, Q, C, R, y, offsets):
    """Return upper-banded Cholesky of trajectory precision and posterior mean.

    Expanded trajectory runs x_(1-p),...,x_0,...,x_(T-1), in chronological
    order. Only x_0,...,x_(T-1) have observations. Exactly T-1 transitions.
    """
    A, y = np.asarray(A), np.asarray(y)
    p, m, _ = A.shape
    T = len(y)
    n, width = (T+p-1)*m, (p+1)*m-1
    precision = np.zeros((width+1, n))
    rhs = np.zeros(n)
    design = np.hstack([-A[k] for k in range(p-1, -1, -1)]+[np.eye(m)])
    qsolve = cho_solve(cho_factor(Q, lower=True), design)
    gram = design.T@qsolve
    transition = np.arange(T-1)*m
    for a in range(design.shape[1]):
        for b in range(a, design.shape[1]):
            precision[width+a-b, transition+b] += gram[a, b]
    local_rhs = offsets[1:]@qsolve
    for a in range(design.shape[1]):
        rhs[transition+a] += local_rhs[:, a]
    rsolve = cho_solve(cho_factor(R, lower=True), C)
    obs_gram = C.T@rsolve
    observed = (np.arange(T)+p-1)*m
    for a in range(m):
        for b in range(a, m):
            precision[width+a-b, observed+b] += obs_gram[a, b]
    rhs.reshape(-1, m)[p-1:] += y@rsolve
    # s0 prior propagated by identity (not F) at the first filter step.
    prior_variance = np.r_[np.full((p-1)*m, 10.), 10.+np.diag(Q)]
    precision[width, :p*m] += 1/prior_variance
    rhs[(p-1)*m:p*m] += offsets[0]/(10.+np.diag(Q))
    chol = cholesky_banded(precision, lower=False, check_finite=False)
    mean = cho_solve_banded((chol, False), rhs, check_finite=False)
    return chol, mean.reshape(-1, m)


def sample_trajectory(chol, mean, rng, n_samples=1):
    n = mean.size
    noise = rng.standard_normal((n, n_samples))
    delta = solve_banded((0, len(chol)-1), chol, noise, check_finite=False)
    return mean[None]+delta.T.reshape(n_samples, *mean.shape)


def trajectory_statistics(expanded, offsets, p):
    x = np.asarray(expanded)
    stop = len(x)
    z = np.hstack([x[p-k:stop-k] for k in range(1, p+1)])
    residual = x[p:]-offsets[1:]
    return {"S_zz": z.T@z, "S_zx": z.T@residual,
            "S_xx": np.sum(residual**2, axis=0), "n_transitions": len(z)}


def kernel_conditional_log_probabilities(beta, alpha, p):
    m = beta.shape[0]
    values = []
    for ell, rho in KERNEL_GRID:
        kernel = lag_kernel(p, ell, rho)
        factor = cho_factor(kernel, lower=True)
        logdet = 2*np.log(np.diag(factor[0])).sum()
        value = -.5*m*(m-1)*logdet
        for target in range(m):
            for source in range(m):
                if target != source:
                    a = beta[target, np.arange(p)*m+source]
                    value -= .5*alpha[target, source]*a@cho_solve(factor, a)
        values.append(value)
    return np.asarray(values)


def initialize_chain(data, seed, initial_kernel_index=0):
    rng = np.random.default_rng(seed)
    p = len(data["A"])
    obj = GPGroupARD(na=p, nb=len(data["B"]), C=data["C"], B_matrices=data["B"],
                     Q=data["Q"], R=data["R"], kernel=lag_kernel(p, *KERNEL_GRID[initial_kernel_index]),
                     posterior_jitter=0.)
    obj.initialize_regression()
    beta = obj._beta_means_.copy()+rng.normal(0, .03, obj._beta_means_.shape)
    return {"model": obj, "beta": beta, "theta_index": initial_kernel_index,
            "rng_state": rng.bit_generator.state, "draws": [], "theta": [], "iterations": 0}


def gibbs_chunk(state, data, offsets, iterations, burn_in):
    """Untruncated conjugate conditionals: never project sampled A to stability."""
    rng = np.random.default_rng()
    rng.bit_generator.state = state["rng_state"]
    obj = state["model"]
    p, m = obj.na, obj.n_states
    kernels = [lag_kernel(p, *pair) for pair in KERNEL_GRID]
    factors = [cho_factor(k, lower=True) for k in kernels]
    precisions = [cho_solve(factor, np.eye(p)) for factor in factors]
    logdets = [float(2*np.log(np.diag(factor[0])).sum()) for factor in factors]
    for _ in range(iterations):
        index = state["theta_index"]
        obj.kernel = kernels[index]
        obj.kernel_precision = precisions[index]
        obj.kernel_logdet = logdets[index]
        chol, mean = trajectory_posterior(obj._unpack_A(state["beta"]), data["Q"], data["C"], data["R"], data["y"], offsets)
        expanded = sample_trajectory(chol, mean, rng)[0]
        stats = trajectory_statistics(expanded, offsets, p)
        obj._update_q_A(stats)
        beta = np.array([rng.multivariate_normal(obj._beta_means_[i], obj.A_row_covariances_[i]) for i in range(m)])
        vectors, alpha = [], []
        for target in range(m):
            for source in range(m):
                if source == target:
                    continue
                a = beta[target, obj._source_columns(source)]
                rate = obj.b0+.5*a@obj.kernel_precision@a
                obj.alpha_mean_[target, source] = rng.gamma(obj.a0+p/2, 1/rate)
                vectors.append(a)
                alpha.append(obj.alpha_mean_[target, source])
        vectors, alpha = np.asarray(vectors), np.asarray(alpha)
        log_probs = np.array([-.5*m*(m-1)*ld-.5*np.sum(alpha*np.einsum("ni,ij,nj->n", vectors, ki, vectors))
                              for ld, ki in zip(logdets, precisions)])
        index = int(rng.choice(len(KERNEL_GRID), p=softmax(log_probs)))
        state["beta"], state["theta_index"] = beta, index
        state["iterations"] += 1
        if state["iterations"] > burn_in:
            state["draws"].append(beta.copy())
            state["theta"].append(index)
    state["rng_state"] = rng.bit_generator.state
    return state

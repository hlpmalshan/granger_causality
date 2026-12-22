"""37B marginalized-alpha Laplace, with AD optimization and Hessian gates."""
from __future__ import annotations

import time
from functools import lru_cache
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
from scipy.special import softmax
from src.ssm.gp_nonvar_jax import collapsed_row_prior, collapsed_prior, oracle_row_loglik, kalman_loglik


def oracle_row_objective(beta, target, kernel, gram, rhs, xx, q, n):
    return -oracle_row_loglik(beta, gram, rhs, xx, q, n)-collapsed_row_prior(beta, target, kernel)


def latent_objective(flat_beta, kernel, y, offsets, C, Q, R):
    beta = flat_beta.reshape(C.shape[1], -1)
    return -kalman_loglik(beta, y, offsets, C, Q, R)-collapsed_prior(beta, kernel)


def hessian_covariance(hessian):
    hessian = (hessian+hessian.T)/2
    eigen, vectors = np.linalg.eigh(hessian)
    largest, smallest = float(eigen[-1]), float(eigen[0])
    row = {"minimum_eigenvalue": smallest, "maximum_eigenvalue": largest,
           "negative_eigenvalues_clipped": 0, "locally_positive": False}
    if largest <= 0 or smallest < -1e-6*largest:
        row["status"] = "LAPLACE_MODE_NOT_LOCALLY_POSITIVE"
        return None, None, row
    negative = eigen < 0
    row["negative_eigenvalues_clipped"] = int(negative.sum())
    eigen[negative] = 1e-10*largest
    if np.any(eigen <= 0):
        row["status"] = "LAPLACE_HESSIAN_SINGULAR"
        return None, None, row
    covariance = (vectors/eigen)@vectors.T
    row.update(locally_positive=True, status="LOCALLY_POSITIVE", condition_number=float(eigen.max()/eigen.min()))
    return covariance, float(np.log(eigen).sum()), row


@lru_cache(maxsize=None)
def derivatives(objective):
    return jax.jit(jax.value_and_grad(objective)), jax.jit(jax.hessian(objective))


def optimize_mode(objective, initial, args, maximum_iterations=2000):
    value_grad, hessian_fn = derivatives(objective)
    evaluations, history = 0, []
    def evaluate(x):
        nonlocal evaluations
        evaluations += 1
        value, gradient = value_grad(jnp.asarray(x), *args)
        return float(value), np.asarray(gradient)
    def hessian(x):
        return np.asarray(hessian_fn(jnp.asarray(x), *args))
    def callback(x):
        history.append(evaluate(x)[0])
    wall = time.perf_counter()
    result = minimize(evaluate, np.asarray(initial), jac=True, hess=hessian, method="trust-exact",
                      callback=callback, options={"maxiter": maximum_iterations, "gtol": 1e-6})
    mode = result.x.copy()
    value, gradient = evaluate(mode)
    H = hessian(mode)
    relative = abs(history[-1]-history[-2])/max(abs(history[-2]), 1.) if len(history) > 1 else np.inf
    # A few actual Newton corrections handle objective roundoff near stationarity.
    # No eigenvalue modification is used in these optimizer steps.
    polished = 0
    while (np.max(abs(gradient)) > 1e-6 or relative > 1e-9) and polished < 3 and result.nit+polished < maximum_iterations:
        try:
            np.linalg.cholesky((H+H.T)/2)
            proposed = mode-np.linalg.solve(H, gradient)
        except np.linalg.LinAlgError:
            break
        new_value, new_gradient = evaluate(proposed)
        if new_value > value+1e-12*max(abs(value), 1.) or np.max(abs(new_gradient)) > np.max(abs(gradient)):
            break
        relative = abs(new_value-value)/max(abs(value), 1.)
        mode, value, gradient = proposed, new_value, new_gradient
        H = hessian(mode)
        polished += 1
    covariance, logdet, hessian_diagnostic = hessian_covariance(H)
    converged = bool(np.max(abs(gradient)) <= 1e-6 and relative <= 1e-9 and covariance is not None)
    diagnostic = {"optimizer_iterations": int(result.nit+polished), "objective_evaluations": evaluations,
                  "gradient_infinity_norm": float(np.max(abs(gradient))), "relative_objective_change": float(relative),
                  "optimizer_message": str(result.message), "converged": converged,
                  "wall_seconds": time.perf_counter()-wall, **hessian_diagnostic}
    return {"mean": mode, "covariance": covariance, "negative_log_posterior": value,
            "Hessian_logdet": logdet, "diagnostics": diagnostic}


def oracle_laplace(stats, kernel, initial, qdiag):
    means, covariances, diagnostics, log_evidence = [], [], [], 0.
    for target in range(len(initial)):
        args = tuple(map(jnp.asarray, (target, kernel, stats["S_zz"], stats["S_zx"][:, target],
                                       stats["S_xx"][target], qdiag[target], stats["n_transitions"])))
        result = optimize_mode(oracle_row_objective, initial[target], args)
        means.append(result["mean"])
        covariances.append(result["covariance"])
        diagnostics.append({"target": target, **result["diagnostics"]})
        if result["diagnostics"]["converged"]:
            log_evidence += -result["negative_log_posterior"]+len(initial[target])/2*np.log(2*np.pi)-.5*result["Hessian_logdet"]
    return {"mean": np.array(means), "covariance": covariances, "diagnostics": diagnostics,
            "passed": all(row["converged"] for row in diagnostics), "Laplace_log_evidence": log_evidence}

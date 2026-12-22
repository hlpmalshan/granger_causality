"""Scientific validation gates for Experiment 36A's observed-data scores."""
from __future__ import annotations

import numpy as np
from src.ssm.kalman_varx_p import kalman_smooth_varx_p_companion
from src.ssm.ssm_varx_p_simulator import (
    build_var_companion_matrix, build_varx_companion_input_matrix,
    build_companion_process_covariance, build_companion_observation_matrix,
    generate_ssm_varx_p_data)
from src.stats.edge_orthogonal_uq import (
    fisher_row_moments, hac_meat, orthogonal_edge, input_design)


def smooth_at(data, A=None, B=None, Q=None):
    A = data["A"] if A is None else A
    B = data["B"] if B is None else B
    Q = data["Q"] if Q is None else Q
    p, m = len(A), len(Q)
    return kalman_smooth_varx_p_companion(data["y"], data["u"],
        build_var_companion_matrix(A), build_varx_companion_input_matrix(B, m, p),
        build_companion_process_covariance(Q, p), data["R"],
        build_companion_observation_matrix(data["C"], p), len(B))


def small_score_case(p=5, T=90, seed=360090):
    rng = np.random.default_rng(seed)
    m, my = 3, 5
    A = np.zeros((p, m, m)); A[0] = .3*np.eye(m)
    if p > 1:
        A[1] = -.04*np.eye(m)
    A[0, 1, 0] = .12
    for lag in range(1, p):
        A[lag, 1, 0] = .04/(lag+1)
    B = rng.normal(0, .12, (3, m, 2))
    C = rng.normal(size=(my, m))/np.sqrt(my)
    Q, R = np.diag([.4, .7, .5]), .6*np.eye(my)
    u = rng.normal(size=(T, 2))
    sim = generate_ssm_varx_p_data(A, B, u, Q, R, C=C, random_seed=seed+1)
    return {"A": A, "B": B, "Q": Q, "R": R, "C": C,
            "u": u, "y": sim["y"], "x": sim["x"]}


def validate_fisher_scores(epsilons=(1e-3, 3e-4, 1e-4, 3e-5), tolerance=1e-4):
    data = small_score_case()
    sm = smooth_at(data)
    moments = fisher_row_moments(sm, data["u"], data["A"], data["B"], data["Q"])
    scores = moments["scores"].sum(axis=1)
    m, p, d_B = len(data["Q"]), len(data["A"]), np.hstack(data["B"]).shape[1]
    directions = [("A", 1, 0, 0), ("A", 1, p-1, 0), ("A", 0, 1, 2),
                  ("B", 0, 0, 0), ("B", 2, 2, 1), ("logQ", 1, 0, 0)]
    rows = []
    for block, target, lag, source in directions:
        col = lag*m+source if block == "A" else (
            p*m+lag*data["u"].shape[1]+source if block == "B" else p*m+d_B)
        analytic = scores[target, col]
        errors = []
        direction_rows = []
        for eps in epsilons:
            likelihoods = []
            for sign in (1., -1.):
                A, B, Q = [data[k].copy() for k in ("A", "B", "Q")]
                if block == "A":
                    A[lag, target, source] += sign*eps
                elif block == "B":
                    B[lag, target, source] += sign*eps
                else:
                    Q[target, target] *= np.exp(sign*eps)
                likelihoods.append(smooth_at(data, A, B, Q)["log_likelihood"])
            finite = (likelihoods[0]-likelihoods[1])/(2*eps)
            error = abs(analytic-finite)/max(abs(analytic), abs(finite), 1e-8)
            errors.append(error)
            direction_rows.append({"parameter_block": block, "target": target,
                "lag": lag+1 if block == "A" else lag, "source_or_input": source,
                "epsilon": eps, "analytic_score": analytic, "finite_difference_score": finite,
                "relative_gradient_error": error, "well_scaled_direction": abs(analytic) > 1e-5,
                "epsilon_passed": error <= tolerance})
        # At least two adjacent passing epsilons; one fortuitous epsilon is insufficient.
        stable = any(errors[k] <= tolerance and errors[k+1] <= tolerance
                     for k in range(len(errors)-1))
        for row in direction_rows:
            row["stable_epsilon_region"] = stable
            row["direction_passed"] = stable
        rows.extend(direction_rows)
    return rows, all(r["direction_passed"] for r in rows)


def direct_regression_validation(T=30000, seed=360091):
    """Known-x Gaussian VARX: profile one-step equals OLS; HC0 is exact.

    Robust reference uses the residuals at the penalized starting center,
    as does the one-step sandwich. Gaussian Fisher agreement is asymptotic.
    """
    rng = np.random.default_rng(seed)
    m, p, nb, q = 3, 5, 3, .7
    A = np.zeros((p, m, m)); A[0] = .3*np.eye(m); A[0, 1, 0] = .13
    B = rng.normal(0, .1, (nb, m, 1))
    u = rng.normal(size=(T+p, 1))
    data = generate_ssm_varx_p_data(A, B, u, q*np.eye(m), .6*np.eye(m),
                                  random_seed=seed+1)
    x = data["x"]
    design = np.column_stack([x[p-k:len(x)-k] for k in range(1, p+1)]
                             + [input_design(u, nb)[p:]])
    response = x[p:, 1]
    gram = design.T @ design
    ols = np.linalg.solve(gram, design.T @ response)
    start = np.linalg.solve(gram+10*np.eye(len(gram)), design.T @ response)
    residual = response-design @ start
    scores = design*residual[:, None]/q
    h = gram/q
    columns = np.arange(p)*m
    result = orthogonal_edge(scores, h, columns, start[columns], 0)
    hc0 = np.linalg.solve(gram, (design*residual[:, None]).T @ (design*residual[:, None]))
    hc0 = np.linalg.solve(gram, hc0.T).T[np.ix_(columns, columns)]
    fisher = np.linalg.solve(h, np.eye(len(h)))[np.ix_(columns, columns)]
    robust_error = np.linalg.norm(result["covariance"]-hc0)/np.linalg.norm(hc0)
    fisher_error = np.linalg.norm(result["covariance"]-fisher)/np.linalg.norm(fisher)
    center_error = np.linalg.norm(result["debiased_center"]-ols[columns])
    row = {"case": "direct_known_x_gaussian_VARX_iid", "T": T, "p": p,
        "HAC_bandwidth": 0, "score_information_scaling": "SUM",
        "robust_covariance_relative_error": float(robust_error),
        "inverse_Fisher_relative_error": float(fisher_error),
        "one_step_vs_OLS_absolute_error": float(center_error),
        "robust_covariance_passed": robust_error <= 1e-10,
        "inverse_Fisher_passed": fisher_error <= .10,
        "one_step_passed": center_error <= 1e-10}
    row["passed"] = all(row[k] for k in ("robust_covariance_passed",
                                         "inverse_Fisher_passed", "one_step_passed"))
    return [row], row["passed"]

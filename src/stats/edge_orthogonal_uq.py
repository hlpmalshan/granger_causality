"""Local observed-data Fisher scores and edge-wise, SUM-scaled HAC inference.

The likelihood convention is the canonical companion Kalman filter: at t=0
the state has mean G phi_0 and covariance 10 I + Q_aug, independently of A.
Later transitions have variance Q. Scores exclude all ARD/other penalties.
Louis bread is E[-d² log p(x,y)] - Cov(sum complete scores | y), including
cross-time missing information, estimated by joint FFBS (never independent
marginal draws). No full estimator refits are used by this module.
"""
from __future__ import annotations

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve

from src.ssm.ssm_varx_p_simulator import make_exogenous_regressor


def sym(matrix):
    return .5 * (matrix + matrix.swapaxes(-1, -2))


def conditioning(matrix):
    """Report raw diagnostics, before any stabilization."""
    singular = np.linalg.svd(matrix, compute_uv=False)
    eigen = np.linalg.eigvalsh(sym(matrix))
    tolerance = max(matrix.shape) * np.finfo(float).eps * singular[0]
    return {"condition_number": float(singular[0] / singular[-1])
            if singular[-1] > 0 else np.inf,
            "numerical_rank": int(np.sum(singular > tolerance)),
            "minimum_singular_value": float(singular[-1]),
            "minimum_eigenvalue": float(eigen[0]),
            "negative_eigenvalues": int(np.sum(eigen < 0)),
            "dimension": len(matrix)}


def numerical_psd(matrix, relative_floor=1e-12, absolute_floor=1e-14):
    """Only a numerical floor, with explicit raw and adjustment diagnostics."""
    matrix = sym(np.asarray(matrix, float))
    if not np.isfinite(matrix).all():
        raise FloatingPointError("Nonfinite covariance/information matrix")
    eigen, vectors = np.linalg.eigh(matrix)
    floor = max(absolute_floor, relative_floor * max(float(np.max(np.abs(eigen))), 1e-30))
    corrected = np.maximum(eigen, floor)
    result = sym((vectors * corrected) @ vectors.T)
    return result, {"raw_min_eigenvalue": float(eigen[0]),
                    "raw_negative_eigenvalues": int(np.sum(eigen < 0)),
                    "eigenvalue_floor": float(floor),
                    "floored_eigenvalues": int(np.sum(eigen < floor)),
                    "stabilization_relative_norm": float(np.linalg.norm(result-matrix)
                                                        / max(np.linalg.norm(matrix), 1e-30))}


def input_design(u, nb):
    u = np.asarray(u, float)
    if u.ndim == 1:
        u = u[:, None]
    return np.asarray([make_exogenous_regressor(u, t, nb) for t in range(len(u))])


def fisher_row_moments(smooth_result, u, A, B, Q, initial_variance=10., backend="numpy"):
    """Exact per-time scores for [lag-major A row, lag-major B row, log Qii].

    Return scores[M,T,d_A+d_B+1] and SUM-scaled expected complete Hessians.
    The Q score uses E[e²], not the squared posterior mean residual. A/B
    scores include Cov(z,e). This is inference at fitted mean parameters;
    q(A) covariance must not be added to these conditional moments.
    """
    A, B, Q = np.asarray(A), np.asarray(B), np.asarray(Q)
    p, m, _ = A.shape
    if not np.allclose(Q, np.diag(np.diag(Q))) or np.any(np.diag(Q) <= 0):
        raise ValueError("Fisher row scores require positive diagonal Q")
    d = p*m
    sm = smooth_result["smoother"]
    means, covs, lag = sm["x_smooth"], sm["P_smooth"], sm["P_lag_one"]
    phi = input_design(u, len(B))
    beta, gamma = np.hstack(A), np.hstack(B)
    if backend == "cuda":
        import torch
        xp = torch
        def array(x):
            return torch.as_tensor(x, dtype=torch.float64, device="cuda")
        z, pc, cross, xc, ph, aa, bb = map(array, (
            means[:-1], covs[:-1], lag[1:, :m], means[1:, :m],
            phi[1:], beta, gamma))
        err = xc - z @ aa.T - ph @ bb.T
        ze = cross.transpose(1, 2) - pc @ aa.T
        ez = z[:, :, None]*err[:, None, :] + ze
        second = (array(np.diagonal(covs[1:, :m, :m], axis1=1, axis2=2))
                  + xp.einsum("id,tdk,ik->ti", aa, pc, aa)
                  - 2*xp.einsum("itd,id->ti", cross.permute(1, 0, 2), aa)
                  + err**2)
        ez, err, second = [v.cpu().numpy() for v in (ez, err, second)]
    elif backend == "numpy":
        z, pc, cross = means[:-1], covs[:-1], lag[1:, :m]
        err = means[1:, :m] - z @ beta.T - phi[1:] @ gamma.T
        ze = cross.swapaxes(1, 2) - pc @ beta.T
        ez = z[:, :, None]*err[:, None, :] + ze
        second = (np.diagonal(covs[1:, :m, :m], axis1=1, axis2=2)
                  + np.einsum("id,tdk,ik->ti", beta, pc, beta)
                  - 2*np.einsum("tid,id->ti", cross, beta) + err**2)
    else:
        raise ValueError("backend must be numpy or cuda")
    q = np.diag(Q)
    n = d + phi.shape[1] + 1
    scores = np.zeros((m, len(means), n))
    scores[:, 1:, :d] = (ez/q[None, None, :]).transpose(2, 0, 1)
    scores[:, 1:, d:-1] = (phi[1:, :, None]*err[:, None, :]/q).transpose(2, 0, 1)
    scores[:, 1:, -1] = (.5*(second/q-1)).T
    # Exact first-observation score; A does not occur in this initial density.
    e0 = means[0, :m] - gamma @ phi[0]
    v0 = initial_variance+q
    e02 = np.diag(covs[0])[:m]+e0**2
    scores[:, 0, d:-1] = e0[:, None]*phi[0]/v0[:, None]
    scores[:, 0, -1] = .5*q*(e02/v0**2-1/v0)
    design = np.column_stack((means[:-1], phi[1:]))
    gram = design.T @ design
    gram[:d, :d] += covs[:-1].sum(axis=0)
    complete = np.empty((m, n, n))
    for i in range(m):
        h = np.zeros((n, n))
        h[:-1, :-1] = gram/q[i]
        h[:-1, -1] = scores[i, 1:, :-1].sum(axis=0)
        h[-1, :-1] = h[:-1, -1]
        h[-1, -1] = .5*second[:, i].sum()/q[i]
        h[d:-1, d:-1] += np.outer(phi[0], phi[0])/v0[i]
        h[d:-1, -1] += q[i]*phi[0]*e0[i]/v0[i]**2
        h[-1, d:-1] = h[d:-1, -1]
        h[-1, -1] += .5*(q[i]/v0[i]-q[i]*e02[i]/v0[i]**2
                                  -q[i]**2/v0[i]**2+2*q[i]**2*e02[i]/v0[i]**3)
        complete[i] = sym(h)
    return {"scores": scores, "complete_information": complete,
            "expected_residual_second_moment": second, "input_design": phi}


def joint_ffbs_cached(smooth_result, F, n_samples, seed):
    """Canonical joint FFBS, caching covariance factors across draws.

    Companion shift blocks can be singular; use eigensquare roots and clip
    roundoff-negative eigenvalues to zero without injecting artificial noise.
    """
    filt, sm = smooth_result["filter"], smooth_result["smoother"]
    mf, pf, mp, pp = [filt[k] for k in ("x_filt", "P_filt", "x_pred", "P_pred")]
    gains = sm["smoother_gains"]
    rng = np.random.default_rng(seed)
    T, d = mf.shape
    draws = np.empty((n_samples, T, d))
    minimum, clipped = 0., 0
    def factor(cov):
        nonlocal minimum, clipped
        eigen, vectors = np.linalg.eigh(sym(cov))
        minimum = min(minimum, float(eigen[0]))
        clipped += int(np.sum(eigen < 0))
        if eigen[0] < -1e-7*max(float(eigen[-1]), 1.):
            raise np.linalg.LinAlgError("FFBS covariance has substantive negative eigenvalues")
        return vectors*np.sqrt(np.maximum(eigen, 0))
    root = factor(sm["P_smooth"][-1])
    draws[:, -1] = sm["x_smooth"][-1] + rng.standard_normal((n_samples, d)) @ root.T
    for t in range(T-2, -1, -1):
        root = factor(pf[t]-gains[t] @ pp[t+1] @ gains[t].T)
        center = mf[t] + (draws[:, t+1]-mp[t+1]) @ gains[t].T
        draws[:, t] = center + rng.standard_normal((n_samples, d)) @ root.T
    return draws, {"FFBS_min_raw_eigenvalue": minimum,
                   "FFBS_roundoff_eigenvalues_clipped": clipped,
                   "FFBS_samples": n_samples}


def complete_row_scores(draws, u, A, B, Q, initial_variance=10.):
    """SUM complete-data scores[M,n_draws,d_row], including initial B/Q."""
    p, m, _ = np.asarray(A).shape
    beta, gamma = np.hstack(A), np.hstack(B)
    phi, q = input_design(u, len(B)), np.diag(Q)
    result = np.empty((m, len(draws), p*m+phi.shape[1]+1))
    for i in range(m):
        residual = draws[:, 1:, i] - draws[:, :-1] @ beta[i] - phi[1:] @ gamma[i]
        result[i, :, :p*m] = np.einsum("std,st->sd", draws[:, :-1], residual)/q[i]
        result[i, :, p*m:-1] = residual @ phi[1:]/q[i]
        result[i, :, -1] = .5*((residual**2).sum(axis=1)/q[i]-(len(phi)-1))
        e0, v0 = draws[:, 0, i]-gamma[i] @ phi[0], initial_variance+q[i]
        result[i, :, p*m:-1] += e0[:, None]*phi[0]/v0
        result[i, :, -1] += .5*q[i]*(e0**2/v0**2-1/v0)
    return result


def local_louis_information(moments, complete_scores):
    """Raw likelihood-only row information. Never include the ARD precision."""
    missing = np.asarray([np.cov(s, rowvar=False, ddof=1) for s in complete_scores])
    return sym(moments["complete_information"]-missing), sym(missing)


def hac_meat(scores, bandwidth=10, backend="numpy"):
    """Uncentered Bartlett/Newey-West SUM meat, supports [...,T,d]."""
    if bandwidth < 0 or int(bandwidth) != bandwidth:
        raise ValueError("HAC bandwidth must be a nonnegative integer")
    if backend == "cuda":
        import torch
        values = torch.as_tensor(scores, device="cuda", dtype=torch.float64)
        meat = values.transpose(-1, -2) @ values
        for h in range(1, min(bandwidth, values.shape[-2]-1)+1):
            lag = values[..., h:, :].transpose(-1, -2) @ values[..., :-h, :]
            meat += (1-h/(bandwidth+1))*(lag+lag.transpose(-1, -2))
        return sym(meat.cpu().numpy())
    if backend != "numpy":
        raise ValueError("backend must be numpy or cuda")
    values = np.asarray(scores, float)
    meat = values.swapaxes(-1, -2) @ values
    for h in range(1, min(bandwidth, values.shape[-2]-1)+1):
        lag = values[..., h:, :].swapaxes(-1, -2) @ values[..., :-h, :]
        meat += (1-h/(bandwidth+1))*(lag+lag.swapaxes(-1, -2))
    return sym(meat)


def scope_dimension(scope, d_A, d_B):
    return {"A": d_A, "AB": d_A+d_B, "ABQ": d_A+d_B+1}[scope]


def orthogonal_edge(scores, information, group_columns, beta, bandwidth=10):
    """Reference Schur solve used by the direct-regression validation."""
    group = np.asarray(group_columns, int)
    nuisance = np.setdiff1d(np.arange(len(information)), group)
    hn = information[np.ix_(nuisance, nuisance)]
    projection = np.linalg.solve(hn, information[np.ix_(nuisance, group)]).T
    effective = scores[:, group] - scores[:, nuisance] @ projection.T
    heff = sym(information[np.ix_(group, group)]
               - projection @ information[np.ix_(nuisance, group)])
    meat = hac_meat(effective, bandwidth)
    covariance = np.linalg.solve(heff, np.linalg.solve(heff, meat).T).T
    return {"effective_scores": effective, "effective_information": heff,
            "covariance": sym(covariance),
            "debiased_center": beta+np.linalg.solve(heff, effective.sum(axis=0)),
            "nuisance_conditioning": conditioning(hn)}


def all_edge_sandwich(scores, information, beta_rows, p, m, d_B, scope,
                      bandwidths=(0, 5, 10, 20), backend="numpy"):
    """Amortize one row factorization and row HAC across all source groups.

    The block-inverse identity gives H_eff^-1=(H^-1)_gg and the edge influence
    W=(H^-1)_g,:. Thus V_g=W J W^T and delta_g=W sum scores. It is algebraically
    identical to explicit nuisance Schur solves. No inverse of H_eta,eta is
    formed, and the largest factorization is one local row, never global A.
    """
    n = scope_dimension(scope, p*m, d_B)
    result, diagnostic, edge_scores = {}, [], []
    start = time.perf_counter()
    meat_time = 0.
    for i in range(m):
        hraw, s = information[i, :n, :n], scores[i, :, :n]
        raw = conditioning(hraw)
        h = sym(hraw)
        # Indefinite observed Hessians may be nonsingular at a penalized fit.
        # Sandwich algebra remains defined; report indefiniteness without
        # replacing negative curvature by an artificial near-zero eigenvalue.
        stabilization = {"raw_min_eigenvalue": raw["minimum_eigenvalue"],
                         "raw_negative_eigenvalues": raw["negative_eigenvalues"],
                         "eigenvalue_floor": 0., "floored_eigenvalues": 0,
                         "stabilization_relative_norm": 0.}
        if raw["numerical_rank"] != n:
            for j in range(m):
                diagnostic.append({"target": i, "source": j, "scope": scope,
                    **{"row_"+k: v for k, v in raw.items()},
                    **{"bread_"+k: v for k, v in stabilization.items()},
                    "row_solve_status": "failed_raw_numerical_rank_deficient",
                    "nuisance_condition_number": np.nan, "nuisance_numerical_rank": np.nan,
                    "nuisance_minimum_singular_value": np.nan,
                    "profile_condition_number": np.nan, "profile_numerical_rank": np.nan,
                    "profile_minimum_singular_value": np.nan})
                edge_scores.append({"target": i, "source": j, "scope": scope,
                                    "effective_score_sum_norm": np.nan,
                                    "effective_score_rms": np.nan, "debiased_step_norm": np.nan})
                for L in bandwidths:
                    result[i, j, L] = {"covariance": np.full((p, p), np.nan),
                        "raw_covariance": np.full((p, p), np.nan), "debiased_center": np.full(p, np.nan),
                        "effective_information": np.full((p, p), np.nan), **stabilization}
            continue
        # Local solve against basis columns, not a nuisance-block inverse.
        if backend == "cuda":
            import torch
            ht = torch.as_tensor(h, dtype=torch.float64, device="cuda")
            it = torch.eye(n, dtype=torch.float64, device="cuda")
            influence_tensor = torch.linalg.solve(ht, it)
            influence = influence_tensor.cpu().numpy()
        else:
            if raw["minimum_eigenvalue"] > 0:
                influence = cho_solve(cho_factor(h, lower=True), np.eye(n))
            else:
                influence = solve(h, np.eye(n), assume_a="sym")
        clock = time.perf_counter()
        meats = {L: hac_meat(s, L, backend) for L in bandwidths}
        meat_time += time.perf_counter()-clock
        delta = influence @ s.sum(axis=0)
        full_covariances = {}
        for L, meat in meats.items():
            if backend == "cuda":
                mt = torch.as_tensor(meat, dtype=torch.float64, device="cuda")
                full_covariances[L] = sym((influence_tensor @ mt @ influence_tensor.T).cpu().numpy())
            else:
                full_covariances[L] = sym(influence @ meat @ influence.T)
        for j in range(m):
            columns = np.arange(p)*m+j
            w = influence[columns]
            nuisance = np.setdiff1d(np.arange(n), columns)
            nd = conditioning(hraw[np.ix_(nuisance, nuisance)])
            if nd["numerical_rank"] != len(nuisance):
                diagnostic.append({"target": i, "source": j, "scope": scope,
                    **{"row_"+k: v for k, v in raw.items()},
                    **{"nuisance_"+k: v for k, v in nd.items()},
                    **{"bread_"+k: v for k, v in stabilization.items()},
                    "profile_condition_number": np.nan, "profile_numerical_rank": 0,
                    "profile_minimum_singular_value": 0.,
                    "row_solve_status": "failed_nuisance_numerical_rank_deficient"})
                edge_scores.append({"target": i, "source": j, "scope": scope,
                                    "effective_score_sum_norm": np.nan,
                                    "effective_score_rms": np.nan, "debiased_step_norm": np.nan})
                for L in bandwidths:
                    result[i, j, L] = {"covariance": np.full((p, p), np.nan),
                        "raw_covariance": np.full((p, p), np.nan), "debiased_center": np.full(p, np.nan),
                        "effective_information": np.full((p, p), np.nan), **stabilization}
                continue
            heff = sym(np.linalg.solve(w[:, columns], np.eye(p)))
            eff = s @ (heff @ w).T
            diagnostic.append({"target": i, "source": j, "scope": scope,
                               **{"row_"+k: v for k, v in raw.items()},
                               **{"nuisance_"+k: v for k, v in nd.items()},
                               **{"profile_"+k: v for k, v in conditioning(heff).items()},
                               **{"bread_"+k: v for k, v in stabilization.items()},
                               "row_solve_status": "success_raw_information"})
            edge_scores.append({"target": i, "source": j, "scope": scope,
                                "effective_score_sum_norm": float(np.linalg.norm(eff.sum(axis=0))),
                                "effective_score_rms": float(np.sqrt(np.mean(eff**2))),
                                "debiased_step_norm": float(np.linalg.norm(delta[columns]))})
            for L, meat in meats.items():
                raw_cov = full_covariances[L][np.ix_(columns, columns)]
                cov, diag = numerical_psd(raw_cov)
                result[i, j, L] = {"covariance": cov, "raw_covariance": raw_cov,
                                   "debiased_center": beta_rows[i, columns]+delta[columns],
                                   "effective_information": heff, **diag}
    return result, diagnostic, edge_scores, {"all_edge_sandwich_seconds": time.perf_counter()-start,
                                            "HAC_seconds": meat_time, "scope": scope}


def simulate_bootstrap_batch(A, B, Q, C, R, u, seeds, backend="numpy"):
    """Fixed-u parametric simulation with common CPU-generated innovations.

    Seed-identical innovations on CPU/CUDA permit stringent equivalence tests.
    Matches canonical simulator zero initialization and 1e-12 shift jitter.
    No burn-in is added: every observed fitted input remains fixed.
    """
    from src.ssm.ssm_varx_p_simulator import (build_var_companion_matrix,
        build_varx_companion_input_matrix, build_companion_process_covariance,
        build_companion_observation_matrix)
    A, B = np.asarray(A), np.asarray(B)
    p, m, _ = A.shape
    F = build_var_companion_matrix(A)
    G = build_varx_companion_input_matrix(B, m, p)
    ca = build_companion_observation_matrix(C, p)
    qa = build_companion_process_covariance(Q, p)+1e-12*np.eye(m*p)
    phi = input_design(u, len(B))
    w, v = [], []
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        w.append(rng.multivariate_normal(np.zeros(m*p), qa, size=len(u)))
        v.append(rng.multivariate_normal(np.zeros(len(C)), R, size=len(u)))
    if backend == "cuda":
        import torch
        def tensor(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float64, device="cuda")
        ft, gt, ct, ph, wt, vt = map(tensor, (F, G, ca, phi, w, v))
        state = torch.zeros((len(seeds), m*p), dtype=torch.float64, device="cuda")
        xs, ys = [], []
        for t in range(len(u)):
            state = (state @ ft.T if t else state)+ph[t] @ gt.T+wt[:, t]
            xs.append(state[:, :m].clone()); ys.append(state @ ct.T+vt[:, t])
        return {"x": torch.stack(xs, dim=1).cpu().numpy(),
                "y": torch.stack(ys, dim=1).cpu().numpy()}
    if backend != "numpy":
        raise ValueError("backend must be numpy or cuda")
    w, v = np.asarray(w), np.asarray(v)
    state = np.zeros((len(seeds), m*p))
    xs, ys = np.empty((len(seeds), len(u), m)), np.empty((len(seeds), len(u), len(C)))
    for t in range(len(u)):
        state = (state @ F.T if t else state)+phi[t] @ G.T+w[:, t]
        xs[:, t], ys[:, t] = state[:, :m], state @ ca.T+v[:, t]
    return {"x": xs, "y": ys}

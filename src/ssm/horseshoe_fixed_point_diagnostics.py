"""Fixed-point diagnostics for the Level-1 horseshoe VARX outer map.

The production estimator remains unchanged.  This module exposes one complete
deterministic outer iteration, including raw proposals and the actually
applied (stabilized/damped) state.  Alternate order, freezing, and relaxation
controls are explicitly diagnostic and are not posterior estimators.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import copy

import numpy as np
from scipy.optimize import minimize

from src.ssm.em_varx_p_known_c_l1_mstep import stabilize_A_matrices_if_needed
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius


BLOCKS = ("A", "B", "Q", "mu_tau", "s_tau", "mu_lambda", "s_lambda")


@dataclass
class OuterMapControls:
    """Controls for numerical diagnosis of the otherwise unchanged map."""

    order: str = "O0_production"
    freeze: frozenset[str] = field(default_factory=frozenset)
    global_gamma: float = 1.0
    scale_gamma: float = 1.0
    include_A_uncertainty_in_Q: bool | None = None
    frozen_smooth: dict | None = None
    frozen_stats: dict | None = None

    def __post_init__(self):
        allowed = {"O0_production", "O1_scales_last", "O2_scales_first",
                   "O3_block_jacobi"}
        if self.order not in allowed:
            raise ValueError(f"Unknown update order {self.order!r}.")
        if not 0 < self.global_gamma <= 1 or not 0 < self.scale_gamma <= 1:
            raise ValueError("Relaxation factors must be in (0, 1].")


def _copy_state(state):
    return copy.deepcopy(state)


def initialize_outer_state(model, y, u):
    """Reproduce the deterministic production initialization without fitting."""
    y, u = np.asarray(y, float), np.asarray(u, float)
    if u.ndim == 1:
        u = u[:, None]
    B = model._initialize_B(y, u)
    A = model._initial_A()
    if model.initial_Q is not None:
        Q = np.diag(np.diag(model.initial_Q))
    elif model.estimate_Q:
        Q = model._proxy_residual_Q(y, u, A, B)
    else:
        Q = model.Q.copy()
    model.B_matrices = [value.copy() for value in B]
    model.Q = Q.copy()
    model.sparse_prior.initialize(model.n_states, model.na, model.random_state)
    model.alpha_mean_ = model.sparse_prior.prior_precision_blocks()
    beta = model._pack_A(A)
    d = model.na * model.n_states
    covariances = np.repeat(np.eye(d)[None, :, :], model.n_states, axis=0)
    smooth = model.smooth(y, u, A)
    return {
        "A_mean_matrices": np.asarray(A).copy(),
        "B_matrices": np.asarray(B).copy(),
        "Q": Q.copy(),
        "sparse_prior_state": model.sparse_prior.state_dict(),
        "beta_means": beta.copy(),
        "A_row_covariances": covariances,
        "objective": float(smooth["log_likelihood"]),
        "total_iterations": 0,
        "converged": False,
    }


def load_outer_state(model, state):
    """Load only persistent numerical state; no smoother is evaluated."""
    model.B_matrices = [np.asarray(x, float).copy() for x in state["B_matrices"]]
    model.Q = np.asarray(state["Q"], float).copy()
    model.sparse_prior.initialize(model.n_states, model.na, model.random_state)
    model.sparse_prior.load_state_dict(state["sparse_prior_state"])
    model.alpha_mean_ = model.sparse_prior.prior_precision_blocks()
    model.prior_precision_matrix_ = model.alpha_mean_.copy()
    model._beta_means_ = np.asarray(state["beta_means"], float).copy()
    model.A_mean_matrices_ = [np.asarray(x, float).copy()
                              for x in state["A_mean_matrices"]]
    model.A_row_covariances_ = [np.asarray(x, float).copy()
                                for x in state["A_row_covariances"]]
    return model


def _prior_vector(prior):
    return prior.posterior_state().copy()


def _set_prior_vector(model, vector):
    prior = model.sparse_prior
    prior.mu_tau_, prior.rho_tau_, prior.mu_local_, prior.rho_local_ = (
        prior._unpack(np.asarray(vector, float).copy()))
    prior.mu_local_ = np.asarray(prior.mu_local_, float).copy()
    prior.rho_local_ = np.asarray(prior.rho_local_, float).copy()
    prior._refresh_moments()
    model.alpha_mean_ = prior.prior_precision_blocks()
    model.prior_precision_matrix_ = model.alpha_mean_.copy()


def state_blocks(state):
    prior = state["sparse_prior_state"]
    return {
        "A": np.asarray(state["A_mean_matrices"], float).ravel(),
        "B": np.asarray(state["B_matrices"], float).ravel(),
        "Q": np.diag(np.asarray(state["Q"], float)).copy(),
        "mu_tau": np.asarray([prior["mu_tau"]], float),
        "s_tau": np.asarray([prior["rho_tau"]], float),
        "mu_lambda": np.asarray(prior["mu_local"], float).copy(),
        "s_lambda": np.asarray(prior["rho_local"], float).copy(),
    }


def block_slices(state):
    slices, start = {}, 0
    for name, value in state_blocks(state).items():
        stop = start + value.size
        slices[name] = slice(start, stop)
        start = stop
    return slices


def pack_state(state):
    return np.concatenate(list(state_blocks(state).values()))


def unpack_state(vector, template):
    """Map the fixed-point vector back to a complete state dictionary."""
    result = _copy_state(template)
    vector = np.asarray(vector, float)
    blocks = block_slices(template)
    A_shape = np.asarray(template["A_mean_matrices"]).shape
    B_shape = np.asarray(template["B_matrices"]).shape
    result["A_mean_matrices"] = vector[blocks["A"]].reshape(A_shape).copy()
    result["B_matrices"] = vector[blocks["B"]].reshape(B_shape).copy()
    q = np.maximum(vector[blocks["Q"]], 1e-10)
    result["Q"] = np.diag(q)
    prior = result["sparse_prior_state"]
    prior["mu_tau"] = float(vector[blocks["mu_tau"]][0])
    prior["rho_tau"] = float(vector[blocks["s_tau"]][0])
    prior["mu_local"] = vector[blocks["mu_lambda"]].copy()
    prior["rho_local"] = vector[blocks["s_lambda"]].copy()
    # Precision fields are derived when the prior is loaded.
    M = A_shape[1]
    beta = np.stack([np.concatenate([result["A_mean_matrices"][lag, target]
                                     for lag in range(A_shape[0])])
                     for target in range(M)])
    result["beta_means"] = beta
    return result


def _blend(old, new, gamma):
    return np.asarray(old, float) + gamma * (np.asarray(new, float)-np.asarray(old, float))


def _qA_update(model, stats, old_state, freeze_A):
    if freeze_A:
        model._beta_means_ = np.asarray(old_state["beta_means"], float).copy()
        model.A_mean_matrices_ = [x.copy() for x in old_state["A_mean_matrices"]]
        model.A_row_covariances_ = [x.copy() for x in old_state["A_row_covariances"]]
        return np.asarray(model.A_mean_matrices_), False, 1.0
    model._update_q_A(stats)
    raw = np.asarray(model.A_mean_matrices_).copy()
    radius = var_companion_spectral_radius(raw)
    rescaled, factor = bool(radius >= .98), 1.0
    if rescaled:
        stabilized, _, factor = stabilize_A_matrices_if_needed(
            model.A_mean_matrices_, target_radius=.90)
        model.A_mean_matrices_ = stabilized
        model._beta_means_ = model._pack_A(stabilized)
    return raw, rescaled, factor


def _scale_update(model, old_prior_vector, freeze):
    if "scales" in freeze or ("tau" in freeze and "lambda" in freeze):
        return old_prior_vector.copy(), old_prior_vector.copy(), {
            "objective": np.nan, "gradient_norm": np.nan,
            "inner_iterations": 0, "success": True, "message": "frozen"}
    partial_freeze = "tau" in freeze or "lambda" in freeze
    if partial_freeze:
        prior = model.sparse_prior
        second = prior._second_moments(model._beta_means_, model.A_row_covariances_)
        G = len(prior.groups_); free = np.ones(2+2*G, dtype=bool)
        if "tau" in freeze: free[:2] = False
        if "lambda" in freeze: free[2:] = False
        start = old_prior_vector[free]
        def expand(value):
            full = old_prior_vector.copy(); full[free] = value; return full
        bounds_all = [(-15., 5.), (-6., 1.)]+[(-15., 10.)]*G+[(-6., 1.)]*G
        result_raw = minimize(
            lambda x: -prior.scale_elbo_and_gradient(expand(x), second)[0], start,
            jac=lambda x: -prior.scale_elbo_and_gradient(expand(x), second)[1][free],
            method="L-BFGS-B", bounds=[b for b, keep in zip(bounds_all, free) if keep],
            options={"maxiter": prior.inner_max_iter, "ftol": prior.inner_tol,
                     "gtol": prior.inner_tol})
        raw = expand(np.asarray(result_raw.x, float)); _set_prior_vector(model, raw)
        result = {"objective": float(-result_raw.fun),
                  "gradient_norm": float(np.linalg.norm(result_raw.jac)),
                  "inner_iterations": int(result_raw.nit),
                  "success": bool(result_raw.success), "message": str(result_raw.message)}
    else:
        result = model._update_sparse_prior()
        raw = _prior_vector(model.sparse_prior)
    applied = raw.copy()
    G = len(model.sparse_prior.groups_)
    if "tau" in freeze:
        applied[:2] = old_prior_vector[:2]
    if "lambda" in freeze:
        applied[2:2+2*G] = old_prior_vector[2:2+2*G]
    _set_prior_vector(model, applied)
    return raw, applied, result


def _B_proposal(model, smooth, u, beta_for_update):
    old_beta = model._beta_means_.copy()
    model._beta_means_ = np.asarray(beta_for_update, float).copy()
    model._update_B(smooth, u)
    value = np.asarray(model.B_matrices).copy()
    model._beta_means_ = old_beta
    return value


def _Q_proposal(model, smooth, u, beta, covariances, B, include_uncertainty):
    old_beta = model._beta_means_.copy()
    old_cov = [x.copy() for x in model.A_row_covariances_]
    old_B = np.asarray(model.B_matrices).copy()
    old_flag = model.include_A_posterior_uncertainty_in_Q
    model._beta_means_ = np.asarray(beta, float).copy()
    model.A_row_covariances_ = [np.asarray(x, float).copy() for x in covariances]
    model.B_matrices = [x.copy() for x in np.asarray(B)]
    if include_uncertainty is not None:
        model.include_A_posterior_uncertainty_in_Q = bool(include_uncertainty)
    if model.estimate_Q:
        stats = model._compute_posterior_sufficient_statistics(smooth, u)
        n = max(stats["n_transitions"], 1); values = np.zeros(model.n_states)
        for target in range(model.n_states):
            row = model._beta_means_[target]
            value = stats["S_xx"][target]-2*row@stats["S_zx"][:, target]
            value += row@stats["S_zz"]@row
            if model.include_A_posterior_uncertainty_in_Q:
                value += np.trace(model.A_row_covariances_[target]@stats["S_zz"])
            values[target] = value/n
        raw = np.diag(values)
        candidate = model._stabilize_Q_candidate(values)
    else:
        raw = candidate = model.Q.copy()
    model._beta_means_, model.A_row_covariances_ = old_beta, old_cov
    model.B_matrices = [x.copy() for x in old_B]
    model.include_A_posterior_uncertainty_in_Q = old_flag
    return raw, candidate


def _make_state(model, old_state, objective, iteration):
    return {
        "A_mean_matrices": np.asarray(model.A_mean_matrices_).copy(),
        "B_matrices": np.asarray(model.B_matrices).copy(),
        "Q": model.Q.copy(),
        "sparse_prior_state": model.sparse_prior.state_dict(),
        "beta_means": model._beta_means_.copy(),
        "A_row_covariances": np.asarray(model.A_row_covariances_).copy(),
        "objective": float(objective),
        "total_iterations": int(iteration),
        "converged": False,
        "last_Szz": old_state.get("last_Szz"),
    }


def outer_map_step(model, y, u, state, controls=None):
    """Apply one complete horseshoe outer iteration.

    ``raw`` means the mathematical block proposal before stabilization,
    production Q damping, diagnostic freezing, or diagnostic relaxation.
    ``base_applied`` is the production/freeze map before relaxation and
    ``applied`` is the state actually returned.
    """
    controls = OuterMapControls() if controls is None else controls
    old = _copy_state(state)
    load_outer_state(model, old)
    old_blocks = state_blocks(old)
    A_old = np.asarray(old["A_mean_matrices"])
    B_old = np.asarray(old["B_matrices"])
    Q_old = np.asarray(old["Q"])
    beta_old = np.asarray(old["beta_means"])
    cov_old = [np.asarray(x) for x in old["A_row_covariances"]]
    prior_old = _prior_vector(model.sparse_prior)

    smooth = controls.frozen_smooth
    if smooth is None:
        smooth = model.smooth(y, u, A_old)
    stats = controls.frozen_stats
    if stats is None:
        stats = model._compute_posterior_sufficient_statistics(smooth, u)

    freeze = set(controls.freeze)
    raw = {}
    rescaled, factor = False, 1.0
    prior_result = {"objective": np.nan, "gradient_norm": np.nan,
                    "inner_iterations": 0, "success": True, "message": "not run"}

    if controls.order == "O2_scales_first":
        raw_prior, applied_prior, prior_result = _scale_update(
            model, prior_old, freeze)
        raw_A, rescaled, factor = _qA_update(model, stats, old, "A" in freeze)
        raw["A"] = raw_A.ravel(); raw["prior"] = raw_prior
        B_raw = _B_proposal(model, smooth, u, model._beta_means_)
        model.B_matrices = [x.copy() for x in (B_old if "B" in freeze else B_raw)]
        Q_raw, Q_candidate = _Q_proposal(model, smooth, u, model._beta_means_,
                            model.A_row_covariances_, model.B_matrices,
                            controls.include_A_uncertainty_in_Q)
    elif controls.order == "O3_block_jacobi":
        raw_A, rescaled, factor = _qA_update(model, stats, old, "A" in freeze)
        proposed_beta = model._beta_means_.copy()
        proposed_cov = [x.copy() for x in model.A_row_covariances_]
        # Scale proposal uses the old q(A), while all nuisance proposals use
        # the same old smoother/statistics and old parameter blocks.
        model._beta_means_ = beta_old.copy(); model.A_row_covariances_ = cov_old
        raw_prior, applied_prior, prior_result = _scale_update(model, prior_old, freeze)
        B_raw = _B_proposal(model, smooth, u, beta_old)
        Q_raw, Q_candidate = _Q_proposal(model, smooth, u, beta_old, cov_old, B_old,
                            controls.include_A_uncertainty_in_Q)
        model._beta_means_ = proposed_beta
        model.A_row_covariances_ = proposed_cov
        model.A_mean_matrices_ = model._unpack_A(proposed_beta)
        raw["A"] = raw_A.ravel(); raw["prior"] = raw_prior
        model.B_matrices = [x.copy() for x in (B_old if "B" in freeze else B_raw)]
    else:
        raw_A, rescaled, factor = _qA_update(model, stats, old, "A" in freeze)
        raw["A"] = raw_A.ravel()
        if controls.order == "O1_scales_last":
            B_raw = _B_proposal(model, smooth, u, model._beta_means_)
            model.B_matrices = [x.copy() for x in (B_old if "B" in freeze else B_raw)]
            Q_raw, Q_candidate = _Q_proposal(model, smooth, u, model._beta_means_,
                                model.A_row_covariances_, model.B_matrices,
                                controls.include_A_uncertainty_in_Q)
            raw_prior, applied_prior, prior_result = _scale_update(
                model, prior_old, freeze)
        else:
            raw_prior, applied_prior, prior_result = _scale_update(
                model, prior_old, freeze)
            B_raw = _B_proposal(model, smooth, u, model._beta_means_)
            model.B_matrices = [x.copy() for x in (B_old if "B" in freeze else B_raw)]
            Q_raw, Q_candidate = _Q_proposal(model, smooth, u, model._beta_means_,
                                model.A_row_covariances_, model.B_matrices,
                                controls.include_A_uncertainty_in_Q)
        raw["prior"] = raw_prior

    raw["B"] = B_raw.ravel()
    raw["Q"] = np.diag(Q_raw).copy()
    raw["Q_stabilized_shrunk_candidate"] = np.diag(Q_candidate).copy()
    if "B" in freeze:
        model.B_matrices = [x.copy() for x in B_old]
    else:
        model.B_matrices = [x.copy() for x in B_raw]
    if "Q" in freeze:
        Q_base = Q_old.copy()
    else:
        Q_base = ((1-model.Q_update_damping)*Q_old +
                  model.Q_update_damping*Q_candidate)
        Q_base = np.diag(np.maximum(np.diag(Q_base), 1e-10))
    model.Q = Q_base.copy()

    # Capture the production/frozen map, then apply diagnostic relaxation in
    # natural coordinates (ordinary A/B/Q coefficients and log scale state).
    base_state = _make_state(model, old, old.get("objective", np.nan),
                             old.get("total_iterations", 0)+1)
    base_vector = pack_state(base_state)
    old_vector = pack_state(old)
    slices = block_slices(old)
    applied_vector = old_vector.copy()
    for name, sl in slices.items():
        gamma = controls.scale_gamma if name in ("mu_tau", "s_tau", "mu_lambda", "s_lambda") else controls.global_gamma
        if controls.global_gamma != 1 and name in ("mu_tau", "s_tau", "mu_lambda", "s_lambda"):
            gamma *= controls.global_gamma
        applied_vector[sl] = _blend(old_vector[sl], base_vector[sl], gamma)
    applied_state = unpack_state(applied_vector, base_state)
    load_outer_state(model, applied_state)
    final_smooth = model.smooth(y, u, model.A_mean_matrices_)
    objective = float(final_smooth["log_likelihood"])
    applied_state = _make_state(model, old, objective,
                                old.get("total_iterations", 0)+1)
    applied_state["last_Szz"] = np.asarray(stats["S_zz"]).copy()

    new_blocks = state_blocks(applied_state)
    changes = {}
    for name in BLOCKS:
        delta = new_blocks[name]-old_blocks[name]
        changes[f"{name}_absolute"] = float(np.linalg.norm(delta))
        changes[f"{name}_relative"] = float(np.linalg.norm(delta)/max(np.linalg.norm(old_blocks[name]), 1e-12))
    total_delta = pack_state(applied_state)-old_vector
    changes["total_absolute"] = float(np.linalg.norm(total_delta))
    changes["total_relative"] = float(np.linalg.norm(total_delta)/max(np.linalg.norm(old_vector), 1e-12))
    changes["loglike_absolute"] = abs(objective-float(old.get("objective", objective)))
    changes["loglike_relative"] = changes["loglike_absolute"]/max(abs(float(old.get("objective", objective))), 1.)
    return {
        "state": applied_state,
        "raw": raw,
        "base_applied_state": base_state,
        "changes": changes,
        "smooth_start": smooth,
        "smooth_final": final_smooth,
        "stats": stats,
        "scale_objective": float(prior_result.get("objective", np.nan)),
        "scale_gradient_norm": float(prior_result.get("gradient_norm", np.nan)),
        "scale_inner_iterations": int(prior_result.get("inner_iterations", 0)),
        "scale_optimizer_success": bool(prior_result.get("success", True)),
        "scale_optimizer_message": str(prior_result.get("message", "")),
        "spectral_radius": float(var_companion_spectral_radius(model.A_mean_matrices_)),
        "rescaled_A": bool(rescaled),
        "A_rescaling_factor": float(factor),
        "objective": objective,
    }


def update_cosine(current, previous):
    current, previous = np.asarray(current), np.asarray(previous)
    denominator = np.linalg.norm(current)*np.linalg.norm(previous)
    return float(current@previous/denominator) if denominator > 0 else np.nan


def central_difference_jvp(model_factory, y, u, state, direction, epsilon,
                           controls=None):
    """Finite-difference JVP of the applied map; this is not an exact JVP."""
    theta = pack_state(state)
    direction = np.asarray(direction, float)
    direction = direction/max(np.linalg.norm(direction), 1e-15)
    plus = unpack_state(theta+epsilon*direction, state)
    minus = unpack_state(theta-epsilon*direction, state)
    fp = pack_state(outer_map_step(model_factory(), y, u, plus, controls)["state"])
    fm = pack_state(outer_map_step(model_factory(), y, u, minus, controls)["state"])
    return (fp-fm)/(2*epsilon)


def orthonormal_block_basis(trajectory, template, components):
    """Build a block-disjoint orthonormal basis from late trajectory PCs."""
    trajectory = np.asarray(trajectory, float)
    slices = block_slices(template)
    vectors, metadata = [], []
    for block, requested in components.items():
        sl = slices[block]
        X = trajectory[:, sl]-trajectory[:, sl].mean(axis=0)
        if X.shape[1] == 1:
            candidates = np.ones((1, 1))
            singular = np.asarray([np.linalg.norm(X)])
        else:
            _, singular, vt = np.linalg.svd(X, full_matrices=False)
            candidates = vt
        count = min(int(requested), len(candidates))
        for pc in range(count):
            full = np.zeros(trajectory.shape[1]); full[sl] = candidates[pc]
            norm = np.linalg.norm(full)
            if norm <= 1e-14:
                continue
            vectors.append(full/norm)
            metadata.append({"basis_index": len(vectors)-1, "block": block,
                             "component": pc+1,
                             "trajectory_singular_value": float(singular[pc])})
    if not vectors:
        raise ValueError("Trajectory did not produce a nonempty projected basis.")
    return np.column_stack(vectors), metadata


def pca_diagnostics(values, component_counts=(1, 2, 5, 10)):
    values = np.asarray(values, float)
    centered = values-values.mean(axis=0)
    u, singular, vt = np.linalg.svd(centered, full_matrices=False)
    variance = singular**2
    ratio = variance/max(variance.sum(), 1e-300)
    summary = {f"cumulative_variance_{n}": float(ratio[:n].sum())
               for n in component_counts}
    summary["effective_rank_99pct"] = int(np.searchsorted(np.cumsum(ratio), .99)+1)
    return summary, vt, ratio, u*singular


__all__ = [
    "BLOCKS", "OuterMapControls", "initialize_outer_state", "load_outer_state",
    "state_blocks", "block_slices", "pack_state", "unpack_state",
    "outer_map_step", "update_cosine", "central_difference_jvp",
    "orthonormal_block_basis", "pca_diagnostics",
]

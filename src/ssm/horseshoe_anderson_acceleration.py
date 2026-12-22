"""Safeguarded Anderson acceleration for the horseshoe production map.

The statistical map is unchanged.  Anderson mixing is applied only to the
variational mean of the local log scales (and, for one explicitly gated
diagnostic, the global log-scale mean).  Convergence is always assessed from
the undamped production residual ``F(theta) - theta``.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from src.ssm.horseshoe_fixed_point_diagnostics import (
    OuterMapControls, load_outer_state, outer_map_step, pack_state,
    state_blocks,
)
from src.ssm.horseshoe_stabilization_validation import state_hash
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius


BLOCKS = ("A", "B", "Q", "mu_tau", "s_tau", "mu_lambda", "s_lambda")


def _relative(delta, reference):
    return float(np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-12))


def _phase(iteration):
    if iteration < 100:
        return "early"
    if iteration < 300:
        return "middle"
    return "late"


def _target(state, target):
    blocks = state_blocks(state)
    if target == "lambda":
        return blocks["mu_lambda"].copy()
    if target == "lambda_tau":
        return np.r_[blocks["mu_lambda"], blocks["mu_tau"]]
    raise ValueError(f"Unknown Anderson target {target!r}.")


def _replace_target(candidate, value, target):
    result = copy.deepcopy(candidate); value = np.asarray(value, float)
    prior = result["sparse_prior_state"]
    n_local = np.asarray(prior["mu_local"]).size
    prior["mu_local"] = value[:n_local].copy()
    if target == "lambda_tau":
        prior["mu_tau"] = float(value[n_local])
    return result


def _residual(old_state, mapped_state):
    old, new = state_blocks(old_state), state_blocks(mapped_state)
    absolute, relative = {}, {}
    for name in BLOCKS:
        delta = new[name] - old[name]
        absolute[name] = float(np.linalg.norm(delta))
        relative[name] = _relative(delta, old[name])
    old_vector, new_vector = pack_state(old_state), pack_state(mapped_state)
    delta = new_vector-old_vector
    prior_old = np.r_[old["mu_tau"], old["s_tau"], old["mu_lambda"], old["s_lambda"]]
    prior_new = np.r_[new["mu_tau"], new["s_tau"], new["mu_lambda"], new["s_lambda"]]
    loglike = abs(float(mapped_state["objective"])-float(old_state["objective"])) / max(abs(float(old_state["objective"])), 1.)
    return {
        "total_absolute": float(np.linalg.norm(delta)),
        "total_relative": _relative(delta, old_vector),
        "prior_relative": _relative(prior_new-prior_old, prior_old),
        "loglike_relative": float(loglike),
        "absolute": absolute,
        "relative": relative,
    }


def _evaluate_map(model_factory, y, u, state):
    """Evaluate the exact 34WB/34WC production map with matched diagnostics.

    The extra likelihood smoother is retained deliberately so one F evaluation
    has the same diagnostic overhead as the 34WC H0 reference.
    """
    result = outer_map_step(
        model_factory(), y, u, state, OuterMapControls(global_gamma=1.0))
    mapped = copy.deepcopy(result["state"])
    check_model = load_outer_state(model_factory(), mapped)
    check = check_model.smooth(y, u, check_model.A_mean_matrices_)
    mapped["objective"] = float(check["log_likelihood"])
    return {
        "mapped_state": mapped,
        "scale_objective": float(result["scale_objective"]),
        "rescaled_A": bool(result["rescaled_A"]),
        "spectral_radius": float(result["spectral_radius"]),
    }


def solve_constrained_anderson(history, ridge=1e-10,
                               condition_limit=1e14,
                               coefficient_norm_limit=1e3):
    """Solve regularized constrained Anderson mixing without a pseudoinverse."""
    residuals = np.column_stack([item["residual"] for item in history])
    gram = residuals.T @ residuals
    n = gram.shape[0]
    scale = max(float(np.trace(gram))/max(n, 1), np.finfo(float).tiny)
    ridge_used = float(ridge*scale)
    regularized = gram + ridge_used*np.eye(n)
    kkt = np.block([[regularized, np.ones((n, 1))],
                    [np.ones((1, n)), np.zeros((1, 1))]])
    rhs = np.r_[np.zeros(n), 1.]
    residual_condition = float(np.linalg.cond(residuals))
    gram_condition = float(np.linalg.cond(regularized))
    diagnostic = {
        "history_size": n,
        "residual_history_condition_number": residual_condition,
        "regularized_gram_condition_number": gram_condition,
        "ridge_used": ridge_used,
        "solve_success": False,
        "failure_reason": "",
    }
    if not np.all(np.isfinite(kkt)) or not np.isfinite(gram_condition):
        diagnostic["failure_reason"] = "nonfinite_system"
        return None, diagnostic
    if gram_condition > condition_limit:
        diagnostic["failure_reason"] = "ill_conditioned_regularized_gram"
        return None, diagnostic
    try:
        alpha = np.linalg.solve(kkt, rhs)[:n]
    except np.linalg.LinAlgError:
        diagnostic["failure_reason"] = "singular_kkt"
        return None, diagnostic
    coefficient_norm = float(np.linalg.norm(alpha))
    max_coefficient = float(np.max(np.abs(alpha)))
    diagnostic.update({"coefficient_norm": coefficient_norm,
                       "max_abs_alpha": max_coefficient})
    if not np.all(np.isfinite(alpha)):
        diagnostic["failure_reason"] = "nonfinite_coefficients"
        return None, diagnostic
    if coefficient_norm > coefficient_norm_limit or max_coefficient > coefficient_norm_limit:
        diagnostic["failure_reason"] = "coefficient_limit"
        return None, diagnostic
    diagnostic["solve_success"] = True
    return alpha, diagnostic


def _candidate_is_valid(model_factory, candidate, target):
    try:
        vector = pack_state(candidate)
        if not np.all(np.isfinite(vector)):
            return False, "nonfinite_state"
        if np.any(np.diag(candidate["Q"]) <= 0):
            return False, "invalid_Q"
        prior = candidate["sparse_prior_state"]
        local = np.asarray(prior["mu_local"], float)
        if np.any(local < -15.) or np.any(local > 10.):
            return False, "local_scale_overflow"
        if target == "lambda_tau" and not -15. <= float(prior["mu_tau"]) <= 5.:
            return False, "global_scale_overflow"
        radius = float(var_companion_spectral_radius(candidate["A_mean_matrices"]))
        if not np.isfinite(radius) or radius >= .98:
            return False, "unstable_VAR"
        model = load_outer_state(model_factory(), candidate)
        precision = np.asarray(model.alpha_mean_, float)
        off_diagonal = ~np.eye(precision.shape[0], dtype=bool)
        # The horseshoe implementation deliberately stores NaN on diagonal
        # self-history entries because those use a separate weak fixed prior.
        # Only off-diagonal edge-group precisions belong to this safeguard.
        edge_precision = precision[off_diagonal]
        if not np.all(np.isfinite(edge_precision)) or np.any(edge_precision <= 0):
            return False, "horseshoe_precision_overflow"
    except Exception as error:
        return False, f"state_validation_{type(error).__name__}"
    return True, ""


def _initial_progress(initial_state):
    return {
        "initial_state": copy.deepcopy(initial_state),
        "state": copy.deepcopy(initial_state),
        "accepted_outer_iterations": 0,
        "F_evaluations": 0,
        "smoother_calls": 0,
        "kalman_filter_calls": 0,
        "scale_optimizer_calls": 0,
        "anderson_least_squares_solves": 0,
        "anderson_safeguard_evaluations": 0,
        "anderson_attempts": 0,
        "accepted_proposals": 0,
        "rejected_proposals": 0,
        "history_restarts": 0,
        "numerical_solve_failures": 0,
        "invalid_state_rejections": 0,
        "VAR_safeguard_rejections": 0,
        "genuine_streak": 0,
        "genuinely_converged": False,
        "genuine_convergence_iteration": None,
        "F_evaluations_to_genuine_convergence": None,
        "walltime_to_genuine_convergence": np.nan,
        "trace": [], "block_trace": [], "attempt_trace": [],
        "coefficient_trace": [], "lambda_trajectory": [],
        "history": [], "cached_map": None,
        "first_raw_proposal_hash": None,
        "saved_states": {0: copy.deepcopy(initial_state)},
        "elapsed_seconds": 0., "run_status": "running",
    }


def run_safeguarded_anderson(
        model_factory, y, u, initial_state, memory,
        target="lambda", warmup=10, ridge=1e-10,
        safeguard_ratio=.95, max_outer_iterations=1000,
        max_F_evaluations=2500, tolerances=None,
        total_raw_tolerance=5e-4, consecutive_required=3,
        checkpoint_iterations=(), checkpoint_interval=25,
        checkpoint_callback=None, resume_progress=None,
        condition_limit=1e14, coefficient_norm_limit=1e3):
    """Run ordinary fixed point (memory=0) or safeguarded Anderson."""
    if memory < 0:
        raise ValueError("memory must be non-negative")
    tolerances = ({"A":1e-4, "B":1e-4, "Q":1e-4,
                   "prior":1e-4, "loglike":1e-4}
                  if tolerances is None else dict(tolerances))
    progress = (_initial_progress(initial_state) if resume_progress is None
                else copy.deepcopy(resume_progress))
    progress.setdefault("kalman_filter_calls", progress.get("smoother_calls", 0))
    if state_hash(progress["initial_state"]) != state_hash(initial_state):
        raise ValueError("Resume checkpoint initialization does not match.")
    state = progress["state"]
    required = set(int(x) for x in checkpoint_iterations)
    segment_started = time.perf_counter()

    def checkpoint(label=None):
        nonlocal segment_started
        if checkpoint_callback is None:
            return
        progress["elapsed_seconds"] += time.perf_counter()-segment_started
        segment_started = time.perf_counter()
        checkpoint_callback(label, progress)

    if checkpoint_callback is not None and progress["accepted_outer_iterations"] == 0 and not progress["trace"]:
        checkpoint(0)

    while (progress["accepted_outer_iterations"] < max_outer_iterations and
           not progress["genuinely_converged"]):
        iteration = progress["accepted_outer_iterations"]+1
        current_eval = progress.get("cached_map")
        progress["cached_map"] = None
        if current_eval is None:
            if progress["F_evaluations"] >= max_F_evaluations:
                progress["run_status"] = "F_evaluation_budget_exhausted"; break
            current_eval = _evaluate_map(model_factory, y, u, state)
            progress["F_evaluations"] += 1
            progress["smoother_calls"] += 3
            progress["kalman_filter_calls"] += 3
            progress["scale_optimizer_calls"] += 1
        mapped = current_eval["mapped_state"]
        if progress["first_raw_proposal_hash"] is None:
            progress["first_raw_proposal_hash"] = state_hash(mapped)
        residual = _residual(state, mapped)
        raw_ok = (
            residual["relative"]["A"] <= tolerances["A"] and
            residual["relative"]["B"] <= tolerances["B"] and
            residual["relative"]["Q"] <= tolerances["Q"] and
            residual["prior_relative"] <= tolerances["prior"] and
            residual["loglike_relative"] <= tolerances["loglike"] and
            residual["total_relative"] <= total_raw_tolerance)
        progress["genuine_streak"] = progress["genuine_streak"]+1 if raw_ok else 0
        elapsed = progress["elapsed_seconds"]+(time.perf_counter()-segment_started)
        row = {
            "iteration": iteration,
            "accepted_outer_iterations_before_step": progress["accepted_outer_iterations"],
            "F_evaluations": progress["F_evaluations"],
            "walltime_seconds": elapsed,
            "raw_total_residual": residual["total_absolute"],
            "normalized_raw_total_residual": residual["total_relative"],
            "raw_A_relative": residual["relative"]["A"],
            "raw_B_relative": residual["relative"]["B"],
            "raw_Q_relative": residual["relative"]["Q"],
            "raw_prior_relative": residual["prior_relative"],
            "raw_loglike_relative": residual["loglike_relative"],
            "raw_tau_residual": float(np.hypot(residual["absolute"]["mu_tau"], residual["absolute"]["s_tau"])),
            "raw_lambda_residual": float(np.hypot(residual["absolute"]["mu_lambda"], residual["absolute"]["s_lambda"])),
            "raw_criterion_this_iteration": raw_ok,
            "raw_consecutive_count": progress["genuine_streak"],
            "observed_log_likelihood": float(state["objective"]),
            "mapped_observed_log_likelihood": float(mapped["objective"]),
            "scale_ELBO": current_eval["scale_objective"],
            "spectral_radius_A": float(var_companion_spectral_radius(state["A_mean_matrices"])),
        }
        progress["trace"].append(row)
        for name in BLOCKS:
            progress["block_trace"].append({
                "iteration": iteration, "F_evaluations": progress["F_evaluations"],
                "block": name,
                "raw_absolute_residual": residual["absolute"][name],
                "raw_normalized_residual": residual["relative"][name]})
        progress["lambda_trajectory"].append(state_blocks(state)["mu_lambda"].copy())

        if progress["genuine_streak"] >= consecutive_required:
            progress["genuinely_converged"] = True
            progress["genuine_convergence_iteration"] = iteration
            progress["F_evaluations_to_genuine_convergence"] = progress["F_evaluations"]
            progress["walltime_to_genuine_convergence"] = elapsed
            progress["state"] = copy.deepcopy(state)
            progress["saved_states"][iteration] = copy.deepcopy(state)
            progress["run_status"] = "genuinely_converged"
            checkpoint(iteration)
            break

        current_target, mapped_target = _target(state, target), _target(mapped, target)
        progress["history"].append({"state": current_target,
                                    "mapped": mapped_target,
                                    "residual": mapped_target-current_target})
        progress["history"] = progress["history"][-(memory+1):] if memory else []
        selected, selected_eval = mapped, None
        attempted = bool(memory and iteration > warmup and len(progress["history"]) >= 2)

        if attempted:
            progress["anderson_attempts"] += 1
            progress["anderson_least_squares_solves"] += 1
            alpha, solve = solve_constrained_anderson(
                progress["history"], ridge, condition_limit,
                coefficient_norm_limit)
            attempt = {"iteration": iteration, "phase": _phase(iteration),
                       "F_evaluations_before_safeguard": progress["F_evaluations"],
                       **solve, "accepted": False, "mildly_beneficial": False,
                       "rejection_reason": ""}
            if alpha is None:
                progress["numerical_solve_failures"] += 1
                progress["rejected_proposals"] += 1
                progress["history_restarts"] += 1
                attempt["rejection_reason"] = solve["failure_reason"]
                progress["history"] = []
            else:
                for index, coefficient in enumerate(alpha):
                    progress["coefficient_trace"].append({
                        "iteration": iteration, "coefficient_index": index,
                        "alpha": float(coefficient), "history_size": len(alpha)})
                proposal = sum(float(a)*item["mapped"] for a, item in zip(alpha, progress["history"]))
                candidate = _replace_target(mapped, proposal, target)
                mapped_blocks, candidate_blocks = state_blocks(mapped), state_blocks(candidate)
                unchanged = [name for name in BLOCKS if name != "mu_lambda" and not (target == "lambda_tau" and name == "mu_tau")]
                attempt["maximum_nonaccelerated_block_difference"] = float(max(
                    np.max(np.abs(candidate_blocks[name]-mapped_blocks[name]))
                    for name in unchanged))
                valid, invalid_reason = _candidate_is_valid(model_factory, candidate, target)
                if not valid:
                    progress["invalid_state_rejections"] += 1
                    progress["VAR_safeguard_rejections"] += int(invalid_reason == "unstable_VAR")
                    progress["rejected_proposals"] += 1
                    progress["history_restarts"] += 1
                    attempt["rejection_reason"] = invalid_reason
                    progress["history"] = []
                elif progress["F_evaluations"]+2 > max_F_evaluations:
                    progress["rejected_proposals"] += 1
                    progress["history_restarts"] += 1
                    attempt["rejection_reason"] = "insufficient_F_evaluation_budget"
                    progress["history"] = []
                else:
                    try:
                        fp_eval = _evaluate_map(model_factory, y, u, mapped)
                        progress["F_evaluations"] += 1
                        progress["smoother_calls"] += 3
                        progress["kalman_filter_calls"] += 3
                        progress["scale_optimizer_calls"] += 1
                        progress["anderson_safeguard_evaluations"] += 1
                        aa_eval = _evaluate_map(model_factory, y, u, candidate)
                        progress["F_evaluations"] += 1
                        progress["smoother_calls"] += 3
                        progress["kalman_filter_calls"] += 3
                        progress["scale_optimizer_calls"] += 1
                        progress["anderson_safeguard_evaluations"] += 1
                        R_fp = _residual(mapped, fp_eval["mapped_state"])["total_relative"]
                        R_aa = _residual(candidate, aa_eval["mapped_state"])["total_relative"]
                        ratio = float(R_aa/max(R_fp, 1e-300))
                        attempt.update({"R_FP":R_fp, "R_AA":R_aa,
                                        "R_AA_over_R_FP":ratio,
                                        "mildly_beneficial":bool(.95 < ratio < 1.)})
                        if aa_eval["rescaled_A"]:
                            selected, selected_eval = mapped, fp_eval
                            progress["VAR_safeguard_rejections"] += 1
                            progress["rejected_proposals"] += 1
                            progress["history_restarts"] += 1
                            attempt["rejection_reason"] = "VAR_map_rescaling"
                            progress["history"] = []
                        elif ratio <= safeguard_ratio:
                            selected, selected_eval = candidate, aa_eval
                            progress["accepted_proposals"] += 1
                            attempt["accepted"] = True
                        else:
                            selected, selected_eval = mapped, fp_eval
                            progress["rejected_proposals"] += 1
                            progress["history_restarts"] += 1
                            attempt["rejection_reason"] = ("mild_benefit_below_margin" if ratio < 1. else "no_raw_residual_improvement")
                            progress["history"] = []
                    except Exception as error:
                        progress["invalid_state_rejections"] += 1
                        progress["rejected_proposals"] += 1
                        progress["history_restarts"] += 1
                        attempt["rejection_reason"] = f"safeguard_{type(error).__name__}"
                        progress["history"] = []
            progress["attempt_trace"].append(attempt)

        state = copy.deepcopy(selected)
        progress["state"] = state
        progress["cached_map"] = selected_eval
        progress["accepted_outer_iterations"] = iteration
        if iteration in required:
            progress["saved_states"][iteration] = copy.deepcopy(state)
            checkpoint(iteration)
        elif checkpoint_callback is not None and iteration % checkpoint_interval == 0:
            checkpoint(None)

    progress["elapsed_seconds"] += time.perf_counter()-segment_started
    progress["state"] = copy.deepcopy(state)
    progress["saved_states"][progress["accepted_outer_iterations"]] = copy.deepcopy(state)
    if progress["run_status"] == "running":
        progress["run_status"] = ("max_outer_iterations" if progress["accepted_outer_iterations"] >= max_outer_iterations else "stopped")
    if progress["trace"]:
        progress["final_raw_residual"] = progress["trace"][-1]["normalized_raw_total_residual"]
    else:
        progress["final_raw_residual"] = np.nan
    progress["history"] = []
    progress["cached_map"] = None
    checkpoint(progress["accepted_outer_iterations"])
    return progress


def summarize_safeguards(attempt_trace):
    attempts = list(attempt_trace); rows = []
    for phase in ("all", "early", "middle", "late"):
        subset = attempts if phase == "all" else [x for x in attempts if x["phase"] == phase]
        ratios = np.asarray([x.get("R_AA_over_R_FP", np.nan) for x in subset], float)
        finite = ratios[np.isfinite(ratios)]
        rows.append({
            "phase": phase, "attempts": len(subset),
            "accepted_proposals": sum(bool(x.get("accepted")) for x in subset),
            "rejected_proposals": sum(not bool(x.get("accepted")) for x in subset),
            "acceptance_fraction": (np.mean([bool(x.get("accepted")) for x in subset]) if subset else np.nan),
            "mean_R_AA_over_R_FP": float(np.mean(finite)) if len(finite) else np.nan,
            "median_R_AA_over_R_FP": float(np.median(finite)) if len(finite) else np.nan,
            "p90_R_AA_over_R_FP": float(np.quantile(finite, .9)) if len(finite) else np.nan,
        })
    return rows


__all__ = [
    "run_safeguarded_anderson", "solve_constrained_anderson",
    "summarize_safeguards",
]

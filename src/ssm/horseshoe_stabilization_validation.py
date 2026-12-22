"""Prospective raw-vs-applied convergence diagnostics for Experiment 34WC."""
from __future__ import annotations

import copy
import hashlib
import time

import numpy as np

from src.ssm.horseshoe_fixed_point_diagnostics import (
    BLOCKS, OuterMapControls, load_outer_state, outer_map_step, pack_state,
    state_blocks,
)


def state_hash(state):
    """Stable hash of the numerical outer state used for paired initialization."""
    vector = np.ascontiguousarray(pack_state(state), dtype=np.float64)
    covariance = np.ascontiguousarray(state["A_row_covariances"], dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(vector.tobytes()); digest.update(covariance.tobytes())
    return digest.hexdigest()


def _relative(delta, old):
    return float(np.linalg.norm(delta)/max(np.linalg.norm(old), 1e-12))


def _prior_relative(old, new):
    names = ("mu_tau", "s_tau", "mu_lambda", "s_lambda")
    left = np.concatenate([old[name] for name in names])
    right = np.concatenate([new[name] for name in names])
    return _relative(right-left, left)


def _block_changes(old_state, new_state):
    old, new = state_blocks(old_state), state_blocks(new_state)
    absolute, relative = {}, {}
    for name in BLOCKS:
        delta = new[name]-old[name]
        absolute[name] = float(np.linalg.norm(delta))
        relative[name] = _relative(delta, old[name])
    return old, new, absolute, relative


def _lambda_group_changes(old, new):
    delta = np.column_stack((new["mu_lambda"]-old["mu_lambda"],
                             new["s_lambda"]-old["s_lambda"]))
    denominator = np.maximum(np.linalg.norm(np.column_stack(
        (old["mu_lambda"], old["s_lambda"])), axis=1), 1e-12)
    values = np.linalg.norm(delta, axis=1)/denominator
    return {"lambda_group_median":float(np.median(values)),
            "lambda_group_p90":float(np.quantile(values, .9)),
            "lambda_group_max":float(np.max(values))}


def _raw_objective(model_factory, y, u, state):
    model = load_outer_state(model_factory(), state)
    smooth = model.smooth(y, u, model.A_mean_matrices_)
    return float(smooth["log_likelihood"])


def _initial_progress(initial_state):
    return {"state":copy.deepcopy(initial_state), "initial_state":copy.deepcopy(initial_state),
            "last_iteration":0, "trace":[], "block_trace":[],
            "lambda_trajectory":[], "saved_states":{0:copy.deepcopy(initial_state)},
            "recent_states":{0:copy.deepcopy(initial_state)},
            "genuine_streak":0, "genuine_convergence_iteration":None,
            "apparent_convergence_iteration":None,
            "walltime_to_genuine":np.nan, "walltime_to_apparent":np.nan,
            "elapsed_seconds":0., "raw_map_evaluations":0,
            "smoother_calls":0, "scale_optimizer_calls":0,
            "first_raw_proposal_hash":None, "first_raw_proposal":None}


def run_relaxed_outer_map(model_factory, y, u, initial_state, gamma,
                          max_outer_iter=1000, minimum_iterations=500,
                          tolerances=None, total_raw_tolerance=5e-4,
                          consecutive_required=3, checkpoint_iterations=(),
                          checkpoint_interval=25, checkpoint_callback=None,
                          resume_progress=None, stop_at_genuine=False):
    """Run H0/H1 while convergence is always judged on the undamped map F.

    One additional smoother evaluation is intentionally made for both methods
    at every iteration to evaluate the observed likelihood at F(theta).  This
    keeps the convergence diagnostic and its wall-clock overhead matched.
    """
    if not 0 < gamma <= 1:
        raise ValueError("gamma must be in (0, 1].")
    tolerances = {"A":1e-4,"B":1e-4,"Q":1e-4,"prior":1e-4,
                  "loglike":1e-4} if tolerances is None else dict(tolerances)
    progress = (_initial_progress(initial_state) if resume_progress is None
                else copy.deepcopy(resume_progress))
    if state_hash(progress["initial_state"]) != state_hash(initial_state):
        raise ValueError("Resume checkpoint initialization does not match.")
    if stop_at_genuine and progress.get("genuine_convergence_iteration") is not None:
        return progress
    state = progress["state"]; segment_started = time.perf_counter()
    required = set(int(x) for x in checkpoint_iterations)
    if checkpoint_callback is not None and progress["last_iteration"] == 0:
        checkpoint_callback(0, state, None, progress)
    for iteration in range(int(progress["last_iteration"])+1, max_outer_iter+1):
        old = copy.deepcopy(state); old_vector = pack_state(old); old_blocks = state_blocks(old)
        step_started = time.perf_counter()
        result = outer_map_step(model_factory(), y, u, old,
                                OuterMapControls(global_gamma=float(gamma)))
        raw_state = copy.deepcopy(result["base_applied_state"])
        raw_objective = _raw_objective(model_factory, y, u, raw_state)
        raw_state["objective"] = raw_objective
        applied_state = result["state"]
        raw_vector, applied_vector = pack_state(raw_state), pack_state(applied_state)
        raw_delta, applied_delta = raw_vector-old_vector, applied_vector-old_vector
        _, raw_blocks, raw_abs, raw_rel = _block_changes(old, raw_state)
        _, applied_blocks, applied_abs, applied_rel = _block_changes(old, applied_state)
        raw_prior = _prior_relative(old_blocks, raw_blocks)
        applied_prior = _prior_relative(old_blocks, applied_blocks)
        raw_total = _relative(raw_delta, old_vector)
        applied_total = _relative(applied_delta, old_vector)
        raw_ll = abs(raw_objective-float(old["objective"]))/max(abs(float(old["objective"])), 1.)
        applied_ll = abs(float(applied_state["objective"])-float(old["objective"]))/max(abs(float(old["objective"])), 1.)
        raw_ok = (raw_rel["A"] <= tolerances["A"] and
                  raw_rel["B"] <= tolerances["B"] and
                  raw_rel["Q"] <= tolerances["Q"] and
                  raw_prior <= tolerances["prior"] and
                  raw_ll <= tolerances["loglike"] and
                  raw_total <= total_raw_tolerance)
        apparent_ok = (applied_rel["A"] <= tolerances["A"] and
                       applied_rel["B"] <= tolerances["B"] and
                       applied_rel["Q"] <= tolerances["Q"] and
                       applied_prior <= tolerances["prior"] and
                       applied_ll <= tolerances["loglike"])
        progress["genuine_streak"] = progress["genuine_streak"]+1 if raw_ok else 0
        elapsed = progress["elapsed_seconds"]+(time.perf_counter()-segment_started)
        if apparent_ok and progress["apparent_convergence_iteration"] is None:
            progress["apparent_convergence_iteration"] = iteration
            progress["walltime_to_apparent"] = elapsed
        if (progress["genuine_streak"] >= consecutive_required and
                progress["genuine_convergence_iteration"] is None):
            progress["genuine_convergence_iteration"] = iteration
            progress["walltime_to_genuine"] = elapsed
            if iteration-10 in progress["recent_states"]:
                progress["saved_states"][iteration-10] = copy.deepcopy(
                    progress["recent_states"][iteration-10])
            progress["saved_states"][iteration] = copy.deepcopy(applied_state)
        row = {"iteration":iteration, "gamma_global":gamma,
            "raw_total_residual":float(np.linalg.norm(raw_delta)),
            "normalized_raw_total_residual":raw_total,
            "applied_total_residual":float(np.linalg.norm(applied_delta)),
            "normalized_applied_total_residual":applied_total,
            "raw_to_applied_ratio":float(np.linalg.norm(raw_delta)/max(np.linalg.norm(applied_delta),1e-300)),
            "raw_A_residual":raw_abs["A"], "raw_B_residual":raw_abs["B"],
            "raw_Q_residual":raw_abs["Q"],
            "raw_tau_residual":float(np.hypot(raw_abs["mu_tau"],raw_abs["s_tau"])),
            "raw_lambda_residual":float(np.hypot(raw_abs["mu_lambda"],raw_abs["s_lambda"])),
            "raw_A_relative":raw_rel["A"], "raw_B_relative":raw_rel["B"],
            "raw_Q_relative":raw_rel["Q"], "raw_prior_relative":raw_prior,
            "raw_loglike_relative":raw_ll,
            "applied_A_relative":applied_rel["A"], "applied_B_relative":applied_rel["B"],
            "applied_Q_relative":applied_rel["Q"], "applied_prior_relative":applied_prior,
            "applied_loglike_relative":applied_ll,
            "raw_criterion_this_iteration":raw_ok,
            "raw_consecutive_count":progress["genuine_streak"],
            "apparent_applied_convergence_this_iteration":apparent_ok,
            "genuine_raw_convergence_reached":progress["genuine_convergence_iteration"] is not None,
            "raw_observed_log_likelihood":raw_objective,
            "applied_observed_log_likelihood":float(applied_state["objective"]),
            "scale_ELBO":result["scale_objective"],
            "iteration_runtime_seconds":time.perf_counter()-step_started,
            **_lambda_group_changes(old_blocks,raw_blocks)}
        row["raw_empirical_contraction_ratio"] = (
            raw_total/max(progress["trace"][-1]["normalized_raw_total_residual"],1e-300)
            if progress["trace"] else np.nan)
        progress["trace"].append(row)
        for name in BLOCKS:
            progress["block_trace"].append({"iteration":iteration,"block":name,
                "raw_absolute_residual":raw_abs[name],"raw_normalized_residual":raw_rel[name],
                "applied_absolute_residual":applied_abs[name],
                "applied_normalized_residual":applied_rel[name]})
        progress["lambda_trajectory"].append(applied_blocks["mu_lambda"].copy())
        progress["raw_map_evaluations"] += 1
        progress["smoother_calls"] += 3
        progress["scale_optimizer_calls"] += 1
        if iteration == 1:
            progress["first_raw_proposal_hash"] = state_hash(raw_state)
            progress["first_raw_proposal"] = raw_vector.copy()
        state = applied_state; progress["state"] = state
        progress["last_iteration"] = iteration
        progress["recent_states"][iteration] = copy.deepcopy(state)
        for key in list(progress["recent_states"]):
            if key < iteration-20: del progress["recent_states"][key]
        if iteration in required:
            progress["saved_states"][iteration] = copy.deepcopy(state)
            if checkpoint_callback is not None:
                progress["elapsed_seconds"] += time.perf_counter()-segment_started
                segment_started = time.perf_counter()
                checkpoint_callback(iteration,state,raw_state,progress)
        if checkpoint_callback is not None and iteration % checkpoint_interval == 0:
            progress["elapsed_seconds"] += time.perf_counter()-segment_started
            segment_started = time.perf_counter()
            checkpoint_callback(None,state,raw_state,progress)
        genuine = progress["genuine_convergence_iteration"]
        if genuine is not None and genuine == iteration:
            if checkpoint_callback is not None:
                progress["elapsed_seconds"] += time.perf_counter()-segment_started
                segment_started = time.perf_counter()
                before = progress["saved_states"].get(iteration-10)
                if before is not None:
                    checkpoint_callback(iteration-10,before,None,progress)
                checkpoint_callback(iteration,state,raw_state,progress)
        if genuine is not None and genuine+10 == iteration:
            progress["saved_states"][iteration] = copy.deepcopy(state)
            if checkpoint_callback is not None:
                progress["elapsed_seconds"] += time.perf_counter()-segment_started
                segment_started = time.perf_counter()
                checkpoint_callback(iteration,state,raw_state,progress)
        if stop_at_genuine and genuine is not None and genuine == iteration:
            break
        # Both methods deliberately consume the same complete iteration
        # budget.  This makes final raw-residual comparisons occur at matched
        # iteration counts; convergence time is still captured above.
    progress["elapsed_seconds"] += time.perf_counter()-segment_started
    progress["state"] = state
    progress["saved_states"][progress["last_iteration"]] = copy.deepcopy(state)
    progress["false_convergence"] = bool(
        progress["apparent_convergence_iteration"] is not None and
        progress["genuine_convergence_iteration"] is None)
    progress["genuinely_converged"] = progress["genuine_convergence_iteration"] is not None
    progress["apparently_converged"] = progress["apparent_convergence_iteration"] is not None
    if checkpoint_callback is not None:
        checkpoint_callback(progress["last_iteration"],state,None,progress)
    return progress


def late_contraction_summary(trace, start_iteration=500):
    rows=[]
    series={"total":"normalized_raw_total_residual","A":"raw_A_relative",
            "B":"raw_B_relative","Q":"raw_Q_relative",
            "tau":"raw_tau_residual","lambda":"raw_lambda_residual"}
    for block,column in series.items():
        values=np.asarray([row[column] for row in trace if row["iteration"]>=start_iteration],float)
        ratios=values[1:]/np.maximum(values[:-1],1e-300)
        rows.append({"block":block,"n_ratios":len(ratios),
            "mean_raw_contraction_ratio":float(np.mean(ratios)) if len(ratios) else np.nan,
            "median_raw_contraction_ratio":float(np.median(ratios)) if len(ratios) else np.nan,
            "q10_raw_contraction_ratio":float(np.quantile(ratios,.1)) if len(ratios) else np.nan,
            "q90_raw_contraction_ratio":float(np.quantile(ratios,.9)) if len(ratios) else np.nan})
    return rows


__all__=["state_hash","run_relaxed_outer_map","late_contraction_summary"]

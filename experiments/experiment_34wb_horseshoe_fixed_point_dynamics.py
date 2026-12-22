"""Experiment 34WB: outer fixed-point dynamics of horseshoe Hybrid VB.

This is a numerical/dynamical diagnostic of the unchanged 34V/34W
regularized-group-horseshoe model.  Alternate orderings, frozen blocks, and
relaxation are diagnostics only and are not valid posterior estimators.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import pickle
import time
import traceback

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMBA_NUM_THREADS"):
    os.environ[_name] = os.environ.get("EXPERIMENT_34WB_INNER_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiments.experiment_34v_regularized_group_horseshoe as v
from experiments.experiment_33c_source_count_scaling_lgc_metric import atomic_csv, relative
from src.ssm.horseshoe_fixed_point_diagnostics import (
    BLOCKS, OuterMapControls, block_slices, central_difference_jvp,
    initialize_outer_state, load_outer_state, orthonormal_block_basis,
    outer_map_step, pack_state, pca_diagnostics, state_blocks, unpack_state,
    update_cosine,
)
from src.ssm.sparse_a_priors import RegularizedGroupHorseshoePrior
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.vb_sparse_prior_varx_ssm import HybridVBSparsePriorVARXSSMKnownC


OUTPUT_ROOT = Path("results/experiment_34wb_horseshoe_fixed_point_dynamics")
SOURCE_34W = Path("results/experiment_34w_horseshoe_uq_diagnosis")
PRIMARY_NETWORKS = [348100, 348106, 348109]
GATED_NETWORKS = [348103, 348112, 348115]
MY_VALUES = [40, 15]
FREEZE_CONDITIONS = {
    "F0_full": (), "F1_tau": ("tau",), "F2_lambda": ("lambda",),
    "F3_tau_lambda": ("tau", "lambda"), "F4_Q": ("Q",),
    "F5_B": ("B",), "F6_Q_B": ("Q", "B"),
    "F7_A_one_cycle": (), "F8_scale_block": ("scales",),
    "F9_scales_only": ("A", "B", "Q"),
}
REQUIRED = [
    "experiment_config.json", "outer_update_map_documentation.md",
    "diagnostic_network_manifest.csv", "deterministic_map_validation.csv",
    "fixed_point_residual_trace.csv", "block_update_norm_trace.csv",
    "update_angle_trace.csv", "oscillation_summary.csv",
    "inner_optimizer_audit.csv", "block_freezing_summary.csv",
    "trajectory_pca_summary.csv", "trajectory_pca_loadings.csv",
    "outer_jvp_validation.csv", "projected_jacobian_summary.csv",
    "projected_jacobian_eigenvalues.csv", "dominant_mode_block_energy.csv",
    "block_response_matrix.csv", "update_order_summary.csv",
    "damping_summary.csv", "q_feedback_diagnostics.csv",
    "sufficient_statistic_feedback.csv", "flat_direction_objective_scan.csv",
    "uq_fixed_point_association.csv", "observability_fixed_point_summary.csv",
    "mechanism_summary.csv", "decision_summary.csv", "runtime_summary.csv",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--results-dir", default=None)
    return parser.parse_args()


def configuration(args):
    smoke = bool(args.smoke or os.environ.get("EXPERIMENT_34WB_SMOKE", "0") == "1")
    root = Path(args.results_dir or os.environ.get(
        "EXPERIMENT_34WB_RESULTS_DIR",
        str(OUTPUT_ROOT/"smoke_test" if smoke else OUTPUT_ROOT)))
    return {
        "experiment": "34WB_horseshoe_fixed_point_dynamics",
        "smoke_test": smoke, "results_directory": str(root),
        "source_34W": str(SOURCE_34W),
        "M_x": 5 if smoke else 20, "M_y_values": [8, 4] if smoke else MY_VALUES,
        "T": 150 if smoke else 1000, "na": 2, "nb": 3,
        "C_family": "gaussian_isotropic", "C_known": True,
        "R_fixed_true": True, "B_update_mode": "free",
        "Q_update_mode": "diag_shrink_scalar", "Q_shrinkage_rho": .25,
        "Q_update_damping": .5,
        "include_A_posterior_uncertainty_in_Q": True,
        "baseline_tau0": .03, "baseline_c": 2.0,
        "primary_network_ids": [348100] if smoke else PRIMARY_NETWORKS,
        "gated_validation_network_ids": [] if smoke else GATED_NETWORKS,
        "max_outer_iter": 8 if smoke else 500,
        "trajectory_checkpoint_interval": 2 if smoke else 25,
        "inner_audit_iterations": [3, 5, 8] if smoke else [75, 150, 300, 500],
        "inner_audit_maxiter": [5, 10, 20] if smoke else [50, 100, 200, 500],
        "freeze_start_iterations": [5] if smoke else [200, 400],
        "freeze_continuation_iterations": 3 if smoke else 150,
        "local_state_iterations": [5, 8] if smoke else [150, 300, 450, 500],
        "jvp_network_ids": [348100] if smoke else [348100, 348106],
        "jvp_gated_network_id": None if smoke else 348109,
        "jvp_epsilons": [1e-3, 1e-4, 1e-5] if smoke else [1e-3, 3e-4, 1e-4, 3e-5, 1e-5],
        "jvp_selected_epsilon": 1e-4,
        "projected_basis_components": ({"A": 2, "B": 1, "Q": 1,
            "mu_tau": 1, "s_tau": 1, "mu_lambda": 2, "s_lambda": 1}
            if smoke else {"A": 5, "B": 2, "Q": 2, "mu_tau": 1,
                           "s_tau": 1, "mu_lambda": 5, "s_lambda": 4}),
        "diagnostic_continuation_iterations": 3 if smoke else 150,
        "global_gamma_grid": [1., .5] if smoke else [1., .75, .5, .25, .1],
        "scale_gamma_grid": [1., .5] if smoke else [1., .75, .5, .25],
        "update_orders": ["O0_production", "O1_scales_last",
                          "O2_scales_first", "O3_block_jacobi"],
        "flat_mode_amplitudes": [-1e-3, 0., 1e-3] if smoke else
            [-1e-2, -3e-3, -1e-3, 0., 1e-3, 3e-3, 1e-2],
        "workers": max(1, int(os.environ.get("EXPERIMENT_34WB_WORKERS",
                                               "2" if smoke else "4"))),
        "inner_threads": max(1, int(os.environ.get(
            "EXPERIMENT_34WB_INNER_THREADS", "1"))),
        "horseshoe_quadrature_order": 12 if smoke else 20,
        "horseshoe_inner_max_iter": 12 if smoke else 50,
        "tolerances": {"A": 1e-4, "B": 1e-4, "Q": 1e-4,
                       "prior": 1e-4, "loglike": 1e-4},
        "legacy_stageB_used": False, "full_LRVB_used": False,
        "spike_slab_used": False, "finite_difference_JVP_is_exact": False,
        "diagnostic_truth_used": True,
    }


def atomic_json(value, path):
    path = Path(path); tmp = Path(str(path)+f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=True), encoding="utf8")
    for attempt in range(12):
        try:
            os.replace(tmp, path); return
        except PermissionError:
            time.sleep(min(.25*2**attempt, 5.))
    raise PermissionError(f"Could not promote {tmp}; recovery file is preserved.")


def atomic_pickle(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path)+f".{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        pickle.dump(value, handle, pickle.HIGHEST_PROTOCOL)
    for attempt in range(12):
        try:
            os.replace(tmp, path); return
        except PermissionError:
            time.sleep(min(.25*2**attempt, 5.))
    raise PermissionError(f"Could not promote {tmp}; recovery file is preserved.")


def read_pickle(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


class Progress:
    def __init__(self, total, label):
        self.total = max(int(total), 1); self.done = 0; self.label = label
        self.started = time.perf_counter(); self.show()
    def show(self):
        f = min(self.done/self.total, 1.); filled = round(30*f)
        eta = (time.perf_counter()-self.started)/max(self.done, 1)*(self.total-self.done)
        print(f"\r{self.label} [{'#'*filled}{'-'*(30-filled)}] "
              f"{self.done}/{self.total} {100*f:5.1f}% ETA {eta/60:6.1f}m",
              end="\n" if self.done >= self.total else "", flush=True)
    def update(self):
        self.done += 1; self.show()


def initialize(c):
    output = Path(c["results_directory"]); output.mkdir(parents=True, exist_ok=True)
    config_path = output/"experiment_config.json"
    operational = {"workers", "inner_threads", "results_directory"}
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf8"))
        changed = [key for key in c if key not in operational and old.get(key) != c.get(key)]
        if changed:
            raise ValueError(f"34WB checkpoint configuration mismatch: {changed}")
    elif any(output.iterdir()):
        raise FileExistsError(f"Non-empty 34WB output has no compatible config: {output}")
    atomic_json(c, config_path)
    for folder in ("plots", "checkpoints/stageA", "checkpoints/stageA_progress",
                   "checkpoints/stageB", "checkpoints/stageB_units",
                   "checkpoints/stageC", "checkpoints/stageC_units",
                   "checkpoints/stageD", "checkpoints/stageD_units",
                   "checkpoints/stageE"):
        (output/folder).mkdir(parents=True, exist_ok=True)
    complete = (output/"_COMPLETED.json").exists()
    if complete:
        missing = [name for name in REQUIRED if not (output/name).exists()]
        if missing:
            raise RuntimeError(f"Completion marker exists but outputs are missing: {missing}")
    return output, complete


def validate_source(c):
    if c["smoke_test"]:
        return
    required = ["experiment_config.json", "diagnostic_network_manifest.csv",
                "convergence_iteration_trace.csv", "decision_summary.csv", "_COMPLETED.json"]
    missing = [name for name in required if not (SOURCE_34W/name).exists()]
    if missing:
        raise FileNotFoundError(f"Completed Experiment 34W is required: {missing}")
    source = json.loads((SOURCE_34W/"experiment_config.json").read_text(encoding="utf8"))
    checks = {"M_x": 20, "T": 1000, "M_y_values": [40, 15],
              "baseline_tau0": .03, "baseline_c": 2.0}
    bad = [key for key, value in checks.items() if source.get(key) != value]
    if bad:
        raise ValueError(f"34W source configuration is incompatible: {bad}")


def write_map_documentation(output):
    text = """# Exact horseshoe outer update map used by Experiment 34WB

The production `HybridVBSparsePriorVARXSSMKnownC.fit` map is deterministic.
It uses no FFBS draws, stochastic quadrature, or random subsampling. The
Gauss-Hermite nodes, L-BFGS-B start, Kalman smoother, and linear solves are
deterministic for a fixed state and data set.

Persistent state is `A_mean`, point-estimated `B`, diagonal `Q`, and the
lognormal horseshoe parameters `mu_tau`, `rho_tau=log(s_tau)`, `mu_lambda`,
and `rho_lambda=log(s_lambda)`. q(A) covariance is retained for diagnostics,
but is recomputed before it can affect the next production iteration.

One production iteration (O0) is exactly:

1. Kalman filter and RTS smoother under the current A, B, and Q.
2. Exact posterior sufficient statistics from those smoothed moments.
3. Gaussian q(A) update using the current horseshoe expected precisions.
4. If companion radius is at least 0.98, rescale A to radius 0.90.
5. Joint deterministic L-BFGS-B update of q(log tau) and every q(log lambda).
6. Free point-B least-squares update using the original smoother and new E[A].
7. An unregularized diagonal raw-Q update using the original smoother, new
   A/B, and q(A) posterior uncertainty. Positivity stabilization and scalar
   shrinkage rho=0.25 produce the Q candidate.
8. Apply production Q damping: Q_new=0.5 Q_old+0.5 Q_candidate.
9. Run a final smoother with the applied A/B/Q and record observed likelihood.

`raw` proposals are stored before A stability projection, Q damping, block
freezing, or diagnostic relaxation. `base_applied` is the production/frozen
map; `applied` additionally includes requested global or scale relaxation.

O1 moves the scale update after A/B/Q. O2 updates scales from the old q(A)
state before updating A/B/Q. O3 is an explicitly approximate block-Jacobi
diagnostic: A, B, Q, and scale proposals use the same old smoother/statistics
and old parameter blocks wherever their dependency permits. These alternate
orders and all frozen/damped maps are numerical diagnostics, not inference
methods.
"""
    path = output/"outer_update_map_documentation.md"
    tmp = Path(str(path)+".tmp"); tmp.write_text(text, encoding="utf8"); os.replace(tmp, path)


def make_model(c, data, seed, inner_max_iter=None, inner_tol=1e-7):
    prior = RegularizedGroupHorseshoePrior(
        .03, 2., c["horseshoe_quadrature_order"],
        c["horseshoe_inner_max_iter"] if inner_max_iter is None else inner_max_iter,
        inner_tol, "neutral", seed)
    return HybridVBSparsePriorVARXSSMKnownC(
        2, 3, data["C"], data["Q"], data["R"], sparse_prior=prior,
        B_update_mode="free", B_ridge_lambda=0., base_B_ridge=0.,
        estimate_Q=True, Q_update_mode="diag_shrink_scalar",
        Q_floor_mode="none", Q_floor_value=0., Q_shrinkage_rho=.25,
        Q_update_damping=.5, include_A_posterior_uncertainty_in_Q=True,
        max_iter=1, tol_objective=c["tolerances"]["loglike"],
        tol_A_change=c["tolerances"]["A"], tol_B_change=c["tolerances"]["B"],
        tol_Q_change=c["tolerances"]["Q"],
        tol_alpha_change=c["tolerances"]["prior"],
        tol_prior_change=c["tolerances"]["prior"], a0=1e-3, b0=1e-3,
        diagonal_prior_precision=1e-4, posterior_jitter=1e-8,
        random_state=seed)


def data_for(c, network, my):
    return v.observed_data(c, network, my)


def convergence(result, previous_state, c):
    ch = result["changes"]
    prior_old = state_blocks(previous_state)
    prior_new = state_blocks(result["state"])
    old = np.r_[prior_old["mu_tau"], prior_old["s_tau"],
                prior_old["mu_lambda"], prior_old["s_lambda"]]
    new = np.r_[prior_new["mu_tau"], prior_new["s_tau"],
                prior_new["mu_lambda"], prior_new["s_lambda"]]
    prior_change = np.linalg.norm(new-old)/max(np.linalg.norm(old), 1e-12)
    return bool(ch["A_relative"] < c["tolerances"]["A"] and
                ch["B_relative"] < c["tolerances"]["B"] and
                ch["Q_relative"] < c["tolerances"]["Q"] and
                prior_change < c["tolerances"]["prior"] and
                ch["loglike_relative"] < c["tolerances"]["loglike"])


def raw_block_deltas(result, old_state):
    old = state_blocks(old_state); raw = result["raw"]
    prior = raw["prior"]; G = len(old["mu_lambda"])
    mapping = {"A": raw["A"], "B": raw["B"], "Q": raw["Q"],
               "mu_tau": prior[:1], "s_tau": prior[1:2],
               "mu_lambda": prior[2:2+G], "s_lambda": prior[2+G:]}
    return {name: np.asarray(mapping[name])-old[name] for name in BLOCKS}


def state_series_values(state, data):
    blocks = state_blocks(state); mu = blocks["mu_lambda"]
    rho = blocks["s_lambda"]; lm = np.exp(mu+.5*np.exp(2*rho))
    n_states = np.asarray(data["A"]).shape[1]
    groups = [(i, j) for i in range(n_states)
              for j in range(n_states) if i != j]
    active = np.asarray([data["mask"][i, j] for i, j in groups], bool)
    return {"log_tau": blocks["mu_tau"][0], "tau_log_sd": np.exp(blocks["s_tau"][0]),
            "Q_trace": blocks["Q"].sum(), "A_norm": np.linalg.norm(blocks["A"]),
            "median_lambda": np.median(lm),
            "active_lambda": np.median(lm[active]) if active.any() else np.nan,
            "zero_lambda": np.median(lm[~active]) if (~active).any() else np.nan}


def support_metrics(state, data):
    A = np.asarray(state["A_mean_matrices"]); M = A.shape[1]
    truth, score = [], []
    for target in range(M):
        for source in range(M):
            if target != source:
                truth.append(data["mask"][target, source])
                score.append(np.linalg.norm(A[:, target, source]))
    metrics = v.curve_metrics(np.asarray(truth), np.asarray(score))
    active = data["mask"]
    metrics["active_RMSE"] = float(np.sqrt(np.mean((A[:, active]-np.asarray(data["A"])[:, active])**2)))
    return metrics


def active_z_sd(state, data):
    A = np.asarray(state["A_mean_matrices"]); true = np.asarray(data["A"])
    cov = np.asarray(state["A_row_covariances"]); M = A.shape[1]; values = []
    for target, source in zip(*np.where(data["mask"])):
        for lag in range(2):
            col = lag*M+source
            values.append((A[lag, target, source]-true[lag, target, source]) /
                          max(np.sqrt(max(cov[target, col, col], 0)), 1e-15))
    return float(np.std(values)) if values else np.nan


def _trajectory_rows(c, data, network, my, seed, checkpoint_path=None):
    factory = lambda: make_model(c, data, seed+500)
    checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
    progress = None
    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            candidate = read_pickle(checkpoint_path)
            if candidate.get("run_status") == "in_progress": progress = candidate
        except Exception:
            progress = None
    if progress is None:
        state = initialize_outer_state(factory(), data["y"], data["u"])
        initial = copy.deepcopy(state); theta = [pack_state(state)]
        residual_rows, block_rows, angle_rows = [], [], []
        deltas, selected, start_iteration = [], {}, 1
    else:
        state = progress["state"]; initial = progress["initial_state"]
        theta = list(progress["theta"]); residual_rows = progress["residual_rows"]
        block_rows = progress["block_rows"]; angle_rows = progress["angle_rows"]
        deltas = progress["deltas"]; selected = progress["selected_states"]
        start_iteration = int(progress["last_iteration"])+1
    selected_iterations = set(c["inner_audit_iterations"]+c["freeze_start_iterations"]+
                              c["local_state_iterations"]+[c["max_outer_iter"]])
    previous_objective = state["objective"]
    for iteration in range(start_iteration, c["max_outer_iter"]+1):
        old = copy.deepcopy(state); result = outer_map_step(factory(), data["y"], data["u"], old)
        state = result["state"]; vector_delta = pack_state(state)-pack_state(old)
        is_converged = convergence(result, old, c)
        raw_delta = raw_block_deltas(result, old); applied = state_blocks(state); oldb = state_blocks(old)
        base = state_blocks(result["base_applied_state"])
        values = state_series_values(state, data)
        common = {"network_id": network, "My": my, "iteration": iteration,
                  "observed_log_likelihood": result["objective"],
                  "scale_ELBO": result["scale_objective"],
                  "spectral_radius_A": result["spectral_radius"],
                  "rescaled_A_flag": result["rescaled_A"],
                  "overall_convergence_flag": is_converged, **values}
        residual_rows.append({**common, "total_residual": np.linalg.norm(vector_delta),
            "normalized_total_residual": result["changes"]["total_relative"],
            "objective_change": result["objective"]-previous_objective,
            **{f"residual_{name}": np.linalg.norm(applied[name]-oldb[name]) for name in BLOCKS},
            **{f"normalized_residual_{name}": result["changes"][f"{name}_relative"] for name in BLOCKS}})
        for name in BLOCKS:
            coordinate_change = np.abs(applied[name]-oldb[name])/np.maximum(np.abs(oldb[name]), 1e-12)
            block_rows.append({**common, "block": name,
                "raw_update_norm": float(np.linalg.norm(raw_delta[name])),
                "base_applied_update_norm": float(np.linalg.norm(base[name]-oldb[name])),
                "applied_update_norm": float(np.linalg.norm(applied[name]-oldb[name])),
                "normalized_applied_update_norm": result["changes"][f"{name}_relative"],
                "mean_groupwise_relative_change": float(np.mean(coordinate_change)) if "lambda" in name else np.nan,
                "median_groupwise_relative_change": float(np.median(coordinate_change)) if "lambda" in name else np.nan,
                "p90_groupwise_relative_change": float(np.quantile(coordinate_change, .9)) if "lambda" in name else np.nan,
                "max_groupwise_relative_change": float(np.max(coordinate_change)) if "lambda" in name else np.nan})
        delta_blocks = {name: applied[name]-oldb[name] for name in BLOCKS}
        deltas.append(delta_blocks | {
            "tau": np.r_[delta_blocks["mu_tau"], delta_blocks["s_tau"]],
            "lambda": np.r_[delta_blocks["mu_lambda"], delta_blocks["s_lambda"]],
            "total": vector_delta})
        for name in ("A", "Q", "tau", "lambda", "total"):
            current = deltas[-1][name]
            angle_rows.append({"network_id": network, "My": my, "iteration": iteration,
                "block": name, "lag1_cosine": update_cosine(current, deltas[-2][name]) if len(deltas)>1 else np.nan,
                "lag2_cosine": update_cosine(current, deltas[-3][name]) if len(deltas)>2 else np.nan})
        theta.append(pack_state(state)); previous_objective = result["objective"]
        if iteration in selected_iterations:
            selected[iteration] = copy.deepcopy(state)
        if checkpoint_path is not None and (iteration % c["trajectory_checkpoint_interval"] == 0):
            atomic_pickle({"run_status":"in_progress", "last_iteration":iteration,
                "state":state, "initial_state":initial, "theta":theta,
                "residual_rows":residual_rows, "block_rows":block_rows,
                "angle_rows":angle_rows, "deltas":deltas,
                "selected_states":selected}, checkpoint_path)
        if is_converged:
            state["converged"] = True
            break
    final_iteration = len(theta)-1
    if final_iteration not in selected:
        selected[final_iteration] = copy.deepcopy(state)
    return initial, state, np.asarray(theta), selected, pd.DataFrame(residual_rows), pd.DataFrame(block_rows), pd.DataFrame(angle_rows)


def deterministic_validation(c, data, state, network, my, seed):
    outputs = [outer_map_step(make_model(c, data, seed+500), data["y"], data["u"], state)
               for _ in range(5)]
    ref = state_blocks(outputs[0]["state"]); rows = []
    for name in BLOCKS:
        differences = [np.asarray(state_blocks(item["state"])[name])-ref[name] for item in outputs[1:]]
        maximum = max((np.max(np.abs(x)) for x in differences), default=0.)
        norm = max((np.linalg.norm(x) for x in differences), default=0.)
        rows.append({"network_id": network, "My": my, "block": name,
                     "n_repeats": 5, "max_absolute_difference": maximum,
                     "relative_norm_difference": norm/max(np.linalg.norm(ref[name]), 1e-12),
                     "deterministic_to_tolerance": bool(maximum <= 1e-12)})
    return pd.DataFrame(rows)


def autocorrelation(x, lag):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) <= lag or np.std(x[:-lag]) == 0 or np.std(x[lag:]) == 0:
        return np.nan
    return float(np.corrcoef(x[:-lag], x[lag:])[0, 1])


def oscillation_rows(trace, network, my, smoke):
    late = trace[trace.iteration >= (max(2, trace.iteration.max()//2) if smoke else 200)]
    rows = []
    for name in ("log_tau", "Q_trace", "A_norm", "normalized_total_residual",
                 "median_lambda", "active_lambda", "zero_lambda"):
        x = late[name].to_numpy(float); finite = x[np.isfinite(x)]
        frequency = power = np.nan
        if len(finite) >= 4:
            detrended = finite-np.polyval(np.polyfit(np.arange(len(finite)), finite, 1), np.arange(len(finite)))
            spectrum = np.abs(np.fft.rfft(detrended))**2
            if len(spectrum) > 1 and spectrum[1:].sum() > 0:
                index = 1+np.argmax(spectrum[1:]); frequency = index/len(finite)
                power = spectrum[index]/spectrum[1:].sum()
        rows.append({"network_id": network, "My": my, "series": name,
                     "late_start_iteration": int(late.iteration.min()) if len(late) else np.nan,
                     "lag1_autocorrelation": autocorrelation(finite, 1),
                     "lag2_autocorrelation": autocorrelation(finite, 2),
                     "dominant_FFT_frequency": frequency, "dominant_FFT_power_fraction": power,
                     "objective_monotone_fraction": float(np.mean(np.diff(late.observed_log_likelihood)>=-1e-9)) if len(late)>1 else np.nan})
    return pd.DataFrame(rows)


def pca_rows(c, trajectory, template, network, my):
    start = min(150, max(1, len(trajectory)//2)); X = trajectory[start:]
    slices = block_slices(template); summaries, loadings, score_rows = [], [], []
    definitions = {"A": ["A"], "mu_lambda": ["mu_lambda"],
                   "scale_variance": ["s_tau", "s_lambda"]}
    for label, names in definitions.items():
        columns = np.concatenate([np.arange(slices[n].start, slices[n].stop) for n in names])
        summary, vt, ratio, scores = pca_diagnostics(X[:, columns])
        summaries.append({"network_id": network, "My": my, "block": label,
                          "late_start_iteration": start, "n_late_states": len(X), **summary})
        for pc in range(min(10, len(vt))):
            for feature, value in enumerate(vt[pc]):
                loadings.append({"network_id": network, "My": my, "block": label,
                                 "component": pc+1, "feature_index": feature,
                                 "loading": value, "variance_explained": ratio[pc]})
            for offset, value in enumerate(scores[:, pc]):
                score_rows.append({"network_id": network, "My": my, "block": label,
                                   "component": pc+1, "iteration": start+offset,
                                   "score": value})
    return pd.DataFrame(summaries), pd.DataFrame(loadings), pd.DataFrame(score_rows)


def inner_audit(c, data, selected, network, my, seed):
    rows = []
    available = sorted(selected)
    for requested in c["inner_audit_iterations"]:
        iteration = min(available, key=lambda x: abs(x-requested)); state = selected[iteration]
        solutions = {}
        for maxiter in c["inner_audit_maxiter"]:
            model = make_model(c, data, seed+500, maxiter, 1e-10)
            load_outer_state(model, state); smooth = model.smooth(data["y"], data["u"], model.A_mean_matrices_)
            stats = model._compute_posterior_sufficient_statistics(smooth, data["u"])
            model._update_q_A(stats)
            old = model.sparse_prior.posterior_state().copy(); result = model._update_sparse_prior()
            vector = model.sparse_prior.posterior_state().copy(); solutions[maxiter] = (vector, result)
        reference_iter = max(c["inner_audit_maxiter"]); reference = solutions[reference_iter][0]
        G = (len(reference)-2)//2
        baseline_residual = np.linalg.norm(pack_state(outer_map_step(
            make_model(c, data, seed+500), data["y"], data["u"], state)["state"])-pack_state(state))
        for maxiter, (vector, result) in solutions.items():
            candidate = copy.deepcopy(state); prior = candidate["sparse_prior_state"]
            prior["mu_tau"], prior["rho_tau"] = float(vector[0]), float(vector[1])
            prior["mu_local"], prior["rho_local"] = vector[2:2+G].copy(), vector[2+G:].copy()
            next_residual = np.linalg.norm(pack_state(outer_map_step(
                make_model(c, data, seed+500), data["y"], data["u"], candidate)["state"])-pack_state(candidate))
            tau_error = abs(vector[0]-reference[0])/max(abs(reference[0]), 1e-12)
            lambda_error = np.linalg.norm(vector[2:]-reference[2:])/max(np.linalg.norm(reference[2:]), 1e-12)
            rows.append({"network_id": network, "My": my, "outer_iteration": iteration,
                "inner_max_iter": maxiter, "is_tight_reference": maxiter == reference_iter,
                "final_scale_ELBO": result["objective"], "gradient_norm": result["gradient_norm"],
                "optimizer_success": result["success"], "optimizer_iterations": result["inner_iterations"],
                "mu_tau": vector[0], "s_tau": np.exp(vector[1]),
                "median_mu_lambda": np.median(vector[2:2+G]),
                "p90_mu_lambda": np.quantile(vector[2:2+G], .9),
                "max_mu_lambda": np.max(vector[2:2+G]), "inner_tau_error": tau_error,
                "inner_lambda_error": lambda_error,
                "inner_objective_gap": solutions[reference_iter][1]["objective"]-result["objective"],
                "baseline_next_residual": baseline_residual,
                "tightened_next_residual": next_residual,
                "next_residual_reduction_fraction": (baseline_residual-next_residual)/max(baseline_residual, 1e-15)})
    return pd.DataFrame(rows)


def stageA_worker(args):
    c, output, network, my = args; path = Path(output)/"checkpoints/stageA"/f"net{network}_My{my}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status") == "success": return str(path)
        except Exception: pass
    started = time.perf_counter()
    try:
        data, seed = data_for(c, network, my)
        progress_path = Path(output)/"checkpoints/stageA_progress"/f"net{network}_My{my}.pkl"
        initial, final, trajectory, selected, residual, blocks, angles = _trajectory_rows(
            c, data, network, my, seed, progress_path)
        deterministic = deterministic_validation(c, data, selected[min(selected)], network, my, seed)
        oscillation = oscillation_rows(residual, network, my, c["smoke_test"])
        pca_summary, pca_loadings, pca_scores = pca_rows(c, trajectory, final, network, my)
        audit = inner_audit(c, data, selected, network, my, seed)
        uq = []
        for iteration, state in selected.items():
            if iteration in c["local_state_iterations"] or iteration == max(selected):
                uq.append({"network_id": network, "My": my, "iteration": iteration,
                           "active_SD_z": active_z_sd(state, data),
                           "total_residual": float(residual.iloc[min(iteration, len(residual))-1].total_residual),
                           "tau_residual": float(residual.iloc[min(iteration, len(residual))-1].residual_mu_tau)})
        result = {"run_status": "success", "network_id": network, "My": my,
                  "initial_state": initial, "final_state": final, "trajectory": trajectory,
                  "selected_states": selected, "residual": residual, "blocks": blocks,
                  "angles": angles, "deterministic": deterministic,
                  "oscillation": oscillation, "pca_summary": pca_summary,
                  "pca_loadings": pca_loadings, "pca_scores": pca_scores,
                  "inner_audit": audit,
                  "uq": pd.DataFrame(uq), "runtime_seconds": time.perf_counter()-started}
    except Exception as error:
        result = {"run_status": "failed", "network_id": network, "My": my,
                  "error_type": type(error).__name__, "error_message": str(error),
                  "traceback": traceback.format_exc(), "runtime_seconds": time.perf_counter()-started}
    atomic_pickle(result, path); return str(path)


def continue_map(c, data, seed, state, iterations, controls_fn):
    rows = []; previous = copy.deepcopy(state); start_objective = float(state["objective"])
    for step in range(1, iterations+1):
        controls = controls_fn(step) if callable(controls_fn) else controls_fn
        result = outer_map_step(make_model(c, data, seed+500), data["y"], data["u"], previous, controls)
        current = result["state"]
        rows.append({"step": step, "total_residual": result["changes"]["total_absolute"],
                     "normalized_total_residual": result["changes"]["total_relative"],
                     "A_residual": result["changes"]["A_absolute"],
                     "B_residual": result["changes"]["B_absolute"],
                     "Q_residual": result["changes"]["Q_absolute"],
                     "tau_residual": np.hypot(result["changes"]["mu_tau_absolute"], result["changes"]["s_tau_absolute"]),
                     "lambda_residual": np.hypot(result["changes"]["mu_lambda_absolute"], result["changes"]["s_lambda_absolute"]),
                     "observed_log_likelihood": result["objective"],
                     "scale_ELBO": result["scale_objective"],
                     "converged": convergence(result, previous, c)})
        previous = current
        if rows[-1]["converged"]: break
    frame = pd.DataFrame(rows); metrics = support_metrics(previous, data)
    ratios = frame.total_residual.to_numpy()[1:]/np.maximum(frame.total_residual.to_numpy()[:-1], 1e-15) if len(frame)>1 else np.asarray([])
    summary = {"converged": bool(frame.converged.iloc[-1]) if len(frame) else False,
               "iterations": len(frame), "final_total_residual": frame.total_residual.iloc[-1] if len(frame) else np.nan,
               "final_A_residual": frame.A_residual.iloc[-1] if len(frame) else np.nan,
               "final_B_residual": frame.B_residual.iloc[-1] if len(frame) else np.nan,
               "final_Q_residual": frame.Q_residual.iloc[-1] if len(frame) else np.nan,
               "final_tau_residual": frame.tau_residual.iloc[-1] if len(frame) else np.nan,
               "final_lambda_residual": frame.lambda_residual.iloc[-1] if len(frame) else np.nan,
               "average_residual_contraction_ratio": float(np.median(ratios[-50:])) if len(ratios) else np.nan,
               "change_observed_log_likelihood": float(previous["objective"]-start_objective),
               "final_observed_log_likelihood": float(previous["objective"]),
               "active_RMSE": metrics["active_RMSE"], "AUPRC": metrics["AUPRC"]}
    return previous, frame, summary


def stageB_worker(args):
    c, output, network, my = args; path = Path(output)/"checkpoints/stageB"/f"net{network}_My{my}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status") == "success": return str(path)
        except Exception: pass
    started = time.perf_counter()
    try:
        stageA = read_pickle(Path(output)/"checkpoints/stageA"/f"net{network}_My{my}.pkl")
        data, seed = data_for(c, network, my); rows = []; traces = []
        available = sorted(stageA["selected_states"])
        for requested in c["freeze_start_iterations"]:
            start_iter = min(available, key=lambda x: abs(x-requested))
            start = stageA["selected_states"][start_iter]; condition_results = {}
            for condition, frozen in FREEZE_CONDITIONS.items():
                unit_path = Path(output)/"checkpoints/stageB_units"/f"net{network}_My{my}_iter{start_iter}_{condition}.pkl"
                if unit_path.exists():
                    try:
                        unit = read_pickle(unit_path)
                        if unit.get("run_status") == "success":
                            summary, trace = unit["summary"], unit["trace"]
                            condition_results[condition] = summary
                            rows.append(summary); traces.append(trace); continue
                    except Exception: pass
                def control(step, frozen=frozen, condition=condition):
                    actual = (frozenset({"A"}) if condition == "F7_A_one_cycle" and step == 1
                              else (frozenset() if condition == "F7_A_one_cycle" else frozenset(frozen)))
                    return OuterMapControls(freeze=actual)
                final, trace, summary = continue_map(c, data, seed, start,
                    c["freeze_continuation_iterations"], control)
                condition_results[condition] = summary
                rows.append({"network_id": network, "My": my, "start_iteration": start_iter,
                             "freeze_condition": condition, **summary})
                trace.insert(0, "freeze_condition", condition); trace.insert(0, "start_iteration", start_iter)
                traces.append(trace)
                atomic_pickle({"run_status":"success", "summary":rows[-1], "trace":trace}, unit_path)
            reference = condition_results["F0_full"]["final_observed_log_likelihood"]
            for row in rows:
                if row["start_iteration"] == start_iter:
                    row["final_loglike_difference_from_standard"] = row["final_observed_log_likelihood"]-reference
        result = {"run_status": "success", "summary": pd.DataFrame(rows),
                  "trace": pd.concat(traces, ignore_index=True),
                  "runtime_seconds": time.perf_counter()-started}
    except Exception as error:
        result = {"run_status": "failed", "network_id": network, "My": my,
                  "error_type": type(error).__name__, "error_message": str(error),
                  "traceback": traceback.format_exc(), "runtime_seconds": time.perf_counter()-started}
    atomic_pickle(result, path); return str(path)


def mode_energies(mode, template):
    slices = block_slices(template); values = {}
    combined = {"A": ["A"], "B": ["B"], "Q": ["Q"],
                "tau": ["mu_tau", "s_tau"],
                "lambda_mean": ["mu_lambda"], "lambda_variance": ["s_lambda"]}
    total = np.linalg.norm(mode)**2
    for label, names in combined.items():
        values[label] = sum(np.linalg.norm(mode[slices[name]])**2 for name in names)/max(total, 1e-300)
    return values


def jvp_analysis(c, data, seed, trajectory, state, network, my, iteration):
    factory = lambda: make_model(c, data, seed+500)
    basis, metadata = orthonormal_block_basis(trajectory, state, c["projected_basis_components"])
    validation = []; epsilons = c["jvp_epsilons"]
    test_indices = list(range(min(3, basis.shape[1])))
    responses_by_epsilon = {}
    for epsilon in epsilons:
        responses_by_epsilon[epsilon] = np.column_stack([
            central_difference_jvp(factory, data["y"], data["u"], state,
                                   basis[:, j], epsilon)
            for j in range(basis.shape[1])])
    reference = {}
    for index in test_indices:
        responses = {epsilon: values[:, index]
                     for epsilon, values in responses_by_epsilon.items()}
        ref = responses[c["jvp_selected_epsilon"]]
        reference[index] = ref
        for epsilon, response in responses.items():
            validation.append({"network_id": network, "My": my, "iteration": iteration,
                "direction": index, "epsilon": epsilon, "response_norm": np.linalg.norm(response),
                "cosine_to_selected_epsilon": update_cosine(response, ref),
                "relative_norm_difference": abs(np.linalg.norm(response)-np.linalg.norm(ref))/max(np.linalg.norm(ref), 1e-15),
                "validation_type": "epsilon_stability"})
    if len(test_indices) >= 2:
        combo = (basis[:, test_indices[0]]+basis[:, test_indices[1]])/np.sqrt(2)
        actual = central_difference_jvp(factory, data["y"], data["u"], state, combo,
                                        c["jvp_selected_epsilon"])
        predicted = (reference[test_indices[0]]+reference[test_indices[1]])/np.sqrt(2)
        validation.append({"network_id": network, "My": my, "iteration": iteration,
            "direction": "linear_combination", "epsilon": c["jvp_selected_epsilon"],
            "response_norm": np.linalg.norm(actual), "cosine_to_selected_epsilon": update_cosine(actual, predicted),
            "relative_norm_difference": np.linalg.norm(actual-predicted)/max(np.linalg.norm(predicted), 1e-15),
            "validation_type": "linearity"})
    summary_rows, eigen_rows = [], []
    selected = c["jvp_selected_epsilon"]
    selected_values = None
    for epsilon, Jv_epsilon in responses_by_epsilon.items():
        J_epsilon = basis.T@Jv_epsilon
        eig_epsilon, vec_epsilon = np.linalg.eig(J_epsilon)
        singular_epsilon = np.linalg.svd(J_epsilon, compute_uv=False)
        dominant_epsilon = int(np.argmax(np.abs(eig_epsilon)))
        commutator = J_epsilon.T@J_epsilon-J_epsilon@J_epsilon.T
        summary_rows.append({"network_id": network, "My": my, "iteration": iteration,
            "projected_dimension": J_epsilon.shape[0], "finite_difference_epsilon": epsilon,
            "selected_epsilon": epsilon == selected,
            "projected_spectral_radius": float(np.max(np.abs(eig_epsilon))),
            "projected_max_singular_value": float(singular_epsilon[0]),
            "numerical_nonnormality": float(np.linalg.norm(commutator)/max(np.linalg.norm(J_epsilon)**2, 1e-15)),
            "dominant_eigenvalue_real": float(eig_epsilon[dominant_epsilon].real),
            "dominant_eigenvalue_imag": float(eig_epsilon[dominant_epsilon].imag),
            "closest_to_plus_one": float(np.min(np.abs(eig_epsilon-1))),
            "closest_to_minus_one": float(np.min(np.abs(eig_epsilon+1))),
            "n_outside_unit_disk": int(np.sum(np.abs(eig_epsilon)>1))})
        eigen_rows.extend({"network_id": network, "My": my, "iteration": iteration,
                   "finite_difference_epsilon": epsilon, "selected_epsilon": epsilon == selected,
                   "eigen_index": i, "eigenvalue_real": value.real,
                   "eigenvalue_imag": value.imag, "eigenvalue_magnitude": abs(value),
                   "distance_to_unit_circle": abs(abs(value)-1),
                   "singular_value": singular_epsilon[i] if i < len(singular_epsilon) else np.nan}
                  for i, value in enumerate(eig_epsilon))
        if epsilon == selected:
            selected_values = (Jv_epsilon, J_epsilon, eig_epsilon, vec_epsilon,
                               singular_epsilon, dominant_epsilon)
    Jv, J, eigval, eigvec, singular, dominant = selected_values
    mode = basis@eigvec[:, dominant]
    energies = mode_energies(mode, state)
    energy_rows = [{"network_id": network, "My": my, "iteration": iteration,
                    "mode": "dominant_projected_eigenmode", "block": key,
                    "energy_fraction": value} for key, value in energies.items()]
    response_rows = []
    slices = block_slices(state); response_blocks = ["A", "mu_tau", "mu_lambda", "Q", "B"]
    for input_block in response_blocks:
        candidates = [i for i, meta in enumerate(metadata) if meta["block"] == input_block]
        if not candidates: continue
        j = candidates[0]; response = Jv[:, j]
        for output_block in response_blocks:
            response_rows.append({"network_id": network, "My": my, "iteration": iteration,
                "input_block": input_block, "output_block": output_block,
                "normalized_response": np.linalg.norm(response[slices[output_block]])})
    # Flat-objective scan along the lifted dominant projected mode.
    flat_rows = []
    theta = pack_state(state); mode = np.real(mode); mode /= max(np.linalg.norm(mode), 1e-15)
    for amplitude in c["flat_mode_amplitudes"]:
        candidate = unpack_state(theta+amplitude*mode, state)
        model = load_outer_state(factory(), candidate)
        smooth = model.smooth(data["y"], data["u"], model.A_mean_matrices_)
        second = model.sparse_prior._second_moments(model._beta_means_, model.A_row_covariances_)
        scale_elbo = model.sparse_prior.scale_elbo_and_gradient(model.sparse_prior.posterior_state(), second)[0]
        flat_rows.append({"network_id": network, "My": my, "iteration": iteration,
                          "amplitude": amplitude, "observed_log_likelihood": smooth["log_likelihood"],
                          "scale_ELBO": scale_elbo,
                          "available_surrogate_objective": smooth["log_likelihood"]+scale_elbo})
    # Observability concentration of the A part of the dominant mode.
    A_mode = np.real(mode[slices["A"]]).reshape(np.asarray(state["A_mean_matrices"]).shape)
    source_energy = np.sum(A_mode*A_mode, axis=(0, 1)); info = np.diag(data["C"].T@np.linalg.solve(data["R"], data["C"]))
    observability = [{"network_id": network, "My": my, "iteration": iteration,
                      "source": source, "canonical_observability": info[source],
                      "dominant_A_mode_energy": source_energy[source],
                      "observability_A_mode_energy_correlation": np.corrcoef(info, source_energy)[0, 1]}
                     for source in range(len(info))]
    return (pd.DataFrame(validation), pd.DataFrame(summary_rows), pd.DataFrame(eigen_rows),
            pd.DataFrame(energy_rows), pd.DataFrame(response_rows), pd.DataFrame(flat_rows),
            pd.DataFrame(observability), mode)


def stageC_worker(args):
    c, output, network, my = args; path = Path(output)/"checkpoints/stageC"/f"net{network}_My{my}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status") == "success": return str(path)
        except Exception: pass
    started = time.perf_counter()
    try:
        stageA = read_pickle(Path(output)/"checkpoints/stageA"/f"net{network}_My{my}.pkl")
        data, seed = data_for(c, network, my); available = sorted(stageA["selected_states"])
        outputs = [[] for _ in range(7)]; modes = {}; associations = []
        late_start = min(150, max(1, len(stageA["trajectory"])//2)); trajectory = stageA["trajectory"][late_start:]
        trajectory_center = np.mean(trajectory, axis=0)
        target_iterations=sorted(set(min(available,key=lambda x:abs(x-requested))
                                     for requested in c["local_state_iterations"]))
        for iteration in target_iterations:
            state = stageA["selected_states"][iteration]
            unit_path = Path(output)/"checkpoints/stageC_units"/f"net{network}_My{my}_iter{iteration}.pkl"
            result = None
            if unit_path.exists():
                try:
                    unit = read_pickle(unit_path)
                    if unit.get("run_status") == "success": result = unit["result"]
                except Exception: pass
            if result is None:
                result = jvp_analysis(c, data, seed, trajectory, state, network, my, iteration)
                atomic_pickle({"run_status":"success", "result":result}, unit_path)
            for bucket, frame in zip(outputs, result[:-1]): bucket.append(frame)
            modes[iteration] = result[-1]
            mode = np.real(result[-1]); mode /= max(np.linalg.norm(mode), 1e-15)
            chosen = result[1][result[1].selected_epsilon.astype(bool)].iloc[0]
            associations.append({"network_id": network, "My": my, "iteration": iteration,
                "projected_spectral_radius": chosen.projected_spectral_radius,
                "dominant_mode_amplitude": abs(mode@(pack_state(state)-trajectory_center))})
        result = {"run_status": "success", "validation": pd.concat(outputs[0], ignore_index=True),
                  "summary": pd.concat(outputs[1], ignore_index=True),
                  "eigenvalues": pd.concat(outputs[2], ignore_index=True),
                  "energies": pd.concat(outputs[3], ignore_index=True),
                  "responses": pd.concat(outputs[4], ignore_index=True),
                  "flat": pd.concat(outputs[5], ignore_index=True),
                  "observability": pd.concat(outputs[6], ignore_index=True),
                  "association": pd.DataFrame(associations), "modes": modes,
                  "runtime_seconds": time.perf_counter()-started}
    except Exception as error:
        result = {"run_status": "failed", "network_id": network, "My": my,
                  "error_type": type(error).__name__, "error_message": str(error),
                  "traceback": traceback.format_exc(), "runtime_seconds": time.perf_counter()-started}
    atomic_pickle(result, path); return str(path)


def diagnostic_run(c, data, seed, state, label, controls):
    final, trace, summary = continue_map(c, data, seed, state,
        c["diagnostic_continuation_iterations"], controls)
    return {"diagnostic": label, **summary}, trace, final


def stageD_worker(args):
    c, output, network, my = args; path = Path(output)/"checkpoints/stageD"/f"net{network}_My{my}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status") == "success": return str(path)
        except Exception: pass
    started = time.perf_counter()
    try:
        stageA = read_pickle(Path(output)/"checkpoints/stageA"/f"net{network}_My{my}.pkl")
        data, seed = data_for(c, network, my); available = sorted(stageA["selected_states"])
        target = min(400, max(available)); iteration = min(available, key=lambda x: abs(x-target))
        state = stageA["selected_states"][iteration]
        order_rows = []; damping_rows = []; q_rows = []; stat_rows = []
        def cached(label, controls):
            safe = label.replace(".", "p").replace("/", "_")
            unit_path = Path(output)/"checkpoints/stageD_units"/f"net{network}_My{my}_{safe}.pkl"
            if unit_path.exists():
                try:
                    unit = read_pickle(unit_path)
                    if unit.get("run_status") == "success": return unit["row"], unit["trace"], unit["final"]
                except Exception: pass
            value = diagnostic_run(c, data, seed, state, label, controls)
            atomic_pickle({"run_status":"success", "row":value[0], "trace":value[1], "final":value[2]}, unit_path)
            return value
        for order in c["update_orders"]:
            row, _, _ = cached(f"order_{order}", OuterMapControls(order=order))
            order_rows.append({"network_id": network, "My": my, "start_iteration": iteration,
                               "update_order": order, **row})
        for gamma in c["global_gamma_grid"]:
            row, _, _ = cached(f"global_{gamma:g}", OuterMapControls(global_gamma=gamma))
            damping_rows.append({"network_id": network, "My": my, "start_iteration": iteration,
                                 "damping_type": "global", "gamma": gamma, **row})
        for gamma in c["scale_gamma_grid"]:
            row, _, _ = cached(f"scale_{gamma:g}", OuterMapControls(scale_gamma=gamma))
            damping_rows.append({"network_id": network, "My": my, "start_iteration": iteration,
                                 "damping_type": "scale_only", "gamma": gamma, **row})
        q_controls = {"baseline": OuterMapControls(), "freeze_Q": OuterMapControls(freeze=frozenset({"Q"})),
                      "omit_A_posterior_uncertainty": OuterMapControls(include_A_uncertainty_in_Q=False)}
        for label, controls in q_controls.items():
            row, _, _ = cached(f"Q_{label}", controls)
            q_rows.append({"network_id": network, "My": my, "start_iteration": iteration,
                           "Q_feedback_condition": label, **row})
        model = load_outer_state(make_model(c, data, seed+500), state)
        frozen_smooth = model.smooth(data["y"], data["u"], model.A_mean_matrices_)
        frozen_stats = model._compute_posterior_sufficient_statistics(frozen_smooth, data["u"])
        stat_controls = {
            "live_smoother": OuterMapControls(),
            "frozen_statistics_ABQscales": OuterMapControls(frozen_smooth=frozen_smooth, frozen_stats=frozen_stats),
            "frozen_statistics_A_scales_only": OuterMapControls(freeze=frozenset({"B", "Q"}), frozen_smooth=frozen_smooth, frozen_stats=frozen_stats),
        }
        for label, controls in stat_controls.items():
            row, _, _ = cached(f"stats_{label}", controls)
            stat_rows.append({"network_id": network, "My": my, "start_iteration": iteration,
                              "sufficient_statistic_condition": label, **row})
        result = {"run_status": "success", "orders": pd.DataFrame(order_rows),
                  "damping": pd.DataFrame(damping_rows), "q_feedback": pd.DataFrame(q_rows),
                  "statistics": pd.DataFrame(stat_rows),
                  "runtime_seconds": time.perf_counter()-started}
    except Exception as error:
        result = {"run_status": "failed", "network_id": network, "My": my,
                  "error_type": type(error).__name__, "error_message": str(error),
                  "traceback": traceback.format_exc(), "runtime_seconds": time.perf_counter()-started}
    atomic_pickle(result, path); return str(path)


def select_stabilization(decision, D):
    if decision["targeted_scale_damping_restores_contraction"]:
        return {"type":"scale_gamma", "value":decision["best_diagnostic_scale_gamma"]}
    if decision["global_damping_restores_contraction"]:
        return {"type":"global_gamma", "value":decision["best_diagnostic_global_gamma"]}
    if decision["update_order_sensitive"]:
        means = D["orders"].groupby("update_order").final_total_residual.mean()
        return {"type":"update_order", "value":str(means.idxmin())}
    if decision["inner_scale_optimizer_incomplete"]:
        return {"type":"inner_max_iter", "value":500}
    return None


def stageE_worker(args):
    c, output, network, my, specification = args
    path = Path(output)/"checkpoints/stageE"/f"net{network}_My{my}.pkl"
    if path.exists():
        try:
            if read_pickle(path).get("run_status") == "success": return str(path)
        except Exception: pass
    started = time.perf_counter()
    try:
        data, seed = data_for(c, network, my)
        progress_path = Path(output)/"checkpoints/stageA_progress"/f"gated_net{network}_My{my}.pkl"
        _, _, _, selected, _, _, _ = _trajectory_rows(c, data, network, my, seed, progress_path)
        available = sorted(selected); target = min(400, max(available))
        start_iteration = min(available, key=lambda x:abs(x-target)); state=selected[start_iteration]
        _, _, standard = continue_map(c, data, seed, state,
            c["diagnostic_continuation_iterations"], OuterMapControls())
        candidate_c = copy.deepcopy(c); controls = OuterMapControls()
        if specification["type"] == "scale_gamma": controls=OuterMapControls(scale_gamma=float(specification["value"]))
        elif specification["type"] == "global_gamma": controls=OuterMapControls(global_gamma=float(specification["value"]))
        elif specification["type"] == "update_order": controls=OuterMapControls(order=str(specification["value"]))
        elif specification["type"] == "inner_max_iter": candidate_c["horseshoe_inner_max_iter"]=int(specification["value"])
        _, _, candidate = continue_map(candidate_c, data, seed, state,
            c["diagnostic_continuation_iterations"], controls)
        rows = [{"network_id":network,"My":my,"start_iteration":start_iteration,
                 "condition":"standard","stabilization_type":"none","stabilization_value":np.nan,**standard},
                {"network_id":network,"My":my,"start_iteration":start_iteration,
                 "condition":"candidate","stabilization_type":specification["type"],
                 "stabilization_value":specification["value"],**candidate}]
        result={"run_status":"success","summary":pd.DataFrame(rows),
                "runtime_seconds":time.perf_counter()-started}
    except Exception as error:
        result={"run_status":"failed","network_id":network,"My":my,
                "error_type":type(error).__name__,"error_message":str(error),
                "traceback":traceback.format_exc(),"runtime_seconds":time.perf_counter()-started}
    atomic_pickle(result,path);return str(path)


def run_tasks(tasks, worker, c, label):
    progress = Progress(len(tasks), label)
    if c["workers"] == 1:
        for task in tasks: worker(task); progress.update()
    else:
        with ProcessPoolExecutor(max_workers=c["workers"]) as pool:
            futures = [pool.submit(worker, task) for task in tasks]
            for future in as_completed(futures): future.result(); progress.update()


def load_stage(paths, keys):
    output = {key: [] for key in keys}; failures = []
    for path in paths:
        item = read_pickle(path)
        if item.get("run_status") != "success": failures.append(item); continue
        for key in keys:
            if key in item and isinstance(item[key], pd.DataFrame): output[key].append(item[key])
    if failures:
        message = "; ".join(f"net{x.get('network_id')} My{x.get('My')}: {x.get('error_type')} {x.get('error_message')}" for x in failures)
        raise RuntimeError(f"34WB checkpoint failures: {message}")
    return {key: pd.concat(value, ignore_index=True) if value else pd.DataFrame()
            for key, value in output.items()}


def projected_conclusions_differ(C):
    """Gate the 348109 Jacobian pair when initial cases disagree materially."""
    summary = C["summary"]
    if not len(summary): return True
    selected = summary[summary.selected_epsilon.astype(bool)]
    last = selected.sort_values("iteration").groupby(["network_id", "My"]).tail(1).copy()
    last["stability_class"] = np.where(last.projected_spectral_radius > 1.02, "unstable",
        np.where(last.projected_spectral_radius >= .95, "near_unit", "contractive"))
    energy = C["energies"].sort_values("iteration").groupby(["network_id", "My", "block"]).tail(1)
    dominant = energy.loc[energy.groupby(["network_id", "My"]).energy_fraction.idxmax(), "block"] if len(energy) else pd.Series(dtype=str)
    return bool(last.stability_class.nunique() > 1 or dominant.nunique() > 1)


def save_tables(output, A, B, C, D):
    mapping = {
        "deterministic_map_validation.csv": A["deterministic"],
        "fixed_point_residual_trace.csv": A["residual"],
        "block_update_norm_trace.csv": A["blocks"],
        "update_angle_trace.csv": A["angles"], "oscillation_summary.csv": A["oscillation"],
        "inner_optimizer_audit.csv": A["inner_audit"],
        "trajectory_pca_summary.csv": A["pca_summary"],
        "trajectory_pca_loadings.csv": A["pca_loadings"],
        "trajectory_pca_scores.csv": A["pca_scores"],
        "block_freezing_summary.csv": B["summary"],
        "outer_jvp_validation.csv": C["validation"],
        "projected_jacobian_summary.csv": C["summary"],
        "projected_jacobian_eigenvalues.csv": C["eigenvalues"],
        "dominant_mode_block_energy.csv": C["energies"],
        "block_response_matrix.csv": C["responses"],
        "flat_direction_objective_scan.csv": C["flat"],
        "observability_fixed_point_summary.csv": C["observability"],
        "update_order_summary.csv": D["orders"], "damping_summary.csv": D["damping"],
        "q_feedback_diagnostics.csv": D["q_feedback"],
        "sufficient_statistic_feedback.csv": D["statistics"],
    }
    for name, frame in mapping.items(): atomic_csv(frame, str(output/name))
    uq = A["uq"].copy()
    if len(C["association"]):
        uq = uq.merge(C["association"], on=["network_id", "My", "iteration"], how="left")
    else:
        uq["projected_spectral_radius"] = np.nan
        uq["dominant_mode_amplitude"] = np.nan
    atomic_csv(uq, str(output/"uq_fixed_point_association.csv"))


def decisions(c, output, A, B, C, D):
    deterministic = bool(len(A["deterministic"]) and A["deterministic"].deterministic_to_tolerance.all())
    audit = A["inner_audit"]; base = audit[~audit.is_tight_reference.astype(bool)]
    material = ((base.inner_tau_error >= .05) | (base.inner_lambda_error >= .05)) & (base.next_residual_reduction_fraction >= .2)
    inner_incomplete = bool(len(material) and material.groupby([base.network_id, base.My]).any().mean() > .5)
    final = A["residual"].sort_values("iteration").groupby(["network_id", "My"]).tail(1)
    jac_all = C["summary"]
    jac_selected = jac_all[jac_all.selected_epsilon.astype(bool)] if len(jac_all) else jac_all
    jac = jac_selected.sort_values("iteration").groupby(["network_id", "My"]).tail(1)
    angle = A["angles"][A["angles"].block.eq("total")].groupby("My").lag1_cosine.median()
    def by_my(frame, my, column, default=np.nan):
        q = frame[frame.My.eq(my)]
        return float(q[column].median()) if len(q) else default
    rows = []
    for _, row in jac.iterrows():
        rho = row.projected_spectral_radius; eig = complex(row.dominant_eigenvalue_real, row.dominant_eigenvalue_imag)
        residual_case = A["residual"][(A["residual"].network_id.eq(row.network_id)) &
                                      (A["residual"].My.eq(row.My))].sort_values("iteration")
        residual_values = residual_case.total_residual.to_numpy()[-50:]
        contraction = np.median(residual_values[1:]/np.maximum(residual_values[:-1], 1e-15)) if len(residual_values)>1 else np.nan
        robust = jac_all[(jac_all.network_id.eq(row.network_id)) & (jac_all.My.eq(row.My))]
        robust_by_state = robust.groupby("iteration").projected_spectral_radius.apply(
            lambda x: bool(len(x) >= min(3, len(c["jvp_epsilons"])) and np.mean(x > 1.02) >= .8))
        robust_unstable = bool(len(robust_by_state) >= min(2, len(c["local_state_iterations"])) and robust_by_state.mean() >= .5)
        rows.append({"network_id": row.network_id, "My": row.My,
            "outer_map_slow_contractive": bool(.95 <= rho < 1 and angle.get(row.My, np.nan) > 0 and .9 <= contraction <= 1.01),
            "outer_map_oscillatory": bool((abs(eig+1)<.15 or (abs(eig.imag)>.05 and abs(abs(eig)-1)<.1)) and angle.get(row.My, 0)<.25),
            "outer_map_locally_unstable": robust_unstable,
            "late_empirical_contraction_ratio": contraction})
    mechanism = pd.DataFrame(rows)
    freeze = B["summary"]
    def freeze_supported(condition):
        p = freeze.pivot_table(index=["network_id", "My", "start_iteration"], columns="freeze_condition", values="final_total_residual")
        return bool(condition in p and "F0_full" in p and (p[condition] <= .8*p.F0_full).mean() > .5)
    freeze_tau, freeze_lambda = freeze_supported("F1_tau"), freeze_supported("F2_lambda")
    freeze_scales, freeze_Q = freeze_supported("F3_tau_lambda"), freeze_supported("F4_Q")
    stats = D["statistics"].pivot_table(index=["network_id", "My", "start_iteration"], columns="sufficient_statistic_condition", values="final_total_residual")
    freeze_stats = bool("frozen_statistics_ABQscales" in stats and "live_smoother" in stats and
                        (stats.frozen_statistics_ABQscales <= .8*stats.live_smoother).mean() > .5)
    damping = D["damping"]
    global_good = damping[damping.damping_type.eq("global")].groupby("gamma").converged.mean()
    scale_good = damping[damping.damping_type.eq("scale_only")].groupby("gamma").converged.mean()
    best_global = float(global_good.idxmax()) if len(global_good) else np.nan
    best_scale = float(scale_good.idxmax()) if len(scale_good) else np.nan
    global_restores = bool(len(global_good) and global_good.max() > global_good.get(1., 0))
    scale_restores = bool(len(scale_good) and scale_good.max() > scale_good.get(1., 0))
    order = D["orders"].pivot_table(index=["network_id", "My", "start_iteration"], columns="update_order", values="final_total_residual")
    order_sensitive = bool("O0_production" in order and len(order.columns)>1 and
                           (order.drop(columns="O0_production").min(axis=1) <= .8*order.O0_production).mean() > .5)
    energy = C["energies"].sort_values("iteration").groupby(["network_id", "My", "block"]).tail(1)
    def energy_my(my, block): return by_my(energy[energy.block.eq(block)], my, "energy_fraction")
    tau_energy_all=energy.loc[energy.block.eq("tau"),"energy_fraction"].median() if len(energy) else np.nan
    lambda_energy_all=energy.loc[energy.block.isin(["lambda_mean","lambda_variance"])].groupby(["network_id","My"]).energy_fraction.sum().median() if len(energy) else np.nan
    flat = C["flat"]; flat_flags = []
    for _, g in flat.groupby(["network_id", "My", "iteration"]):
        span = g.available_surrogate_objective.max()-g.available_surrogate_objective.min()
        flat_flags.append(span/max(abs(g[g.amplitude.eq(0)].available_surrogate_objective.iloc[0]), 1) < 1e-5)
    flat_mode = bool(flat_flags and np.mean(flat_flags)>.5)
    q = D["q_feedback"].pivot_table(index=["network_id", "My", "start_iteration"], columns="Q_feedback_condition", values="final_total_residual")
    q_dominant = bool("freeze_Q" in q and "baseline" in q and (q.freeze_Q <= .8*q.baseline).mean()>.5)
    decision = {"deterministic_outer_map": deterministic,
        "inner_scale_optimizer_incomplete": inner_incomplete,
        "My40_standard_convergence_fraction": float(final[final.My.eq(c["M_y_values"][0])].overall_convergence_flag.mean()),
        "My15_standard_convergence_fraction": float(final[final.My.eq(c["M_y_values"][1])].overall_convergence_flag.mean()),
        "My40_median_final_residual": by_my(final, c["M_y_values"][0], "total_residual"),
        "My15_median_final_residual": by_my(final, c["M_y_values"][1], "total_residual"),
        "My40_update_pattern": "positive/monotone" if angle.get(c["M_y_values"][0], 0)>.5 else "oscillatory_or_rotating",
        "My15_update_pattern": "positive/monotone" if angle.get(c["M_y_values"][1], 0)>.5 else "oscillatory_or_rotating",
        "My40_projected_spectral_radius": by_my(jac, c["M_y_values"][0], "projected_spectral_radius"),
        "My15_projected_spectral_radius": by_my(jac, c["M_y_values"][1], "projected_spectral_radius"),
        "My40_dominant_eigenvalue_real": by_my(jac, c["M_y_values"][0], "dominant_eigenvalue_real"),
        "My40_dominant_eigenvalue_imag": by_my(jac, c["M_y_values"][0], "dominant_eigenvalue_imag"),
        "My15_dominant_eigenvalue_real": by_my(jac, c["M_y_values"][1], "dominant_eigenvalue_real"),
        "My15_dominant_eigenvalue_imag": by_my(jac, c["M_y_values"][1], "dominant_eigenvalue_imag"),
        "My40_projected_max_singular_value": by_my(jac, c["M_y_values"][0], "projected_max_singular_value"),
        "My15_projected_max_singular_value": by_my(jac, c["M_y_values"][1], "projected_max_singular_value"),
        "dominant_mode_A_energy_My40": energy_my(c["M_y_values"][0], "A"),
        "dominant_mode_tau_energy_My40": energy_my(c["M_y_values"][0], "tau"),
        "dominant_mode_lambda_energy_My40": energy_my(c["M_y_values"][0], "lambda_mean")+energy_my(c["M_y_values"][0], "lambda_variance"),
        "dominant_mode_Q_energy_My40": energy_my(c["M_y_values"][0], "Q"),
        "dominant_mode_A_energy_My15": energy_my(c["M_y_values"][1], "A"),
        "dominant_mode_tau_energy_My15": energy_my(c["M_y_values"][1], "tau"),
        "dominant_mode_lambda_energy_My15": energy_my(c["M_y_values"][1], "lambda_mean")+energy_my(c["M_y_values"][1], "lambda_variance"),
        "dominant_mode_Q_energy_My15": energy_my(c["M_y_values"][1], "Q"),
        "freeze_tau_restores_contraction": freeze_tau, "freeze_lambda_restores_contraction": freeze_lambda,
        "freeze_scales_restores_contraction": freeze_scales, "freeze_Q_restores_contraction": freeze_Q,
        "freeze_smoother_stats_restores_contraction": freeze_stats,
        "tau_feedback_dominant": bool(freeze_tau and tau_energy_all>.2),
        "lambda_feedback_dominant": bool(freeze_lambda and lambda_energy_all>.2),
        "Q_feedback_dominant": q_dominant, "smoother_feedback_dominant": freeze_stats,
        "outer_map_slow_contractive": bool(len(mechanism) and mechanism.outer_map_slow_contractive.mean()>.5),
        "outer_map_oscillatory": bool(len(mechanism) and mechanism.outer_map_oscillatory.mean()>.5),
        "outer_map_locally_unstable": bool(len(mechanism) and mechanism.outer_map_locally_unstable.mean()>.5),
        "update_order_sensitive": order_sensitive, "best_diagnostic_global_gamma": best_global,
        "best_diagnostic_scale_gamma": best_scale, "global_damping_restores_contraction": global_restores,
        "targeted_scale_damping_restores_contraction": scale_restores,
        "damping_converges_to_same_objective": bool(damping.groupby(["network_id", "My"]).final_observed_log_likelihood.apply(lambda x:(x.max()-x.min())/max(abs(x.mean()),1)<1e-4).mean()>.5),
        "dominant_mode_is_flat_objective_direction": flat_mode}
    identified = bool(inner_incomplete or decision["outer_map_slow_contractive"] or decision["outer_map_oscillatory"] or decision["outer_map_locally_unstable"] or decision["tau_feedback_dominant"] or decision["lambda_feedback_dominant"] or q_dominant or freeze_stats)
    candidate = bool((global_restores or scale_restores or order_sensitive or inner_incomplete) and identified)
    decision.update({"mechanism_identified": identified,
        "numerical_stabilization_candidate_identified": candidate,
        "ready_for_34WC_stabilization_validation": candidate,
        "ready_to_proceed_to_spike_slab": False,
        "recommended_next_experiment": "34WC prospective stabilization validation" if candidate else "redesign joint scale/A optimization before a new sparse prior"})
    atomic_csv(mechanism, str(output/"mechanism_summary.csv"))
    atomic_csv(pd.DataFrame([decision]), str(output/"decision_summary.csv"))
    return decision


def plots(output, A, B, C, D):
    p = output/"plots"
    def save_line(frame, x, y, name, group="My", log=False):
        fig, ax = plt.subplots()
        if len(frame) and x in frame and y in frame:
            for key, g in frame.groupby(group):
                q = g.groupby(x)[y].median(); ax.plot(q.index, q.values, label=str(key))
            ax.legend()
        ax.set(xlabel=x, ylabel=y)
        if log: ax.set_yscale("log")
        fig.tight_layout(); fig.savefig(p/name); plt.close(fig)
    save_line(A["residual"], "iteration", "total_residual", "01_total_residual.png", log=True)
    save_line(A["blocks"], "iteration", "applied_update_norm", "02_block_residuals.png", "block", True)
    save_line(A["blocks"][A["blocks"].block.isin(["A", "B", "Q"])], "iteration", "applied_update_norm", "03_ABQ_residuals.png", "block", True)
    save_line(A["residual"], "iteration", "residual_mu_tau", "04_tau_residual.png", log=True)
    save_line(A["residual"], "iteration", "residual_mu_lambda", "05_lambda_residual.png", log=True)
    save_line(A["residual"], "iteration", "observed_log_likelihood", "06_loglike.png")
    save_line(A["residual"], "iteration", "scale_ELBO", "07_scale_elbo.png")
    save_line(A["angles"], "iteration", "lag1_cosine", "08_update_cosine.png", "block")
    save_line(A["residual"], "iteration", "log_tau", "09_tau_trajectory.png")
    save_line(A["residual"], "iteration", "Q_trace", "10_Q_trace.png")
    save_line(A["residual"], "iteration", "active_lambda", "11_selected_lambda.png")
    fig, ax = plt.subplots()
    if len(A["pca_summary"]):
        q=A["pca_summary"].groupby("block")[["cumulative_variance_1","cumulative_variance_2","cumulative_variance_5","cumulative_variance_10"]].mean().T
        for col in q: ax.plot([1,2,5,10],q[col],marker="o",label=col)
        ax.legend()
    ax.set(xlabel="PC count",ylabel="cumulative variance");fig.tight_layout();fig.savefig(p/"12_pca_variance.png");plt.close(fig)
    scores = A["pca_scores"]
    save_line(scores[scores.component.eq(1)] if len(scores) else scores,
              "iteration", "score", "13_pca_scores.png", "block")
    fig,ax=plt.subplots();e=C["eigenvalues"]
    if len(e) and "selected_epsilon" in e: e=e[e.selected_epsilon.astype(bool)]
    if len(e): ax.scatter(e.eigenvalue_real,e.eigenvalue_imag,s=10);circle=plt.Circle((0,0),1,fill=False);ax.add_patch(circle)
    ax.set(xlabel="real",ylabel="imag");ax.axis("equal");fig.tight_layout();fig.savefig(p/"14_projected_eigenvalues.png");plt.close(fig)
    for y,name in (("distance_to_unit_circle","15_unit_circle_distance.png"),("singular_value","16_singular_values.png")):
        save_line(e,"eigen_index",y,name)
    fig,ax=plt.subplots();energy=C["energies"]
    if len(energy): energy.groupby("block").energy_fraction.mean().plot.bar(ax=ax)
    fig.tight_layout();fig.savefig(p/"17_mode_block_energy.png");plt.close(fig)
    fig,ax=plt.subplots();response=C["responses"]
    if len(response):
        table=response.pivot_table(index="input_block",columns="output_block",values="normalized_response",aggfunc="mean");im=ax.imshow(table);ax.set_xticks(range(len(table.columns)),table.columns,rotation=45);ax.set_yticks(range(len(table.index)),table.index);fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(p/"18_block_response.png");plt.close(fig)
    fig,ax=plt.subplots();freeze=B["summary"]
    if len(freeze): freeze.groupby("freeze_condition").final_total_residual.median().plot.bar(ax=ax)
    ax.set_yscale("log");fig.tight_layout();fig.savefig(p/"19_freeze_residual.png");plt.close(fig)
    save_line(D["damping"],"gamma","converged","20_gamma_convergence.png","damping_type")
    save_line(D["damping"],"gamma","final_observed_log_likelihood","21_gamma_objective.png","damping_type")
    save_line(C["flat"],"amplitude","available_surrogate_objective","22_flat_objective.png")
    selected_summary=C["summary"][C["summary"].selected_epsilon.astype(bool)] if len(C["summary"]) else C["summary"]
    save_line(selected_summary,"iteration","projected_spectral_radius","23_rho_iteration.png")
    fig,ax=plt.subplots();s=selected_summary
    if len(s): [ax.scatter([str(my)]*len(g),g.projected_spectral_radius,label=str(my)) for my,g in s.groupby("My")]
    ax.axhline(1,color="k",linewidth=.8);ax.set(ylabel="projected rho",xlabel="My");fig.tight_layout();fig.savefig(p/"24_rho_My.png");plt.close(fig)
    fig,ax=plt.subplots();o=C["observability"]
    if len(o): ax.scatter(o.canonical_observability,o.dominant_A_mode_energy,s=8)
    ax.set(xlabel="observability",ylabel="A-mode energy");fig.tight_layout();fig.savefig(p/"25_observability_mode_energy.png");plt.close(fig)
    fig,ax=plt.subplots();u=A["uq"]
    if "projected_spectral_radius" in u: ax.scatter(u.projected_spectral_radius,u.active_SD_z,s=12)
    ax.set(xlabel="projected rho",ylabel="active SD(z)");fig.tight_layout();fig.savefig(p/"26_uq_rho.png");plt.close(fig)


def main():
    c = configuration(parse_args()); output, complete = initialize(c)
    if complete: Progress(1, "34WB complete").update(); return
    try:
        validate_source(c); write_map_documentation(output)
        manifest = []
        for network in c["primary_network_ids"]:
            for my in c["M_y_values"]:
                data, _ = data_for(c, network, my)
                manifest.append({"network_id": network, "My": my, "primary_case": True,
                    "development_diagnostic_data": True, "future_prospective_use_prohibited": True,
                    "n_true_edges": int(data["mask"].sum()), "latent_checksum": float(np.sum(data["x"])),
                    "C_condition_number": float(np.linalg.cond(data["C"]))})
        atomic_csv(pd.DataFrame(manifest), str(output/"diagnostic_network_manifest.csv"))
        common = [(c, str(output), network, my) for network in c["primary_network_ids"] for my in c["M_y_values"]]
        run_tasks(common, stageA_worker, c, "34WB-A baseline")
        A = load_stage(sorted((output/"checkpoints/stageA").glob("*.pkl")),
                       ("deterministic","residual","blocks","angles","oscillation","pca_summary","pca_loadings","pca_scores","inner_audit","uq"))
        run_tasks(common, stageB_worker, c, "34WB-B freezing")
        B = load_stage(sorted((output/"checkpoints/stageB").glob("*.pkl")), ("summary","trace"))
        jvp_tasks = [(c, str(output), network, my) for network in c["jvp_network_ids"] for my in c["M_y_values"]]
        run_tasks(jvp_tasks, stageC_worker, c, "34WB-C projected map")
        C = load_stage(sorted((output/"checkpoints/stageC").glob("*.pkl")),
                       ("validation","summary","eigenvalues","energies","responses","flat","observability","association"))
        gated_jvp = c.get("jvp_gated_network_id")
        if gated_jvp is not None and projected_conclusions_differ(C):
            extra = [(c, str(output), gated_jvp, my) for my in c["M_y_values"]]
            run_tasks(extra, stageC_worker, c, "34WB-C gated map")
            C = load_stage(sorted((output/"checkpoints/stageC").glob("*.pkl")),
                           ("validation","summary","eigenvalues","energies","responses","flat","observability","association"))
        run_tasks(common, stageD_worker, c, "34WB-D controls")
        D = load_stage(sorted((output/"checkpoints/stageD").glob("*.pkl")),
                       ("orders","damping","q_feedback","statistics"))
        save_tables(output, A, B, C, D); decision = decisions(c, output, A, B, C, D)
        specification = select_stabilization(decision, D)
        gated = pd.DataFrame()
        if specification is not None and c["gated_validation_network_ids"]:
            gated_tasks=[(c,str(output),network,my,specification)
                         for network in c["gated_validation_network_ids"] for my in c["M_y_values"]]
            run_tasks(gated_tasks,stageE_worker,c,"34WB-E gated validation")
            gated=load_stage(sorted((output/"checkpoints/stageE").glob("*.pkl")),("summary",))["summary"]
            for network in c["gated_validation_network_ids"]:
                for my in c["M_y_values"]:
                    data,_=data_for(c,network,my);manifest.append({"network_id":network,"My":my,
                        "primary_case":False,"development_diagnostic_data":True,
                        "future_prospective_use_prohibited":True,"n_true_edges":int(data["mask"].sum()),
                        "latent_checksum":float(np.sum(data["x"])),"C_condition_number":float(np.linalg.cond(data["C"]))})
            atomic_csv(pd.DataFrame(manifest),str(output/"diagnostic_network_manifest.csv"))
        atomic_csv(gated,str(output/"stabilization_gated_validation.csv"))
        gated_pass=False; gated_same=False
        if len(gated):
            pivot=gated.pivot_table(index=["network_id","My"],columns="condition",
                values=["final_total_residual","final_observed_log_likelihood"])
            if ("final_total_residual","candidate") in pivot and ("final_total_residual","standard") in pivot:
                gated_pass=bool((pivot[("final_total_residual","candidate")]<=.8*pivot[("final_total_residual","standard")]).mean()>.5)
                delta=np.abs(pivot[("final_observed_log_likelihood","candidate")]-pivot[("final_observed_log_likelihood","standard")])
                gated_same=bool((delta/np.maximum(np.abs(pivot[("final_observed_log_likelihood","standard")]),1)<1e-4).mean()>.5)
        decision.update({"gated_stabilization_validation_run":bool(len(gated)),
            "gated_stabilization_improves_residual":gated_pass,
            "gated_stabilization_same_objective":gated_same,
            "ready_for_34WC_stabilization_validation":bool(specification is not None and gated_pass and gated_same)})
        atomic_csv(pd.DataFrame([decision]),str(output/"decision_summary.csv"))
        runtime = []
        for stage in ("stageA","stageB","stageC","stageD","stageE"):
            for path in (output/f"checkpoints/{stage}").glob("*.pkl"):
                item=read_pickle(path);runtime.append({"stage":stage,"work_unit":path.stem,
                    "runtime_seconds":item.get("runtime_seconds",np.nan),"run_status":item.get("run_status")})
        atomic_csv(pd.DataFrame(runtime), str(output/"runtime_summary.csv")); plots(output,A,B,C,D)
        for name in REQUIRED:
            if not (output/name).exists():
                atomic_csv(pd.DataFrame(), str(output/name))
        atomic_json({"completed":True,"completed_at":time.time(),"mechanism_identified":decision["mechanism_identified"],
                     "legacy_stageB_used":False,"full_LRVB_used":False,"spike_slab_used":False}, output/"_COMPLETED.json")
        (output/"_FAILED.json").unlink(missing_ok=True)
        # Only after every final output and completion marker is durable may
        # stale atomic-promotion recovery files be removed.
        for temporary in output.rglob("*.tmp"):
            try: temporary.unlink()
            except PermissionError: pass
    except Exception as error:
        atomic_json({"completed":False,"error_type":type(error).__name__,"error_message":str(error),
                     "traceback":traceback.format_exc(),"failed_at":time.time()}, output/"_FAILED.json")
        raise


if __name__ == "__main__":
    main()

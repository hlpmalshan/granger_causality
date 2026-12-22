"""36A: scalable edge-wise uncertainty as an alternative to full Stage-B LRVB.

Extends the controlled Gaussian-C/estimated-BQ workflow of 34R/34UG, retaining
their canonical ARD estimator, Louis settings and selected Stage-B epsilon.
Historical scripts/results are not modified. Production estimates remain A_VB.

Run from the repository root with ``python -m experiments.experiment_36a_scalable_edge_uq``.
``--validate-only`` runs the scientific score and regression gates. ``--smoke``
exercises the complete pipeline in a labeled subdirectory with reduced work.
The new lag-3:5 coefficient rule must be explicitly supplied for a full run.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = os.environ.get("EXPERIMENT_36A_INNER_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.gc.spectral_varx_gc import compute_pairwise_transfer_spectral_gc_diagonal_Q
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data, var_companion_spectral_radius
from src.ssm.vb_ard_varx_ssm_bq_controls import HybridVBARDVARXSSMKnownCWithBQControls
from src.ssm.vb_ard_bq_continuation import continue_vb_ard_bq_fit
from src.utils.edge_uq_budget_resume import prepare_budget_extension
from src.stats.edge_orthogonal_uq import (
    all_edge_sandwich, complete_row_scores, fisher_row_moments, hac_meat,
    joint_ffbs_cached, local_louis_information, numerical_psd, simulate_bootstrap_batch)
from src.stats.edge_uq_validation import validate_fisher_scores, direct_regression_validation
from src.stats.edge_uq_reporting import (
    choose_development_scope, compare_covariances, correlation, covariance_groups,
    evaluate_method, method_network_metrics, paired_network_bootstrap, point_recovery,
    ranking_metrics, relative)
from src.stats.louis_missing_information import stabilized_louis_covariance
from src.stats.lrvb_stageB_smoother_feedback import global_index, sensitivity_column, project_selected_covariance
from src.utils.edge_uq_experiment_support import (
    atomic_csv, atomic_json, atomic_pickle, checkpoint_load, checkpoint_save,
    configuration_digest, initialize_directory, load_pickle, measured, peak_ram_bytes,
    remove_restart_checkpoints)
from src.varx.varx_generator import generate_colored_input

OUTPUT_ROOT = Path("results/experiment_36a_scalable_edge_uq")
REQUIRED_CSV = [
    "network_manifest", "score_validation", "direct_regression_unit_test", "fit_summary",
    "convergence_summary", "A_recovery_summary", "B_recovery_summary", "Q_recovery_summary",
    "latent_recovery_summary", "edge_score_summary", "bread_conditioning_summary",
    "hac_bandwidth_sensitivity", "sandwich_calibration_summary", "sandwich_group_calibration",
    "debiased_center_summary", "bootstrap_manifest", "bootstrap_refit_summary",
    "bootstrap_covariance_summary", "bootstrap_calibration_summary", "lrvb_reference_panel",
    "lrvb_covariance_comparison", "edge_detection_summary", "covariance_method_comparison",
    "development_method_selection", "confirmation_summary", "network_bootstrap_summary",
    "cpu_gpu_equivalence", "cpu_gpu_runtime", "runtime_summary", "decision_summary"]


def env_int(name, default):
    return int(os.environ.get("EXPERIMENT_36A_"+name, default))


def configuration(args):
    smoke = args.smoke
    output = OUTPUT_ROOT / (args.output_label or "smoke_test") if smoke else OUTPUT_ROOT
    if args.validate_only and not smoke:
        output = OUTPUT_ROOT/"validation_only"
    if not output.resolve().is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError("All 36A outputs must remain under the specified experiment root")
    extension = args.lag_extension or os.environ.get("EXPERIMENT_36A_LAG_EXTENSION")
    if smoke and extension is None:
        extension = "repeat_lag2_range"  # Explicit plumbing design, no scientific claim.
    files = [Path(__file__), Path("src/stats/edge_orthogonal_uq.py"),
             Path("src/stats/edge_uq_validation.py"), Path("src/stats/edge_uq_reporting.py"),
             Path("src/utils/edge_uq_experiment_support.py"),
             Path("src/utils/edge_uq_budget_resume.py"), Path("src/ssm/vb_ard_bq_continuation.py"),
             Path("src/ssm/kalman_varx_p.py"), Path("src/ssm/vb_ard_varx_ssm.py"),
             Path("src/ssm/vb_ard_varx_ssm_b_controls.py"),
             Path("src/ssm/vb_ard_varx_ssm_bq_controls.py"),
             Path("src/stats/louis_missing_information.py"),
             Path("src/stats/lrvb_stageB_smoother_feedback.py")]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    cfg = {"experiment": "36A_scalable_edge_uq", "smoke_test": smoke,
        "execution_stage": "validation_only" if args.validate_only else ("smoke" if smoke else "production"),
        "results_directory": str(output), "source_hashes": hashes,
        "M_x": 4 if smoke else 20, "M_y": 8 if smoke else 40,
        "T": 120 if smoke else 1000, "na": 5, "p": 5, "nb": 3,
        "development_network_ids": [360100, 360101] if smoke else list(range(360100, 360106)),
        "confirmation_network_ids": [360106] if smoke else list(range(360106, 360112)),
        "network_seed_convention": "network_id itself; independent offsets C=100,u=200,data=300,B=19,lags=37",
        "canonical_generator_source": "experiment_33c_source_count_scaling_lgc_metric.make_network",
        "link_density": .05, "lag_extension": extension, "target_radius_upper_bound": .82,
        "self_history_lags_3_to_5": "zero; historical diagonal first two lags preserved",
        "C_family": "gaussian_isotropic", "C_known": True, "R_fixed_true": True,
        "Q_true_scalar": .5, "R_true_scalar": .6, "burn_in": 300,
        "input_AR_coefficient": .95, "input_noise_std": 1.,
        "B_scales": [.45, .25, .15], "B_update_mode": "free", "B_ridge_lambda": 0.,
        "Q_update_mode": "diag_shrink_scalar", "Q_shrinkage_rho": .25, "Q_update_damping": .5,
        "include_A_posterior_uncertainty_in_Q": True, "a0": 1e-3, "b0": 1e-3,
        "diagonal_prior_precision": 1e-4, "posterior_jitter": 1e-8,
        "VB_MAX_ITER": env_int("VB_MAX_ITER", 300 if smoke else 600),
        "BOOTSTRAP_RESCUE_MAX_ITER": env_int("BOOTSTRAP_RESCUE_MAX_ITER", 300 if smoke else 600),
        "VB_iteration_cap_reason": "p=5 smoke fits exceeded historical p=2 budgets; require convergence before UQ",
        "fit_tolerance": 1e-4, "N_FFBS_SAMPLES": env_int("N_FFBS", 24 if smoke else 50),
        "Louis_eta": .7, "Louis_tau": .9,
        "sandwich_bread": "likelihood_only_local_joint_FFBS_Louis; SUM; no ARD curvature",
        "bread_regularization": "none; raw symmetric solve; rank-deficient rows unusable",
        "covariance_numerical_relative_floor": 1e-12, "primary_HAC_bandwidth": 10,
        "HAC_bandwidths": [0, 5, 10, 20], "HAC_score_centering": "uncentered_as_specified",
        "runtime_sandwich_includes_bandwidth_sensitivity": True,
        "B_boot": env_int("B_BOOT", 4 if smoke else 64),
        "min_bootstrap_successes": 3 if smoke else 56,
        "bootstrap_nested_counts": [2, 3, 4] if smoke else [16, 32, 48, 64],
        "warm_start_pilot_replicates": 2 if smoke else 10,
        "warm_start_parameter_relative_tolerance": 1e-3,
        "warm_start_loglike_relative_tolerance": 1e-6,
        "bootstrap_batch_size": 16, "bootstrap_keep_u_C_R_fixed": True,
        "bootstrap_initialization": "canonical_simulator_zero_companion; same_fixed_observed_u_no_added_burn_in",
        "LRVB_development_network_count": 1 if smoke else 3,
        "LRVB_active_groups": 1 if smoke else 6, "LRVB_zero_groups": 1 if smoke else 6,
        "LRVB_panel_label": "oracle_LRVB_reference_panel",
        "LRVB_epsilon": 1e-4, "LRVB_MAX_ITER": env_int("LRVB_MAX_ITER", 12 if smoke else 30),
        "LRVB_RESCUE_MAX_ITER": env_int("LRVB_RESCUE_MAX_ITER", 25 if smoke else 50),
        "LRVB_convergence_tolerance": 1e-4, "LRVB_min_iter": 5,
        "full_network_LRVB_prohibited": True, "network_bootstrap_resamples": 5000,
        "development_selection_rule": "simpler eligible scope; paired network loss CI upgrade",
        "confirmation_material_improvement_rule": "paired network improvement mean CI95 lower > 0 in at least 2 of 4 metrics",
        "production_A_center": "A_VB", "debiased_centers_inference_only": True,
        "workers": max(1, env_int("WORKERS", 2)),
        "bootstrap_workers": max(1, env_int("BOOTSTRAP_WORKERS", 2)),
        "lrvb_workers": max(1, env_int("LRVB_WORKERS", 2)),
        "inner_threads": max(1, env_int("INNER_THREADS", 1)),
        "use_cuda_requested": os.environ.get("EXPERIMENT_36A_USE_CUDA", "0") == "1",
        "CUDA_dtype": "torch.float64", "CUDA_min_speedup": 1.5,
        "CUDA_score_relative_tolerance": 1e-8, "CUDA_covariance_relative_tolerance": 1e-7,
        "wild_bootstrap_status": "skipped_no_validated_state_space_wild_residual_implementation",
        "realistic_leadfield_available": False,
        "leadfield_search_status": "repository contains only synthetic leadfield_like_correlated C; no validated matrix/provenance",
        "scalability_network_count": 1, "scalability_M_x": 80, "scalability_M_y": 100,
        "python_version": sys.version.split()[0], "numpy_version": np.__version__}
    if extension not in (None, "repeat_lag2_range", "geometric_half"):
        raise ValueError("Unknown lag extension; use repeat_lag2_range or geometric_half")
    if not smoke and cfg["B_boot"] != 64:
        raise ValueError("Production 36A requires 64 bootstrap slots; use --smoke for reduced validation")
    if cfg["N_FFBS_SAMPLES"] < 2 or cfg["VB_MAX_ITER"] < 1:
        raise ValueError("Invalid numerical work configuration")
    return cfg


def generalized_network(m, seed, p, extension, target_radius=.82):
    """Copy canonical support/first-two-lag draws exactly; explicit new lag rule."""
    if extension is None:
        raise ValueError("Choose the lag-3:5 simulation rule before running networks")
    rng = np.random.default_rng(seed)
    A = np.zeros((p, m, m))
    A[0] += np.diag(rng.uniform(.25, .45, m))
    A[1] += np.diag(rng.uniform(-.12, -.04, m))
    pairs = [(source, target) for source in range(m) for target in range(m) if source != target]
    selected = rng.choice(len(pairs), max(1, round(.05*m*(m-1))), replace=False)
    mask = np.zeros((m, m), bool)
    for index in selected:
        source, target = pairs[index]; sign = rng.choice((-1., 1.))
        A[0, target, source] = sign*rng.uniform(.08, .16)
        A[1, target, source] = sign*rng.uniform(.03, .09)
        mask[target, source] = True
    extra_rng = np.random.default_rng(seed+37)
    for lag in range(2, p):
        if extension == "repeat_lag2_range":
            A[lag][mask] = np.sign(A[1][mask])*extra_rng.uniform(.03, .09, int(mask.sum()))
        else:
            A[lag][mask] = A[1][mask]*(.5**(lag-1))
    before = var_companion_spectral_radius(A)
    scale = 1.
    if before > target_radius:
        # VAR(p) radius is not linear in coefficient scale. Validate the actual
        # companion radius after bisection, instead of using radius ratios.
        lo, hi = 0., 1.
        for _ in range(50):
            mid = (lo+hi)/2
            if var_companion_spectral_radius(A*mid) <= target_radius:
                lo = mid
            else:
                hi = mid
        scale = lo; A *= scale
    radius = var_companion_spectral_radius(A)
    if radius >= 1:
        raise ValueError("Unstable generated companion matrix")
    return A, mask, {"spectral_radius_before_scaling": before,
                    "spectral_radius": radius, "stability_scale": scale}


def simulate_network(cfg, network):
    A, mask, diagnostics = generalized_network(cfg["M_x"], network, cfg["p"], cfg["lag_extension"])
    rng = np.random.default_rng(network+19)
    B = np.asarray([rng.normal(0, scale, (cfg["M_x"], 1)) for scale in cfg["B_scales"]])
    rng_C = np.random.default_rng(network+100)
    C = rng_C.normal(0, 1/np.sqrt(cfg["M_y"]), (cfg["M_y"], cfg["M_x"]))
    C /= np.median(np.linalg.norm(C, axis=0))
    Q, R = cfg["Q_true_scalar"]*np.eye(cfg["M_x"]), cfg["R_true_scalar"]*np.eye(cfg["M_y"])
    u = generate_colored_input(cfg["T"]+cfg["burn_in"], cfg["input_AR_coefficient"],
                              cfg["input_noise_std"], random_seed=network+200)
    simulated = generate_ssm_varx_p_data(A, B, u, Q, R, C=C,
        burn_in=cfg["burn_in"], random_seed=network+300, return_augmented=True)
    data = {"A": A, "B": B, "C": C, "Q": Q, "R": R, "mask": mask,
            "x": simulated["x"], "y": simulated["y"], "u": simulated["u"]}
    return data, diagnostics


def fit_model(cfg, data, seed, initial=None, max_iter=None):
    warm = {} if initial is None else {"init_A_matrices": initial.A_mean_matrices_,
        "initial_B_matrices": initial.B_matrices, "initial_Q": initial.Q,
        "initial_alpha_mean": initial.alpha_mean_}
    tol = cfg["fit_tolerance"]
    return HybridVBARDVARXSSMKnownCWithBQControls(cfg["p"], cfg["nb"],
        data["C"], data["Q"], data["R"], B_update_mode="free", B_ridge_lambda=0., base_B_ridge=0.,
        estimate_Q=True, Q_update_mode="diag_shrink_scalar", Q_shrinkage_rho=.25,
        Q_update_damping=.5, include_A_posterior_uncertainty_in_Q=True,
        max_iter=max_iter or cfg["VB_MAX_ITER"], tol_objective=tol, tol_A_change=tol,
        tol_B_change=tol, tol_Q_change=tol, tol_alpha_change=tol,
        a0=cfg["a0"], b0=cfg["b0"], diagonal_prior_precision=cfg["diagonal_prior_precision"],
        posterior_jitter=cfg["posterior_jitter"], random_state=seed, **warm).fit(data["y"], data["u"])


def meta_for(cfg, network, split):
    return {"experiment_name": cfg["experiment"], "split": split, "true_network_id": network,
        "M_x": cfg["M_x"], "M_y": cfg["M_y"], "T": cfg["T"], "p": cfg["p"],
        "na": cfg["p"], "nb": cfg["nb"], "C_family": cfg["C_family"],
        "smoke_test": cfg["smoke_test"], "replicate_id": 0}


def bundle_path(cfg, network):
    return Path(cfg["results_directory"])/"artifacts"/f"network_{network}.pkl"


def network_work(cfg, digest, network, split, scopes, backend="numpy"):
    """No nested pools: independent base fits/local UQ run in network workers."""
    output = Path(cfg["results_directory"])
    checkpoint = output/"checkpoints"/f"network_{network}"
    final = bundle_path(cfg, network)
    cached = checkpoint_load(final, digest)
    if cached is not None:
        return str(final)
    meta = meta_for(cfg, network, split)
    base = checkpoint_load(checkpoint/"base.pkl", digest)
    if base is None:
        data, geometry = simulate_network(cfg, network)
        with measured("base_model_fit", **meta) as fit_time:
            model = fit_model(cfg, data, network+500)
        base = {"data": data, "model": model, "geometry": geometry, "runtime": [fit_time]}
        checkpoint_save(base, checkpoint/"base.pkl", digest)
    data, model = base["data"], base["model"]
    while not model.converged_ and model.n_iter_ < cfg["VB_MAX_ITER"]:
        completed = model.n_iter_
        boundary = min(completed + 50, cfg["VB_MAX_ITER"])
        print(f"36A continuing base fit net={network}: iteration {completed + 1} through {boundary} "
              f"(total cap {cfg['VB_MAX_ITER']})", flush=True)
        with measured("base_model_fit", **meta, continuation=True,
                      starting_iteration=completed, iteration_cap=boundary) as fit_time:
            continue_vb_ard_bq_fit(model, data["y"], data["u"], boundary)
        base["runtime"].append(fit_time)
        checkpoint_save(base, checkpoint/"base.pkl", digest)
        print(f"36A saved base fit net={network}: iteration {model.n_iter_}, "
              f"converged={model.converged_}", flush=True)
    if not model.converged_:
        raise RuntimeError(f"Base fit net={network} did not converge within {cfg['VB_MAX_ITER']} iterations; "
                           "base checkpoint preserved; no UQ run at an unconverged model")
    runtime = list(base["runtime"])
    inference = checkpoint_load(checkpoint/"bread.pkl", digest)
    if inference is None:
        with measured("score_construction", **meta, backend=backend) as score_time:
            moments = fisher_row_moments(model.smooth_result_, data["u"], model.A_mean_matrices_,
                                         model.B_matrices, model.Q, backend=backend)
        with measured("bread_construction_joint_FFBS_Louis", **meta) as bread_time:
            draws, sampling = joint_ffbs_cached(model.smooth_result_, model.F,
                                                cfg["N_FFBS_SAMPLES"], network+700)
            complete_scores = complete_row_scores(draws, data["u"], model.A_mean_matrices_,
                                                  model.B_matrices, model.Q)
            info, missing = local_louis_information(moments, complete_scores)
        with measured("Louis_covariance", **meta) as louis_time:
            Louis, louis_diagnostics = [], []
            for i, vb in enumerate(model.A_row_covariances_):
                cov, _, diag = stabilized_louis_covariance(np.linalg.solve(vb, np.eye(len(vb))),
                    missing[i, :cfg["p"]*cfg["M_x"], :cfg["p"]*cfg["M_x"]],
                    cfg["Louis_eta"], cfg["Louis_tau"])
                Louis.append(cov); louis_diagnostics.append({**meta, "target": i, **diag})
        inference = {"moments": moments, "information": info, "Louis": Louis,
                     "Louis_diagnostics": louis_diagnostics, "sampling": sampling,
                     "runtime": [score_time, bread_time, louis_time]}
        checkpoint_save(inference, checkpoint/"bread.pkl", digest)
    runtime.extend(inference["runtime"])
    p, m = cfg["p"], cfg["M_x"]
    point = np.asarray(model.A_mean_matrices_).copy()
    methods = {"M0-VB": {"covariance": covariance_groups(model.A_row_covariances_, p, m), "center": point},
               "M1-Louis": {"covariance": covariance_groups(inference["Louis"], p, m), "center": point}}
    bread_rows, score_rows, bandwidth_rows = [], [], []
    for scope in scopes:
        method_result = checkpoint_load(checkpoint/f"method_{scope}.pkl", digest)
        if method_result is None:
            with measured("all_edge_sandwich", **meta, scope=scope, backend=backend) as method_time:
                result, diagnostics, scores, timing = all_edge_sandwich(
                    inference["moments"]["scores"], inference["information"], model._pack_A(),
                    p, m, np.hstack(model.B_matrices).shape[1], scope,
                    cfg["HAC_bandwidths"], backend)
            method_time["HAC_seconds"] = timing["HAC_seconds"]
            method_result = {"result": result, "diagnostics": diagnostics, "scores": scores,
                             "runtime": method_time}
            checkpoint_save(method_result, checkpoint/f"method_{scope}.pkl", digest)
        runtime.append(method_result["runtime"])
        bread_rows.extend({**meta, **row} for row in method_result["diagnostics"])
        score_rows.extend({**meta, **row} for row in method_result["scores"])
        for L in cfg["HAC_bandwidths"]:
            covariance = np.empty((m, m, p, p)); center = np.empty_like(point)
            for i in range(m):
                for j in range(m):
                    edge = method_result["result"][i, j, L]
                    covariance[i, j] = edge["covariance"]; center[:, i, j] = edge["debiased_center"]
                    bandwidth_rows.append({**meta, "scope": scope, "HAC_bandwidth": L,
                        "target": i, "source": j, "covariance_trace": float(np.trace(edge["covariance"])),
                        **{k: edge[k] for k in ("raw_min_eigenvalue", "raw_negative_eigenvalues",
                            "eigenvalue_floor", "floored_eigenvalues", "stabilization_relative_norm")}})
            name = "M2-"+scope if L == cfg["primary_HAC_bandwidth"] else f"M2-{scope}-L{L}"
            methods[name] = {"covariance": covariance, "center": point}
            methods[name+"-db"] = {"covariance": covariance, "center": center}
    if not np.array_equal(point, np.asarray(model.A_mean_matrices_)):
        raise AssertionError("Inference altered the production A estimator")
    recovery = point_recovery(model, data, meta)
    with measured("spectral_GC_point_consistency", **meta) as spectral_time:
        omega = np.linspace(0, np.pi, 32 if cfg["smoke_test"] else 128)
        estimated = np.array([compute_pairwise_transfer_spectral_gc_diagonal_Q(point, model.Q, w) for w in omega])
        true = np.array([compute_pairwise_transfer_spectral_gc_diagonal_Q(data["A"], data["Q"], w) for w in omega])
        production_scores = np.trapezoid(estimated, omega, axis=0)
        true_scores = np.trapezoid(true, omega, axis=0)
        off = ~np.eye(m, dtype=bool)
        spectral = {**meta, "score_type": "transfer_spectral_gc_diagQ", "A_center": "A_VB",
            "relative_spectral_score_error": relative(production_scores[off], true_scores[off]),
            "spectral_score_correlation": correlation(production_scores[off], true_scores[off]),
            **ranking_metrics(data["mask"][off], production_scores[off]),
            "production_A_unchanged": np.array_equal(point, np.asarray(model.A_mean_matrices_))}
    runtime.append(spectral_time)
    manifest = {**meta, **base["geometry"], "lag_extension": cfg["lag_extension"],
        "number_true_active_directed_groups": int(data["mask"].sum()),
        "number_zero_groups": int(m*(m-1)-data["mask"].sum()),
        "rank_C": int(np.linalg.matrix_rank(data["C"])), "condition_number_C": float(np.linalg.cond(data["C"]))}
    for lag in range(p):
        values = data["A"][lag][data["mask"]]
        manifest.update({f"lag{lag+1}_active_mean": float(values.mean()),
            f"lag{lag+1}_active_sd": float(values.std()), f"lag{lag+1}_active_min": float(values.min()),
            f"lag{lag+1}_active_max": float(values.max()), f"lag{lag+1}_active_median_abs": float(np.median(abs(values)))})
    convergence = {**meta, "converged": bool(model.converged_), "n_iter": model.n_iter_,
        **{f"final_relative_{key}_change": float(getattr(model, key+"_change_history_")[-1])
           for key in ("A", "B", "Q", "alpha")},
        "final_relative_loglike_change": float(model.loglike_relative_change_history_[-1]),
        "spectral_radius_estimated_A": var_companion_spectral_radius(point),
        "number_stability_rescalings": int(sum(model.rescaling_history_))}
    bundle = {"meta": meta, "data": data, "model": model, "methods": methods,
        "manifest": manifest, "recovery": recovery, "spectral": spectral,
        "convergence": convergence, "runtime": runtime, "bread": bread_rows,
        "scores": score_rows, "bandwidth": bandwidth_rows, "inference": inference}
    checkpoint_save(bundle, final, digest)
    return str(final)


def completed_jobs(tasks, worker, workers, progress_label):
    """Bounded independent process tasks, no nested pools or BLAS oversubscription."""
    if not tasks:
        return
    if workers == 1:
        for k, task in enumerate(tasks, 1):
            yield worker(*task)
            print(f"36A {progress_label} {k}/{len(tasks)}", flush=True)
        return
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        futures = [pool.submit(worker, *task) for task in tasks]
        for k, future in enumerate(as_completed(futures), 1):
            yield future.result()
            print(f"36A {progress_label} {k}/{len(tasks)}", flush=True)


def bootstrap_fit_job(cfg, digest, network, replicate, y, warm_start, pilot=False):
    """Every bootstrap slot has one reproducible dataset; failed slots stay failed."""
    bundle = checkpoint_load(bundle_path(cfg, network), digest)
    data, baseline = bundle["data"], bundle["model"]
    bootstrap_data = {**data, "y": y, "Q": baseline.Q}
    path = Path(cfg["results_directory"])/"artifacts"/"bootstrap"/f"network_{network}"/f"replicate_{replicate}.pkl"
    cached = checkpoint_load(path, digest)
    if cached is not None and (not pilot or cached.get("pilot") is not None):
        return str(path)
    record = {**bundle["meta"], "replicate": replicate,
              "seed": network*1000+replicate+360000000, "warm_start_used": warm_start}
    models, timings, errors = {}, [], []
    initializations = ["cold", "warm"] if pilot else ["warm" if warm_start else "cold"]
    for initialization in initializations:
        with measured("bootstrap_refit_"+initialization, **record) as timing:
            try:
                model = fit_model(cfg, bootstrap_data, record["seed"]+500,
                                  baseline if initialization == "warm" else None)
                if not model.converged_ or not np.isfinite(np.asarray(model.A_mean_matrices_)).all():
                    raise RuntimeError(f"Nonconverged bootstrap {initialization} fit after {model.n_iter_} iterations")
                models[initialization] = model
            except Exception as error:
                errors.append(f"{initialization}: {type(error).__name__}: {error}")
        timings.append(timing)
    comparison = None
    if pilot:
        cold, warm = models.get("cold"), models.get("warm")
        comparison = {**record, "cold_converged": cold is not None, "warm_converged": warm is not None}
        for key, attr in (("A", "A_mean_matrices_"), ("B", "B_matrices"), ("Q", "Q")):
            comparison[key+"_relative_difference"] = relative(np.asarray(getattr(warm, attr)),
                np.asarray(getattr(cold, attr))) if cold is not None and warm is not None else np.nan
        comparison["loglike_relative_difference"] = abs(warm.smooth_result_["log_likelihood"]-cold.smooth_result_["log_likelihood"])/max(
            abs(cold.smooth_result_["log_likelihood"]), 1.) if cold is not None and warm is not None else np.nan
        comparison["warm_start_agreement_passed"] = bool(cold is not None and warm is not None and
            all(comparison[k+"_relative_difference"] <= cfg["warm_start_parameter_relative_tolerance"] for k in ("A", "B", "Q"))
            and comparison["loglike_relative_difference"] <= cfg["warm_start_loglike_relative_tolerance"])
    chosen = models.get("warm" if warm_start else "cold")
    retry_used = chosen is None
    if chosen is None:
        # Exactly one retry, original fitted A/B/Q/ARD initialization, same y*.
        with measured("bootstrap_refit_retry_original_fit", **record) as timing:
            try:
                rescued = fit_model(cfg, bootstrap_data, record["seed"]+500, baseline,
                                    cfg["BOOTSTRAP_RESCUE_MAX_ITER"])
                if rescued.converged_ and np.isfinite(np.asarray(rescued.A_mean_matrices_)).all():
                    chosen = rescued
                else:
                    errors.append("retry: nonconverged")
            except Exception as error:
                errors.append(f"retry: {type(error).__name__}: {error}")
        timings.append(timing)
    success = chosen is not None
    record.update(success=success, retry_used=retry_used, error="; ".join(errors),
        n_iter=chosen.n_iter_ if success else np.nan,
        final_initialization="original_fit_retry" if retry_used else initializations[0],
        **{f"final_relative_{key}_change": float(getattr(chosen, key+"_change_history_")[-1])
           if success else np.nan for key in ("A", "B", "Q", "alpha")},
        final_log_likelihood=chosen.smooth_result_["log_likelihood"] if success else np.nan,
        runtime_seconds=sum(r["wall_seconds"] for r in timings))
    result = {"record": record, "runtime": timings, "pilot": comparison,
        "A": np.asarray(chosen.A_mean_matrices_) if success else None,
        "B": np.asarray(chosen.B_matrices) if success else None,
        "Q": chosen.Q if success else None}
    checkpoint_save(result, path, digest)
    return str(path)


def bootstrap_network(cfg, digest, network, warm_start, pilot=False, simulation_backend="numpy"):
    bundle = checkpoint_load(bundle_path(cfg, network), digest)
    data, model, meta = bundle["data"], bundle["model"], bundle["meta"]
    output = Path(cfg["results_directory"])
    checkpoint = output/"artifacts"/"bootstrap"/f"network_{network}"/"summary.pkl"
    cached = checkpoint_load(checkpoint, digest)
    if cached is not None:
        return cached
    progress_path = output/"checkpoints"/f"bootstrap_progress_{network}.pkl"
    progress = checkpoint_load(progress_path, digest) or {"runtime": []}
    runtime = progress["runtime"]
    for batch in range(0, cfg["B_boot"], cfg["bootstrap_batch_size"]):
        ids = list(range(batch, min(batch+cfg["bootstrap_batch_size"], cfg["B_boot"])))
        pending = [r for r in ids if not (output/"artifacts"/"bootstrap"/f"network_{network}"/f"replicate_{r}.pkl").exists()]
        if not pending:
            continue
        seeds = [network*1000+r+360000000 for r in pending]
        with measured("bootstrap_simulation", **meta, backend=simulation_backend) as simulation_time:
            simulated = simulate_bootstrap_batch(model.A_mean_matrices_, model.B_matrices, model.Q,
                data["C"], data["R"], data["u"], seeds, simulation_backend)
        runtime.append(simulation_time)
        checkpoint_save({"runtime": runtime}, progress_path, digest)
        jobs = [(cfg, digest, network, r, simulated["y"][k], warm_start,
                 pilot and r < cfg["warm_start_pilot_replicates"]) for k, r in enumerate(pending)]
        # Replicate files are committed individually, exceeding the every-eight requirement.
        clock = time.perf_counter()
        for _ in completed_jobs(jobs, bootstrap_fit_job, cfg["bootstrap_workers"], f"bootstrap net={network}"):
            pass
        runtime.append({**meta, "operation": "bootstrap_parallel_refits", "wall_seconds": time.perf_counter()-clock,
                        "workers": min(cfg["bootstrap_workers"], len(jobs)), "cpu_seconds": np.nan,
                        "replicate_slots_in_segment": pending,
                        "peak_RAM_bytes": peak_ram_bytes(), "peak_RAM_scope": "parent_process_lifetime",
                        "peak_GPU_memory_bytes": 0})
        checkpoint_save({"runtime": runtime}, progress_path, digest)
    replicates = [checkpoint_load(output/"artifacts"/"bootstrap"/f"network_{network}"/f"replicate_{r}.pkl", digest)
                  for r in range(cfg["B_boot"])]
    measured_slots = {slot for row in runtime if row["operation"] == "bootstrap_parallel_refits"
                      for slot in row["replicate_slots_in_segment"]}
    unmeasured = set(range(cfg["B_boot"]))-measured_slots
    if unmeasured:
        # Completed replicate work survives interruption, even if the parent
        # was killed before committing an elapsed parallel-segment timer.
        # Keep its independently measured worker times and label the bound.
        lower_bound = sum(replicates[r]["record"]["runtime_seconds"] for r in unmeasured)/cfg["bootstrap_workers"]
        runtime.append({**meta, "operation": "bootstrap_refits_restart_wall_lower_bound",
            "wall_seconds": lower_bound, "cpu_seconds": np.nan, "workers": cfg["bootstrap_workers"],
            "runtime_label": "lower_bound_from_completed_worker_wall_times; parent_segment_lost_on_restart"})
    success = [r for r in replicates if r["record"]["success"]]
    usable = len(success) >= cfg["min_bootstrap_successes"]
    p, m = cfg["p"], cfg["M_x"]
    covariance = np.full((m, m, p, p), np.nan)
    low, high = np.full((p, m, m), np.nan), np.full((p, m, m), np.nan)
    stability, covariance_rows = [], []
    if usable:
        draws = np.asarray([r["A"] for r in success])
        low, high = np.quantile(draws, [.025, .975], axis=0)
        for i in range(m):
            for j in range(m):
                raw = np.cov(draws[:, :, i, j], rowvar=False, ddof=1)
                covariance[i, j], diag = numerical_psd(raw)
                covariance_rows.append({**meta, "target": i, "source": j, "n_successes": len(success),
                    "covariance_trace": float(np.trace(covariance[i, j])), **diag})
        # Nested subsets refer to original replicate slots, not replacements for failures.
        for count in cfg["bootstrap_nested_counts"]:
            subset = [r["A"] for r in replicates[:count] if r["record"]["success"]]
            if len(subset) < 2:
                stability.append({**meta, "replicate_slots": count, "successful_replicates": len(subset),
                                  "status": "insufficient_successes"}); continue
            traces, se = [], []
            for i, j in zip(*np.where(data["mask"])):
                cv = np.cov(np.asarray(subset)[:, :, i, j], rowvar=False, ddof=1)
                traces.append(np.trace(cv)); se.extend(np.sqrt(np.diag(cv)))
            stability.append({**meta, "replicate_slots": count, "successful_replicates": len(subset),
                "status": "success", "active_median_SE": float(np.median(se)),
                "active_mean_covariance_trace": float(np.mean(traces)),
                "active_mean_interval_width": float(3.92*np.mean(se))})
        final_stats = stability[-1]
        for row in stability:
            if row["status"] == "success":
                for key in ("active_median_SE", "active_mean_covariance_trace", "active_mean_interval_width"):
                    row[key+"_relative_to_full_bootstrap"] = row[key]/final_stats[key]
    runtime.extend(r for replicate in replicates for r in replicate["runtime"])
    result = {"covariance": covariance, "interval_bounds": (low, high), "replicates": replicates,
        "covariance_rows": covariance_rows, "stability": stability, "runtime": runtime,
        "manifest": {**meta, "attempted_replicate_slots": cfg["B_boot"], "successful_refits": len(success),
            "minimum_required_successes": cfg["min_bootstrap_successes"], "bootstrap_usable": usable,
            "success_fraction": len(success)/cfg["B_boot"], "warm_start_used": warm_start,
            "parallel_wall_time_completely_measured": not bool(unmeasured),
            "failed_replicates_not_replaced": True,
            "bootstrap_interpretation": "repeated_data_reference_for_fitted_estimator; not_exact_posterior"}}
    checkpoint_save(result, checkpoint, digest)
    return result


def lrvb_group_job(cfg, digest, network, target, source):
    output = Path(cfg["results_directory"])
    group_path = output/"artifacts"/"lrvb"/f"network_{network}"/f"group_{target}_{source}.pkl"
    cached = checkpoint_load(group_path, digest)
    if cached is not None:
        return str(group_path)
    bundle = checkpoint_load(bundle_path(cfg, network), digest)
    model, data, meta = bundle["model"], bundle["data"], bundle["meta"]
    indices = [global_index(target, lag, source, cfg["M_x"], cfg["p"]) for lag in range(cfg["p"])]
    columns, records, runtime = [], [], []
    for lag, index in enumerate(indices):
        path = group_path.parent/f"direction_{index}.pkl"
        saved = checkpoint_load(path, digest)
        if saved is None:
            with measured("selected_StageB_direction", **meta, target=target, source=source, lag=lag+1) as timing:
                rescue, error = False, ""
                try:
                    col, plus, minus = sensitivity_column(model, data["y"], data["u"], index,
                        cfg["LRVB_epsilon"], max_iter=cfg["LRVB_MAX_ITER"],
                        convergence_tol=cfg["LRVB_convergence_tolerance"], min_iter=cfg["LRVB_min_iter"])
                    if not (plus.converged and minus.converged):
                        rescue = True
                        col, plus, minus = sensitivity_column(model, data["y"], data["u"], index,
                            cfg["LRVB_epsilon"], max_iter=cfg["LRVB_RESCUE_MAX_ITER"],
                            convergence_tol=cfg["LRVB_convergence_tolerance"], min_iter=cfg["LRVB_min_iter"])
                    valid = plus.converged and minus.converged and np.isfinite(col).all()
                    record = {"plus_converged": plus.converged, "minus_converged": minus.converged,
                        "plus_n_iter": plus.n_iter, "minus_n_iter": minus.n_iter,
                        "plus_A_change": plus.final_relative_A_change, "minus_A_change": minus.final_relative_A_change,
                        "plus_B_change": plus.final_relative_B_change, "minus_B_change": minus.final_relative_B_change,
                        "plus_Q_change": plus.final_relative_Q_change, "minus_Q_change": minus.final_relative_Q_change,
                        "plus_loglike": plus.final_loglikelihood, "minus_loglike": minus.final_loglikelihood,
                        "raw_variance": float(col[index])}
                except Exception as exception:
                    col, valid, record = np.full(cfg["M_x"]**2*cfg["p"], np.nan), False, {}
                    error = f"{type(exception).__name__}: {exception}"
            saved = {"column": col, "runtime": timing, "record": {**meta, **record,
                "panel_label": cfg["LRVB_panel_label"], "target": target, "source": source,
                "lag": lag+1, "direction_index": index, "epsilon": cfg["LRVB_epsilon"],
                "rescue_used": rescue, "finite_difference_valid": bool(valid), "error": error}}
            checkpoint_save(saved, path, digest)
        columns.append(saved["column"]); records.append(saved["record"]); runtime.append(saved["runtime"])
    usable = all(r["finite_difference_valid"] for r in records)
    if usable:
        raw, covariance, projection = project_selected_covariance(np.column_stack(columns), indices)
    else:
        raw, covariance, projection = np.full((cfg["p"], cfg["p"]), np.nan), np.full((cfg["p"], cfg["p"]), np.nan), {
            "status": "unusable_nonconverged_perturbation; no_covariance_substitution"}
    result = {"target": target, "source": source, "covariance": covariance,
              "raw_covariance": raw, "projection": projection,
              "records": records, "runtime": runtime, "usable": usable}
    checkpoint_save(result, group_path, digest)
    return str(group_path)


def lrvb_network(cfg, digest, network):
    output = Path(cfg["results_directory"])
    final = output/"artifacts"/"lrvb"/f"network_{network}"/"panel.pkl"
    saved = checkpoint_load(final, digest)
    if saved is not None:
        return saved
    bundle = checkpoint_load(bundle_path(cfg, network), digest)
    truth = bundle["data"]["mask"]; m = cfg["M_x"]
    rng = np.random.default_rng(network+900)
    panel, manifest = [], []
    for active, count in ((True, cfg["LRVB_active_groups"]), (False, cfg["LRVB_zero_groups"])):
        candidates = [(i, j) for i in range(m) for j in range(m) if i != j and bool(truth[i, j]) == active]
        if len(candidates) < count:
            raise ValueError("Insufficient canonical-support groups for the specified oracle LRVB panel")
        for chosen in rng.choice(len(candidates), count, replace=False):
            i, j = candidates[chosen]; panel.append((i, j))
            manifest.append({**bundle["meta"], "panel_label": cfg["LRVB_panel_label"],
                "target": i, "source": j, "true_link": active, "selection_seed": network+900,
                "oracle_evaluation_only": True, "deployable_selection_strategy": False,
                "number_directions": cfg["p"]})
    covariance = np.full((m, m, cfg["p"], cfg["p"]), np.nan)
    tasks = [(cfg, digest, network, i, j) for i, j in panel]
    preexisting_group_count = sum((output/"artifacts"/"lrvb"/f"network_{network}"/f"group_{i}_{j}.pkl").exists()
                                 for i, j in panel)
    records, runtime, projection = [], [], []
    with measured("selected_LRVB_parallel_panel", **bundle["meta"]) as panel_time:
        for path in completed_jobs(tasks, lrvb_group_job, cfg["lrvb_workers"], f"LRVB net={network}"):
            group = checkpoint_load(path, digest)
            covariance[group["target"], group["source"]] = group["covariance"]
            records.extend(group["records"]); runtime.extend(group["runtime"])
            projection.append({**bundle["meta"], "target": group["target"], "source": group["source"], **group["projection"]})
    runtime.append(panel_time)
    direction_work = sum(row["wall_seconds"] for row in runtime if row["operation"] == "selected_StageB_direction")
    projection_basis = max(panel_time["wall_seconds"], direction_work/min(cfg["lrvb_workers"], len(panel)))
    panel_time.update(number_groups=len(panel), number_directions=len(panel)*cfg["p"],
        workers=cfg["lrvb_workers"], summed_direction_wall_seconds=direction_work,
        parallel_efficiency=direction_work/(min(cfg["lrvb_workers"], len(panel))*panel_time["wall_seconds"])
            if preexisting_group_count == 0 else np.nan,
        measured_panel_wall_covers_all_groups=preexisting_group_count == 0,
        projected_full_LRVB_seconds=projection_basis*m*(m-1)/len(panel),
        projection_label="projected_same_worker_budget; max_measured_segment_and_ideal_parallel_recorded_direction_work")
    result = {"covariance": covariance, "pairs": panel, "manifest": manifest,
              "records": records, "runtime": runtime, "projection": projection}
    checkpoint_save(result, final, digest)
    return result


def cuda_gate(cfg, digest, network):
    """Validate each optional operation before a measured >=1.5 speed gate."""
    output = Path(cfg["results_directory"])
    final = output/"artifacts"/"cuda_gate.pkl"
    cached = checkpoint_load(final, digest)
    if cached is not None:
        return cached
    decision = {"CUDA_available": False, "CUDA_equivalence_passed": False,
                "CUDA_used_for_production": False, "CUDA_score_HAC_speedup": np.nan,
                "CUDA_simulation_used": False, "CUDA_score_HAC_used": False,
                "requested": cfg["use_cuda_requested"]}
    equivalence, runtime = [], []
    try:
        import torch
        decision["CUDA_available"] = torch.cuda.is_available()
    except ImportError as error:
        decision["reason"] = "torch_import_unavailable: "+str(error)
    if not cfg["use_cuda_requested"] or not decision["CUDA_available"]:
        decision.setdefault("reason", "CUDA_not_requested" if not cfg["use_cuda_requested"] else "CUDA_device_unavailable")
        equivalence.append({"operation": "score_HAC_simulation", "status": "skipped", **decision})
        runtime.append({"operation": "score_HAC_simulation", "status": "skipped", **decision})
        result = {"decision": decision, "equivalence": equivalence, "runtime": runtime}
        checkpoint_save(result, final, digest); return result
    torch.use_deterministic_algorithms(True)
    decision.update(CUDA_device=torch.cuda.get_device_name(0), torch_version=torch.__version__)
    bundle = checkpoint_load(bundle_path(cfg, network), digest)
    model, data = bundle["model"], bundle["data"]
    with measured("GPU_transfer_setup") as setup:
        torch.empty(1, dtype=torch.float64, device="cuda"); torch.cuda.synchronize()
    setup["peak_GPU_memory_bytes"] = torch.cuda.max_memory_allocated()
    runtime.append(setup)
    score_values, edge_values, simulated, timings = {}, {}, {}, {}
    for backend in ("numpy", "cuda"):
        if backend == "cuda":
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        with measured("CPU_GPU_score_HAC", backend=backend, **bundle["meta"]) as row:
            score_values[backend] = fisher_row_moments(model.smooth_result_, data["u"],
                model.A_mean_matrices_, model.B_matrices, model.Q, backend=backend)
            edge_values[backend] = all_edge_sandwich(score_values[backend]["scores"],
                bundle["inference"]["information"], model._pack_A(), cfg["p"], cfg["M_x"],
                np.hstack(model.B_matrices).shape[1], "ABQ", (10,), backend)[0]
            if backend == "cuda":
                torch.cuda.synchronize()
        if backend == "cuda":
            row["peak_GPU_memory_bytes"] = torch.cuda.max_memory_allocated()
        timings[backend] = row["wall_seconds"]; runtime.append(row)
    a, b = score_values["cuda"], score_values["numpy"]
    score_error = relative(a["scores"], b["scores"])
    bread_error = relative(a["complete_information"], b["complete_information"])
    meat_error = relative(hac_meat(a["scores"], 10, "cuda"), hac_meat(b["scores"], 10))
    profile_error = max(relative(edge_values["cuda"][k]["effective_information"],
                                  edge_values["numpy"][k]["effective_information"]) for k in edge_values["numpy"])
    covariance_error = max(relative(edge_values["cuda"][k]["covariance"],
                                     edge_values["numpy"][k]["covariance"]) for k in edge_values["numpy"])
    passed = (score_error <= cfg["CUDA_score_relative_tolerance"] and bread_error <= 1e-8 and
              meat_error <= 1e-8 and profile_error <= cfg["CUDA_covariance_relative_tolerance"] and
              covariance_error <= cfg["CUDA_covariance_relative_tolerance"])
    for name, error in (("Fisher_scores", score_error), ("complete_information", bread_error),
                        ("H_eff", profile_error), ("HAC_meat", meat_error), ("sandwich_covariance", covariance_error)):
        equivalence.append({**bundle["meta"], "operation": name, "relative_error": error,
                            "CUDA_dtype": "float64", "equivalence_passed": passed})
    speedup = timings["numpy"]/timings["cuda"]
    decision.update(CUDA_equivalence_passed=passed, CUDA_score_HAC_speedup=speedup,
                    CUDA_score_HAC_used=passed and speedup >= cfg["CUDA_min_speedup"])
    sim_times = {}
    seeds = [network*1000+i+360000000 for i in range(min(cfg["bootstrap_batch_size"], cfg["B_boot"]))]
    for backend in ("numpy", "cuda"):
        with measured("CPU_GPU_bootstrap_simulation", backend=backend, **bundle["meta"]) as row:
            simulated[backend] = simulate_bootstrap_batch(model.A_mean_matrices_, model.B_matrices,
                model.Q, data["C"], data["R"], data["u"], seeds, backend)
            if backend == "cuda":
                torch.cuda.synchronize()
        if backend == "cuda":
            row["peak_GPU_memory_bytes"] = torch.cuda.max_memory_allocated()
        sim_times[backend] = row["wall_seconds"]; runtime.append(row)
    sim_errors = {key: relative(simulated["cuda"][key], simulated["numpy"][key]) for key in ("x", "y")}
    sim_passed = max(sim_errors.values()) <= 1e-8
    equivalence.append({**bundle["meta"], "operation": "bootstrap_simulated_moments_and_paths",
        "relative_error": max(sim_errors.values()), "equivalence_passed": sim_passed,
        "innovations_identical_across_backends": True})
    sim_speedup = sim_times["numpy"]/sim_times["cuda"]
    decision.update(CUDA_simulation_used=sim_passed and sim_speedup >= cfg["CUDA_min_speedup"],
                    CUDA_simulation_equivalence_passed=sim_passed, CUDA_simulation_speedup=sim_speedup)
    decision["CUDA_used_for_production"] = decision["CUDA_score_HAC_used"] or decision["CUDA_simulation_used"]
    decision["reason"] = "operation_equivalence_and_speed_gates_measured"
    result = {"decision": decision, "equivalence": equivalence, "runtime": runtime}
    checkpoint_save(result, final, digest)
    return result


def collect_tables(cfg, digest, networks, bootstrap_results, lrvb_results):
    tables = {name: [] for name in REQUIRED_CSV}
    tables.update(coefficient_details=[], group_details=[], covariance_group_comparison=[],
                  bootstrap_replicate_stability=[], bootstrap_warm_start_validation=[],
                  lrvb_direction_diagnostics=[], lrvb_projection_diagnostics=[], spectral_gc_consistency=[],
                  bandwidth_calibration=[], bandwidth_group_calibration=[])
    for network in networks:
        bundle = checkpoint_load(bundle_path(cfg, network), digest)
        data, model, meta, methods = bundle["data"], bundle["model"], bundle["meta"], dict(bundle["methods"])
        point = np.asarray(model.A_mean_matrices_)
        tables["network_manifest"].append(bundle["manifest"])
        tables["fit_summary"].append({**meta, "log_likelihood": model.smooth_result_["log_likelihood"],
                                     "fit_converged": model.converged_, "n_iter": model.n_iter_})
        tables["convergence_summary"].append(bundle["convergence"])
        for name, row in zip(("A_recovery_summary", "B_recovery_summary", "Q_recovery_summary", "latent_recovery_summary"),
                             bundle["recovery"]):
            tables[name].append(row)
        tables["edge_score_summary"].extend(bundle["scores"])
        tables["bread_conditioning_summary"].extend(bundle["bread"])
        tables["hac_bandwidth_sensitivity"].extend(bundle["bandwidth"])
        tables["runtime_summary"].extend(bundle["runtime"])
        tables["spectral_gc_consistency"].append(bundle["spectral"])
        bootstrap = bootstrap_results.get(network)
        if bootstrap is not None:
            methods["M3-bootstrap"] = {"covariance": bootstrap["covariance"], "center": point}
            methods["M3-bootstrap-percentile"] = {"covariance": bootstrap["covariance"], "center": point,
                                                   "interval_bounds": bootstrap["interval_bounds"]}
            tables["bootstrap_manifest"].append(bootstrap["manifest"])
            tables["bootstrap_covariance_summary"].extend(bootstrap["covariance_rows"])
            tables["bootstrap_replicate_stability"].extend(bootstrap["stability"])
            tables["runtime_summary"].extend(bootstrap["runtime"])
            for replicate in bootstrap["replicates"]:
                tables["bootstrap_refit_summary"].append(replicate["record"])
                if replicate["pilot"] is not None:
                    tables["bootstrap_warm_start_validation"].append(replicate["pilot"])
        lrvb = lrvb_results.get(network)
        if lrvb is not None:
            methods["M4-selected-LRVB"] = {"covariance": lrvb["covariance"], "center": point,
                                           "evaluated_pairs": lrvb["pairs"]}
            tables["lrvb_reference_panel"].extend(lrvb["manifest"])
            tables["lrvb_direction_diagnostics"].extend(lrvb["records"])
            tables["lrvb_projection_diagnostics"].extend(lrvb["projection"])
            tables["runtime_summary"].extend(lrvb["runtime"])
        for method, value in methods.items():
            evaluated = evaluate_method(data, point, value["covariance"], value["center"], method, meta,
                                         value.get("interval_bounds"), value.get("evaluated_pairs"))
            diagnostic_bandwidth = "-L" in method and method.startswith("M2")
            if diagnostic_bandwidth:
                tables["bandwidth_calibration"].extend(evaluated["coefficient_calibration"])
                tables["bandwidth_group_calibration"].extend(evaluated["group_calibration"])
                continue
            tables["sandwich_calibration_summary"].extend(evaluated["coefficient_calibration"])
            tables["sandwich_group_calibration"].extend(evaluated["group_calibration"])
            tables["edge_detection_summary"].extend(evaluated["edge_detection"])
            tables["coefficient_details"].extend(evaluated["coefficient_details"])
            tables["group_details"].extend(evaluated["group_details"])
            if method.endswith("-db"):
                tables["debiased_center_summary"].extend(evaluated["coefficient_calibration"])
            if method.startswith("M3"):
                tables["bootstrap_calibration_summary"].extend(evaluated["coefficient_calibration"])
            # Compare a covariance once, not again for its identical db variant.
            if method.endswith("-db") or method.endswith("percentile"):
                continue
            references = []
            if bootstrap is not None:
                references.append(("bootstrap", bootstrap["covariance"], None))
            if lrvb is not None:
                references.append(("selected_LRVB_oracle_panel", lrvb["covariance"], lrvb["pairs"]))
            for name, covariance, pairs in references:
                if method == "M4-selected-LRVB" and name == "bootstrap":
                    pairs = lrvb["pairs"]
                group_comparison, comparison = compare_covariances(value["covariance"], covariance,
                    methods["M0-VB"]["covariance"], method, name, meta, pairs)
                tables["covariance_group_comparison"].extend(group_comparison)
                tables["covariance_method_comparison"].append(comparison)
                if name.startswith("selected_LRVB"):
                    tables["lrvb_covariance_comparison"].append(comparison)
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}


def write_tables(output, tables):
    for name, frame in tables.items():
        atomic_csv(frame, output/(name+".csv"))


def confirmation_gate(cfg, tables, selected, development_gate):
    calibration, groups, detection = [tables[name] for name in (
        "sandwich_calibration_summary", "sandwich_group_calibration", "edge_detection_summary")]
    expected = cfg["confirmation_network_ids"]
    metrics = {name: method_network_metrics(calibration, groups, detection, "confirmation", name).reindex(expected)
               for name in ("M1-Louis", "M2-"+selected, "M2-"+selected+"-db", "M3-bootstrap")}
    louis, sandwich = metrics["M1-Louis"], metrics["M2-"+selected]
    paired = []
    for label, baseline, candidate in (
        ("active_coverage", louis.active_coverage, sandwich.active_coverage),
        ("active_zSD_calibration", -abs(louis.active_zSD-1), -abs(sandwich.active_zSD-1)),
        ("active_group_coverage", louis.active_group_coverage, sandwich.active_group_coverage),
        ("active_Mahalanobis_calibration", -abs(louis.active_D2-cfg["p"]), -abs(sandwich.active_D2-cfg["p"]))):
        row = paired_network_bootstrap(candidate, baseline, label, cfg["network_bootstrap_resamples"])
        row.update(covariance_estimator="M2-"+selected, reference="M1-Louis", split="confirmation")
        row["material_improvement"] = bool(row["mean_CI95_lower"] > 0)
        paired.append(row)
    # Report the same network-paired comparisons for the inferential db centers
    # and the independent bootstrap without changing the predeclared main gate.
    for name in ("M2-"+selected+"-db", "M3-bootstrap"):
        candidate = metrics[name]
        for key in ("active_coverage", "active_zSD", "zero_FPR", "active_group_coverage", "active_D2"):
            row = paired_network_bootstrap(candidate[key], louis[key], key, cfg["network_bootstrap_resamples"])
            row.update(covariance_estimator=name, reference="M1-Louis", split="confirmation")
            paired.append(row)
    comparison = tables["covariance_method_comparison"]
    agreement = comparison.loc[(comparison.split == "confirmation")&
        (comparison.covariance_estimator == "M2-"+selected)&(comparison.reference == "bootstrap")].set_index("true_network_id").reindex(expected)
    rho = correlation(agreement.network_mean_SE_method, agreement.network_mean_SE_reference, rank=True)
    ratio = float(agreement.variance_ratio_median.median())
    bootstrap_valid = tables["bootstrap_manifest"].loc[tables["bootstrap_manifest"].split == "confirmation"].set_index("true_network_id").reindex(expected)
    runtime = tables["runtime_summary"]
    projected = runtime.loc[runtime.operation == "selected_LRVB_parallel_panel", "projected_full_LRVB_seconds"].mean()
    all_edge_times = []
    for network in expected:
        rows = runtime.loc[runtime.true_network_id == network]
        total = rows.loc[rows.operation.isin(["score_construction", "bread_construction_joint_FFBS_Louis"]), "wall_seconds"].sum()
        total += rows.loc[(rows.operation == "all_edge_sandwich")&(rows.scope == selected), "wall_seconds"].sum()
        all_edge_times.append(total)
    mean_time = float(np.mean(all_edge_times))
    speedup = float(projected/mean_time)
    bread = tables["bread_conditioning_summary"]
    bread = bread.loc[(bread.split == "confirmation")&(bread.scope == selected)]
    stable = bool(len(bread) and (bread.row_numerical_rank == bread.row_dimension).all()
                  and not bread.row_solve_status.str.startswith("failed").any()
                  and sandwich.finite_covariance_fraction.eq(1).all())
    base_convergence = tables["convergence_summary"].loc[tables["convergence_summary"].split == "confirmation"]
    base_valid = bool(len(base_convergence) == len(expected) and base_convergence.converged.all())
    calibration_gate = bool(sum(r["material_improvement"] for r in paired[:4]) >= 2
                            and metrics["M2-"+selected+"-db"].zero_FPR.mean() <= .10)
    agreement_gate = bool(bootstrap_valid.bootstrap_usable.eq(True).all() and
                          (rho >= .75 or .67 <= ratio <= 1.5))
    speed_gate = bool(speedup >= 5)
    passed = bool(development_gate and calibration_gate and agreement_gate and speed_gate
                  and stable and base_valid and not cfg["smoke_test"])
    records = [{"selected_scope": selected, "primary_HAC_bandwidth": cfg["primary_HAC_bandwidth"],
        "development_gate_passed": development_gate, "calibration_gate_passed": calibration_gate,
        "bootstrap_agreement_gate_passed": agreement_gate, "runtime_gate_passed": speed_gate,
        "bread_stability_gate_passed": stable, "base_fit_convergence_gate_passed": base_valid,
        "confirmation_gate_passed": passed, "smoke_test": cfg["smoke_test"],
        "number_materially_improved_metrics": sum(r["material_improvement"] for r in paired[:4]),
        "sandwich_bootstrap_SE_spearman": rho, "sandwich_bootstrap_variance_ratio_median": ratio,
        "sandwich_bootstrap_within_network_SE_spearman_mean": float(agreement.SE_spearman.mean()),
        "all_edge_sandwich_runtime_seconds": mean_time, "projected_full_LRVB_runtime_seconds": projected,
        "projected_LRVB_over_sandwich_speedup": speedup}]
    return records, paired, metrics


def final_decision(cfg, tables, selection, dev_gate, confirmation, metrics, cuda, warm_validated):
    row = {**confirmation[0], "p": cfg["p"], "n_development_networks": len(cfg["development_network_ids"]),
        "n_confirmation_networks": len(cfg["confirmation_network_ids"]), "score_validation_passed": True,
        "selected_sandwich_scope": selection, **cuda["decision"],
        "warm_start_bootstrap_validated": warm_validated,
        "bootstrap_success_fraction": float(tables["bootstrap_manifest"].success_fraction.mean()),
        "realistic_leadfield_available": cfg["realistic_leadfield_available"],
        "realistic_leadfield_unavailable": not cfg["realistic_leadfield_available"],
        "scalability_smoke_completed": False}
    for label, name in (("Louis", "M1-Louis"), ("sandwich", "M2-"+selection),
                        ("sandwich_db", "M2-"+selection+"-db"), ("bootstrap", "M3-bootstrap")):
        for key in ("active_coverage", "active_zSD", "zero_FPR", "active_group_coverage"):
            row[label+"_"+key] = float(metrics[name][key].mean())
    comp = tables["lrvb_covariance_comparison"]
    comp = comp.loc[comp.covariance_estimator == "M2-"+selection] if len(comp) else pd.DataFrame()
    row["sandwich_LRVB_SE_spearman"] = float(comp.SE_spearman.mean()) if len(comp) else np.nan
    row["sandwich_LRVB_variance_ratio_median"] = float(comp.variance_ratio_median.median()) if len(comp) else np.nan
    runtime = tables["runtime_summary"]
    def mean_runtime(operation):
        return float(runtime.loc[runtime.operation == operation, "wall_seconds"].mean())
    # End-to-end parallel wall times, not sum of overlapping worker wall times.
    boot_wall = runtime.loc[runtime.operation.isin(["bootstrap_simulation", "bootstrap_parallel_refits", "bootstrap_refits_restart_wall_lower_bound"])]
    row["bootstrap_runtime_seconds"] = float(boot_wall.groupby("true_network_id").wall_seconds.sum().mean())
    row["bootstrap_parallel_wall_time_completely_measured"] = bool(tables["bootstrap_manifest"].parallel_wall_time_completely_measured.all())
    row["selected_LRVB_runtime_seconds"] = mean_runtime("selected_LRVB_parallel_panel")
    bootstrap_good = (row["base_fit_convergence_gate_passed"] and row["bootstrap_active_coverage"] >= .85 and .75 <= row["bootstrap_active_zSD"] <= 1.5
                      and row["bootstrap_zero_FPR"] <= .10 and
                      tables["bootstrap_manifest"].bootstrap_usable.all() and not cfg["smoke_test"])
    sandwich_good = row["confirmation_gate_passed"]
    row.update(scalable_UQ_candidate_identified=bool(sandwich_good or bootstrap_good),
        sandwich_preferred=bool(sandwich_good), bootstrap_preferred=bool(bootstrap_good and not sandwich_good),
        selected_LRVB_remains_required=bool(not (sandwich_good or bootstrap_good)),
        A_only_nuisance_sufficient=bool(selection == "A" and sandwich_good),
        ready_for_Mx80_My100_scaleup=bool(sandwich_good),
        B_nuisance_material=False, Q_nuisance_material=False)
    # Nuisance claims also use paired network differences rather than pooled coefficients.
    development = tables["development_method_selection"]
    for scope, field in (("AB", "B_nuisance_material"), ("ABQ", "Q_nuisance_material")):
        f = development.loc[development.scope == scope]
        if len(f) and "nuisance_increment_loss_CI95_upper" in f:
            row[field] = bool(f.nuisance_increment_loss_CI95_upper.iloc[0] < 0 and not cfg["smoke_test"])
    if cfg["smoke_test"]:
        next_experiment = "Run untouched full 36A; smoke results do not support scientific method decisions."
    elif sandwich_good:
        next_experiment = "36B: validate realistic lead-field geometry, then scaled p>=5 orthogonal UQ."
    elif bootstrap_good:
        next_experiment = "36B: optimize validated state-space parametric bootstrap and refit parallelism."
    else:
        next_experiment = "36B: investigate coupled-estimation UQ/structured VI with empirical coverage; retain selected LRVB audits."
    row["recommended_next_experiment"] = next_experiment
    row["wild_bootstrap_status"] = cfg["wild_bootstrap_status"]
    row["statistical_replicate"] = "base_network"
    return [row]


def plots(cfg, tables, output, selected):
    """Separate matplotlib artifacts, including explicit unavailable panels."""
    directory = output/"plots"
    c, g, detail = [tables[k] for k in ("sandwich_calibration_summary", "sandwich_group_calibration", "coefficient_details")]
    primary = c.loc[c.split == "confirmation"]
    active = primary.loc[primary.coefficient_type == "offdiag_nonzero"]
    zero = primary.loc[primary.coefficient_type == "offdiag_zero"]
    gg = g.loc[(g.split == "confirmation")&(g.edge_group_type == "true_edge_group")]
    def save(name, draw):
        fig, ax = plt.subplots(figsize=(8, 4.6))
        draw(ax); fig.tight_layout(); fig.savefig(directory/(name+".png"), dpi=160); plt.close(fig)
    def unavailable(ax, reason):
        ax.text(.5, .5, reason, ha="center", va="center", transform=ax.transAxes, wrap=True)
        ax.set_axis_off()
    def bars(frame, field, title, reference=None):
        def draw(ax):
            values = frame.groupby("covariance_estimator", sort=False)[field].mean()
            if values.empty or not np.isfinite(values).any():
                unavailable(ax, title+"\nNo usable covariance results"); return
            ax.bar(values.index, values); ax.set_ylabel(field); ax.set_title(title)
            ax.tick_params(axis="x", labelrotation=30)
            if reference is not None:
                ax.axhline(reference, color="black", linestyle="--", linewidth=1)
        return draw
    save("01_active_coverage", bars(active, "coverage_95", "Active coefficient coverage (network means)", .95))
    save("02_zero_coverage", bars(zero, "coverage_95", "Zero coefficient coverage", .95))
    detection = tables["edge_detection_summary"]
    save("02_zero_group_FPR", bars(detection.loc[detection.split == "confirmation"], "fpr", "Zero-edge group FPR", .05))
    for name, field, title, reference in (
        ("03_active_zSD", "SD_z", "Active standardized error SD", 1),
        ("04_robust_z_scale", "robust_z_scale", "Active robust z scale", 1),
        ("05_active_interval_width", "mean_interval_width", "Active interval width", None)):
        save(name, bars(active, field, title, reference))
    save("06_group_coverage", bars(gg, "group_coverage_95", "Active group ellipsoid coverage", .95))
    save("07_group_D2", bars(gg, "mean_mahalanobis_D2", "Active group Mahalanobis calibration", cfg["p"]))
    def se_scatter(reference, candidate, split=None, panel=False):
        def draw(ax):
            frame = detail.loc[detail.coefficient_type != "diagonal"]
            if split:
                frame = frame.loc[frame.split == split]
            keys = ["true_network_id", "target", "source", "lag"]
            a = frame.loc[frame.covariance_estimator == reference, keys+["posterior_sd"]]
            b = frame.loc[frame.covariance_estimator == candidate, keys+["posterior_sd"]]
            joined = a.merge(b, on=keys, suffixes=("_reference", "_candidate"))
            valid = joined.dropna()
            if not len(valid):
                unavailable(ax, f"{candidate} vs {reference}\nNo usable reference covariance"); return
            ax.scatter(valid.posterior_sd_reference, valid.posterior_sd_candidate, s=7, alpha=.35)
            limit = max(valid.posterior_sd_reference.max(), valid.posterior_sd_candidate.max())
            ax.plot([0, limit], [0, limit], "k--", linewidth=1)
            ax.set_xlabel(reference+" SE"); ax.set_ylabel(candidate+" SE")
            ax.set_title("Oracle evaluation panel" if panel else "Coefficient SE comparison")
        return draw
    save("08_Louis_vs_sandwich_SE", se_scatter("M1-Louis", "M2-"+selected, "confirmation"))
    save("09_bootstrap_vs_sandwich_SE", se_scatter("M3-bootstrap", "M2-"+selected, "confirmation"))
    save("10_LRVB_vs_sandwich_SE", se_scatter("M4-selected-LRVB", "M2-"+selected, "development", True))
    comparison = tables["covariance_group_comparison"]
    if len(comparison):
        save("11_covariance_trace_ratios", bars(comparison.loc[comparison.reference == "bootstrap"], "trace_ratio", "Trace ratios vs empirical bootstrap", 1))
    else:
        save("11_covariance_trace_ratios", lambda ax: unavailable(ax, "No usable bootstrap/reference covariances"))
    def hac_plot(ax):
        frame = tables["hac_bandwidth_sensitivity"]
        for scope, f in frame.loc[frame.split == "development"].groupby("scope"):
            values = f.groupby("HAC_bandwidth").covariance_trace.median()
            ax.plot(values.index, values, marker="o", label=scope)
        ax.set_xlabel("Bartlett bandwidth L"); ax.set_ylabel("Median covariance trace"); ax.legend()
        ax.set_title("Development-only HAC sensitivity (L=10 fixed)")
    save("12_HAC_bandwidth_sensitivity", hac_plot)
    dev = c.loc[(c.split == "development")&(c.coefficient_type == "offdiag_nonzero")&
                c.covariance_estimator.isin(["M2-A", "M2-AB", "M2-ABQ"])]
    save("13_nuisance_scope_calibration", bars(dev, "coverage_95", "Development nuisance-scope coverage", .95))
    save("14_VB_vs_debiased_center", bars(active.loc[active.covariance_estimator.str.startswith("M2")], "coverage_95", "A_VB vs inference-only debiased centers", .95))
    def error_scatter(ax):
        f = detail.loc[(detail.split == "confirmation")&(detail.coefficient_type == "offdiag_nonzero")&
                       (detail.covariance_estimator == "M2-"+selected)]
        ax.scatter(f.posterior_sd, f.absolute_error, s=7, alpha=.4)
        ax.set_xlabel("Estimated sandwich SE"); ax.set_ylabel("|A_VB - truth|")
        ax.set_title("Active coefficient errors vs uncertainty")
    save("15_error_vs_SE", error_scatter)
    def fpr_tpr(ax):
        for method, f in detection.loc[detection.split == "confirmation"].groupby("covariance_estimator"):
            ax.scatter(f.fpr.mean(), f.tpr.mean(), label=method)
        ax.axvline(.05, color="black", linestyle="--"); ax.set_xlabel("Group FPR"); ax.set_ylabel("Group TPR"); ax.legend(fontsize=7)
    save("16_FPR_vs_TPR", fpr_tpr)
    def stability(ax):
        frame = tables["bootstrap_replicate_stability"]
        if not len(frame) or "active_median_SE_relative_to_full_bootstrap" not in frame:
            unavailable(ax, "Bootstrap replicate stability unavailable: too few successful refits"); return
        for network, f in frame.groupby("true_network_id"):
            ax.plot(f.replicate_slots, f.active_median_SE_relative_to_full_bootstrap, marker="o", label=str(network))
        ax.axhline(1, color="black", linestyle="--"); ax.set_xlabel("Nested bootstrap replicate slots")
        ax.set_ylabel("Active median SE / full-bootstrap SE"); ax.legend(fontsize=6)
    save("17_bootstrap_covariance_convergence", stability)
    runtime = tables["runtime_summary"]
    def runtime_plot(ax):
        operations = ["base_model_fit", "Louis_covariance", "bread_construction_joint_FFBS_Louis", "all_edge_sandwich",
                      "bootstrap_parallel_refits", "selected_LRVB_parallel_panel"]
        values = runtime.loc[runtime.operation.isin(operations)].groupby("operation").wall_seconds.mean()
        ax.bar(values.index, values); ax.set_yscale("log"); ax.tick_params(axis="x", labelrotation=30)
        ax.set_ylabel("Measured wall seconds (mean per work unit)")
    save("18_runtime_by_method", runtime_plot)
    def projected(ax):
        row = tables["confirmation_summary"].iloc[0]
        ax.bar(["All-edge sandwich\nmeasured", "Full-network LRVB\nprojected same workers"],
               [row.all_edge_sandwich_runtime_seconds, row.projected_full_LRVB_runtime_seconds])
        ax.set_yscale("log"); ax.set_ylabel("Wall seconds")
    save("19_projected_LRVB_cost", projected)
    gpu = tables["cpu_gpu_runtime"]
    def gpu_runtime(ax):
        if "backend" not in gpu or "wall_seconds" not in gpu:
            unavailable(ax, "CUDA benchmark unavailable; see cpu_gpu_runtime.csv"); return
        f = gpu.loc[gpu.operation == "CPU_GPU_score_HAC"].set_index("backend")
        ax.bar(f.index, f.wall_seconds); ax.set_ylabel("Wall seconds including transfers")
    save("20_CPU_vs_CUDA_runtime", gpu_runtime)
    def speed_plot(ax):
        if "backend" not in gpu:
            unavailable(ax, "CUDA speedup unavailable; no unvalidated GPU calculation used"); return
        f = gpu.loc[gpu.operation == "CPU_GPU_score_HAC"]
        if len(f) < 2:
            unavailable(ax, "CUDA score/HAC benchmark unavailable"); return
        speed = f.loc[f.backend == "numpy", "wall_seconds"].iloc[0]/f.loc[f.backend == "cuda", "wall_seconds"].iloc[0]
        ax.scatter([cfg["M_x"]*cfg["p"]], [speed]); ax.axhline(1.5, color="black", linestyle="--")
        ax.set_xlabel("Row A dimension (only measured problem sizes)"); ax.set_ylabel("CPU/CUDA speedup")
    save("21_GPU_speedup_vs_problem_size", speed_plot)


def write_report(cfg, tables, output):
    row = tables["decision_summary"].iloc[0]
    lines = ["# Experiment 36A execution report", "",
        f"Score validation max relative error: {tables['score_validation'].relative_gradient_error.max():.6g}; stable adjacent epsilons required in [1e-3,3e-4,1e-4,3e-5].",
        f"Known-state HC0 relative error: {tables['direct_regression_unit_test'].robust_covariance_relative_error.iloc[0]:.6g}; inverse Fisher difference: {tables['direct_regression_unit_test'].inverse_Fisher_relative_error.iloc[0]:.6g}.", "",
        "This is a reduced pipeline smoke test; it cannot establish calibration or scale-up readiness." if cfg["smoke_test"]
        else "The base network is the independent statistical replicate; confirmation scope was frozen using development only.", "",
        f"Model: Mx={cfg['M_x']}, My={cfg['M_y']}, T={cfg['T']}, p=5, nb=3; Gaussian isotropic known C, fixed true R.",
        f"Canonical directed support density: 0.05; lag extension: {cfg['lag_extension']}; companion radius upper bound 0.82.",
        "A remains the hybrid group-ARD VB estimate; B is free, Q diagonal shrinkage rho=0.25 with damping 0.5 and A posterior uncertainty.",
        "", "Fisher scores use E[z e]/Q, phi E[e]/Q and 0.5(E[e²]/Q-1), with exact RTS means/covariances/cross moments.",
        "The first observation includes B and log-Q scores for the canonical 10I+Q initial covariance; A has no initial score.",
        "Bread is local-row, likelihood-only Louis information with joint FFBS missing-information covariance across time.",
        "Raw bread eigenvalues/rank/conditioning and failed solves are reported. Bread is not eigenvalue-regularized; only covariance roundoff floors are applied and recorded.",
        "All A/AB/ABQ scopes reuse one base fit. Schur-complement inference uses local row solves; scores/information/HAC use SUM scaling.",
        "Debiased coefficients are inference-only. The spectral GC/ranking pipeline uses A_VB.", "",
        f"Selected development scope: {row.selected_sandwich_scope}; primary Bartlett HAC bandwidth: 10; diagnostics: 0, 5, 20.",
        f"Development gate: {row.development_gate_passed}; confirmation gate: {row.confirmation_gate_passed}.", "",
        "| Method | Active coverage | Active SD(z) | Zero-group FPR | Active group coverage |",
        "|---|---:|---:|---:|---:|"]
    for label in ("Louis", "sandwich", "sandwich_db", "bootstrap"):
        values = [row.get(label+"_"+key, np.nan) for key in ("active_coverage", "active_zSD", "zero_FPR", "active_group_coverage")]
        lines.append("| "+label+" | "+" | ".join(f"{v:.6g}" for v in values)+" |")
    lines.extend(["", f"Sandwich/bootstrap SE Spearman across confirmation-network mean SEs: {row.sandwich_bootstrap_SE_spearman:.6g}; median variance ratio: {row.sandwich_bootstrap_variance_ratio_median:.6g}.",
        f"Sandwich/selected-LRVB SE Spearman (oracle development panel): {row.sandwich_LRVB_SE_spearman:.6g}.",
        "Selected LRVB is diagnostic, not ground truth. Nonconverged perturbations are unusable; their covariance is not substituted.",
        "The bootstrap is an independent repeated-data reference for the fitted estimator, not an exact posterior covariance.",
        f"Bootstrap success fraction: {row.bootstrap_success_fraction:.6g}; warm-start validation: {row.warm_start_bootstrap_validated}.",
        "Nested bootstrap covariance/SE/interval-width stability is saved in bootstrap_replicate_stability.csv.", "",
        f"Measured all-edge sandwich wall time: {row.all_edge_sandwich_runtime_seconds:.6g}s (score + FFBS bread + chosen scope including bandwidth diagnostics).",
        f"Measured bootstrap wall time per network: {row.bootstrap_runtime_seconds:.6g}s; selected LRVB panel: {row.selected_LRVB_runtime_seconds:.6g}s.",
        f"Projected full-network LRVB cost with the same worker budget: {row.projected_full_LRVB_runtime_seconds:.6g}s; projected speedup: {row.projected_LRVB_over_sandwich_speedup:.6g}.",
        "The LRVB projection is not a measured full-network run. Worker CPU time, elapsed parallel time and process-lifetime peak RAM are saved separately.",
        f"CUDA available: {row.CUDA_available}; equivalence passed: {row.CUDA_equivalence_passed}; production CUDA: {row.CUDA_used_for_production}.",
        f"Measured CUDA score/HAC speedup: {row.CUDA_score_HAC_speedup:.6g}; only validated float64 operations meeting the speed gate are eligible.",
        "", f"A-only nuisance sufficient: {row.A_only_nuisance_sufficient}; B material: {row.B_nuisance_material}; Q material: {row.Q_nuisance_material}.",
        f"Sandwich preferred: {row.sandwich_preferred}; bootstrap preferred: {row.bootstrap_preferred}; selected LRVB remains required: {row.selected_LRVB_remains_required}.",
        "No validated realistic lead-field matrix exists in this repository. The large-scale realistic-C smoke stage was skipped.",
        f"Ready for scale-up: {row.ready_for_Mx80_My100_scaleup}; scalability smoke completed: {row.scalability_smoke_completed}.",
        "", "Recommended next experiment: "+row.recommended_next_experiment, ""])
    temporary = output/"execution_report.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf8")
    os.replace(temporary, output/"execution_report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--lag-extension", choices=["repeat_lag2_range", "geometric_half"])
    parser.add_argument("--output-label", help="Smoke subdirectory under the required 36A root")
    parser.add_argument("--extend-iteration-budget", action="store_true",
        help="Archive/migrate the unfinished original 300-iteration production fit to the 600-iteration budget")
    parser.add_argument("--revised-inspect-only", action="store_true",
        help="Inventory preserved work and save the revised plan without launching fits")
    args = parser.parse_args()
    if args.output_label and (not args.smoke or Path(args.output_label).name != args.output_label):
        parser.error("--output-label must be a simple smoke subdirectory name")
    # Production 36A now follows the staged screening plan. Never resume the
    # superseded 768-bootstrap/180-LRVB workflow from the normal command.
    if not args.smoke and not args.validate_only:
        from src.stats.edge_uq_staged_workflow import run_revised
        run_revised(OUTPUT_ROOT, inspect_only=args.revised_inspect_only)
        return
    cfg = configuration(args)
    if cfg["lag_extension"] is None and not args.validate_only:
        parser.error("The canonical generator defines two lags; explicitly choose --lag-extension before the full p=5 study.")
    if args.extend_iteration_budget and prepare_budget_extension(cfg):
        print("36A budget extended 300 -> 600; original configuration/checkpoints archived; "
              "saved fit will continue at iteration 301", flush=True)
    output, digest = initialize_directory(cfg)
    if (output/"_COMPLETED.json").exists():
        remove_restart_checkpoints(output)
        print(f"36A already completed with matching numerical configuration: {output}", flush=True); return
    validation_path = output/"checkpoints"/"validation.pkl"
    validated = checkpoint_load(validation_path, digest)
    if validated is None:
        score_rows, score_passed = validate_fisher_scores()
        regression_rows, regression_passed = direct_regression_validation()
        validated = {"score_rows": score_rows, "score_passed": score_passed,
                     "regression_rows": regression_rows, "regression_passed": regression_passed}
        checkpoint_save(validated, validation_path, digest)
    atomic_csv(validated["score_rows"], output/"score_validation.csv")
    atomic_csv(validated["regression_rows"], output/"direct_regression_unit_test.csv")
    if not validated["score_passed"] or not validated["regression_passed"]:
        raise RuntimeError("Mandatory score/regression validation failed; no latent UQ method used")
    print("36A Fisher score and known-state regression validation passed", flush=True)
    if args.validate_only:
        atomic_json({"validation_passed": True, "full_experiment_completed": False}, output/"_VALIDATED.json")
        return
    if cfg["lag_extension"] is None:
        raise ValueError("The historical generator defines two lags. Explicitly choose --lag-extension before a full p=5 simulation.")
    development = cfg["development_network_ids"]
    # Representative CPU result comes first; CUDA requires this numerical reference.
    network_work(cfg, digest, development[0], "development", ["A", "AB", "ABQ"])
    try:
        cuda = cuda_gate(cfg, digest, development[0])
    except (RuntimeError, ValueError, OSError, np.linalg.LinAlgError) as error:
        # Optional GPU failures never authorize unvalidated scientific results.
        # Retain the full failure evidence, then continue the validated CPU path.
        decision = {"CUDA_available": None, "CUDA_equivalence_passed": False,
            "CUDA_used_for_production": False, "CUDA_score_HAC_used": False,
            "CUDA_simulation_used": False, "CUDA_score_HAC_speedup": np.nan,
            "reason": f"CUDA_validation_exception: {type(error).__name__}: {error}"}
        failure = {"operation": "CUDA_validation", "status": "failed_CPU_retained",
                   "traceback": traceback.format_exc(), **decision}
        cuda = {"decision": decision, "equivalence": [failure], "runtime": [failure]}
        checkpoint_save(cuda, output/"artifacts"/"cuda_gate.pkl", digest)
        print("36A optional CUDA validation failed; evidence saved; CPU retained", flush=True)
    backend = "cuda" if cuda["decision"]["CUDA_score_HAC_used"] else "numpy"
    simulation_backend = "cuda" if cuda["decision"]["CUDA_simulation_used"] else "numpy"
    jobs = [(cfg, digest, n, "development", ["A", "AB", "ABQ"], backend) for n in development[1:]]
    for _ in completed_jobs(jobs, network_work, cfg["workers"], "development networks"):
        pass
    bootstraps, references = {}, {}
    pilot = bootstrap_network(cfg, digest, development[0], False, True, simulation_backend)
    bootstraps[development[0]] = pilot
    warm_rows = [r["pilot"] for r in pilot["replicates"] if r["pilot"] is not None]
    warm_validated = len(warm_rows) == cfg["warm_start_pilot_replicates"] and all(r["warm_start_agreement_passed"] for r in warm_rows)
    atomic_json({"warm_start_bootstrap_validated": warm_validated, "pilot_rows": warm_rows}, output/"artifacts"/"warm_start_decision.json")
    for index, network in enumerate(development):
        if network not in bootstraps:
            bootstraps[network] = bootstrap_network(cfg, digest, network, warm_validated, False, simulation_backend)
        if index < cfg["LRVB_development_network_count"]:
            references[network] = lrvb_network(cfg, digest, network)
        # Persist reviewable development summaries after each expensive network.
        partial = collect_tables(cfg, digest, development, bootstraps, references)
        partial["score_validation"] = pd.DataFrame(validated["score_rows"])
        partial["direct_regression_unit_test"] = pd.DataFrame(validated["regression_rows"])
        write_tables(output, partial)
    tables = collect_tables(cfg, digest, development, bootstraps, references)
    freeze_path = output/"artifacts"/"development_selection.json"
    if freeze_path.exists():
        freeze = json.loads(freeze_path.read_text(encoding="utf8"))
        if freeze["configuration_digest"] != digest:
            raise ValueError("Frozen method configuration mismatch")
        selected, selection_rows, dev_gate = freeze["selected_scope"], freeze["selection_rows"], freeze["development_gate_passed"]
    else:
        selected, selection_rows, dev_gate = choose_development_scope(
            tables["sandwich_calibration_summary"], tables["sandwich_group_calibration"],
            tables["edge_detection_summary"], cfg, tables["bread_conditioning_summary"])
        atomic_json({"configuration_digest": digest, "selected_scope": selected, "selection_rows": selection_rows,
                     "development_gate_passed": dev_gate, "confirmation_read_before_freeze": False}, freeze_path)
    print(f"36A frozen development scope={selected}, L=10, promising={dev_gate}", flush=True)
    confirmation = cfg["confirmation_network_ids"]
    jobs = [(cfg, digest, n, "confirmation", [selected], backend) for n in confirmation]
    for _ in completed_jobs(jobs, network_work, cfg["workers"], "untouched confirmation networks"):
        pass
    for network in confirmation:
        bootstraps[network] = bootstrap_network(cfg, digest, network, warm_validated, False, simulation_backend)
        checkpoint_save({"complete": True}, output/"checkpoints"/f"confirmation_{network}.pkl", digest)
    all_networks = development+confirmation
    tables = collect_tables(cfg, digest, all_networks, bootstraps, references)
    tables["score_validation"] = pd.DataFrame(validated["score_rows"])
    tables["direct_regression_unit_test"] = pd.DataFrame(validated["regression_rows"])
    tables["development_method_selection"] = pd.DataFrame(selection_rows)
    confirmation_rows, paired, metrics = confirmation_gate(cfg, tables, selected, dev_gate)
    tables["confirmation_summary"] = pd.DataFrame(confirmation_rows)
    tables["network_bootstrap_summary"] = pd.DataFrame(paired)
    tables["cpu_gpu_equivalence"] = pd.DataFrame(cuda["equivalence"])
    tables["cpu_gpu_runtime"] = pd.DataFrame(cuda["runtime"])
    tables["decision_summary"] = pd.DataFrame(final_decision(cfg, tables, selected, dev_gate,
        confirmation_rows, metrics, cuda, warm_validated))
    # The repository currently has no validated realistic geometry. A passed
    # calibration gate alone cannot authorize fabricating an Mx80 lead-field.
    atomic_json({"run": False, "confirmation_gate_passed": confirmation_rows[0]["confirmation_gate_passed"],
        "realistic_leadfield_unavailable": True, "reason": cfg["leadfield_search_status"]}, output/"scalability_stage_status.json")
    write_tables(output, tables)
    plots(cfg, tables, output, selected)
    write_report(cfg, tables, output)
    for name in REQUIRED_CSV:
        pd.read_csv(output/(name+".csv"))  # Verify complete, readable schemas.
    atomic_json({"experiment": cfg["experiment"], "smoke_test": cfg["smoke_test"],
        "configuration_digest": digest, "networks_completed": all_networks,
        "scientific_confirmation_gate_passed": confirmation_rows[0]["confirmation_gate_passed"],
        "status": "completed_outputs_written; failed_refits_retained_in_manifests"}, output/"_COMPLETED.json")
    # Only restart material is removed; model/bootstrap/LRVB artifacts remain.
    remove_restart_checkpoints(output)
    print(f"36A completed: {output}", flush=True)


if __name__ == "__main__":
    main()

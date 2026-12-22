"""37A Stage B orchestration; inherits Stage-A truth and frozen GP kernel."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd

from src.ssm.gp_group_ard import lag_kernel, oracle_statistics
from src.ssm.gp_ard_smoother_cache import CachedGPGroupARDLatent as GPGroupARDLatent
from src.stats.gp_ard_workflow import (
    STAGES, truth_unit, make_model, work_unit, assess, write_A_tables, file_hash)
from src.stats.gp_ard_diagnostics import paired_gate
from src.stats.meg_leadfield_qualification import latent_metrics
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_ard_io import atomic_csv, atomic_json, checkpoint_load, checkpoint_save
from src.utils.research_progress import Progress


def validate_numerical_acceleration(root, cfg):
    """Check production equivalence on a frozen development-data prefix."""
    sources = ("src/ssm/gp_ard_kalman.py", "src/ssm/gp_ard_smoother_cache.py")
    hashes = {p: file_hash(p) for p in sources}
    path = root/"numerical_acceleration_validation.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("source_hashes") == hashes and saved.get("passed"):
            return saved
    from src.ssm.gp_ard_kalman import kalman_smooth_cholesky
    data = truth_unit(root, configuration_digest(cfg), cfg, cfg["development_network_ids"][0])
    base = make_model(cfg, data)
    y, u = data["y"][:80], data["u"][:80]
    started = time.perf_counter()
    original = base.smooth(y, u, base._initial_A())
    historical_seconds = time.perf_counter()-started
    started = time.perf_counter()
    accelerated = kalman_smooth_cholesky(y, u, base.F, base.G, base.Q_aug, base.R, base.C_aug, base.nb)
    accelerated_seconds = time.perf_counter()-started
    old_stats = base._compute_posterior_sufficient_statistics(original, u)
    new_stats = base._compute_posterior_sufficient_statistics(accelerated, u)
    relative = lambda a, b: float(np.linalg.norm(a-b)/max(np.linalg.norm(a), 1e-30))
    errors = {key: relative(original["smoother"][key], accelerated["smoother"][key])
              for key in ("x_smooth", "P_smooth", "P_lag_one")}
    errors.update({key: relative(old_stats[key], new_stats[key]) for key in ("S_zz", "S_zx", "S_xx")})
    errors["log_likelihood"] = relative(original["log_likelihood"], accelerated["log_likelihood"])
    if max(errors.values()) >= 1e-9:
        raise RuntimeError(f"Numerical smoother equivalence failed: {errors}")
    saved = {"validation_only": True, "network": cfg["development_network_ids"][0],
             "T_validation_prefix": 80, "M_x": cfg["M_x"], "p": cfg["p"],
             "relative_errors": errors, "passed": True, "source_hashes": hashes,
             "historical_seconds": historical_seconds, "Cholesky_seconds": accelerated_seconds,
             "speedup": historical_seconds/accelerated_seconds,
             "Cholesky_fallbacks": accelerated["SPD_Cholesky_fallback_count"],
             "numerical_configuration_changed": False, "equations_changed": False}
    atomic_json(saved, path)
    return saved


def stage_B_configuration(cfg, selection):
    return {"parent_numerical_configuration_digest": configuration_digest(cfg),
            "kernel": [selection["ell"], selection["rho"]], "fixed_parameters": ["B", "Q", "C", "R"],
            "controlled_C": "exact inherited Gaussian generator; one global median-column-norm gain",
            "plugin_smoother": "common posterior at converged IND-MOMENT A; no true A used",
            "latent_gain_retention": .5, "latent_MSE_max_increase": .10,
            "latent_median_source_correlation_max_decrease": .02,
            "reference_cutoffs": {"mean_standardized_RMSE_max": .5,
                "median_active_variance_ratio_min": .5, "median_active_variance_ratio_max": 2.,
                "median_active_group_relative_Frobenius_covariance_error_max": .5,
                "Rhat_max": 1.05, "active_coefficient_ESS_min": 200},
            "reference_cutoff_rationale": "variance range follows 36A staged sandwich/bootstrap factor-two discrepancy rule; mean mismatch <=half a reference posterior SD in RMS; median group covariance Frobenius error <=50%; frozen before reference evaluation",
            "latent_implementation_SHA256": file_hash("src/ssm/gp_group_ard_latent.py")}


def latent_fit(root, digest, cfg, data, network, method, selection, stage="B"):
    kernel = None if method.startswith("IND") else lag_kernel(cfg["p"], selection["ell"], selection["rho"])
    name = f"{stage}_{network}_{method}"
    def calculate():
        resume = checkpoint_load(root/"checkpoints"/(name+"_iteration.pkl"), digest)
        if resume is None:
            base = make_model(cfg, data, kernel)
            model = GPGroupARDLatent(na=base.na, nb=base.nb, C=base.C, B_matrices=base.B_matrices,
                  Q=base.Q, R=base.R, kernel=kernel,
                  **{key: cfg[key] for key in ("max_iter", "tol_A_change", "tol_alpha_change", "tol_objective",
                                               "a0", "b0", "diagonal_prior_precision", "posterior_jitter")})
        else:
            model = GPGroupARDLatent.from_checkpoint(resume)
        def save(model):
            checkpoint_save(model, root/"checkpoints"/(name+"_iteration.pkl"), digest)
            if len(model.history_) % 10 == 0 or model.converged_:
                row = model.history_[-1]
                print(f"37A {name} iteration={len(model.history_)} A={row['A_relative_change']:.3g} alpha={row['alpha_relative_change']:.3g} converged={model.converged_}", flush=True)
        model.fit_latent(data["y"], data["u"], save)
        if not model.converged_:
            raise RuntimeError(f"{name} did not converge at frozen cap")
        return model
    saved = work_unit(root, digest, name, calculate)
    # Include time from all completed pre-resume iterations exactly once.
    return {**saved, "wall_seconds": saved["value"].fit_wall_seconds_, "CPU_seconds": saved["value"].fit_CPU_seconds_}


def evaluate_latent(root, digest, cfg, data, saved, network, method, split, stage="B"):
    evaluation = assess(root, digest, cfg, data, saved, network, method, split, stage)
    metrics, per_source = latent_metrics(saved["value"].smoothed_state_mean_, data["x"])
    evaluation["latent"] = {**evaluation["fit"], **metrics}
    evaluation["latent_per_source"] = per_source
    return evaluation


def run_B_network(root, digest, cfg, selection, network, split):
    parent_digest = configuration_digest(cfg)
    data = truth_unit(root, parent_digest, cfg, network)
    evaluations, models = [], {}
    # Fit IND-MOMENT first; its means are a common truth-free plugin input.
    for method in ("IND-MOMENT", "GP-MOMENT"):
        saved = latent_fit(root, digest, cfg, data, network, method, selection)
        models[method] = saved["value"]
        evaluations.append(evaluate_latent(root, digest, cfg, data, saved, network, method, split))
    plugin_states = models["IND-MOMENT"].smoothed_state_mean_
    stats = oracle_statistics(plugin_states, data["u"], data["B"], cfg["p"])
    for method in ("IND-PLUGIN", "GP-PLUGIN"):
        kernel = None if method.startswith("IND") else lag_kernel(cfg["p"], selection["ell"], selection["rho"])
        def calculate(kernel=kernel):
            obj = make_model(cfg, data, kernel).fit_statistics(stats)
            obj.smoothed_state_mean_ = plugin_states.copy()
            if not obj.converged_:
                raise RuntimeError("Plugin did not converge at frozen cap")
            return obj
        saved = work_unit(root, digest, f"B_{network}_{method}", calculate)
        evaluations.append(evaluate_latent(root, digest, cfg, data, saved, network, method, split))
    # Reuse the exact Stage-A GP fit; no oracle refit and no duplicated runtime.
    ell, rho = selection["ell"], selection["rho"]
    oracle = checkpoint_load(root/"artifacts"/f"A_{network}_GP_ell{ell:g}_rho{rho:g}.pkl", parent_digest)
    oracle_evaluation = assess(root, digest, cfg, data, oracle, network, "ORACLE-GP", split, "B")
    oracle_evaluation["fit"]["role"] = "Stage-A reference only"
    evaluations.append(oracle_evaluation)
    return evaluations


def write_B_tables(root, evaluations):
    path = root/STAGES[1]
    write_A_tables(path, evaluations)
    atomic_csv([e["latent"] for e in evaluations if "latent" in e], path/"latent_recovery_summary.csv")
    atomic_csv([e["gate_row"] for e in evaluations if e["fit"]["method"] in ("GP-PLUGIN", "GP-MOMENT")],
               path/"plugin_vs_moment_summary.csv")
    atomic_csv([e["fit"] for e in evaluations], path/"runtime_summary.csv")


def stage_B_gate(evaluations, oracle_gate):
    choose = lambda method: [e for e in evaluations if e["fit"]["method"] == method]
    ind, gp, plugin = choose("IND-MOMENT"), choose("GP-MOMENT"), choose("GP-PLUGIN")
    base = paired_gate([e["gate_row"] for e in ind], [e["gate_row"] for e in gp])
    retention = {key: base[key]/oracle_gate[key] if oracle_gate[key] > 0 else None
                 for key in ("active_RMSE_reduction", "spectral_gc_NRMSE_reduction")}
    retained = any(value is not None and value >= .5 for value in retention.values())
    plugin_ok = np.mean([e["A"]["active_RMSE"] for e in gp]) <= np.mean([e["A"]["active_RMSE"] for e in plugin])
    mse = lambda rows: np.mean([e["latent"]["smoothed_state_MSE"] for e in rows])
    corr = lambda rows: np.mean([e["latent"]["median_source_correlation"] for e in rows])
    latent_ok = bool(mse(gp) <= 1.10*mse(ind) and corr(gp) >= corr(ind)-.02)
    return {**base, "oracle_gain_retention": retention, "retained_half_oracle_gain": bool(retained),
            "GP_MOMENT_no_worse_than_GP_PLUGIN_active_RMSE": bool(plugin_ok),
            "latent_reconstruction_safety_passed": latent_ok,
            "passed": bool(base["safety_passed"] and retained and plugin_ok and latent_ok)}


def run_stage_B(root, cfg, selection, oracle_gate):
    validate_numerical_acceleration(root, cfg)
    config = stage_B_configuration(cfg, selection)
    path = root/STAGES[1]
    location = path/"stage_B_config.json"
    digest = configuration_digest(config)
    if location.exists() and configuration_digest(json.loads(location.read_text())) != digest:
        raise ValueError("Stage-B numerical configuration changed on resume")
    atomic_json(config, location)
    evaluations = []
    with Progress("37A Stage B development networks", 3) as progress:
        for network in cfg["development_network_ids"]:
            evaluations += run_B_network(root, digest, cfg, selection, network, "development")
            write_B_tables(root, evaluations)
            progress.update()
    gate = stage_B_gate(evaluations, oracle_gate)
    atomic_json(gate, path/"development_gate.json")
    checkpoint_save(gate, root/"checkpoints"/"stage_B_development.pkl", digest)
    return evaluations, gate, config, digest

"""Gated, atomic experiment orchestration for GP lag-structured ARD (37A)."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.ssm.gp_group_ard import GPGroupARD, KERNEL_GRID, lag_kernel, kernel_mixture, oracle_statistics
from src.ssm.gp_ard_simulation import simulate_network
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.stats.gp_ard_diagnostics import (
    coefficient_metrics, posterior_metrics, spectral_metrics, production_spectra,
    kernel_diagnostics, paired_gate)
from src.utils.edge_uq_experiment_support import (
    configuration_digest, initialize_directory, peak_ram_bytes, remove_restart_checkpoints)
from src.utils.gp_ard_io import atomic_csv, atomic_json, checkpoint_load, checkpoint_save
from src.utils.research_progress import Progress


ROOT = Path("results/experiment_37a_gp_structured_group_ard")
STAGES = ("stage_A_oracle_states", "stage_B_latent_uncertainty", "stage_C_meg_and_scaling")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configuration():
    historical = ["AGENTS.md", "experiments/experiment_36a_scalable_edge_uq.py",
                  "experiments/experiment_36c_synthetic_meg_geometry.py",
                  "results/experiment_36a_scalable_edge_uq/experiment_config.json",
                  "results/experiment_36c_synthetic_meg_geometry/continuation_1200/C_synthetic_meg.npy",
                  "results/experiment_36c_synthetic_meg_geometry/continuation_1200/experiment_config.json"]
    return {"experiment": "37A_gp_structured_group_ard", "results_directory": str(ROOT),
            "M_x": 20, "M_y": 40, "T": 1000, "p": 5, "nb": 3,
            "development_network_ids": [370100, 370101, 370102],
            "confirmation_network_ids": [370106, 370107, 370108],
            "lag_extension": "repeat_lag2_range", "link_density": .05,
            "B_scales": [.45, .25, .15], "Q_true_scalar": .5, "R_true_scalar": .6,
            "burn_in": 300, "input_AR_coefficient": .95, "input_noise_std": 1.,
            "seed_convention": "historical: network ID; B+19, extra lags+37, C+100, u+200, data+300",
            "a0": .001, "b0": .001, "diagonal_prior_precision": 1e-4,
            "posterior_jitter": 1e-8, "kernel_jitter": 1e-8,
            "kernel_grid": [list(pair) for pair in KERNEL_GRID], "max_iter": 600,
            "tol_A_change": 1e-4, "tol_alpha_change": 1e-4, "tol_objective": 1e-4,
            "oracle_transitions": "t=p,...,T-1; condition on observed first p states",
            "stability": "historical: if radius>=.98 invoke target .90 projection",
            "n_freqs": 128, "spectral_definition": "production transfer_spectral_gc_diagQ; includes indirect paths",
            "gate_aggregation": "paired network arithmetic means; relative changes are ratios of means",
            "stability_safety": "no increase in unstable final pre-projection fit count",
            "confirmation_rule": "same positive direction in at least one development-qualifying benefit; all safety conditions",
            "kernel_selection": "maximum mean development ELBO per effective transition; no truth metrics",
            "hyperparameter_mixture": "one trajectory anchor per development network; raw ELBO weights",
            "historical_input_hashes": {p: file_hash(p) for p in historical},
            "numerical_implementation_hashes": {p: file_hash(p) for p in
                ("src/ssm/gp_group_ard.py", "src/ssm/gp_ard_simulation.py", "src/stats/gp_ard_diagnostics.py")},
            "numpy_version": np.__version__, "inner_threads": 1}


def work_unit(root, digest, name, calculate):
    """Immutable successful work-unit artifact is also its resumable checkpoint.

    Runtime is recorded only for fresh work. Failed/incomplete units are retried;
    a loaded unit retains its original timing and is never added to it again.
    """
    path = root/"artifacts"/(name+".pkl")
    saved = checkpoint_load(path, digest)
    if saved is not None:
        return saved
    wall, cpu = time.perf_counter(), time.process_time()
    value = calculate()
    result = {"value": value, "wall_seconds": time.perf_counter()-wall,
              "CPU_seconds": time.process_time()-cpu, "peak_RAM_bytes": peak_ram_bytes(),
              "RAM_scope": "process lifetime; not used as a per-method scaling comparison"}
    checkpoint_save(result, path, digest)
    checkpoint_save({"completed_artifact": str(path)}, root/"checkpoints"/(name+".pkl"), digest)
    return result


def make_model(cfg, data, kernel=None):
    return GPGroupARD(na=cfg["p"], nb=cfg["nb"], C=data["C"], B_matrices=data["B"],
                      Q=data["Q"], R=data["R"], kernel=kernel,
                      **{key: cfg[key] for key in ("max_iter", "tol_A_change", "tol_alpha_change",
                         "tol_objective", "a0", "b0", "diagonal_prior_precision", "posterior_jitter")})


def truth_unit(root, digest, cfg, network):
    return work_unit(root, digest, f"truth_{network}", lambda: simulate_network(cfg, network))["value"][0]


def oracle_fit(root, digest, cfg, data, network, ell=None, rho=None):
    label = "IND" if ell is None else f"GP_ell{ell:g}_rho{rho:g}"
    kernel = None if ell is None else lag_kernel(cfg["p"], ell, rho, cfg["kernel_jitter"])
    def calculate():
        stats = oracle_statistics(data["x"], data["u"], data["B"], cfg["p"])
        model = make_model(cfg, data, kernel).fit_statistics(stats)
        if not model.converged_:
            raise RuntimeError(f"{network} {label} did not converge at frozen cap {cfg['max_iter']}")
        return model
    return work_unit(root, digest, f"A_{network}_{label}", calculate)


def assess(root, digest, cfg, data, saved, network, method, split, stage="A"):
    meta = {"network": network, "split": split, "method": method, "stage": stage}
    model = saved["value"]
    def calculate():
        recovery, ranking, edges = coefficient_metrics(model, data, meta)
        posterior = posterior_metrics(model, data, meta)
        spectra, spectral_edges, curves = spectral_metrics(model, data, meta, np.linspace(0, np.pi, cfg["n_freqs"]))
        fit = {**meta, **model.history_[-1], "converged": model.converged_,
               "iterations": len(model.history_), "wall_seconds": saved["wall_seconds"],
               "CPU_seconds": saved["CPU_seconds"], "peak_RAM_bytes": saved["peak_RAM_bytes"],
               "peak_RAM_scope": saved["RAM_scope"],
               "actual_smoother_calls": getattr(model, "actual_smoother_calls_", None),
               "smoother_cache_hits": getattr(model, "smoother_cache_hits_", None),
               "smoother_Cholesky_fallbacks": getattr(model, "smoother_Cholesky_fallbacks_", None),
               "stability_projections": sum(r["stability_projection"] for r in model.history_),
               "fitted_spectral_radius": var_companion_spectral_radius(model.A_mean_matrices_),
               "unstable_raw_final_fit": model.history_[-1]["spectral_radius_before_projection"] >= 1}
        return {"A": recovery, "ranking": ranking, "posterior": posterior,
                "spectral": spectra, "edges": edges, "spectral_edges": spectral_edges,
                "fit": fit, "gate_row": {**recovery, **ranking, **spectra, **fit}}
    evaluation = work_unit(root, digest, f"assessment_{stage}_{network}_{method}", calculate)["value"]
    execution = {"peak_RAM_scope": saved["RAM_scope"],
                 "actual_smoother_calls": getattr(model, "actual_smoother_calls_", None),
                 "smoother_cache_hits": getattr(model, "smoother_cache_hits_", None),
                 "smoother_Cholesky_fallbacks": getattr(model, "smoother_Cholesky_fallbacks_", None)}
    evaluation["fit"].update(execution)
    evaluation["gate_row"].update(execution)
    return evaluation


def write_A_tables(path, evaluations):
    for key, name in (("fit", "fit_summary"), ("A", "A_recovery_summary"),
                      ("ranking", "edge_ranking_summary"), ("posterior", "posterior_calibration_summary"),
                      ("spectral", "spectral_gc_recovery")):
        atomic_csv([e[key] for e in evaluations], path/(name+".csv"))
    for key, name in (("edges", "edge_lag_vector_recovery"), ("spectral_edges", "spectral_gc_edge_recovery")):
        atomic_csv([r for e in evaluations for r in e[key]], path/(name+".csv"))


def run_stage_A(root, digest, cfg):
    path = root/STAGES[0]
    atomic_json(cfg, path/"stage_A_config.json")
    grid_rows, diagnostics = [], []
    for ell, rho in KERNEL_GRID:
        grid_rows.append({"ell": ell, "rho": rho})
        diagnostics.append(kernel_diagnostics(lag_kernel(cfg["p"], ell, rho), ell, rho))
    atomic_csv(grid_rows, path/"kernel_grid.csv")
    atomic_csv(diagnostics, path/"kernel_diagnostics.csv")
    m, p = cfg["M_x"], cfg["p"]
    marker = np.arange(p*m*m).reshape(p, m, m)
    index_rows = [{"target": i, "source": j, "lag": lag+1, "row_column": lag*m+j,
                   "packed_value": int(np.hstack(marker)[i, lag*m+j]),
                   "A_value": int(marker[lag, i, j]),
                   "validated": bool(np.hstack(marker)[i, lag*m+j] == marker[lag, i, j])}
                  for i in range(m) for j in range(m) for lag in range(p)]
    assert all(r["validated"] for r in index_rows)
    atomic_csv(index_rows, path/"group_index_validation.csv")
    candidates, evidence_rows = {}, []
    with Progress("37A Stage A development fits", len(cfg["development_network_ids"])*13) as progress:
        for network in cfg["development_network_ids"]:
            data = truth_unit(root, digest, cfg, network)
            baseline = oracle_fit(root, digest, cfg, data, network)
            candidates[network] = {"IND": baseline}
            progress.update()
            for ell, rho in KERNEL_GRID:
                saved = oracle_fit(root, digest, cfg, data, network, ell, rho)
                candidates[network][ell, rho] = saved
                objective = saved["value"].history_[-1]["ELBO"]
                evidence_rows.append({"network": network, "ell": ell, "rho": rho,
                                      "ELBO": objective, "effective_sample_count": cfg["T"]-cfg["p"],
                                      "ELBO_per_transition": objective/(cfg["T"]-cfg["p"])})
                atomic_csv(evidence_rows, path/"kernel_elbo_summary.csv")
                progress.update()
    evidence = pd.DataFrame(evidence_rows)
    candidate_diagnostics = []
    fit_trajectory = []
    for network, fits in candidates.items():
        for pair, saved in fits.items():
            model = saved["value"]
            meta = {"network": network, "method": "IND-ARD" if pair == "IND" else "GP-ARD",
                    "ell": None if pair == "IND" else pair[0], "rho": None if pair == "IND" else pair[1]}
            candidate_diagnostics.append({**meta, **model.history_[-1], "converged": model.converged_,
                                          "wall_seconds": saved["wall_seconds"], "CPU_seconds": saved["CPU_seconds"]})
            fit_trajectory.extend({**meta, **row} for row in model.history_)
    atomic_csv(candidate_diagnostics, path/"kernel_fit_diagnostics.csv")
    atomic_csv(fit_trajectory, path/"kernel_fit_trajectory.csv")
    aggregate = evidence.groupby(["ell", "rho"], sort=True).ELBO_per_transition.mean()
    selected = tuple(map(float, aggregate.idxmax()))
    selection = {"ell": selected[0], "rho": selected[1], "selection_uses_truth": False,
                 "selection_rule": cfg["kernel_selection"],
                 "development_networks": cfg["development_network_ids"],
                 "K": lag_kernel(p, *selected).tolist(), "frozen_before_confirmation_and_B": True}
    selection_path = path/"kernel_selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("Frozen kernel selection changed on resume")
    atomic_json(selection, selection_path)
    evaluations, uncertainty, mixture_diagnostics = [], [], []
    for network in cfg["development_network_ids"]:
        data = truth_unit(root, digest, cfg, network)
        for key, method in (("IND", "IND-ARD"), (selected, "GP-ARD")):
            evaluations.append(assess(root, digest, cfg, data, candidates[network][key], network, method, "development"))
        models = [candidates[network][pair]["value"] for pair in KERNEL_GRID]
        weights, mean, covariances = kernel_mixture(models, [model.history_[-1]["ELBO"] for model in models])
        plugin = candidates[network][selected]["value"]
        mixture = make_model(cfg, data, plugin.kernel)
        mixture._beta_means_, mixture.A_row_covariances_ = mean, covariances
        mixture.A_mean_matrices_ = mixture._unpack_A(mean)
        # No artificial alpha is assigned to the mixture: A2 is covariance diagnostic only.
        diag_mix = np.concatenate([np.diag(cov) for cov in covariances])
        diag_plugin = np.concatenate([np.diag(cov) for cov in plugin.A_row_covariances_])
        median_change = float(abs(np.median(diag_mix)/np.median(diag_plugin)-1))
        mixture.alpha_mean_ = sum(weight*model.alpha_mean_ for weight, model in zip(weights, models))
        meta = {"network": network, "split": "development", "method": "GP-ARD-MIX", "stage": "A"}
        mix_A, mix_ranking, _ = coefficient_metrics(mixture, data, meta)
        mix_posterior = posterior_metrics(mixture, data, meta)
        mix_spectral, _, _ = spectral_metrics(mixture, data, meta, np.linspace(0, np.pi, cfg["n_freqs"]))
        mixture_diagnostics.append({**mix_A, **mix_ranking, **mix_posterior, **mix_spectral})
        for pair, weight in zip(KERNEL_GRID, weights):
            uncertainty.append({"network": network, "method": "GP-ARD-MIX", "ell": pair[0], "rho": pair[1],
                                "evidence_weight": float(weight), "median_absolute_relative_marginal_variance_change": median_change,
                                "median_of_absolute_coefficient_variance_changes": float(np.median(abs(diag_mix/diag_plugin-1))),
                                "ratio_of_median_marginal_variances": float(np.median(diag_mix)/np.median(diag_plugin)),
                                "GP_HYPERPARAMETER_UNCERTAINTY_MATERIAL": median_change > .10})
        checkpoint_save({"weights": weights, "mean": mean, "row_covariances": covariances},
                        root/"artifacts"/f"A_{network}_GP_MIX.pkl", digest)
    atomic_csv(uncertainty, path/"hyperparameter_uncertainty.csv")
    atomic_csv(mixture_diagnostics, path/"mixture_posterior_diagnostics.csv")
    write_A_tables(path, evaluations)
    ind = [e["gate_row"] for e in evaluations if e["fit"]["method"] == "IND-ARD"]
    gp = [e["gate_row"] for e in evaluations if e["fit"]["method"] == "GP-ARD"]
    development = paired_gate(ind, gp)
    atomic_json(development, path/"development_gate.json")
    checkpoint_save(development, root/"checkpoints"/"stage_A_development.pkl", digest)
    if not development["passed"]:
        atomic_csv([{"status": "NOT_OPENED", "reason": "Stage-A development gate failed"}], path/"confirmation_summary.csv")
        return "GP_LAG_STRUCTURE_NOT_SUPPORTED_STAGE_A", evaluations, selection, development, uncertainty
    with Progress("37A Stage A confirmation fits", 6) as progress:
        for network in cfg["confirmation_network_ids"]:
            data = truth_unit(root, digest, cfg, network)
            for ell, rho, method in ((None, None, "IND-ARD"), (*selected, "GP-ARD")):
                saved = oracle_fit(root, digest, cfg, data, network, ell, rho)
                evaluations.append(assess(root, digest, cfg, data, saved, network, method, "confirmation"))
                progress.update()
    confirmation_evaluations = [e for e in evaluations if e["fit"]["split"] == "confirmation"]
    confirmation = paired_gate([e["gate_row"] for e in confirmation_evaluations if e["fit"]["method"] == "IND-ARD"],
                               [e["gate_row"] for e in confirmation_evaluations if e["fit"]["method"] == "GP-ARD"],
                               confirmation=True, development=development)
    atomic_json(confirmation, path/"confirmation_gate.json")
    atomic_csv([e["gate_row"] for e in confirmation_evaluations], path/"confirmation_summary.csv")
    write_A_tables(path, evaluations)
    status = "GP_PRIOR_VALIDATED_ORACLE_STATES" if confirmation["passed"] else "GP_PRIOR_NOT_CONFIRMED_ORACLE_STATES"
    checkpoint_save({"status": status}, root/"checkpoints"/"stage_A.pkl", digest)
    return status, evaluations, selection, development, uncertainty


def historical_inventory(root):
    """Hash historical source; inventory historical results by size and mtime.

    Large result artifacts are not all read. Every historical scientific input
    actually used is additionally SHA256 hashed in the experiment config.
    """
    sources, results = {}, {}
    for folder in ("src", "experiments", "tests"):
        for path in Path(folder).rglob("*.py"):
            if "gp_ard" not in path.name and "gp_group_ard" not in path.name and "experiment_37a" not in path.name:
                sources[path.as_posix()] = file_hash(path)
    for parent, dirs, files in os.walk("results"):
        if Path(parent).resolve() == root.resolve():
            dirs[:] = []
            continue
        for name in files:
            path = Path(parent)/name
            stat = path.stat()
            results[path.as_posix()] = [stat.st_size, stat.st_mtime_ns]
    return {"historical_source_SHA256": sources, "historical_result_size_mtime_ns": results}


def run(cfg):
    root, digest = initialize_directory(cfg)
    if (root/"_COMPLETED.json").exists():
        done = json.loads((root/"_COMPLETED.json").read_text())
        if done["configuration_digest"] != digest:
            raise ValueError("Completed-run configuration changed")
        verification = json.loads((root/"noninterference_verification.json").read_text())
        changed = [p for p, h in verification["new_implementation_SHA256"].items() if file_hash(p) != h]
        if changed:
            raise ValueError(f"Completed-run implementation changed: {changed}")
        remove_restart_checkpoints(root)
        print(done["primary_status"], flush=True)
        return done["primary_status"]
    for stage in STAGES:
        (root/stage).mkdir(exist_ok=True)
    before_path = root/"artifacts"/"historical_inventory.json"
    if not before_path.exists():
        atomic_json(historical_inventory(root), before_path)
    before = json.loads(before_path.read_text())
    atomic_csv([{"path": p, "SHA256": h, "role": "historical_input"}
                for p, h in cfg["historical_input_hashes"].items()], root/"source_manifest.csv")
    atomic_json({"global_network_coefficient_covariance_allowed": False, "maximum_primary_row_dimension": cfg["M_x"]*cfg["p"],
                 "C2_maximum_screened_row_dimension": 125, "inner_threads": 1,
                 "production_networks_reduced": False, "confirmation_gated": True}, root/"computational_guard.json")
    status, evaluations, selection, development, uncertainty = run_stage_A(root, digest, cfg)
    atomic_json({"status": status, "development_gate": development}, root/"stage_A_status.json")
    if status == "GP_PRIOR_VALIDATED_ORACLE_STATES":
        from src.stats.gp_ard_latent_workflow import run_stage_B
        from src.stats.gp_ard_reference_workflow import run_reference
        from src.stats.gp_ard_reporting import complete_after_B
        B_evaluations, B_gate, B_config, _ = run_stage_B(root, cfg, selection, development)
        references = run_reference(root, cfg, selection, B_config)
        return complete_after_B(root, digest, cfg,
            (status, evaluations, selection, development, uncertainty), B_evaluations, B_gate, references, B_config)
    finalize(root, digest, cfg, status, evaluations, selection, development, uncertainty, before)
    return status


def finalize(root, digest, cfg, status, evaluations, selection, development, uncertainty, before):
    flags = {"GP_IMPROVES_ACTIVE_A_RECOVERY": development["active_RMSE_reduction"] >= .1,
             "GP_IMPROVES_LAG_SHAPE_RECOVERY": None,
             "GP_IMPROVES_EDGE_RANKING": development["AUPRC_increase"] >= .05,
             "GP_IMPROVES_SPECTRAL_GC": development["spectral_gc_NRMSE_reduction"] >= .1,
             "GP_HYPERPARAMETER_UNCERTAINTY_MATERIAL": any(r["GP_HYPERPARAMETER_UNCERTAINTY_MATERIAL"] for r in uncertainty),
             **{key: None for key in ("LATENT_UNCERTAINTY_REDUCES_GP_GAIN", "MOMENT_AWARE_BETTER_THAN_PLUGIN",
                 "GP_VI_MATCHES_JOINT_REFERENCE", "MEG_OBSERVABILITY_REDUCES_GP_GAIN", "ACTIVE_SET_RECALL_QUALIFIED",
                 "GP_SCALEUP_RUNTIME_QUALIFIED", "GP_SCALEUP_MEMORY_QUALIFIED")}}
    ind = [e["A"]["active_lag_shape_error"] for e in evaluations if e["fit"]["method"] == "IND-ARD" and e["fit"]["split"] == "development"]
    gp = [e["A"]["active_lag_shape_error"] for e in evaluations if e["fit"]["method"] == "GP-ARD" and e["fit"]["split"] == "development"]
    flags["GP_IMPROVES_LAG_SHAPE_RECOVERY"] = bool(np.mean(gp) < np.mean(ind))
    atomic_csv([{"primary_status": status, **flags}], root/"decision_summary.csv")
    atomic_json(flags, root/"mechanism_flags.json")
    for stage, config_name in ((STAGES[1], "stage_B_config.json"), (STAGES[2], "stage_C_config.json")):
        atomic_json({"execution_status": "NOT_RUN", "reason": status, "planned_dimensions": {"M_x": 20, "M_y": 40, "p": 5, "T": 1000},
                     "confirmation_opened": False}, root/stage/config_name)
    after = historical_inventory(root)
    source_changes = [p for p, h in before["historical_source_SHA256"].items() if after["historical_source_SHA256"].get(p) != h]
    result_changes = [p for p, stat in before["historical_result_size_mtime_ns"].items() if after["historical_result_size_mtime_ns"].get(p) != stat]
    input_changes = [p for p, h in cfg["historical_input_hashes"].items() if file_hash(p) != h]
    new_paths = [p for folder in ("src", "experiments", "tests", "docs") for p in Path(folder).rglob("*37a*") if p.is_file()]
    new_paths += [p for folder in ("src/ssm", "src/stats", "src/utils", "tests") for p in Path(folder).glob("*gp*ard*.py")]
    verification = {"historical_input_hashes_unchanged": not input_changes,
                    "historical_source_hashes_unchanged": not source_changes,
                    "historical_results_metadata_unchanged": not result_changes,
                    "historical_source_changes": source_changes, "historical_result_changes": result_changes,
                    "historical_input_changes": input_changes,
                    "results_verification_scope": "all pre-existing result file sizes and nanosecond mtimes; used inputs additionally SHA256",
                    "new_implementation_SHA256": {p.as_posix(): file_hash(p) for p in sorted(set(new_paths))}}
    atomic_json(verification, root/"noninterference_verification.json")
    write_report(root, status, evaluations, selection, development, flags)
    atomic_json({"primary_status": status, "configuration_digest": digest,
                 "confirmation_opened": any(e["fit"]["split"] == "confirmation" for e in evaluations),
                 "skipped_stages": ["B", "C1", "C2"], "completed_scientific_stop": True}, root/"_COMPLETED.json")
    remove_restart_checkpoints(root)
    print(status, flush=True)


def write_report(root, status, evaluations, selection, gate, flags):
    frame = pd.DataFrame([e["gate_row"] for e in evaluations])
    means = frame.groupby(["split", "method"])[["A_relative_frobenius_error", "active_RMSE", "zero_RMSE",
              "active_lag_shape_error", "AUPRC", "ROC_AUC", "TPR_at_empirical_FPR_le_0p05", "active_spectral_gc_NRMSE"]].mean()
    calibration = pd.DataFrame([e["posterior"] for e in evaluations]).groupby(["split", "method"]).mean(numeric_only=True)
    kernel = np.asarray(selection["K"])
    corr = kernel/np.sqrt(np.outer(np.diag(kernel), np.diag(kernel)))
    report = ["# Experiment 37A execution report", "", f"Primary status: `{status}`", "",
        "## A. What exactly changed?", "", "Only the off-diagonal edge-group prior covariance changes from I_p to K_theta. The model remains linear latent VARX. IND-ARD calls the unchanged historical row and alpha updates; self coefficients retain fixed precision 1e-4. B/Q/C/R remain known. No HFD, LRVB, adjoint or covariance repair is used.", "",
        "## B. Stage A: known states", "", f"Selected ell={selection['ell']:g}, rho={selection['rho']:g} using aggregate development ELBO per transition across twelve frozen kernels. Truth labels and recovery scores were excluded from selection.", "",
        means.to_csv(), "", "Posterior calibration (descriptive; not a frequentist validity claim):", "", calibration.to_csv(), "",
        "Development gate:", "", "```json", json.dumps(gate, indent=2), "```", "",
        "## C. Selected lag structure", "", "```", np.array2string(kernel, precision=7), "```", "",
        f"Adjacent-lag correlation: {corr[0,1]:.6f}; lag-1/lag-5 correlation: {corr[0,-1]:.6f}. Lag variances: {np.diag(kernel).tolist()}. These describe the simulation prior; no neuroscientific interpretation is implied.", "",
        "## D. Stage B: latent uncertainty", "", f"Not run because the oracle-stage stop is `{status}`. No conclusion about latent uncertainty is available.", "",
        "## E. Joint Bayesian reference", "", "Not run: Stage B was not opened. VI-versus-Gibbs agreement is unassessed.", "",
        "## F. Stage C1: synthetic-MEG geometry", "", "Not run: preceding gate did not qualify the branch. Observability effects are unassessed.", "",
        "## G. Stage C2: scaling", "", "Not run: preceding stages did not qualify the branch. Active-set recall, method runtime ratios and method RAM ratios are unassessed.", "",
        "## H. Frequency-domain endpoint", "",
        f"Development active-edge production spectral-GC curve NRMSE reduction: {100*gate['spectral_gc_NRMSE_reduction']:.3f}%. Material improvement (10% rule): {flags['GP_IMPROVES_SPECTRAL_GC']}. The inherited production score is total innovation-transfer influence for diagonal Q and may include indirect paths; it is not refitted conditional Geweke GC. No alternative definition was introduced.", "",
        "## I. Exact recommendation", "", "Stop the GP branch under the frozen protocol. Do not recommend 37B. Do not expand or retune the kernel grid using these truth metrics.", "",
        "All three development networks used the full 20-state, p=5, T=1000 setting. A single saved latent trajectory per network is retained. Gate aggregation uses arithmetic network means; TPR/precision are descriptive ROC operating points, with no truth-selected confirmation decision threshold. Runtime for cached work is retained exactly once. Unevaluated mechanism flags are null."]
    (root/"execution_report.md").write_text("\n".join(report)+"\n", encoding="utf8")
    (root/"method_specification.md").write_text(
        "# Frozen 37A method\n\n"+inspect.getdoc(GPGroupARD.regression_elbo)+
        "\n\nPrior: alpha_ij^-1 K_theta on strided columns j+lag*M; no inter-edge covariance. "
        "K is trace-normalized to p before fixed jitter 1e-8. Self prior precision=1e-4. "
        "Gamma shape/rate a0=b0=.001. Oracle fit uses T-p conditional transitions. "
        "All A, alpha and ELBO relative changes must be <1e-4, cap=600. "
        "Selection maximizes mean development ELBO/(T-p).\n", encoding="utf8")

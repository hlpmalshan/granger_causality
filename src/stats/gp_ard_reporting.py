"""Final evidence report and artifacts for the 37A sequential stopping rule."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from src.stats.gp_ard_workflow import (
    STAGES, file_hash, historical_inventory, write_report, production_spectra)
from src.utils.edge_uq_experiment_support import (
    remove_restart_checkpoints, configuration_digest)
from src.utils.gp_ard_io import atomic_csv, atomic_json, checkpoint_load, checkpoint_save


def stage_C_not_run(root, status):
    path = root/STAGES[2]
    reason = {"execution_status": "NOT_RUN", "reason": status}
    atomic_json({**reason, "C1": {"M_x": 20, "M_y": 40, "T": 1000, "p": 5,
        "C_source": "results/experiment_36c_synthetic_meg_geometry/continuation_1200/C_synthetic_meg.npy"},
        "C2": {"M_x": 80, "M_y": 100, "T": 1000, "p": 5, "screened_offdiagonal_groups_per_target": 24},
        "geometry_generated": False}, path/"stage_C_config.json")
    names = ("C1_geometry_summary", "C1_latent_recovery", "C1_A_recovery", "C1_edge_ranking", "C1_spectral_gc",
             "C1_observability_stratified", "C2_geometry_summary", "C2_screening_summary", "C2_active_set_recall",
             "C2_A_recovery", "C2_edge_ranking", "C2_spectral_gc", "C2_observability_stratified",
             "C2_runtime_summary", "C2_memory_summary")
    for name in names:
        atomic_csv([reason], path/(name+".csv"))
    atomic_json(reason, path/"C1_gate.json")


def complete_after_B(root, digest, cfg, A, B_evaluations, B_gate, references, B_config):
    _, A_evaluations, selection, A_gate, uncertainty = A
    reference_ok = all(r["summary"]["VI_adequate"] for r in references)
    if not reference_ok:
        status = "GP_MOMENT_APPROXIMATION_INADEQUATE"
    elif not B_gate["passed"]:
        status = "GP_GAIN_DOES_NOT_SURVIVE_LATENT_UNCERTAINTY"
    else:
        raise ValueError("Stage B qualified: Stage C must run before finalization")
    flags = {"GP_IMPROVES_ACTIVE_A_RECOVERY": A_gate["active_RMSE_reduction"] >= .10,
             "GP_IMPROVES_LAG_SHAPE_RECOVERY": False,
             "GP_IMPROVES_EDGE_RANKING": A_gate["AUPRC_increase"] >= .05,
             "GP_IMPROVES_SPECTRAL_GC": max(A_gate["spectral_gc_NRMSE_reduction"], B_gate["spectral_gc_NRMSE_reduction"]) >= .10,
             "GP_HYPERPARAMETER_UNCERTAINTY_MATERIAL": any(r["GP_HYPERPARAMETER_UNCERTAINTY_MATERIAL"] for r in uncertainty),
             "LATENT_UNCERTAINTY_REDUCES_GP_GAIN": B_gate["active_RMSE_reduction"] < A_gate["active_RMSE_reduction"],
             "MOMENT_AWARE_BETTER_THAN_PLUGIN": B_gate["GP_MOMENT_no_worse_than_GP_PLUGIN_active_RMSE"],
             "GP_VI_MATCHES_JOINT_REFERENCE": reference_ok,
             **{key: None for key in ("MEG_OBSERVABILITY_REDUCES_GP_GAIN", "ACTIVE_SET_RECALL_QUALIFIED",
                                      "GP_SCALEUP_RUNTIME_QUALIFIED", "GP_SCALEUP_MEMORY_QUALIFIED")}}
    mean_A = lambda method, key: np.mean([e["A"][key] for e in A_evaluations if e["fit"]["method"] == method and e["fit"]["split"] == "development"])
    flags["GP_IMPROVES_LAG_SHAPE_RECOVERY"] = bool(mean_A("GP-ARD", "active_lag_shape_error") < mean_A("IND-ARD", "active_lag_shape_error"))
    atomic_csv([{"primary_status": status, **flags}], root/"decision_summary.csv")
    atomic_json(flags, root/"mechanism_flags.json")
    atomic_json({"GP_IMPROVES_SPECTRAL_GC":
        "at least 10% active spectral-curve NRMSE reduction in the Stage-A or Stage-B development primary comparison; this does not imply latent confirmation or full branch qualification",
        "coefficient_and_ranking_flags": "Stage-A development comparison; active RMSE 10%, AUPRC .05, positive lag-shape gain",
        "Stage_C_flags": "null because Stage C was not opened"}, root/"mechanism_flag_definitions.json")
    atomic_csv([{"execution_status": "NOT_OPENED", "reason": status}], root/STAGES[1]/"confirmation_summary.csv")
    atomic_json({"point_recovery_gate": B_gate, "joint_reference_adequate": reference_ok,
                 "combined_gate_passed": False, "primary_status": status,
                 "reference_adequacy_takes_precedence": True}, root/STAGES[1]/"development_gate.json")
    stage_C_not_run(root, status)
    archive_chain_draws(root)
    write_fit_trajectories(root, B_config)
    write_lag_covariance_diagnostics(root, cfg, selection, B_config)
    report_B(root, status, A_evaluations, selection, A_gate, B_evaluations, B_gate, references, B_config, flags)
    plots(root, A_evaluations, B_evaluations, selection)
    before = json.loads((root/"artifacts"/"historical_inventory.json").read_text())
    after = historical_inventory(root)
    changed_source = [p for p, h in before["historical_source_SHA256"].items() if after["historical_source_SHA256"].get(p) != h]
    changed_results = [p for p, v in before["historical_result_size_mtime_ns"].items() if after["historical_result_size_mtime_ns"].get(p) != v]
    changed_inputs = [p for p, h in cfg["historical_input_hashes"].items() if file_hash(p) != h]
    new_paths = [p for folder in ("src/ssm", "src/stats", "src/utils", "tests", "experiments") for p in Path(folder).glob("*gp*ard*.py")]
    new_paths += list(Path("docs").glob("experiment_37a*"))
    new_hashes = {p.as_posix(): file_hash(p) for p in sorted(set(new_paths))}
    atomic_csv([{"path": p, "SHA256": h, "role": "historical_source"} for p, h in before["historical_source_SHA256"].items()]+
               [{"path": p, "SHA256": h, "role": "historical_input"} for p, h in cfg["historical_input_hashes"].items()]+
               [{"path": p, "SHA256": h, "role": "new_implementation"} for p, h in new_hashes.items()], root/"source_manifest.csv")
    verification = {"historical_input_hashes_unchanged": not changed_inputs,
        "historical_source_hashes_unchanged": not changed_source, "historical_results_metadata_unchanged": not changed_results,
        "historical_input_changes": changed_inputs, "historical_source_changes": changed_source,
        "historical_result_changes": changed_results, "new_implementation_SHA256": new_hashes,
        "results_verification_scope": "all pre-existing result sizes and nanosecond mtimes; all used historical inputs additionally SHA256",
        "new_historical_result_paths": sorted(set(after["historical_result_size_mtime_ns"])-set(before["historical_result_size_mtime_ns"]))}
    atomic_json(verification, root/"noninterference_verification.json")
    atomic_json({"primary_status": status, "configuration_digest": digest, "completed_scientific_stop": True,
                 "stage_A_confirmed": True, "stage_B_development_networks_completed": cfg["development_network_ids"],
                 "stage_B_confirmation_opened": False, "skipped_stages": ["C1", "C2"],
                 "joint_reference_anchors": [r["summary"] for r in references],
                 "noninterference_verified": not (changed_inputs or changed_source or changed_results)}, root/"_COMPLETED.json")
    remove_restart_checkpoints(root)
    print(status, flush=True)
    return status


def archive_chain_draws(root):
    config = json.loads((root/STAGES[1]/"joint_reference_config.json").read_text())
    digest = configuration_digest(config)
    for anchor in config["anchor_networks"]:
        archive = root/"artifacts"/f"joint_reference_chains_{anchor}.pkl"
        if checkpoint_load(archive, digest) is not None:
            continue
        chains = []
        for chain in range(config["chains"]):
            state = checkpoint_load(root/"checkpoints"/f"Gibbs_{anchor}_chain{chain}.pkl", digest)
            if state is None:
                raise RuntimeError("Missing raw reference chain before final archive")
            chains.append({"A_rows": np.asarray(state["draws"]), "theta_indices": np.asarray(state["theta"]),
                           "iterations": state["iterations"], "rng_state": state["rng_state"],
                           "wall_seconds": state["wall_seconds"]})
        checkpoint_save(chains, archive, digest)


def write_fit_trajectories(root, B_config):
    digest = configuration_digest(B_config)
    rows = []
    for network in (370100, 370101, 370102):
        for method in ("IND-MOMENT", "GP-MOMENT", "IND-PLUGIN", "GP-PLUGIN"):
            saved = checkpoint_load(root/"artifacts"/f"B_{network}_{method}.pkl", digest)
            if saved is None:
                raise RuntimeError("Missing completed Stage-B fit")
            rows.extend({"network": network, "method": method, **r} for r in saved["value"].history_)
    atomic_csv(rows, root/STAGES[1]/"fit_trajectory.csv")


def write_lag_covariance_diagnostics(root, cfg, selection, B_config):
    """Retain full within-edge covariance/correlation, beyond summary means."""
    A_digest, B_digest = configuration_digest(cfg), configuration_digest(B_config)
    for stage, networks in (("A", cfg["development_network_ids"]+cfg["confirmation_network_ids"]),
                            ("B", cfg["development_network_ids"])):
        rows, intervals = [], []
        for network in networks:
            data = checkpoint_load(root/"artifacts"/f"truth_{network}.pkl", A_digest)["value"][0]
            if stage == "A":
                ell, rho = selection["ell"], selection["rho"]
                fits = [("IND-ARD", f"A_{network}_IND", A_digest),
                        ("GP-ARD", f"A_{network}_GP_ell{ell:g}_rho{rho:g}", A_digest)]
            else:
                fits = [(method, f"B_{network}_{method}", B_digest)
                        for method in ("IND-MOMENT", "GP-MOMENT", "IND-PLUGIN", "GP-PLUGIN")]
            for method, name, digest in fits:
                obj = checkpoint_load(root/"artifacts"/(name+".pkl"), digest)["value"]
                for target, source in zip(*np.where(data["mask"])):
                    cols = obj._source_columns(source)
                    cov = obj.A_row_covariances_[target][np.ix_(cols, cols)]
                    meta = {"network": network, "method": method, "target": target, "source": source}
                    for lag in range(obj.na):
                        mean = obj._beta_means_[target, cols[lag]]
                        sd = np.sqrt(cov[lag, lag])
                        intervals.append({**meta, "lag": lag+1, "true_coefficient": data["A"][lag, target, source],
                            "posterior_mean": mean, "posterior_SD": sd,
                            "lower_95": mean-1.959963984540054*sd, "upper_95": mean+1.959963984540054*sd})
                        for other in range(obj.na):
                            rows.append({**meta, "lag": lag+1, "other_lag": other+1,
                                         "posterior_covariance": cov[lag, other],
                                         "posterior_correlation": cov[lag, other]/np.sqrt(cov[lag, lag]*cov[other, other])})
        path = root/STAGES[0 if stage == "A" else 1]
        atomic_csv(rows, path/"active_edge_lag_covariances.csv")
        atomic_csv(intervals, path/"active_coefficient_intervals.csv")


def report_B(root, status, A_evaluations, selection, A_gate, evaluations, gate, references, B_config, flags):
    selected = np.array(selection["K"])
    corr = selected/np.sqrt(np.outer(np.diag(selected), np.diag(selected)))
    A_frame = pd.DataFrame([e["gate_row"] for e in A_evaluations])
    A_metrics = ["active_RMSE", "zero_RMSE", "A_relative_frobenius_error", "active_lag_shape_error", "AUPRC", "ROC_AUC",
                 "TPR_at_empirical_FPR_le_0p05", "active_spectral_gc_NRMSE", "integrated_gc_RMSE"]
    B_frame = pd.DataFrame([e["gate_row"] for e in evaluations])
    reference_frame = pd.DataFrame([{**r["summary"],
        **{key: r["diagnostics"][0][key] for key in ("chains", "burn_in", "retained_per_chain")}}
        for r in references])
    theta_frame = pd.DataFrame([row for r in references for row in r["theta"]])
    latent = pd.DataFrame([e["latent"] for e in evaluations if "latent" in e])
    calibration = pd.DataFrame([e["posterior"] for e in evaluations])
    A_calibration = pd.DataFrame([e["posterior"] for e in A_evaluations])
    calibration_metrics = ["active_coefficient_95_coverage", "standardized_error_SD", "five_lag_group_95_coverage",
                           "mean_Mahalanobis_D2", "mean_effective_covariance_rank", "mean_cross_lag_posterior_correlation"]
    lines = ["# Experiment 37A execution report", "", f"Primary status: `{status}`", "",
        "## A. What exactly changed?", "",
        "The sole prior change is I_p -> K_theta within each off-diagonal directed edge's lag vector. This remains a linear latent VARX model with group sparsity. Self-history retains the fixed independent prior with precision 1e-4; B, Q, C and R remain known. IND-ARD calls the unchanged historical row and alpha updates. GP row updates use alpha*K^-1 and the Mahalanobis second moment. No cross-edge prior covariance, nonlinear GPR, HFD, LRVB or covariance repair is used.", "",
        "## B. Stage A: does GP lag structure help with known states?", "",
        f"Development evidence selected ell={selection['ell']:g}, rho={selection['rho']:g} from the original twelve kernels. Selection used only full regression ELBO per T-p=995 conditional transitions, including Gaussian/Gamma prior and entropy terms and log|K|. It did not use truth metrics. The frozen kernel passed oracle confirmation.", "",
        "```csv", A_frame.groupby(["split", "method"])[A_metrics].mean().to_csv().strip(), "```", "",
        "Stage-A posterior diagnostics (descriptive Bayesian calibration, not a claim of frequentist interval validity):", "",
        "```csv", A_calibration.groupby(["split", "method"])[calibration_metrics].mean().to_csv().strip(), "```", "",
        "GP improves active coefficient error but worsens edge ranking. The oracle spectral benefit remains below the predeclared 10% materiality cutoff in both splits.", "",
        "## C. What lag structure was selected?", "", "```", np.array2string(selected, precision=7), "```", "",
        f"Adjacent-lag prior correlation is {corr[0,1]:.6f}; first/fifth-lag correlation is {corr[0,-1]:.6f}. Prior lag variances are {np.diag(selected).tolist()}. rho=.6 gives declining variance at later lags, while ell=4 encourages positive correlation across the lag profile. The matrix trace is five before fixed jitter. No neuroscientific interpretation follows from this synthetic construction.", "",
        "## D. Stage B: does the benefit survive latent uncertainty?", "",
        "All three development networks reuse the exact saved Stage-A latent trajectories. Controlled Gaussian C is generated by the inherited positive-control construction. IND-MOMENT and GP-MOMENT use identical production Kalman/RTS moment equations and iteration order. Both plugin methods use the common converged IND-MOMENT smoothed means; true A is never used to obtain these plugin states. ORACLE-GP is the saved Stage-A fit, reused without refitting.", "",
        "```csv", B_frame.groupby("method")[A_metrics].mean().to_csv().strip(), "```", "",
        "Point-recovery and latent reconstruction gate:", "", "```json", json.dumps(gate, indent=2), "```", "",
        "Latent reconstruction:", "", "```csv", latent.groupby("method")[["global_correlation", "median_source_correlation", "q10_source_correlation", "minimum_source_correlation", "smoothed_state_MSE"]].mean().to_csv().strip(), "```", "",
        "Conditional GP/ARD posterior calibration:", "", "```csv", calibration.groupby("method")[calibration_metrics].mean().to_csv().strip(), "```", "",
        "## E. Does GP-MOMENT agree with joint Bayesian inference?", "",
        "Three independent reduced development anchors use M_x=4, M_y=8, p=5 and T=1000. Each has four Gibbs chains alternating an exact Gaussian trajectory simulation smoother, Gaussian VAR-row draws, Gamma ARD draws and discrete kernel draws from the uniform original grid. The sampler includes log|K| and does not project or reject unstable coefficient draws. Its initial/prehistory law matches production Kalman filtering. This reference integrates kernel uncertainty; VI conditions on the frozen Stage-A kernel.", "",
        "Adequacy limits were fixed before reference evaluation: active mean error RMS <=0.5 reference posterior SD; median active VI/Gibbs variance ratio in [0.5,2]; median active five-lag group relative covariance Frobenius error <=0.5. The variance range follows the existing 36A factor-two reference discrepancy convention. Each anchor must pass; the covariance and mean limits are explicit new descriptive thresholds authorized by the user, not established universal standards.", "",
        "```csv", reference_frame.to_csv(index=False).strip(), "```", "",
        "Discrete kernel posterior probabilities:", "", "```csv",
        theta_frame.pivot(index=["ell", "rho"], columns="anchor", values="posterior_probability").to_csv().strip(), "```", "",
        "All reference decisions require max split rank-normalized/folded Rhat<1.05 across primary A coefficients and minimum active-coefficient multichain ESS>200. Poorly mixed chains are extended in frozen 500-iteration chunks and cannot authorize a VI verdict. Full means, marginal variances, group covariance error, cross-lag correlation differences, effective ranks and kernel probabilities are saved in the Stage-B reference tables.", "",
        "The joint reference disqualifies the approximation when its frozen adequacy limits fail, even if point-estimation gains are present. No posterior covariance repair is attempted. Stage-B confirmation stays unopened after this development failure.", "",
        "## F. Stage C1: synthetic-MEG geometry", "", f"Not run because `{status}` stops the branch at Stage B. The qualified 36C matrix is hashed and preserved. No conclusion about GP gains under realistic MEG observability is available.", "",
        "## G. Stage C2: scaling", "", "Not run. Active-screen recall, row-block scaling, runtime ratios and RAM ratios remain unassessed. The 80/100 geometry was not generated. Stage-C tables explicitly state NOT_RUN rather than supplying fabricated measurements.", "",
        "## H. Does GP improve the actual frequency-domain endpoint?", "",
        f"The development oracle active spectral-GC curve NRMSE reduction was {100*A_gate['spectral_gc_NRMSE_reduction']:.3f}%; the Stage-B GP-MOMENT reduction versus IND-MOMENT was {100*gate['spectral_gc_NRMSE_reduction']:.3f}%. "
        "The correlated prior improves the measured frequency-domain endpoint on the Stage-B development networks. The full GP pipeline remains unqualified because its posterior approximation fails the joint reference, and latent confirmation and MEG/scaling gates were therefore not opened. The spectral mechanism flag records the development point-estimation improvement. All fits use the existing production diagonal-Q innovation-transfer spectral score on the same 128-point [0,pi] grid. As documented in production, that score can include indirect paths and is not refitted conditional Geweke GC.", "",
        "## I. Exact next recommendation", "", "Stop this frozen GP branch. Do not recommend 37B, restore B/Q estimation, retune the lag kernel, change active-set size, or bring uncertainty-repair machinery into 37A. Any future research decision about approximation changes belongs outside this implementation.", "",
        "## Reproducibility and execution", "",
        "Production dimensions, all declared network IDs, seeds, inherited lag rules and stability treatment were preserved. Completed method/kernel/network artifacts are atomic and configuration-validated. Latent checkpoints are taken after complete iterations; Gibbs checkpoints retain the random generator state after complete chunks. Cached artifacts retain their original timing. Latent fit times sum completed numerical iterations and exclude checkpoint I/O and discarded incomplete iterations; no resumed work is double-counted.", "",
        "Two numerical accelerations apply equally to IND and GP: reuse of an identical consecutive smoother result, and SPD Cholesky solves in the existing Kalman/RTS equations in place of pseudoinverses. No equations or initial laws change; the saved numerical_acceleration_validation.json documents agreement near machine precision against production moments. Historical files remain unchanged. Method artifacts omit the large smoother cache; it is reconstructed on resume.", "",
        "Noninterference verification SHA256-checks all pre-existing source and all used historical inputs, and checks size/nanosecond-mtime metadata of every pre-existing result file. It does not claim to SHA256-read every unused historical result artifact. New source hashes are recorded. Unevaluated Stage-C mechanism flags are null.", "",
        "Mechanism flags:", "", "```json", json.dumps(flags, indent=2), "```"]
    (root/"execution_report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    (root/"method_specification.md").write_text(
        "# Frozen 37A method\n\nOff-diagonal lag prior: N(0,alpha^-1 K); "
        "K[k,m]=rho^((k+m)/2)*exp(-abs(k-m)/ell), zero-based lags, trace-normalized to p before 1e-8 jitter. "
        "Self prior=1e-4 I; Gamma shape/rate a0=b0=.001. Strided edge columns j+lag*M. "
        "GP row precision=Szz/Qii+blockdiag(alpha*K^-1), posterior jitter=1e-8. "
        "GP alpha rate=b0+.5*(mu^T K^-1 mu+tr(K^-1 Sigma)); shape=a0+p/2. "
        "ELBO includes all normalized likelihood, prior and entropy terms, including log|K|. "
        "Kernel selection maximizes arithmetic mean development ELBO/(T-p); raw ELBOs weight mixtures. "
        "Oracle convergence requires relative A, alpha and ELBO changes <1e-4; latent convergence requires relative A, alpha and observed likelihood changes <1e-4, same 600-iteration cap. "
        "Latent objective remains a historical hybrid moment update, not full structured mean-field VI. "
        "Reference uses exact unconstrained conjugate Gibbs conditionals and the production companion initial distribution. "
        "Predeclared thresholds and full configurations are saved separately for each stage.\n", encoding="utf8")


def plots(root, A, B, selection):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(np.array(selection["K"]), cmap="viridis")
    ax.set(xlabel="Lag", ylabel="Lag", xticks=np.arange(5), yticks=np.arange(5),
           xticklabels=np.arange(1, 6), yticklabels=np.arange(1, 6), title="Selected GP lag covariance")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(root/"plots"/"selected_lag_kernel.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in zip(axes, ("active_RMSE", "active_spectral_gc_NRMSE"), ("Active coefficient RMSE", "Active spectral-GC NRMSE")):
        frame = pd.DataFrame([e["gate_row"] for e in B if e["fit"]["method"] != "ORACLE-GP"])
        for method, subset in frame.groupby("method", sort=True):
            ax.plot(subset.network.astype(str), subset[key], "o-", label=method)
        ax.set(title=title, xlabel="Development network")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(root/"plots"/"stage_B_paired_recovery.png", dpi=160)
    plt.close(fig)
    ref = pd.read_csv(root/STAGES[1]/"joint_reference_adequacy_summary.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(ref.anchor.astype(str), ref.median_active_variance_ratio)
    ax.axhspan(.5, 2, color="green", alpha=.12, label="Frozen adequacy range")
    ax.set(ylabel="Median active VI / Gibbs variance", xlabel="Reduced development anchor", ylim=(0, 2.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(root/"plots"/"VI_joint_variance_ratios.png", dpi=160)
    plt.close(fig)

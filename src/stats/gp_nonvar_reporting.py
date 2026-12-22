"""37B scientific stop records, unopened-stage tables and historical integrity."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from src.stats.gp_nonvar_support import ROOT, STAGES, inventory, file_hash, atomic_csv, atomic_json
from src.utils.edge_uq_experiment_support import remove_restart_checkpoints


REQUIRED = {
    STAGES[0]: ("analytic_gaussian_reference", "fixed_alpha_sampler_validation", "inferred_alpha_sampler_validation",
               "sampler_convergence", "posterior_mean_comparison", "posterior_covariance_comparison"),
    STAGES[1]: ("reference_manifest", "fixed_theta_method_summary", "fixed_theta_posterior_fidelity",
        "theta_integrated_method_summary", "theta_posterior", "kernel_uncertainty_decomposition",
        "vi_variance_gap_decomposition", "mcmc_diagnostics", "laplace_diagnostics", "posterior_gc_comparison",
        "runtime_summary", "memory_summary"),
    STAGES[2]: ("truth_network_manifest", "dataset_manifest", "coefficient_recovery", "marginal_calibration",
        "group_calibration", "null_edge_inference", "edge_ranking", "spectral_gc_point_recovery",
        "spectral_gc_posterior_calibration", "gibbs_sentinel_comparison", "runtime_summary"),
    STAGES[3]: ("C20_controlled_summary", "C20_meg_summary", "Mx20_point_recovery", "Mx20_posterior_summary",
        "Mx20_runtime", "Mx20_observability_stratified", "C80_geometry_summary", "Mx80_screening",
        "Mx80_active_set_recall", "Mx80_point_recovery", "Mx80_spectral_gc", "Mx80_runtime", "Mx80_memory")}


def read_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def flags_from_results(qualified_A, summaries, decomposition, repeated, scaling):
    eligible = lambda method: bool(summaries) and all(r.get("posterior_faithful", False) for r in summaries
        if r["method"] == method and r["prior"] in ("IND", "GP-FIXED"))
    flags = {"FIXED_ALPHA_NUTS_VALIDATED": qualified_A.get("NUTS", False),
        "FIXED_ALPHA_ESS_VALIDATED": qualified_A.get("ESS", False),
        **{f"{m}_MATCHES_GIBBS": eligible(m) if summaries else None for m in ("NUTS", "ESS", "LAPLACE")},
        "KERNEL_UNCERTAINTY_MATERIAL": any(r["KERNEL_UNCERTAINTY_MATERIAL"] for r in decomposition) if decomposition else None,
        "VI_VARIANCE_GAP_DOMINATED_BY_KERNEL_UNCERTAINTY": None,
        "VI_VARIANCE_GAP_DOMINATED_BY_LATENT_ARD_COUPLING": None,
        "MIXED_VARIANCE_GAP": None,
        "NONVAR_POSTERIOR_CALIBRATED": None,
        "GP_IMPROVES_ACTIVE_A_NONVAR": None, "GP_IMPROVES_LAG_SHAPE_NONVAR": None,
        "GP_IMPROVES_EDGE_RANKING_NONVAR": None, "GP_IMPROVES_SPECTRAL_GC_NONVAR": None,
        "MEG_OBSERVABILITY_REDUCES_NONVAR_GP_GAIN": None,
        "NONVAR_SCALEUP_QUALIFIED": scaling.get("passed", False) if scaling else None}
    if decomposition:
        vi_fixed = np.median([r["VI_fixed_variance_ratio"] for r in decomposition])
        fixed_full = np.median([r["Gibbs_fixed_full_variance_ratio"] for r in decomposition])
        flags["VI_VARIANCE_GAP_DOMINATED_BY_KERNEL_UNCERTAINTY"] = bool(fixed_full < .67 and vi_fixed >= .5)
        flags["VI_VARIANCE_GAP_DOMINATED_BY_LATENT_ARD_COUPLING"] = bool(vi_fixed < .5)
        flags["MIXED_VARIANCE_GAP"] = bool(vi_fixed < .5 and fixed_full < .67)
        flags["variance_gap_aggregation"] = "median active-group ratios across the three reduced anchors; per-anchor table retained"
    if repeated:
        benefit = repeated["GP_versus_IND"]
        calibration_keys = ("all_30_numerical_and_stability", "six_sentinel_references_qualified",
            "coefficient_coverage", "coefficient_zSD", "group_coverage", "mean_D2", "null_FPR",
            "sentinel_TPR_loss", "spectral_GC_coverage", "spectral_GC_zSD")
        flags["NONVAR_POSTERIOR_CALIBRATED"] = all(repeated["gates"][key] for key in calibration_keys)
        flags["STAGE2_COMPOSITE_GATE_PASSED"] = repeated["passed"]
        flags.update(GP_IMPROVES_ACTIVE_A_NONVAR=benefit["active_RMSE_reduction"] >= .10,
            GP_IMPROVES_LAG_SHAPE_NONVAR=benefit["lag_shape_error_reduction"] >= .15,
            GP_IMPROVES_EDGE_RANKING_NONVAR=benefit["AUPRC_increase"] > 0,
            GP_IMPROVES_SPECTRAL_GC_NONVAR=benefit["spectral_GC_NRMSE_reduction"] >= .10)
    for method in ("NUTS", "ESS", "LAPLACE"):
        flags[f"{method}_POSTERIOR_VALIDATED_REDUCED"] = flags[f"{method}_MATCHES_GIBBS"]
        integrated = [r for r in summaries if r["method"] == method and r["prior"] == "GP-THETA"]
        flags[f"{method}_MATCHES_GIBBS_GP_THETA"] = all(r["posterior_faithful"] for r in integrated) if integrated else None
    if scaling and scaling.get("MEG", {}).get("gain_retention"):
        retention = scaling["MEG"]["gain_retention"].values()
        flags["MEG_OBSERVABILITY_REDUCES_NONVAR_GP_GAIN"] = any(v is not None and v < .5 for v in retention)
    flags["unassessed_flag_convention"] = "null means NOT_RUN or not assessable; it does not mean a negative scientific finding"
    return flags


def verify_noninterference():
    before = read_json(ROOT/"historical_inventory.json")
    after = inventory()
    changed = {}
    for kind in before:
        changed[kind] = [p for p, value in before[kind].items() if after[kind].get(p) != value]
    result = {"passed": not any(changed.values()), "changes": changed,
              "historical_source_count": len(before["historical_source_SHA256"]),
              "historical_result_count": len(before["historical_result_size_mtime_ns"]),
              "37A_result_SHA256_count": len(before["all_37A_result_SHA256"]),
              "verification": "all historical sources SHA256; every historical result size/mtime; all 37A results SHA256"}
    atomic_json(result, ROOT/"noninterference_verification.json")
    if not result["passed"]:
        raise RuntimeError("Historical noninterference verification failed; completion marker withheld")
    return result


def ensure_required_outputs(config, completed_stages, primary_status):
    paths = []
    for stage, names in REQUIRED.items():
        reason = f"Scientific gate stopped at {primary_status}; stage was not opened"
        if stage in completed_stages:
            reason = f"No applicable rows or substage not opened; see its stage gate and {primary_status}"
        for name in names:
            path = ROOT/stage/(name+".csv")
            if not path.exists():
                atomic_csv([{"execution_status": "NOT_RUN", "reason": reason}], path)
            paths.append(path)
        cfg = ROOT/stage/"config.json"
        if not cfg.exists():
            atomic_json({"execution_status": "NOT_RUN", "reason": reason, "numerical_configuration": config}, cfg)
        paths.append(cfg)
        gate = ROOT/stage/f"stage_{STAGES.index(stage)}_gate.json"
        if not gate.exists():
            atomic_json({"execution_status": "NOT_RUN", "reason": reason, "passed": None}, gate)
        paths.append(gate)
    path = ROOT/STAGES[1]/"stage_1_method_selection.json"
    if not path.exists():
        atomic_json({"primary": None, "runner_up": None, "execution_status": "NOT_RUN", "reason": primary_status}, path)
    paths.append(path)
    return paths


def archive_excluded_chunks():
    audit = read_json(ROOT/"resume_boundary_correction.json")
    if not audit:
        return
    destination = ROOT/"artifacts"/"resume_cap_excluded_chunks"
    destination.mkdir(exist_ok=True)
    directory = ROOT/"checkpoints"/"0A_370100_IND_ESS_chunks"
    original = audit["original_manifest"]
    names = {c["file"] for r in original["history"].values() for c in r["chunks"] if c["stop"] > 8000}
    names.add(original["state_file"])
    archived = []
    for name in sorted(names):
        source, target = directory/name, destination/name
        if not target.exists():
            shutil.copyfile(source, target)
        archived.append({"file": str(target), "SHA256": file_hash(target)})
    atomic_json({"excluded_from_all_scientific_analyses": True, "files": archived,
                 "retained_per_chain_in_analysis": 8000}, destination/"manifest.json")


def write_report(primary, qualified_A, qualified_B, selection, summaries, decomposition, repeated, scaling):
    # Plain Markdown avoids an optional tabulate dependency.
    def lines(rows, fields):
        return "\n".join("- "+", ".join(f"{key}={row.get(key)}" for key in fields) for row in rows)
    first = pd.read_csv(ROOT/STAGES[0]/"fixed_alpha_sampler_validation.csv").to_dict("records")
    learned = pd.read_csv(ROOT/STAGES[0]/"inferred_alpha_sampler_validation.csv").to_dict("records")
    report = ["# Experiment 37B execution report", f"\nPrimary status: **{primary}**.",
        "\nThe stages below describe work actually executed. NOT_RUN means the preceding scientific gate remained closed.",
        "\n## A. Can the samplers reproduce exact known-state Gaussian posteriors?",
        f"\nAll-network qualification: NUTS={qualified_A.get('NUTS')}; elliptical slice={qualified_A.get('ESS')}.",
        "\n"+lines(first, ("network", "prior", "method", "mean_norm_over_sqrt_trace", "median_marginal_variance_ratio",
                        "median_active_group_covariance_error", "max_active_Rhat", "min_active_bulk_ESS", "passed")),
        f"\nKnown-state learned-alpha qualification: {qualified_B}.",
        "\n"+lines(learned, ("network", "prior", "method", "numerically_qualified",
            "active_mean_standardized_RMSE", "median_active_variance_ratio",
            "median_active_group_covariance_error", "divergence_fraction", "maximum_tree_depth_fraction",
            "E_BFMI_min", "passed", "execution_status")),
        "\nNUTS requires divergence fraction <=0.005, maximum-depth fraction <=0.01, and minimum E-BFMI >=0.30, in addition to active rank-Rhat <1.05 and bulk ESS >200. Oracle posterior fidelity uses the section-19 aggregation; Stage-1 fidelity requires every active edge.",
        "\n## B. Which methods reproduce the reduced joint Gibbs posterior?",
        "\n"+(lines(summaries, ("anchor", "prior", "method", "posterior_faithful", "max_active_Rhat", "min_active_bulk_ESS"))
                if summaries else "NOT_RUN: no method advanced from oracle validation."),
        "\n## C. How much of the 37A VI variance deficit comes from kernel uncertainty?",
        "\n"+(lines(decomposition, ("anchor", "target", "source", "VI_fixed_variance_ratio", "VI_full_variance_ratio",
            "Gibbs_fixed_full_variance_ratio", "KERNEL_UNCERTAINTY_MATERIAL", "variance_gap_mechanism")) if decomposition else "NOT_RUN."),
        "\n## D. Which method is the best accuracy/cost compromise?",
        f"\nSelected primary: {selection.get('primary') if selection else None}; runner-up: {selection.get('runner_up') if selection else None}.",
        "\nSelection requires fidelity and stability on all three anchors under both IND and GP-FIXED, then uses the frozen wall-time/ESS/RAM order.",
        "\n## E. Does the selected posterior have repeated-sampling calibration?",
        "\n"+(json.dumps(repeated["calibration"], indent=2) if repeated else "NOT_RUN: no candidate was promoted to repeated sampling."),
        "\n## F. Does GP structure remain useful under non-variational inference?",
        "\n"+(json.dumps(repeated["GP_versus_IND"], indent=2) if repeated else
                "Unassessed beyond local oracle/reduced comparisons. An inference failure does not invalidate the historical GP point-estimation gains."),
        "\n## G. Does posterior spectral-GC uncertainty calibrate?",
        "\n"+(f"Coverage gate={repeated['gates']['spectral_GC_coverage']}; standardized-error SD gate={repeated['gates']['spectral_GC_zSD']}."
                if repeated else "NOT_RUN: repeated-sampling spectral-GC calibration was not opened. Local Stage-1 GC fidelity is a separate test."),
        "\n## H. Can the selected method handle 20 states / 40 observations?",
        "\n"+(json.dumps(scaling.get("controlled", {}), indent=2) if scaling else "NOT_RUN: earlier gates did not qualify scale-up."),
        "\n## I. Does realistic MEG geometry remove the benefit?",
        "\n"+(json.dumps(scaling.get("MEG", {}), indent=2) if scaling else "NOT_RUN."),
        "\n## J. Can it scale to 80 states / 100 observations?",
        "\n"+(json.dumps(scaling.get("large", {}), indent=2) if scaling else "NOT_RUN."),
        "\n## Reproducibility and implementation checks",
        "\nB,Q,C,R stayed known. Posterior draws were never projected or rejected for stability. No covariance inflation, repair, HFD, LRVB or solver detour was used.",
        "\nImmutable sample chunks and atomically committed manifests preserve complete sampler/RNG state. Restart configuration/source guards remain enforced. Raw successful and failed chains are retained as artifacts.",
        "\nThe resume boundary correction, diagnostic API compatibility adjustment, and correction of the Stage-0B median aggregation rule are documented in separate root audit records. Section 19 uses median active-group covariance error; Stage 1 retains its per-edge requirements. No cutoff was loosened and no raw fits were refitted for this correction. The first failed ESS analysis uses exactly 8,000 retained samples per chain; excess transitions from the corrected scheduling bug are excluded and archived.",
        "\nHistorical noninterference is verified in noninterference_verification.json. Required skipped-stage tables state NOT_RUN. The completion marker records a scientific stopping decision, not execution of every planned stage."]
    (ROOT/"execution_report.md").write_text("\n".join(report)+"\n", encoding="utf8")


def finalize(config, primary, qualified_A, qualified_B, selection=None, summaries=None, decomposition=None, repeated=None, scaling=None):
    summaries, decomposition = summaries or [], decomposition or []
    completed = [STAGES[0]]
    if summaries:
        completed.append(STAGES[1])
    if repeated:
        completed.append(STAGES[2])
    if scaling:
        completed.append(STAGES[3])
    required = ensure_required_outputs(config, completed, primary)
    flags = flags_from_results(qualified_A, summaries, decomposition, repeated, scaling)
    atomic_json(flags, ROOT/"mechanism_flags.json")
    atomic_json({"fixed_alpha_flags": "all six network/prior Gaussian cases must pass",
        "method_MATCHES_GIBBS_flags": "all three reduced anchors, both IND and GP-FIXED; GP-THETA reported separately",
        "NONVAR_POSTERIOR_CALIBRATED": "selected-GP numerical, marginal/group, null-Wald, sentinel, and posterior-GC calibration gates; excludes the independent GP-versus-IND point-benefit gate",
        "STAGE2_COMPOSITE_GATE_PASSED": "all required calibration, comparator-qualification, and GP point-benefit/safety gates",
        "GP_improvement_flags": "Stage-2 paired means: active/GC RMSE reduction >=10%, lag-shape reduction >=15%, positive AUPRC difference",
        "MEG_observability_flag": "at least one positive controlled gain retains less than 50% under realistic MEG",
        "unassessed_flags": "null; not a negative scientific conclusion"}, ROOT/"mechanism_flag_definitions.json")
    decisions = [{"stage": "0A", "method": method, "passed": passed,
                  "status": "QUALIFIED" if passed else "STAGE0_SAMPLER_IMPLEMENTATION_FAILURE"}
                 for method, passed in qualified_A.items()]
    decisions += [{"stage": "0B", "method": method, "passed": passed} for method, passed in qualified_B.items()]
    decisions += [{"stage": "1", "method": (selection or {}).get("primary"), "passed": bool((selection or {}).get("primary")),
                   "status": "EXECUTED" if summaries else "NOT_RUN"},
                  {"stage": "2", "passed": repeated["passed"] if repeated else None, "status": "EXECUTED" if repeated else "NOT_RUN"},
                  {"stage": "3", "passed": scaling["passed"] if scaling else None, "status": "EXECUTED" if scaling else "NOT_RUN"},
                  {"stage": "experiment", "status": primary}]
    atomic_csv(decisions, ROOT/"decision_summary.csv")
    from src.stats.gp_nonvar_plots import save_figures
    figures = save_figures(repeated)
    atomic_json({"figures": figures}, ROOT/"figure_manifest.json")
    sources = [p for folder in ("src", "experiments", "tests", "docs") for p in Path(folder).rglob("*")
               if p.suffix in (".py", ".md") and ("gp_nonvar" in p.name or "experiment_37b" in p.name)]
    historical = read_json(ROOT/"historical_inventory.json")["historical_source_SHA256"]
    atomic_csv([{"path": str(p), "SHA256": file_hash(p), "role": "37B implementation"} for p in sources]+
               [{"path": p, "SHA256": h, "role": "unchanged historical source"} for p, h in historical.items()], ROOT/"source_manifest.csv")
    archive_excluded_chunks()
    verification = verify_noninterference()
    guard = {"stage_3_caps": config["stage_3"], "all_requested_stages_executed": scaling is not None and scaling.get("all_substages_executed", False),
             "completed_stage_groups": completed, "historical_inputs_preserved": verification["passed"],
             "scientific_early_stop": primary != "NONVAR_GP_VALIDATED_READY_FOR_37C", "primary_status": primary,
             "checkpoint_strategy": "immutable appended sample chunks and small atomic manifest; exact RNG/state resume"}
    atomic_json(guard, ROOT/"computational_guard.json")
    write_report(primary, qualified_A, qualified_B, selection, summaries, decomposition, repeated, scaling)
    required += [ROOT/name for name in ("method_specification.md", "source_manifest.csv", "decision_summary.csv",
        "mechanism_flags.json", "computational_guard.json", "noninterference_verification.json", "execution_report.md", "experiment_config.json")]
    if not all(p.is_file() and p.stat().st_size > 0 for p in required):
        raise RuntimeError("Required 37B final outputs missing; completion marker withheld")
    atomic_json({"primary_status": primary, "scientific_early_stop": guard["scientific_early_stop"],
        "completed_stage_groups": completed, "all_requested_stages_executed": guard["all_requested_stages_executed"],
        "required_output_files": len(required), "historical_noninterference_passed": True}, ROOT/"_COMPLETED.json")
    atomic_json({"execution_status": "COMPLETED_SCIENTIFIC_STOP", "primary_status": primary,
                 "completed_stage_groups": completed}, ROOT/"progress_status.json")
    remove_restart_checkpoints(ROOT)
    print(f"37B scientific stopping decision: {primary}", flush=True)

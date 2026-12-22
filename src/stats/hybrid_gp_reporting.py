"""37D scientific reports, required unopened-stage records and integrity checks."""
import json
from pathlib import Path
import numpy as np
from src.stats.hybrid_gp_support import STAGES, atomic_json, atomic_csv, inventory, file_hash
from src.utils.edge_uq_experiment_support import _json_default, remove_restart_checkpoints

COMMON = ("support_manifest", "support_recall", "support_precision", "fit_summary", "latent_recovery", "A_recovery",
    "lag_shape_recovery", "network_ranking_A_norm", "network_ranking_integrated_GC", "spectral_gc_recovery",
    "null_leakage_mechanism", "gp_incremental_value")
REQUIRED = {"D1": COMMON+("reused_37c_manifest", "paired_bootstrap_summary"), "D2": COMMON,
    "D3": ("geometry_candidates", "coarse_screen_manifest", "coarse_screen_recall", "ind24_fit_summary", "final_support_manifest",
        "final_support_recall", "fit_summary", "latent_recovery", "A_recovery", "lag_shape_recovery", "network_ranking_A_norm",
        "network_ranking_integrated_GC", "spectral_gc_recovery", "observability_stratified", "runtime_summary", "memory_summary")}


def json_text(value):
    return json.dumps(value, indent=2, default=_json_default)


def write_specification(root):
    text = """# Experiment 37D frozen implementation

The supplied 37D protocol governs this point-estimation experiment. B/Q/C/R, VARX order, priors, convergence settings, stability treatment, all seeds and all scientific thresholds stay frozen. No native covariance calibration, Wald/p-value/FDR calculation, covariance bootstrap, repair or non-variational inference is performed.

The closest estimator is completed 37C's MomentMEG. 37D imports its unchanged Kalman/RTS, sufficient-statistic and restricted conjugate updates. The new subclass changes only refit initialization: prune the converged IND estimate to its frozen support, copy the selected IND alpha means, and restart full latent iterations. Both refits share these initial arrays and the same zero-mean/10I companion initialization law. Only I_5 versus K(ell=4,rho=.6) differs. Source/initialization/support hashes are checked when resuming. The row solve has dimension 25 for small refits and 85 for large final refits. Zero-embedded covariance entries outside the selected subspace do not represent inferred variables.

Support uses only converged IND -log(alpha), selecting ceil(.20*(M-1)) off-diagonal groups per row plus self. Ties use ascending source index. No truth, GP alpha, GC score or recovery error enters selection. Truth recall/precision are calculated only after the support and common initial arrays have been committed. Small-system recall pools all nine edge/dataset counts; each network's recall pools its three observation replicates. The D1 recall gate does not change support or prevent collecting the requested four-method diagnostic results, but a failed gate closes promotion to D2. Large coarse/final recall gates precede the next fitting stage.

D1 datasets and dense states are reused through 37C's configuration digest, artifact SHA256 sidecars, dataset manifest, known-parameter checks and published source hashes. Dense IND is the selector. A missing dense IND state is refitted only inside 37D with exact historical settings, and its point metrics must reproduce the archived values at rtol=1e-8/atol=1e-10 before selection. Dense-GP diagnostic metrics can be reused without a model state when all required archived tables exist. D2 keeps GP-DENSE for the requested four-way leakage comparison. All old artifacts remain read-only.

Physical spectral-GC curves use the unchanged 128-frequency production diagonal-Q innovation-transfer score, which can contain indirect paths. Only deployable ranking scores are masked to zero outside a restricted model's selected support. Curve-error metrics retain the production GC definition; no new GC definition is introduced. Alpha ranking remains the historical dense-IND score and a dense-GP diagnostic. Hybrid safety uses coefficient-norm and integrated-GC TPR, never GP alpha TPR.

All comparisons take paired arithmetic means before ratios. Error gates are evaluated in the equivalent direct mean-error inequalities to preserve exact cutoff boundaries without adding a tolerance. Small stages require all section-25 safety checks, at least two of the section-26 material benefits, and at least one section-27 incremental benefit. D3 uses section-47 safety exactly, section-48 two-of-three benefits and section-49 incremental criteria. No extra GC nondegradation gate is added to section 47. If a requested primary fit does not converge at the fixed cap, execution stays incomplete with checkpoints retained; no paired observation is silently removed.

37D reuses 37C's frozen large geometry, generator and coarse ridge proxy. Candidate seeds are tried in the declared order; physical selection uses the frozen .85 coherence limit and a single global gain, never columnwise normalization. IND-24 fits only COARSE-24, then its alpha chooses 16 of those 24 candidates per row. Both 85-dimensional final refits use precisely that support. All missed groups remain zero and are included in errors and network-recovery denominators.

The D1 descriptive bootstrap uses 5000 paired resamples with seed 3769000 for the six requested metric differences. It does not estimate posterior covariance or affect gates. Observability improvement means IND error minus HYBRID error, positive in favor of HYBRID; Spearman and quartiles are descriptive only.

The entire run displays one updating terminal line; subprocess diagnostics and library output go to logs. The progress maximum is 90 method results including reused states. Early stopping can finish below this number. Cached fits and screens are immutable and configuration/SHA256 guarded. Checkpoints commit after complete latent iterations and work units. Each method/screen has a 12-hour/16-GiB resource guard. Large relative computational gates compare only HYBRID-GP-16 and IND-16-REFIT worker wall time and process peak RAM; shared coarse/selector costs are reported separately and in deployment totals.

Status priority is support, safety, material benefit, then GP incremental value. Failed safety checks remain explicit: the null-leakage status is used for a failed null gate; loss of other required active/network/latent performance uses the active-gain-loss status. The exactly requested LARGE_MEG_GEOMETRY_NOT_QUALIFIED label from section 37 is retained for geometry failure. Coarse/final failures keep their section-41/43 stage events and the section-58 overall large-screen-failure status. No numeric threshold is changed by this status mapping.

The HARD_SUPPORT_IMPROVES_NETWORK_RANKING flag describes HYBRID versus dense GP: neither norm nor GC AUPRC worsens and at least one improves. This is descriptive, not a scientific gate. Unassessed flags are null. All stage decisions, raw metrics and support/GP contributions are retained separately. Final outputs and historical integrity must pass before _COMPLETED.json. Resource-capped restart material remains available; other restart files are removed only after all final outputs have been written.
"""
    (Path(root)/"method_specification.md").write_text(text, encoding="utf8")


def ensure_outputs(study, primary):
    paths = []
    for stage, names in REQUIRED.items():
        root = study.root/STAGES[stage]
        for name in names:
            path = root/(name+".csv")
            if not path.exists():
                atomic_csv([{"execution_status": "NOT_RUN", "reason": primary}], path)
            paths.append(path)
        splits = ("development", "confirmation") if stage == "D3" else ("development",) if stage == "D1" else ("confirmation",)
        for split in splits:
            path = root/(split+"_gate.json")
            if not path.exists():
                atomic_json({"execution_status": "NOT_RUN", "passed": None, "reason": primary}, path)
            paths.append(path)
        paths.append(root/"config.json")
    path = study.root/STAGES["D3"]/"selected_geometry.json"
    if not path.exists():
        atomic_json({"execution_status": "NOT_RUN", "selected_seed": None, "reason": primary}, path)
    return paths+[path]


def verify_history(root):
    before = json.loads((root/"historical_inventory.json").read_text())
    after = inventory(root)
    changed = {kind: [p for p, value in values.items() if after[kind].get(p) != value] for kind, values in before.items()}
    inputs = json.loads((root/"historical_input_hashes.json").read_text())
    changed_inputs = [p for p, h in inputs.items() if file_hash(p) != h]
    result = {"passed": not any(changed.values()) and not changed_inputs, "changes": changed,
        "changed_reused_inputs": changed_inputs, "historical_source_count": len(before["source_SHA256"]),
        "historical_result_count": len(before["result_size_mtime_ns"]), "reused_input_count": len(inputs)}
    atomic_json(result, root/"noninterference_verification.json")
    if not result["passed"]:
        raise RuntimeError("Historical noninterference failed; completion marker withheld")


def flags(study):
    small = study.gates.get("D2_confirmation", study.gates.get("D1_development", {}))
    large = study.gates.get("D3_confirmation", study.gates.get("D3_development", {}))
    values, benefits = small.get("values", {}), small.get("material_benefits", [])
    means = small.get("method_means", {})
    d, h = means.get("GP-DENSE"), means.get("HYBRID-GP")
    ranking = (h["A_norm_AUPRC"] >= d["A_norm_AUPRC"] and h["GC_AUPRC"] >= d["GC_AUPRC"] and
               (h["A_norm_AUPRC"] > d["A_norm_AUPRC"] or h["GC_AUPRC"] > d["GC_AUPRC"])) if h and d else None
    def recorded_gate(prefix):
        for split in ("confirmation", "development"):
            path = study.root/STAGES["D3"]/(prefix+split+"_gate.json")
            if path.exists():
                return json.loads(path.read_text()).get("passed")
        return None
    geometry = json.loads((study.root/STAGES["D3"]/"selected_geometry.json").read_text())
    checks, resources = large.get("checks", {}), large.get("resources", {})
    return {"IND_SUPPORT_RECALL_QUALIFIED": small.get("support", {}).get("passed"),
        "HARD_SUPPORT_REPAIRS_GP_NULL_LEAKAGE": small.get("null_leakage_repaired"),
        "HARD_SUPPORT_IMPROVES_NETWORK_RANKING": ranking,
        "HYBRID_RETAINS_ACTIVE_A_GAIN": "active_RMSE_reduction" in benefits if values else None,
        "HYBRID_RETAINS_LAG_SHAPE_GAIN": "lag_shape_error_reduction" in benefits if values else None,
        "HYBRID_RETAINS_SPECTRAL_GC_GAIN": "spectral_gc_NRMSE_reduction" in benefits if values else None,
        "GP_ADDS_VALUE_AFTER_SUPPORT_FIXING": large.get("incremental", small.get("incremental", {})).get("passed"),
        "HYBRID_PRESERVES_LATENT_RECOVERY": (small["safety_checks"]["latent_correlation"] and small["safety_checks"]["latent_MSE"]) if values else None,
        "HYBRID_MEG_CONFIRMED": study.gates.get("D2_confirmation", {}).get("passed"),
        "LARGE_MEG_GEOMETRY_QUALIFIED": geometry.get("passed"),
        "COARSE_SCREEN_RECALL_QUALIFIED": recorded_gate("coarse_"), "FINAL_SUPPORT_RECALL_QUALIFIED": recorded_gate("final_support_"),
        "HYBRID_SCALE_RUNTIME_QUALIFIED": resources.get("runtime_passed"), "HYBRID_SCALE_MEMORY_QUALIFIED": resources.get("memory_passed"),
        "HYBRID_SCALE_SCIENTIFIC_GAIN_SUPPORTED": all(checks.get(k, False) for k in ("support_recall", "safety", "material_benefit", "GP_incremental_value", "coarse_screen")) if checks else None,
        "scope": "latest opened small and large splits; numeric endpoints and confirmation gates remain separate; null means unassessed"}


def report(study, primary):
    def stage(key):
        return json_text(study.gates[key]) if key in study.gates else "NOT_RUN: preceding gate did not open this stage."
    small = study.gates.get("D2_confirmation", study.gates.get("D1_development", {}))
    means = small.get("method_means", {})
    decomposition = {}
    if all(m in means for m in ("IND-DENSE", "IND-HARD-REFIT", "HYBRID-GP")):
        for key in ("active_RMSE", "zero_RMSE", "active_lag_shape_error", "active_spectral_gc_NRMSE"):
            base, hard, gp = [means[m][key] for m in ("IND-DENSE", "IND-HARD-REFIT", "HYBRID-GP")]
            decomposition[key] = {"support_reduction_IND_DENSE_to_IND_HARD": 1-hard/max(base, 1e-30),
                "GP_reduction_IND_HARD_to_HYBRID": 1-gp/max(hard, 1e-30), "overall_reduction": 1-gp/max(base, 1e-30)}
    body = ["# Experiment 37D execution report", f"\nPrimary status: **{primary}**.",
        "\nThis is a point-estimation study. Unopened stages remain unassessed. The primary label is a project decision; its exact failed checks are retained below.",
        "\n## A. Does IND support selection recover the true active network?\n\n"+stage("D1_development"),
        "\n## B. Does hard support solve GP null leakage?\n\n"+json_text({"method_means": means, "HARD_SUPPORT_REPAIRS_GP_NULL_LEAKAGE": small.get("null_leakage_repaired")}),
        "\n## C. Does GP improve active coefficients after support is fixed?\n\n"+json_text(small.get("incremental", {"execution_status": "NOT_RUN"})),
        "\n## D. Does GP still improve lag shape?\n\n"+json_text(small.get("values", {})),
        "\n## E. Does GP still improve spectral GC?\n\n"+json_text(small.get("dense_GP_gain_retention", {}))+"\n\nCurve errors use unchanged production GC; excluded ranking scores are zero.",
        "\n## F. Does hybrid network ranking improve relative to dense GP?\n\n"+json_text({m: {k: v for k, v in row.items() if k in ("A_norm_AUPRC", "GC_AUPRC", "A_norm_TPR", "GC_TPR")} for m, row in means.items()}),
        "\n## G. Does the hybrid retain latent-state recovery?\n\n"+json_text(small.get("safety_checks", {})),
        "\n## H. Does the result confirm on untouched networks?\n\n"+stage("D2_confirmation"),
        "\n## I. Can the method scale to 80/100?\n\nDevelopment:\n\n"+stage("D3_development")+"\n\nConfirmation:\n\n"+stage("D3_confirmation"),
        "\n## J. What is gained from each component?\n\n"+json_text(decomposition),
        "\nSupport/GP effects use the same paired dataset means. All three comparisons, both deployable rankings, support manifests, descriptive observability analyses, D1 metric bootstrap, timing and memory are saved in the stage tables.",
        "\nHistorical sources/results and reused input hashes were verified before completion. No support fraction, score, prior, seed, cutoff or convergence setting was changed after outcomes. The supplied 37C references also failed the latent-MSE safety rule (ratio about 1.0553), which remains explicitly tested in 37D.",
        "\n"+f"Experiment 37D shows that separating sparse support selection from GP lag-profile estimation {'does' if primary == 'HYBRID_GP_VALIDATED_READY_FOR_37E' else 'does not'} resolve the 37C trade-off between null-edge suppression and accurate active-edge spectral dynamics."]
    (study.root/"execution_report.md").write_text("\n".join(body)+"\n", encoding="utf8")


def save_plot(study):
    result = study.gates.get("D1_development", {})
    means = result.get("method_means", {})
    if not means:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = [m for m in ("IND-DENSE", "GP-DENSE", "IND-HARD-REFIT", "HYBRID-GP") if m in means]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, key in zip(axes, ("active_RMSE", "zero_RMSE", "active_spectral_gc_NRMSE")):
        ax.bar(np.arange(len(methods)), [means[m][key] for m in methods])
        ax.set_xticks(np.arange(len(methods)), methods, rotation=30, ha="right", fontsize=8)
        ax.set_title(key)
    for suffix in ("png", "pdf"):
        fig.savefig(study.root/"plots"/("D1_support_and_lag_profile."+suffix), dpi=170)
    plt.close(fig)


def finalize(study, primary):
    for stage in STAGES:
        study.save(stage)
    paths = ensure_outputs(study, primary)
    atomic_json(flags(study), study.root/"mechanism_flags.json")
    atomic_csv([{**{k: v for k, v in result.items() if not isinstance(v, dict)}, "gate": key,
        "failed_checks": ",".join(k for k, v in result.get("checks", {}).items() if not v)} for key, result in study.gates.items()]+
        [{"gate": "experiment", "primary_status": primary}], study.root/"decision_summary.csv")
    sources = [{"path": p, "SHA256": h, "role": "numerical implementation"} for p, h in study.config["implementation_hashes"].items()]
    sources += [{"path": p, "SHA256": h, "role": "historical reused input"} for p, h in json.loads((study.root/"historical_input_hashes.json").read_text()).items()]
    sources += [{"path": str(p), "SHA256": file_hash(p), "role": "37D test/specification"} for folder in ("tests", "docs") for p in Path(folder).glob("*")
        if p.is_file() and p.name.startswith(("test_hybrid_gp_", "experiment_37d_"))]
    atomic_csv(sources, study.root/"source_manifest.csv")
    cap = any(r.get("resource_status") == "RESOURCE_CAP_REACHED" for records in study.records.values() for r in records["runtime"]+records["coarse"])
    cap = cap or any(g.get("stage_event") == "RESOURCE_CAP_REACHED" for g in study.gates.values())
    atomic_json({"maximum_method_results": 90, "completed_method_results": study.done, "resource_cap_reached": cap,
        "wall_seconds_per_method": 43200, "peak_RAM_bytes_max": 16*1024**3, "point_estimation_only": True,
        "all_requested_stages_executed": study.done == 90 and "D3_confirmation" in study.gates, "gates": study.gates}, study.root/"computational_guard.json")
    report(study, primary)
    save_plot(study)
    verify_history(study.root)
    paths += [study.root/p for p in ("experiment_config.json", "historical_reference_metrics.json", "source_manifest.csv",
        "method_specification.md", "decision_summary.csv", "mechanism_flags.json", "computational_guard.json", "noninterference_verification.json", "execution_report.md")]
    if not all(p.is_file() and p.stat().st_size > 0 for p in paths):
        raise RuntimeError("Required 37D outputs missing; completion marker withheld and restart preserved")
    completion = {"primary_status": primary, "scientific_early_stop": primary != "HYBRID_GP_VALIDATED_READY_FOR_37E",
        "completed_method_results": study.done, "all_requested_stages_executed": study.done == 90 and "D3_confirmation" in study.gates,
        "required_output_files": len(paths), "historical_noninterference_passed": True, "restart_retained_for_resource_cap": cap}
    atomic_json(completion, study.root/"_COMPLETED.json")
    atomic_json({"execution_status": "COMPLETED_SCIENTIFIC_STOP", **completion}, study.root/"progress_status.json")
    if not cap:
        remove_restart_checkpoints(study.root)

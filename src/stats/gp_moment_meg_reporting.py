"""37C point-only audit records, reports and scientific completion."""
import json
from pathlib import Path
import numpy as np
from src.stats.gp_moment_meg_support import STAGES, REFERENCES, atomic_csv, atomic_json, inventory, file_hash
from src.utils.edge_uq_experiment_support import remove_restart_checkpoints
from src.utils.edge_uq_experiment_support import _json_default


def json_text(value):
    return json.dumps(value, indent=2, default=_json_default)


COMMON_TABLES = ("dataset_manifest", "fit_summary", "convergence_summary", "stability_summary", "latent_recovery",
    "A_recovery", "lag_shape_recovery", "edge_ranking_alpha", "edge_ranking_A_norm", "spectral_gc_recovery",
    "spectral_gc_edge_ranking", "observability_stratified", "observability_mechanism")
REQUIRED = {"C1": COMMON_TABLES+("truth_lineage", "geometry_verification", "paired_bootstrap_summary"),
    "C2": COMMON_TABLES+("geometry_candidates", "geometry_summary", "truth_network_manifest", "screening_summary",
        "screening_active_recall", "active_set_manifest", "runtime_summary", "memory_summary")}


def write_specification(root, config):
    text = """# Experiment 37C frozen implementation

37C evaluates point estimation and network recovery. Native covariance is used only in conjugate moment/ARD updates. No posterior calibration, Wald inference, p-values, FDR, covariance repair, or non-variational sampler is invoked.

The closest estimator is 37A's CachedGPGroupARDLatent. Its initialization, fixed B/Q/C/R, two smoother calls per iteration with exact reuse at identical A, sufficient moments, relative convergence quantities and stability rule are retained. The timed Kalman/RTS equations match the 37A implementation. Maximum iterations are 1200 with unchanged 1e-4 tolerances; crossing iteration 600 is a deterministic continuation, not a new fit. Both methods share these choices. Only the off-diagonal lag-group kernel differs: I_5 versus trace-normalized K(ell=4,rho=.6)+1e-8 I. Self precision remains 1e-4; a0=b0=.001.

C1 reads the hash-verified 37A truth artifacts without regenerating latent states. Only observation noise changes, using the requested NumPy default_rng seeds and unchanged canonical 36C C. Development is completed before opening confirmation. Metrics use converged paired fits; at least eight pairs and eight converged fits per method are required. Stability counts include all numerically completed fits. Unconverged fits remain visible in the output tables.

C2 uses 36C sensor/source/forward/selection functions, with 37C's frozen .85 coherence limit supplied to the inherited selector. Each frozen candidate seed s maps to sensor=s, position=s+1, depth=s+2, orientation=s+3, preserving 37B's first large-geometry construction. Candidate choice is the first passing geometry, without truth-recovery inputs. A single global gain sets the median selected column norm to one; there is no individual column normalization. Latent/B/input generation uses the exact 37A functions and seed offsets. Observation noise uses the separate requested seeds. All seed mappings are registered before execution.

37C screening follows its supplied ridge-proxy formula, rather than 37B's converged-IND posterior anchor. The common top-24-off-diagonal-plus-self set is frozen before either fit. Selected row solves have dimension 125. The full latent Kalman/RTS posterior remains unchanged. Unselected coefficients remain exactly zero, contribute to all errors and point rankings, and have alpha-ranking score -infinity because the restricted model does not infer their alpha variables. Convergence compares only inferred alpha variables. Restricted conditional ELBO entropy/prior terms are evaluated in the selected subspace; observed-data likelihood remains the latent convergence quantity.

The same production diagonal-Q innovation-transfer spectral-GC definition and 128-point grid are used for truth and both estimates. This historical score may include indirect paths. All method comparisons use paired arithmetic means before taking ratios. Candidate-edge observability quartiles use min(source,target observability); repeated boundary values stay in the same quartile. Mechanism improvements are IND error minus GP error, so positive means a GP benefit. Negative Spearman rho means larger benefit at lower observability. Descriptive 5000-resample paired dataset bootstrap intervals are not posterior covariance estimates or scientific gates.

The frozen C1 benefit limits are .1015 active-RMSE, .15 lag-shape and .065 spectral-NRMSE reductions. Historical reference gains are reported separately and never redefine these limits. C2 uses .10, .15 and .10 respectively. All required safety gates apply before promotion; alpha AUPRC alone is not a gate. Development and confirmation use identical thresholds.

Per-fit worker processes write to individual logs. A single terminal bar refreshes in place for the entire run. Resource clocks include initialization, checkpoint writes, fitting and point/GC evaluation across resumes. Shared C2 screening cost is reported separately and charged identically to both methods for time ratios; comparison RAM is the maximum of screening and inference peaks. Each worker enforces the 12-hour/16-GiB guard and preserves its latest complete-iteration checkpoint on interruption/cap. No numerical settings are degraded.

Immutable artifacts are guarded by configuration/source digests and SHA256 sidecars. Model checkpoints use the atomic logical-checkpoint mechanism introduced in 37B, retaining current/previous versions. Completed fits are reused. Terminal scientific failures produce all required output schemas with explicit NOT_RUN records for unopened work. Historical integrity and final outputs are checked before _COMPLETED.json. Resource-capped restart material is retained; ordinary restart material is removed only after successful finalization.

Scientific status labels follow the supplied phase: C1 development safety/benefit failures use GP_MOMENT_POINT_GAIN_FAILS_REALISTIC_MEG, with failed safety checks explicit; confirmation failure uses GP_MOMENT_MEG_GAIN_NOT_CONFIRMED. C2 scientific safety/benefit/convergence failures are reported separately from measured resource failures, and no untested later stage is claimed successful.
"""
    (Path(root)/"method_specification.md").write_text(text, encoding="utf8")


def ensure_outputs(study, primary):
    required = []
    for stage, names in REQUIRED.items():
        path = study.root/STAGES[stage]
        for name in names:
            destination = path/(name+".csv")
            if not destination.exists():
                atomic_csv([{"execution_status": "NOT_RUN", "reason": primary}], destination)
            required.append(destination)
        for split in ("development", "confirmation"):
            destination = path/(split+"_gate.json")
            if not destination.exists():
                atomic_json({"execution_status": "NOT_RUN", "passed": None, "reason": primary}, destination)
            required.append(destination)
        required.append(path/"config.json")
    destination = study.root/STAGES["C2"]/"selected_geometry.json"
    if not destination.exists():
        atomic_json({"execution_status": "NOT_RUN", "selected_seed": None, "reason": primary}, destination)
    required.append(destination)
    return required


def verify_history(root):
    before = json.loads((Path(root)/"historical_inventory.json").read_text())
    after = inventory(root)
    changed = {kind: [p for p, value in values.items() if after[kind].get(p) != value] for kind, values in before.items()}
    protected = json.loads((Path(root)/"historical_input_hashes.json").read_text())
    changed_inputs = [p for p, value in protected.items() if not Path(p).exists() or file_hash(p) != value]
    result = {"passed": not any(changed.values()) and not changed_inputs, "historical_changes": changed,
        "reused_input_hash_changes": changed_inputs, "historical_source_count": len(before["source_SHA256"]),
        "historical_result_count": len(before["result_size_mtime_ns"]), "reused_input_hashes": protected}
    atomic_json(result, Path(root)/"noninterference_verification.json")
    if not result["passed"]:
        raise RuntimeError("Historical files changed; 37C completion marker withheld")
    return result


def flags(study):
    latest = lambda stage: study.gates.get(stage+"_confirmation", study.gates.get(stage+"_development", {}))
    c1, c2 = latest("C1"), latest("C2")
    a, b = c1.get("values", {}), c2.get("values", {})
    observed = [r["Spearman_rho"] for record in study.records.values() for r in record["mechanism"] if np.isfinite(r["Spearman_rho"])]
    signed = float(np.median(observed)) if observed else None
    geometry = study.root/STAGES["C2"]/"selected_geometry.json"
    geom = json.loads(geometry.read_text()) if geometry.exists() else {}
    value = lambda d, key, limit: d[key] >= limit if key in d else None
    return {"GP_MEG_IMPROVES_ACTIVE_A": value(a, "active_RMSE_reduction", .1015),
        "GP_MEG_IMPROVES_LAG_SHAPE": value(a, "lag_shape_error_reduction", .15),
        "GP_MEG_IMPROVES_SPECTRAL_GC": value(a, "spectral_gc_NRMSE_reduction", .065),
        "GP_MEG_PRESERVES_LATENT_RECOVERY": (a["latent_correlation_difference"] >= -.01 and a["latent_MSE_ratio"] <= 1.05) if a else None,
        "GP_MEG_WORSENS_ALPHA_RANKING": a["alpha_AUPRC_difference"] < 0 if a else None,
        "GP_GAIN_STRONGER_LOW_OBSERVABILITY": signed < 0 if signed is not None else None,
        "GP_GAIN_WEAKER_LOW_OBSERVABILITY": signed > 0 if signed is not None else None,
        "LARGE_MEG_GEOMETRY_QUALIFIED": geom.get("passed"),
        "ACTIVE_SET_RECALL_QUALIFIED": c2.get("checks", {}).get("screening"),
        "GP_SCALE_IMPROVES_ACTIVE_A": value(b, "active_RMSE_reduction", .10),
        "GP_SCALE_IMPROVES_LAG_SHAPE": value(b, "lag_shape_error_reduction", .15),
        "GP_SCALE_IMPROVES_SPECTRAL_GC": value(b, "spectral_gc_NRMSE_reduction", .10),
        "GP_SCALE_RUNTIME_QUALIFIED": c2.get("checks", {}).get("runtime"),
        "GP_SCALE_MEMORY_QUALIFIED": c2.get("checks", {}).get("memory"),
        "flag_scope": "latest opened split per stage; confirmation and development remain separately gated; observability flags use median descriptive endpoint rho",
        "unassessed": "null means not assessed, not a negative finding"}


def report(study, primary):
    def result(key):
        value = study.gates.get(key)
        return json_text(value) if value else "NOT_RUN: preceding gate did not open this split."
    c1 = study.gates.get("C1_confirmation", study.gates.get("C1_development", {})).get("values", {})
    retention = {"active_A_retention": c1["active_RMSE_reduction"]/REFERENCES["active_RMSE_reduction"],
        "spectral_GC_retention": c1["spectral_gc_NRMSE_reduction"]/REFERENCES["spectral_gc_NRMSE_reduction"]} if c1 else {"execution_status": "NOT_RUN"}
    mechanism = [r for records in study.records.values() for r in records["mechanism"]]
    geometry_path = study.root/STAGES["C2"]/"selected_geometry.json"
    geometry = geometry_path.read_text() if geometry_path.exists() else "NOT_RUN"
    ranking = [{"stage": stage, **e["ranking_alpha"], "A_norm_AUPRC": e["ranking_A"]["AUPRC"],
        "integrated_GC_AUPRC": e["gc_ranking"]["AUPRC"]} for stage, rec in study.records.items() for e in rec["evaluations"]]
    scope = "All stages passed." if primary == "GP_MOMENT_MEG_AND_SCALE_VALIDATED_READY_FOR_37D" else (
        "The required overall validation was not established. Unopened stages remain unassessed; the project decision is bounded by the recorded failed gate.")
    decision = "does" if primary == "GP_MOMENT_MEG_AND_SCALE_VALIDATED_READY_FOR_37D" else "does not"
    text = ["# Experiment 37C execution report", f"\nPrimary status: **{primary}**.\n\n{scope}",
        "\n## A. Why did we return to GP-MOMENT?\n\n37A showed promising point-estimation gains but uncalibrated native VI covariance. 37B found no promotable non-variational replacement. 37C therefore evaluates GP-MOMENT strictly as a point estimator.",
        "\n## B. What exactly differs between IND and GP?\n\nI_5 is replaced by K(ell=4,rho=.6) within each off-diagonal five-lag prior. All data, initialization, known B/Q/C/R, tolerances, stability treatment, active sets and production spectral-GC definitions are shared.",
        "\n## C. Does GP survive realistic 20x40 MEG geometry?\n\nDevelopment:\n\n"+result("C1_development")+"\n\nConfirmation:\n\n"+result("C1_confirmation"),
        "\n## D. How much of the Stage-B gain survives?\n\n"+json_text(retention)+"\n\nRetention uses the supplied historical reference gains; the frozen C1 gates remain 10.15%, 15%, and 6.50%.",
        "\n## E. What happens to edge ranking?\n\nPoint-estimation quality and sparsity-ranking quality are distinct. Alpha ranking remains primary; coefficient-norm and integrated-GC rankings are secondary. Alpha AUPRC degradation alone is not a failure, but the TPR safety gate applies.\n\n"+json_text(ranking),
        "\n## F. Does observability explain where GP helps?\n\n"+json_text(mechanism)+"\n\nQuartile results are in observability_stratified.csv. No geometry/prior selection uses these descriptive analyses.",
        "\n## G. Does the 80/100 geometry qualify?\n\n"+geometry,
        "\n## H. Does active-set screening retain the true network?\n\n"+json_text(study.records["C2"]["screens"]),
        "\n## I. Can GP-MOMENT scale computationally?\n\n"+json_text(study.records["C2"]["runtime"]),
        "\n## J. Does GP still improve spectral GC at Mx=80?\n\nDevelopment:\n\n"+result("C2_development")+"\n\nConfirmation:\n\n"+result("C2_confirmation"),
        "\n## K. Final project decision\n\n"+f"Experiment 37C shows that GP-structured moment-aware variational estimation {decision} retain a meaningful point-estimation and spectral-Granger-causality advantage under realistic MEG geometry and large-scale conditions.",
        "\n## Reproducibility\n\nAll seeds and numerical/source guards are in experiment_config.json. Reused inputs are SHA256 verified. Historical noninterference is checked before completion. Raw successful and failed fits remain in artifacts. Native covariance was used internally only; no calibrated-UQ claim, p-value, Wald/FDR gate, covariance bootstrap, repair or non-variational inference was performed. The paired metric bootstrap is descriptive.\n"]
    (study.root/"execution_report.md").write_text("\n".join(text), encoding="utf8")


def save_plot(study):
    if not study.records["C1"]["evaluations"]:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    rows = [e["row"] for e in study.records["C1"]["evaluations"]
            if e["row"]["converged"] and e["row"].get("valid_for_comparison", True)]
    for ax, key, title in zip(axes, ("active_RMSE", "active_lag_shape_error", "active_spectral_gc_NRMSE"),
                             ("Active coefficient RMSE", "Lag-shape error", "Spectral-GC NRMSE")):
        labels, means = [], []
        for split in ("development", "confirmation"):
            for method in ("IND-MOMENT", "GP-MOMENT"):
                selected = [r[key] for r in rows if r["split"] == split and r["method"] == method]
                if selected:
                    labels.append(split+"\n"+method)
                    means.append(np.mean(selected))
        ax.bar(np.arange(len(means)), means, color=["#4c78a8" if "IND" in l else "#f58518" for l in labels])
        ax.set_xticks(np.arange(len(means)), labels, rotation=25, ha="right", fontsize=8)
        ax.set_title(title)
    for extension in ("png", "pdf"):
        fig.savefig(study.root/"plots"/("C1_point_recovery."+extension), dpi=170)
    plt.close(fig)


def finalize(study, primary):
    for stage in STAGES:
        study.save(stage)
    required = ensure_outputs(study, primary)
    atomic_json(flags(study), study.root/"mechanism_flags.json")
    decisions = [{"stage": key, **value} for key, value in study.gates.items()]
    atomic_csv([{**{k: v for k, v in row.items() if not isinstance(v, dict)}, "failed_checks": ",".join(k for k, v in row.get("checks", {}).items() if not v)} for row in decisions]+
               [{"stage": "experiment", "primary_status": primary}], study.root/"decision_summary.csv")
    rows = [{"path": p, "SHA256": h, "role": "numerical implementation"} for p, h in study.config["implementation_hashes"].items()]
    rows += [{"path": p, "SHA256": h, "role": "reused historical input"} for p, h in json.loads((study.root/"historical_input_hashes.json").read_text()).items()]
    rows += [{"path": str(p), "SHA256": file_hash(p), "role": "37C verification/specification"}
             for folder in ("tests", "docs") for p in Path(folder).glob("*37c*") if p.is_file()]
    rows += [{"path": str(p), "SHA256": file_hash(p), "role": "37C verification"} for p in Path("tests").glob("test_gp_moment*.py")]
    atomic_csv(rows, study.root/"source_manifest.csv")
    cap = any(r["resource_status"] == "RESOURCE_CAP_REACHED" for rec in study.records.values() for r in rec["runtime"]+rec["screens"])
    atomic_json({"point_estimation_only": True, "maximum_iterations": 1200, "wall_seconds_per_method": 43200,
        "peak_RAM_bytes_max": 16*1024**3, "resource_cap_reached": cap,
        "completed_fit_attempts": study.done, "all_requested_stages_executed": study.done == 48 and "C2_confirmation" in study.gates,
        "all_gates": study.gates}, study.root/"computational_guard.json")
    report(study, primary)
    save_plot(study)
    verify_history(study.root)
    required += [study.root/p for p in ("experiment_config.json", "source_manifest.csv", "method_specification.md",
        "historical_reference_metrics.json", "decision_summary.csv", "mechanism_flags.json", "computational_guard.json",
        "noninterference_verification.json", "execution_report.md")]
    if not all(p.is_file() and p.stat().st_size > 0 for p in required):
        raise RuntimeError("Required final 37C outputs missing; checkpoint retained")
    completion = {"primary_status": primary, "scientific_early_stop": primary != "GP_MOMENT_MEG_AND_SCALE_VALIDATED_READY_FOR_37D",
        "all_requested_stages_executed": study.done == 48 and "C2_confirmation" in study.gates,
        "completed_fit_attempts": study.done, "required_output_files": len(required), "historical_noninterference_passed": True,
        "restart_retained_for_resource_cap": cap}
    atomic_json(completion, study.root/"_COMPLETED.json")
    atomic_json({"execution_status": "COMPLETED_SCIENTIFIC_STOP", **completion}, study.root/"progress_status.json")
    if not cap:
        remove_restart_checkpoints(study.root)

"""37E reports keep development selection separate from confirmation validation."""
import json
from pathlib import Path
from src.stats.high_recall_support import STAGES, atomic_json, atomic_csv, inventory, file_hash
from src.utils.edge_uq_experiment_support import _json_default, remove_restart_checkpoints

COMMON = ("support_manifest", "support_recall", "support_precision", "fit_summary", "latent_recovery", "A_recovery",
    "lag_shape_recovery", "network_ranking_A_norm", "network_ranking_integrated_GC", "spectral_gc_recovery",
    "gp_incremental_value", "runtime_summary", "memory_summary", "paired_bootstrap_summary")


def write_specification(root):
    (Path(root)/"method_specification.md").write_text("""# Experiment 37E frozen implementation

This point-estimation experiment changes only the IND support rule from 37D. Known B/Q/C/R, data seeds, priors, kernel, convergence, stability projection and production spectral GC remain unchanged. Completed experiments are read-only.

Phase 1 loads the nine saved converged development IND-DENSE fits. Exactly ALPHA_K4..K8, ANORM_K4..K8 and UNION_M2..M4 are audited, without fitting, filtering, smoothing or new GC. Self groups are retained. Equal scores use ascending source index. UNION is a set union without padding. Recall pools edge counts across replicates, then networks. Eligibility requires aggregate recall >=.95, every network >=.90 and maximum off-diagonal size <=8. Selection minimizes mean size (ties within 1e-12), then maximizes minimum-network recall, aggregate recall and precision, then minimizes rule ID lexicographically. No post-hoc rescue is allowed. The selected JSON bytes and SHA256 are immutable.

Phase 2 reuses development IND-DENSE and fits only IND-HARD-REFIT and HYBRID-GP. Both receive identical pruned A, selected IND alpha means and support hashes. The unchanged 37D equations alternate full Kalman/RTS, sufficient statistics, A and alpha updates. The new constructor permits variable-length row lists for UNION without padding or changing any update equation. Excluded coefficients remain exactly zero. Maximum row solve dimension is 45 versus dense 100. Physical GC retains indirect paths; only deployable edge ranking scores are zeroed outside support.

Development must reproduce the Phase-1 support sets and pooled metrics exactly. All seven safety checks, two of three material benefits and one incremental GP benefit are required, with the supplied cutoffs. The historical dense-GP null ratio is diagnostic. Confirmation opens only after development scientific gates pass. Confirmation IND-DENSE fits once as baseline and selector, without truth evaluation or GC. All nine supports freeze before truth recall is evaluated. A failed confirmation support gate closes restricted fitting; support is never enlarged. Otherwise the same scientific gates are applied. Confirmation is mandatory for scientific validation because selection used development truth.

The descriptive paired bootstrap uses 5000 resamples separately for development and confirmation, seeds 3779000 and 3779001, on six requested metric differences. There is no native covariance, posterior calibration, Wald/FDR, non-variational inference or 80-source scaling.

Each new dataset/method has a 12-hour wall and 16-GiB peak-RAM cap. Confirmation IND fitting and deferred evaluation share one combined wall budget. Relative efficiency uses the median of nine paired HYBRID/IND-HARD refit ratios separately in each split; both splits must satisfy <=2.5 for wall time and RAM for final validation. Shared selector costs are reported separately. Development science opens confirmation even if relative efficiency fails; confirmed science with failed efficiency receives the prescribed inefficient status. Absolute caps and nonconvergence leave execution incomplete with restart material retained.

One terminal progress line updates in place. Logs receive library and worker output. Configuration/source hashes guard all artifacts and model checkpoints. Complete iterations and dataset/method work units commit atomically; resume cannot duplicate finished fitting or reset resource budgets. Final required outputs and historical integrity precede completion and restart cleanup. Unopened outputs explicitly say NOT_RUN; unassessed mechanism flags are null.
""", encoding="utf8")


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
    return result


def flags(study):
    dev, conf = study.gates.get("DEV", {}), study.gates.get("CONF", {})
    science = conf if "values" in conf else dev
    means, benefits, values = science.get("method_means", {}), science.get("material_benefits", []), science.get("values", {})
    family = study.selected.get("score_family")
    resources = [g["resources"] for g in (dev, conf) if "resources" in g]
    return {"HIGH_RECALL_SCREEN_FOUND": study.gates["P1"]["passed"],
        "HIGH_RECALL_SCREEN_CONFIRMED": conf.get("support", {}).get("passed"),
        **{f"{f}_SCORE_SELECTED": family == f for f in ("ALPHA", "ANORM", "UNION")},
        "HIGH_RECALL_SCREEN_PRESERVES_NULL_REPAIR": dev.get("null_leakage_repaired"),
        "HYBRID_RETAINS_ACTIVE_A_GAIN": "active_RMSE_reduction" in benefits if values else None,
        "HYBRID_RETAINS_LAG_SHAPE_GAIN": "lag_shape_error_reduction" in benefits if values else None,
        "HYBRID_RETAINS_SPECTRAL_GC_GAIN": "spectral_gc_NRMSE_reduction" in benefits if values else None,
        "GP_ADDS_VALUE_AFTER_HIGH_RECALL_SCREEN": science.get("incremental", {}).get("passed"),
        "HYBRID_PRESERVES_LATENT_RECOVERY": all(science["safety_checks"][k] for k in ("latent_correlation", "latent_MSE")) if values else None,
        "HYBRID_IMPROVES_A_NORM_RANKING": means["HYBRID-GP"]["A_norm_AUPRC"] > means["IND-DENSE"]["A_norm_AUPRC"] if values else None,
        "HYBRID_IMPROVES_GC_RANKING": means["HYBRID-GP"]["GC_AUPRC"] > means["IND-DENSE"]["GC_AUPRC"] if values else None,
        "HYBRID_RUNTIME_QUALIFIED": all(r["runtime_passed"] for r in resources) if resources else None,
        "HYBRID_MEMORY_QUALIFIED": all(r["memory_passed"] for r in resources) if resources else None,
        "scientific_flag_scope": "confirmation" if "values" in conf else "development" if values else "unassessed",
        "efficiency_scope": "all assessed splits; final success requires both splits"}


def ensure_outputs(study, primary):
    paths = [study.root/STAGES["P1"]/p for p in ("config.json", "candidate_rules.csv", "support_rule_dataset_metrics.csv",
        "support_rule_network_metrics.csv", "support_rule_aggregate_metrics.csv", "support_size_summary.csv", "selected_screen_rule.json", "phase_1_gate.json")]
    for phase in ("DEV", "CONF"):
        root = study.root/STAGES[phase]
        for name in COMMON+(("null_leakage_repair",) if phase == "DEV" else ()):
            path = root/(name+".csv")
            if not path.exists():
                atomic_csv([{"execution_status": "NOT_RUN", "reason": primary}], path)
            paths.append(path)
        for name in ("selected_screen_rule", "development_gate" if phase == "DEV" else "confirmation_gate")+(("support_reproduction_check",) if phase == "DEV" else ()):
            path = root/(name+".json")
            if not path.exists():
                atomic_json({"execution_status": "NOT_RUN", "passed": None, "reason": primary}, path)
            paths.append(path)
        paths.append(root/"config.json")
    return paths


def report(study, primary):
    dump = lambda value: json.dumps(value, indent=2, default=_json_default)
    dev, conf = study.gates.get("DEV", {}), study.gates.get("CONF", {})
    science = conf if "values" in conf else dev
    old = json.loads((study.root/"historical_reference_metrics.json").read_text())
    succeeded = primary in ("HIGH_RECALL_HYBRID_VALIDATED_READY_FOR_37F", "HIGH_RECALL_HYBRID_VALID_BUT_COMPUTATIONALLY_INEFFICIENT")
    text = f"""# Experiment 37E execution report

Primary status: {primary}. Completed audit/method units: {study.done}/171.

## A. Why did 37D fail?
The hybrid mechanism passed its point-estimation gates, but the top-4 IND support had inadequate recall. Historical support: {dump(old['37D_support'])}

## B. Which screening rules were tested?
{', '.join(r['rule_id'] for r in study.config['candidate_rules'])}. All 13 were declared before auditing.

## C. What screen was selected?
{dump(study.selected)}

## D. Was the repair obtained without new fitting?
Phase 1 used only saved, converged development IND-DENSE artifacts. No fit, filter, smoother or new GC was called. {dump(study.gates['P1'])}

## E. Does wider support recreate GP null leakage?
Development safety: {dump(dev.get('safety_checks', 'NOT_RUN'))}. Historical dense-GP null ratio: {dev.get('historical_dense_GP_null_ratio', 'NOT_RUN')}. Null-repair diagnostic: {dev.get('null_leakage_repaired', 'NOT_RUN')}.

## F. Does GP add value after fixing support?
Development incremental gains: {dump(dev.get('incremental', 'NOT_RUN'))}. Confirmation: {dump(conf.get('incremental', 'NOT_RUN'))}.

## G. Are active A, lag profile and spectral GC improved?
Each endpoint and its gate: {dump(science.get('values', 'NOT_RUN'))}. Material benefits: {dump(science.get('material_benefits', 'NOT_RUN'))}.

## H. Is network ranking preserved or improved?
Method means include A-norm and integrated-GC TPR and AUPRC: {dump(science.get('method_means', 'NOT_RUN'))}.

## I. Does the frozen screen generalize?
Confirmation support recall (evaluated before restricted fitting): {dump(conf.get('support', 'NOT_RUN'))}.
Confirmation scientific decision: {dump(conf.get('checks', 'NOT_RUN'))}. Confirmation is mandatory for validation; development truth selected the rule.

## J. What is the computational cost?
Maximum selected row dimension: {study.selected.get('maximum_row_dimension', 'NOT_SELECTED')} versus dense 100. Development resources: {dump(dev.get('resources', 'NOT_RUN'))}. Confirmation resources: {dump(conf.get('resources', 'NOT_RUN'))}. Per-method timing and memory tables include shared selector costs separately. No 80-source fits belong to 37E.

Experiment 37E shows that replacing the overly aggressive top-4 IND screen with a frozen high-recall candidate screen {'does' if succeeded else 'does not'} preserve the null-control advantage of hard sparsity while retaining the GP improvement in active-edge lag dynamics and spectral Granger causality.
"""
    (study.root/"execution_report.md").write_text(text, encoding="utf8")


def finalize(study, primary):
    for phase in study.records:
        study.save(phase)
    paths = ensure_outputs(study, primary)
    atomic_json(flags(study), study.root/"mechanism_flags.json")
    atomic_csv([{"gate": k, "passed": v.get("passed"), "failed_checks": ','.join(n for n, ok in v.get("checks", {}).items() if not ok)}
        for k, v in study.gates.items()]+[{"gate": "experiment", "primary_status": primary}], study.root/"decision_summary.csv")
    sources = [{"path": p, "SHA256": h, "role": "numerical implementation"} for p, h in study.config["implementation_hashes"].items()]
    sources += [{"path": p, "SHA256": h, "role": "historical reused input"} for p, h in json.loads((study.root/"historical_input_hashes.json").read_text()).items()]
    sources += [{"path": str(p), "SHA256": file_hash(p), "role": "37E tests/specification"} for folder in ("tests", "docs") for p in Path(folder).glob("*")
        if p.is_file() and p.name.startswith(("test_high_recall_", "experiment_37e_"))]
    atomic_csv(sources, study.root/"source_manifest.csv")
    complete = "values" in study.gates.get("CONF", {})
    atomic_json({"maximum_work_units": 171, "completed_work_units": study.done, "all_requested_stages_executed": complete,
        "wall_seconds_per_method": 43200, "peak_RAM_bytes_max": 16*1024**3, "point_estimation_only": True,
        "gates": study.gates}, study.root/"computational_guard.json")
    report(study, primary)
    verify_history(study.root)
    paths += [study.root/p for p in ("experiment_config.json", "historical_reference_metrics.json", "source_manifest.csv", "method_specification.md",
        "decision_summary.csv", "mechanism_flags.json", "computational_guard.json", "noninterference_verification.json", "execution_report.md")]
    if not all(p.is_file() and p.stat().st_size > 0 for p in paths):
        raise RuntimeError("Required 37E outputs missing; restart preserved")
    completion = {"primary_status": primary, "completed_work_units": study.done, "all_requested_stages_executed": complete,
        "scientific_early_stop": not complete, "required_output_files": len(paths), "historical_noninterference_passed": True}
    atomic_json(completion, study.root/"_COMPLETED.json")
    atomic_json({"execution_status": "COMPLETED", **completion}, study.root/"progress_status.json")
    remove_restart_checkpoints(study.root)

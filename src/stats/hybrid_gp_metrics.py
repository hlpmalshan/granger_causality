"""37D point metrics and gates; unselected deployable GC scores are zero."""
from types import SimpleNamespace
import time
import numpy as np
from src.stats.gp_ard_diagnostics import coefficient_metrics, spectral_metrics, production_spectra
from src.stats.edge_uq_reporting import correlation
from src.stats.gp_moment_meg_metrics import point_ranking
from src.ssm.synthetic_meg_geometry import geometry_summary
from src.stats.hybrid_gp_support import REFERENCES


def evaluate(data, fit, meta, true_spectra=None, n_frequencies=128):
    m = len(data["Q"])
    off = ~np.eye(m, dtype=bool)
    alpha = np.asarray(fit["alpha_mean"]).copy()
    alpha[off&~fit["retained"]] = np.inf
    adapter = SimpleNamespace(A_mean_matrices_=fit["A"], n_states=m, alpha_mean_=alpha)
    recovery, _, edges = coefficient_metrics(adapter, data, meta)
    ranking_alpha = point_ranking(data["mask"][off], -np.log(alpha[off]), meta, "negative_log_alpha_mean; diagnostic for GP")
    norm = np.linalg.norm(fit["A"], axis=0)
    norm[~fit["retained"]] = 0.
    ranking_A = point_ranking(data["mask"][off], norm[off], meta, "lag_vector_norm; excluded=0")
    started = time.perf_counter()
    omega = np.linspace(0, np.pi, n_frequencies)
    gc, gc_edges, spectra = spectral_metrics(adapter, data, meta, omega, true_spectra)
    integral = np.trapezoid(spectra, omega, axis=0)
    integral[~fit["retained"]] = 0.
    gc_rank = point_ranking(data["mask"][off], integral[off], meta, "integrated_production_transfer_GC; excluded score=0")
    gc_seconds = time.perf_counter()-started
    estimate, truth = fit["state_mean"], data["x"]
    per_source = np.array([correlation(estimate[:, j], truth[:, j]) for j in range(m)])
    latent = {**meta, "global_correlation": correlation(estimate, truth),
        "median_source_correlation": float(np.median(per_source)), "q10_source_correlation": float(np.quantile(per_source, .1)),
        "minimum_source_correlation": float(np.min(per_source)), "smoothed_state_MSE": float(np.mean((estimate-truth)**2))}
    _, observability, _ = geometry_summary(data["C"], data["R"])
    edge_obs = np.minimum(observability[:, None], observability[None, :])
    quartiles = np.searchsorted(np.quantile(edge_obs[off], [.25, .5, .75]), edge_obs, side="right")+1
    gc_by_edge = {(e["target"], e["source"]): e for e in gc_edges}
    for edge in edges:
        pair = edge["target"], edge["source"]
        edge.update(edge_observability=float(edge_obs[pair]), observability_quartile=int(quartiles[pair]),
            spectral_gc_curve_NRMSE=gc_by_edge[pair]["spectral_gc_curve_NRMSE"] if pair in gc_by_edge else np.nan)
    strata = []
    for q in range(1, 5):
        active = [e for e in edges if e["observability_quartile"] == q and e["true_active"]]
        strata.append({**meta, "observability_quartile": q, "active_edges": len(active),
            "active_RMSE": float(np.sqrt(np.mean([e["edge_lag_vector_error"]**2/5 for e in active]))) if active else np.nan,
            "active_lag_shape_error": float(np.mean([e["lag_shape_error"] for e in active])) if active else np.nan,
            "active_spectral_gc_NRMSE": float(np.mean([e["spectral_gc_curve_NRMSE"] for e in active])) if active else np.nan})
    row = {**meta, **recovery, **latent, **gc,
        **{key: ranking_alpha[key] for key in ("ROC_AUC", "AUPRC", "TPR_at_empirical_FPR_le_0p05", "precision_at_empirical_FPR_le_0p05")},
        "A_norm_TPR": ranking_A["TPR_at_empirical_FPR_le_0p05"], "GC_TPR": gc_rank["TPR_at_empirical_FPR_le_0p05"],
        "A_norm_AUPRC": ranking_A["AUPRC"], "GC_AUPRC": gc_rank["AUPRC"],
        "converged": fit["converged"], "unstable_raw_final_fit": fit["last_iteration"]["spectral_radius_before_projection"] >= 1.,
        "n_iter": fit["n_iter"], "final_radius": fit["final_radius"]}
    return {"row": row, "A_recovery": recovery, "latent": latent, "ranking_alpha": ranking_alpha,
        "ranking_A": ranking_A, "spectral": gc, "gc_ranking": gc_rank, "edges": edges,
        "gc_edges": gc_edges, "observability": strata, "spectral_GC_seconds": gc_seconds,
        "A_norm_scores": norm, "integrated_GC_scores": integral}


def support_gate(rows, aggregate=.90, per_network=.85):
    if not rows:
        return {"passed": False, "reason": "No support audits available", "per_network": {}}
    pooled = {}
    for row in rows:
        values = pooled.setdefault(row["network"], [0, 0, 0])
        for k, key in enumerate(("active_retained", "active_total", "selected_offdiag")):
            values[k] += row[key]
    per = {n: {"active_retained": v[0], "active_total": v[1], "selected_offdiag": v[2],
        "recall": v[0]/max(v[1], 1), "precision": v[0]/max(v[2], 1)} for n, v in pooled.items()}
    retained, total, selected = [sum(v[k] for v in pooled.values()) for k in range(3)]
    recall, precision = retained/max(total, 1), retained/max(selected, 1)
    return {"passed": bool(recall >= aggregate and all(v["recall"] >= per_network for v in per.values())),
        "aggregate_recall": recall, "aggregate_precision": precision, "per_network": per,
        "aggregate_recall_min": aggregate, "per_network_recall_min": per_network,
        "aggregation": "pool active edge/dataset counts; per-network audits pool its observation replicates"}


def panels(evaluations, large=False, expected=None):
    methods = ("IND-24", "IND-16-REFIT", "HYBRID-GP-16") if large else ("IND-DENSE", "IND-HARD-REFIT", "HYBRID-GP")
    grouped = {}
    for e in evaluations:
        r = e["row"]
        grouped.setdefault((r["network"], r["replicate"]), {})[r["method"]] = e
    ordered = [v for _, v in sorted(grouped.items())]
    if (expected is not None and len(ordered) != expected) or any(
        m not in p or not p[m]["row"]["converged"] or not p[m]["row"].get("valid_for_comparison", True) for p in ordered for m in methods):
        raise RuntimeError("37D_PRIMARY_FIT_INCOMPLETE: every requested primary paired fit must converge; no dataset was dropped")
    return ordered, methods


def compare(evaluations, support_rows, config, large=False, expected=9, runtime=None):
    paired, methods = panels(evaluations, large, expected)
    baseline, hard, hybrid = methods
    mean = lambda method, key: float(np.mean([p[method]["row"][key] for p in paired]))
    reduction = lambda reference, key: 1-mean(hybrid, key)/max(mean(reference, key), 1e-30)
    values = {"active_RMSE_reduction": reduction(baseline, "active_RMSE"),
        "lag_shape_error_reduction": reduction(baseline, "active_lag_shape_error"),
        "spectral_gc_NRMSE_reduction": reduction(baseline, "active_spectral_gc_NRMSE"),
        "null_RMSE_increase": -reduction(baseline, "zero_RMSE"),
        "A_norm_TPR_difference": mean(hybrid, "A_norm_TPR")-mean(baseline, "A_norm_TPR"),
        "GC_TPR_difference": mean(hybrid, "GC_TPR")-mean(baseline, "GC_TPR"),
        "latent_correlation_difference": mean(hybrid, "global_correlation")-mean(baseline, "global_correlation"),
        "latent_MSE_ratio": mean(hybrid, "smoothed_state_MSE")/max(mean(baseline, "smoothed_state_MSE"), 1e-30),
        "spectral_gc_ratio": mean(hybrid, "active_spectral_gc_NRMSE")/max(mean(baseline, "active_spectral_gc_NRMSE"), 1e-30),
        "unstable_count_increase": sum(int(p[hybrid]["row"]["unstable_raw_final_fit"])-int(p[baseline]["row"]["unstable_raw_final_fit"]) for p in paired)}
    safety = {"null_RMSE": mean(hybrid, "zero_RMSE") <= 1.10*mean(baseline, "zero_RMSE"),
        "A_norm_TPR": mean(hybrid, "A_norm_TPR") >= mean(baseline, "A_norm_TPR")-.03,
        "GC_TPR": mean(hybrid, "GC_TPR") >= mean(baseline, "GC_TPR")-.05,
        "latent_correlation": mean(hybrid, "global_correlation") >= mean(baseline, "global_correlation")-.01,
        "latent_MSE": mean(hybrid, "smoothed_state_MSE") <= 1.05*mean(baseline, "smoothed_state_MSE"),
        "stability": values["unstable_count_increase"] <= 0}
    if not large:
        safety["spectral_gc_nondegradation"] = values["spectral_gc_ratio"] <= 1.
    benefit_limits = {"active_RMSE_reduction": .10, "lag_shape_error_reduction": .15, "spectral_gc_NRMSE_reduction": .10 if large else .075}
    error_keys = {"active_RMSE_reduction": "active_RMSE", "lag_shape_error_reduction": "active_lag_shape_error", "spectral_gc_NRMSE_reduction": "active_spectral_gc_NRMSE"}
    benefits = [key for key, limit in benefit_limits.items() if mean(hybrid, error_keys[key]) <= (1-limit)*mean(baseline, error_keys[key])]
    incremental = {"active_RMSE_reduction": reduction(hard, "active_RMSE"),
        "lag_shape_error_reduction": reduction(hard, "active_lag_shape_error"),
        "spectral_gc_NRMSE_reduction": reduction(hard, "active_spectral_gc_NRMSE")}
    incremental["passed"] = bool(mean(hybrid, "active_RMSE") <= .95*mean(hard, "active_RMSE") or
        mean(hybrid, "active_lag_shape_error") <= .90*mean(hard, "active_lag_shape_error") or
        mean(hybrid, "active_spectral_gc_NRMSE") <= .95*mean(hard, "active_spectral_gc_NRMSE"))
    support = support_gate(support_rows)
    checks = {"support_recall": support["passed"], "safety": bool(all(safety.values())),
              "material_benefit": len(benefits) >= 2, "GP_incremental_value": incremental["passed"]}
    method_means = {m: {key: mean(m, key) for key in ("active_RMSE", "zero_RMSE", "active_lag_shape_error", "active_spectral_gc_NRMSE",
        "A_norm_TPR", "GC_TPR", "A_norm_AUPRC", "GC_AUPRC", "global_correlation", "smoothed_state_MSE")} for m in methods}
    dense_gp = None
    if not large and all("GP-DENSE" in p and p["GP-DENSE"]["row"]["converged"] for p in paired):
        dense_gp = {key: mean("GP-DENSE", key) for key in method_means[baseline]}
        method_means["GP-DENSE"] = dense_gp
    repaired = (mean(hybrid, "zero_RMSE") <= 1.10*mean(baseline, "zero_RMSE") and
        mean(hybrid, "zero_RMSE") <= .85*dense_gp["zero_RMSE"]) if dense_gp else None
    resources = {}
    if large:
        if runtime is None:
            raise ValueError("Large comparison requires measured refit resources")
        measured = {(r["network"], r["method"]): r for r in runtime}
        tr, mr = [], []
        for p in paired:
            n = p[baseline]["row"]["network"]
            a, b = measured[n, hard], measured[n, hybrid]
            tr.append(b["wall_seconds"]/max(a["wall_seconds"], 1e-30))
            mr.append(b["peak_RAM_bytes"]/max(a["peak_RAM_bytes"], 1))
        resources = {"median_runtime_ratio": float(np.median(tr)), "median_RAM_ratio": float(np.median(mr)),
            "runtime_passed": bool(np.median(tr) <= 2.5), "memory_passed": bool(np.median(mr) <= 2.5)}
        checks.update(runtime=resources["runtime_passed"], memory=resources["memory_passed"],
                      absolute_resources=all(r["resource_status"] == "WITHIN_CAPS" for r in runtime))
    return {"passed": bool(all(checks.values())), "checks": checks, "safety_checks": safety, "values": values,
        "support": support, "paired_datasets": len(paired), "material_benefits": benefits, "incremental": incremental,
        "null_leakage_repaired": repaired, "method_means": method_means, "resources": resources,
        "dense_GP_gain_retention": {key: values[key]/value for key, value in REFERENCES.items() if key in values and key.endswith("reduction")}}


def development_status(result):
    if not result["checks"]["support_recall"]:
        return "HYBRID_SUPPORT_RECALL_INADEQUATE"
    if not result["checks"]["safety"]:
        return ("HYBRID_RETAINS_GAIN_BUT_NULL_LEAKAGE_PERSISTS" if not result["safety_checks"]["null_RMSE"]
                else "HYBRID_FIXES_NULL_LEAKAGE_BUT_LOSES_ACTIVE_GAIN")
    if not result["checks"]["material_benefit"]:
        return "HYBRID_FIXES_NULL_LEAKAGE_BUT_LOSES_ACTIVE_GAIN"
    if not result["checks"]["GP_incremental_value"]:
        return "HARD_SUPPORT_HELPS_BUT_GP_REFIT_ADDS_NO_VALUE"
    return None


def bootstrap(evaluations, seed=3769000, samples=5000):
    paired, methods = panels(evaluations, expected=9)
    baseline, _, hybrid = methods
    draws = np.random.default_rng(seed).integers(0, len(paired), (samples, len(paired)))
    rows = []
    for key in ("active_RMSE", "zero_RMSE", "active_lag_shape_error", "active_spectral_gc_NRMSE", "A_norm_AUPRC", "GC_AUPRC"):
        delta = np.array([p[hybrid]["row"][key]-p[baseline]["row"][key] for p in paired])
        means = delta[draws].mean(axis=1)
        rows.append({"metric": key, "HYBRID_minus_IND_mean_difference": float(delta.mean()), "lower95": float(np.quantile(means, .025)),
            "upper95": float(np.quantile(means, .975)), "paired_datasets": len(paired), "resamples": samples, "seed": seed,
            "interpretation": "descriptive paired point-metric bootstrap; no covariance or gate inference"})
    return rows


def mechanism(evaluations, large=False):
    paired, methods = panels(evaluations, large)
    base, _, hybrid = methods
    values = []
    for p in paired:
        other = {(e["target"], e["source"]): e for e in p[hybrid]["edges"]}
        for edge in p[base]["edges"]:
            if edge["true_active"]:
                values.append((edge, other[edge["target"], edge["source"]]))
    return [{"metric": key, "active_edge_dataset_pairs": len(values),
        "Spearman_rho": correlation([a["edge_observability"] for a, b in values], [a[key]-b[key] for a, b in values], rank=True) if values else np.nan,
        "improvement_definition": "IND error minus HYBRID error; positive favors HYBRID; descriptive only"}
        for key in ("edge_lag_vector_error", "lag_shape_error", "spectral_gc_curve_NRMSE")]

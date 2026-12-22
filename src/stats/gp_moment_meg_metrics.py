"""Point-estimation metrics and frozen 37C gates. No covariance-based inference."""
from types import SimpleNamespace
import time
import numpy as np
from src.stats.gp_ard_diagnostics import coefficient_metrics, spectral_metrics, production_spectra
from src.stats.edge_uq_reporting import correlation, ranking_metrics
from src.ssm.synthetic_meg_geometry import geometry_summary
from src.gc.spectral_varx_gc import integrate_spectral_score


def point_ranking(labels, scores, meta, kind):
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    result = {**meta, "score_type": kind, **ranking_metrics(labels, scores)}
    operating = []
    for threshold in np.r_[np.inf, np.unique(scores)[::-1]]:
        selected = scores >= threshold
        tp, fp = int(np.sum(selected&labels)), int(np.sum(selected&~labels))
        if fp/max(int((~labels).sum()), 1) <= .05:
            operating.append((tp/max(int(labels.sum()), 1), tp/max(tp+fp, 1)))
    best = max(t for t, _ in operating)
    result["precision_at_empirical_FPR_le_0p05"] = max(p for t, p in operating if t == best)
    return result


def evaluate(data, fit, meta, true_spectra=None, n_frequencies=128):
    m = len(data["Q"])
    alpha = np.asarray(fit["alpha_mean"]).copy()
    off = ~np.eye(m, dtype=bool)
    # An excluded group is fixed at zero and has no fitted ARD variable.
    # Its ranking score is -infinity, below every fitted group.
    alpha[off&~fit["retained"]] = np.inf
    adapter = SimpleNamespace(A_mean_matrices_=fit["A"], n_states=m, alpha_mean_=alpha)
    recovery, _, edges = coefficient_metrics(adapter, data, meta)
    alpha_score = -np.log(alpha[off])
    ranking_alpha = point_ranking(data["mask"][off], alpha_score, meta, "negative_log_alpha_mean; excluded=-infinity")
    ranking_A = point_ranking(data["mask"][off], np.linalg.norm(fit["A"], axis=0)[off], meta, "lag_vector_norm")
    gc_started = time.perf_counter()
    omega = np.linspace(0, np.pi, n_frequencies)
    gc, gc_edges, spectra = spectral_metrics(adapter, data, meta, omega, true_spectra)
    integral = np.trapezoid(spectra, omega, axis=0)
    gc_rank = point_ranking(data["mask"][off], integral[off], meta, "integrated_production_transfer_GC")
    gc_seconds = time.perf_counter()-gc_started
    estimate, truth = fit["state_mean"], data["x"]
    per_source = np.array([correlation(estimate[:, j], truth[:, j]) for j in range(m)])
    latent = {**meta, "global_correlation": correlation(estimate, truth),
        "median_source_correlation": float(np.median(per_source)), "q10_source_correlation": float(np.quantile(per_source, .1)),
        "minimum_source_correlation": float(np.min(per_source)), "smoothed_state_MSE": float(np.mean((estimate-truth)**2))}
    _, observability, _ = geometry_summary(data["C"], data["R"])
    edge_obs = np.minimum(observability[:, None], observability[None, :])
    cuts = np.quantile(edge_obs[off], [.25, .5, .75])
    quartiles = np.searchsorted(cuts, edge_obs, side="right")+1
    gc_by_edge = {(e["target"], e["source"]): e for e in gc_edges}
    for edge in edges:
        pair = edge["target"], edge["source"]
        edge["edge_observability"] = float(edge_obs[pair])
        edge["observability_quartile"] = int(quartiles[pair])
        edge["spectral_gc_curve_NRMSE"] = gc_by_edge[pair]["spectral_gc_curve_NRMSE"] if pair in gc_by_edge else np.nan
    strata = []
    for q in range(1, 5):
        values = [e for e in edges if e["observability_quartile"] == q]
        active = [e for e in values if e["true_active"]]
        null = [e for e in values if not e["true_active"]]
        group_rmse = lambda rows: float(np.sqrt(np.mean([e["edge_lag_vector_error"]**2/5 for e in rows]))) if rows else np.nan
        strata.append({**meta, "observability_quartile": q, "candidate_edges": len(values), "active_edges": len(active),
            "null_edges": len(null), "active_RMSE": group_rmse(active), "zero_RMSE": group_rmse(null),
            "active_lag_shape_error": float(np.mean([e["lag_shape_error"] for e in active])) if active else np.nan,
            "active_spectral_gc_NRMSE": float(np.mean([e["spectral_gc_curve_NRMSE"] for e in active])) if active else np.nan})
    row = {**meta, **recovery, **latent, **gc,
        **{key: ranking_alpha[key] for key in ("ROC_AUC", "AUPRC", "TPR_at_empirical_FPR_le_0p05", "precision_at_empirical_FPR_le_0p05")},
        "converged": fit["converged"], "unstable_raw_final_fit": fit["last_iteration"]["spectral_radius_before_projection"] >= 1.,
        "n_iter": fit["n_iter"], "final_radius": fit["final_radius"]}
    return {"row": row, "A_recovery": recovery, "latent": latent, "ranking_alpha": ranking_alpha,
        "ranking_A": ranking_A, "spectral": gc, "gc_ranking": gc_rank, "edges": edges,
        "gc_edges": gc_edges, "observability": strata, "spectral_GC_seconds": gc_seconds}


def paired_rows(evaluations):
    by = {}
    for e in evaluations:
        row = e["row"]
        by.setdefault((row["network"], row["replicate"]), {})[row["method"]] = row
    return [v for _, v in sorted(by.items()) if set(v) == {"IND-MOMENT", "GP-MOMENT"}
            and all(r["converged"] and r.get("valid_for_comparison", True) for r in v.values())]


def gate(evaluations, stage, config, expected_pairs, runtime=None, screening=None):
    pairs = paired_rows(evaluations)
    counts = {m: sum(e["row"]["converged"] for e in evaluations if e["row"]["method"] == m)
              for m in ("IND-MOMENT", "GP-MOMENT")}
    minimum = 8 if stage == "C1" else expected_pairs
    checks = {"convergence": min(counts.values(), default=0) >= minimum and len(pairs) >= minimum}
    if not pairs:
        return {"passed": False, "checks": checks, "counts": counts, "valid_pairs": 0,
                "material_benefits": [], "reason": "No converged method pairs", "values": {}}
    ind, gp = [[p[m] for p in pairs] for m in ("IND-MOMENT", "GP-MOMENT")]
    mean = lambda rows, key: float(np.mean([r[key] for r in rows]))
    reduction = lambda key: 1-mean(gp, key)/max(mean(ind, key), 1e-30)
    values = {"active_RMSE_reduction": reduction("active_RMSE"), "lag_shape_error_reduction": reduction("active_lag_shape_error"),
        "spectral_gc_NRMSE_reduction": reduction("active_spectral_gc_NRMSE"), "null_RMSE_increase": -reduction("zero_RMSE"),
        "TPR_difference": mean(gp, "TPR_at_empirical_FPR_le_0p05")-mean(ind, "TPR_at_empirical_FPR_le_0p05"),
        "latent_correlation_difference": mean(gp, "global_correlation")-mean(ind, "global_correlation"),
        "latent_MSE_ratio": mean(gp, "smoothed_state_MSE")/max(mean(ind, "smoothed_state_MSE"), 1e-30),
        "spectral_gc_ratio": mean(gp, "active_spectral_gc_NRMSE")/max(mean(ind, "active_spectral_gc_NRMSE"), 1e-30),
        "unstable_final_count_increase": sum(r["unstable_raw_final_fit"] for r in gp)-sum(r["unstable_raw_final_fit"] for r in ind),
        "alpha_AUPRC_difference": mean(gp, "AUPRC")-mean(ind, "AUPRC")}
    limits = config["limits"]
    checks.update(null_RMSE=values["null_RMSE_increase"] <= limits["null_RMSE_increase_max"],
        TPR=values["TPR_difference"] >= limits["TPR_difference_min"],
        latent_correlation=values["latent_correlation_difference"] >= limits["latent_correlation_difference_min"],
        stability=values["unstable_final_count_increase"] <= 0,
        spectral_gc_nondegradation=values["spectral_gc_ratio"] <= limits["spectral_gc_ratio_max"])
    # Count final unstable raw fits on every available fit, including invalid pairs.
    all_counts = {m: sum(e["row"]["unstable_raw_final_fit"] for e in evaluations if e["row"]["method"] == m)
                  for m in ("IND-MOMENT", "GP-MOMENT")}
    checks["stability"] = all_counts["GP-MOMENT"] <= all_counts["IND-MOMENT"]
    values["unstable_final_count_increase"] = all_counts["GP-MOMENT"]-all_counts["IND-MOMENT"]
    if stage == "C1":
        checks["latent_MSE"] = values["latent_MSE_ratio"] <= limits["C1_latent_MSE_ratio_max"]
    criteria = {"active_RMSE_reduction": limits[stage+"_active_reduction_min"],
        "lag_shape_error_reduction": limits[stage+"_lag_reduction_min"],
        "spectral_gc_NRMSE_reduction": limits[stage+"_GC_reduction_min"]}
    benefits = [key for key, threshold in criteria.items() if values[key] >= threshold]
    safety = bool(all(checks.values()))
    if stage == "C2":
        if screening is None or runtime is None:
            raise ValueError("C2 requires screening and measured runtime/memory records")
        total = sum(s["active_total"] for s in screening)
        recall = sum(s["active_retained"] for s in screening)/max(total, 1)
        checks["screening"] = recall >= .95 and all(s["active_recall"] >= .90 for s in screening) and len(screening) == expected_pairs
        records = {(r["network"], r["method"]): r for r in runtime}
        tr, mr = [], []
        for pair in pairs:
            n = pair["IND-MOMENT"]["network"]
            i, g = records[n, "IND-MOMENT"], records[n, "GP-MOMENT"]
            tr.append(g["comparison_wall_seconds"]/max(i["comparison_wall_seconds"], 1e-30))
            mr.append(g["peak_RAM_bytes"]/max(i["peak_RAM_bytes"], 1))
        values.update(screening_recall=recall, median_runtime_ratio=float(np.median(tr)), median_RAM_ratio=float(np.median(mr)))
        checks.update(runtime=values["median_runtime_ratio"] <= 2.5, memory=values["median_RAM_ratio"] <= 2.5,
            absolute_resources=all(r.get("resource_status") == "WITHIN_CAPS" for r in runtime))
    checks["material_benefit"] = bool(benefits)
    return {"passed": bool(all(checks.values())), "safety_passed": safety, "checks": checks, "values": values,
        "counts": counts, "valid_pairs": len(pairs), "expected_pairs": expected_pairs, "material_benefits": benefits,
        "aggregation": "paired arithmetic means, then ratios; stability counts include all fits"}


def paired_bootstrap(evaluations, seed, samples=5000):
    pairs = paired_rows(evaluations)
    if not pairs:
        return []
    indices = np.random.default_rng(seed).integers(0, len(pairs), (samples, len(pairs)))
    rows = []
    for key in ("active_RMSE", "active_lag_shape_error", "active_spectral_gc_NRMSE"):
        differences = np.array([p["GP-MOMENT"][key]-p["IND-MOMENT"][key] for p in pairs])
        boot = differences[indices].mean(axis=1)
        rows.append({"metric": key, "GP_minus_IND_mean_difference": float(differences.mean()),
            "lower95": float(np.quantile(boot, .025)), "upper95": float(np.quantile(boot, .975)),
            "paired_datasets": len(pairs), "resamples": samples, "seed": seed,
            "interpretation": "descriptive paired dataset bootstrap; not posterior covariance or a scientific gate"})
    return rows


def mechanism(evaluations):
    selected = {(e["row"]["network"], e["row"]["replicate"], e["row"]["method"]): e for e in evaluations
                if e["row"]["converged"] and e["row"].get("valid_for_comparison", True)}
    values = []
    for n, rep, method in selected:
        if method != "IND-MOMENT" or (n, rep, "GP-MOMENT") not in selected:
            continue
        a = selected[n, rep, method]
        b = {(r["target"], r["source"]): r for r in selected[n, rep, "GP-MOMENT"]["edges"]}
        for edge in a["edges"]:
            if edge["true_active"]:
                other = b[edge["target"], edge["source"]]
                values.append((edge, other))
    rows = []
    for key in ("edge_lag_vector_error", "lag_shape_error", "spectral_gc_curve_NRMSE"):
        obs = [a["edge_observability"] for a, b in values]
        improvements = [a[key]-b[key] for a, b in values]
        rows.append({"metric": key, "n_active_edge_dataset_pairs": len(values),
            "Spearman_rho": correlation(obs, improvements, rank=True) if values else np.nan,
            "improvement_definition": "IND error minus GP error; positive favors GP",
            "interpretation": "descriptive mechanism only; negative rho means larger GP benefit at lower observability"})
    return rows

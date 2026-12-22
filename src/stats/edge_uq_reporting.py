"""Network-level calibration, covariance comparisons and paired inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, pearsonr, spearmanr
from src.stats.scalable_debiased_varx_network import compute_confusion_metrics


def relative(a, b):
    return float(np.linalg.norm(np.asarray(a)-b)/max(np.linalg.norm(b), 1e-30))


def correlation(a, b, rank=False):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    valid = np.isfinite(a)&np.isfinite(b)
    if valid.sum() < 3 or np.std(a[valid]) == 0 or np.std(b[valid]) == 0:
        return np.nan
    return float((spearmanr if rank else pearsonr)(a[valid], b[valid]).statistic)


def ranking_metrics(truth, score):
    """Canonical ROC/AUPRC definitions, with stable tied-score ordering."""
    truth, score = np.asarray(truth, bool), np.asarray(score, float)
    points = [compute_confusion_metrics(truth, score >= threshold)
              for threshold in np.r_[np.inf, np.unique(score)[::-1]]]
    fpr, tpr = [np.array([r[k] for r in points]) for k in ("fpr", "tpr")]
    order = np.argsort(-score, kind="mergesort"); labels = truth[order]
    return {"ROC_AUC": float(np.trapezoid(tpr, fpr)),
            "AUPRC": float(np.sum(np.cumsum(labels)/np.arange(1, len(labels)+1)*labels)
                           / max(labels.sum(), 1)),
            "TPR_at_empirical_FPR_le_0p05": float(np.max(tpr[fpr <= .05]))}


def point_recovery(model, data, meta):
    a, truth = np.asarray(model.A_mean_matrices_), np.asarray(data["A"])
    m = a.shape[1]; off = np.broadcast_to(~np.eye(m, dtype=bool), a.shape)
    active = np.broadcast_to(data["mask"], a.shape); zero = off&~active
    error = a-truth
    row = {**meta, "A_center": "A_VB",
        "A_relative_frobenius_error": relative(a, truth),
        "A_offdiag_relative_frobenius_error": relative(a[off], truth[off]),
        "A_diagonal_relative_frobenius_error": relative(a[~off], truth[~off]),
        "active_RMSE": float(np.sqrt(np.mean(error[active]**2))),
        "active_bias": float(np.mean(error[active])),
        "zero_RMSE": float(np.sqrt(np.mean(error[zero]**2))),
        "zero_mean_absolute_estimate": float(np.mean(abs(a[zero]))),
        **ranking_metrics(data["mask"][~np.eye(m, dtype=bool)],
                          np.linalg.norm(a, axis=0)[~np.eye(m, dtype=bool)])}
    b = {**meta, "B_relative_error": relative(np.asarray(model.B_matrices), data["B"]),
         "B_correlation": correlation(model.B_matrices, data["B"])}
    q = {**meta, "Q_relative_error": relative(model.Q, data["Q"])}
    latent = {**meta, "smoothed_state_MSE": float(np.mean((model.smoothed_state_mean_-data["x"])**2)),
              "smoothed_state_correlation": float(np.mean([
                  correlation(model.smoothed_state_mean_[:, j], data["x"][:, j]) for j in range(m)]))}
    return row, b, q, latent


def covariance_groups(row_covariances, p, m):
    out = np.empty((m, m, p, p))
    for i in range(m):
        for j in range(m):
            columns = np.arange(p)*m+j
            out[i, j] = row_covariances[i][np.ix_(columns, columns)]
    return out


def coefficient_summary(frame, metadata):
    rows = []
    for kind, f in frame.groupby("coefficient_type", sort=False):
        valid = f.covariance_usable.to_numpy(bool)
        z = f.loc[valid, "standardized_error"].to_numpy()
        az = abs(z)
        rows.append({**metadata, "coefficient_type": kind, "n_coefficients": len(f),
            "finite_covariance_fraction": float(valid.mean()),
            "coverage_95": float(f.ci95_contains_true.mean()),
            "coverage_95_among_usable": float(f.loc[valid, "ci95_contains_true"].mean()),
            "mean_interval_width": float(f.interval_width.mean()),
            "median_interval_width": float(f.interval_width.median()),
            "mean_z": float(np.mean(z)) if len(z) else np.nan,
            "SD_z": float(np.std(z)) if len(z) else np.nan,
            "robust_z_scale": float(1.4826*np.median(abs(z-np.median(z)))) if len(z) else np.nan,
            "median_abs_z": float(np.median(az)) if len(z) else np.nan,
            **{f"q{q}_abs_z": float(np.percentile(az, q)) if len(z) else np.nan for q in (90, 95, 99)}})
    return rows


def evaluate_method(data, point_A, covariance, center, method, meta,
                    interval_bounds=None, evaluated_pairs=None):
    """Evaluate coefficients/groups, retaining failures in coverage denominators.

    Each summary row is one network. Coefficients are descriptive observations,
    never resampling units for a method-level claim.
    """
    truth = np.asarray(data["A"]); p, m, _ = truth.shape
    coefficient_rows, group_rows = [], []
    pairs = list(evaluated_pairs) if evaluated_pairs is not None else [
        (i, j) for i in range(m) for j in range(m)]
    for i, j in pairs:
        cov, mu, true = covariance[i, j], center[:, i, j], truth[:, i, j]
        kind = "diagonal" if i == j else ("offdiag_nonzero" if data["mask"][i, j] else "offdiag_zero")
        finite = np.isfinite(cov).all() and np.isfinite(mu).all()
        eigen = np.linalg.eigvalsh(cov) if finite else np.full(p, np.nan)
        usable = finite and eigen[0] > 0
        se = np.sqrt(np.maximum(np.diag(cov), 0)) if usable else np.full(p, np.nan)
        lower, upper = (mu-1.96*se, mu+1.96*se) if interval_bounds is None else (
            interval_bounds[0][:, i, j], interval_bounds[1][:, i, j])
        for lag in range(p):
            coefficient_rows.append({**meta, "covariance_estimator": method,
                "target": i, "source": j, "lag": lag+1, "coefficient_type": kind,
                "A_VB": point_A[lag, i, j], "inferential_center": mu[lag],
                "true_value": true[lag], "posterior_sd": se[lag],
                "signed_error": mu[lag]-true[lag], "absolute_error": abs(mu[lag]-true[lag]),
                "standardized_error": (mu[lag]-true[lag])/se[lag] if usable else np.nan,
                "ci95_lower": lower[lag], "ci95_upper": upper[lag],
                "ci95_contains_true": bool(usable and lower[lag] <= true[lag] <= upper[lag]),
                "interval_width": upper[lag]-lower[lag], "covariance_usable": bool(usable)})
        if i == j:
            continue
        err = mu-true
        d2 = float(err @ np.linalg.solve(cov, err)) if usable else np.nan
        wald = float(mu @ np.linalg.solve(cov, mu)) if usable else np.nan
        group_rows.append({**meta, "covariance_estimator": method, "target": i, "source": j,
            "edge_group_type": "true_edge_group" if data["mask"][i, j] else "false_edge_group",
            "true_link": bool(data["mask"][i, j]), "covariance_usable": bool(usable),
            "raw_PSD": bool(finite and eigen[0] >= -1e-12),
            "mahalanobis_D2": d2, "D2_below_chi2_95_df_p": bool(usable and d2 <= chi2.ppf(.95, p)),
            "group_covariance_trace": float(np.trace(cov)),
            "minimum_covariance_eigenvalue": eigen[0], "maximum_covariance_eigenvalue": eigen[-1],
            "Wald_statistic": wald, "Wald_p_value": float(chi2.sf(wald, p)) if usable else np.nan,
            "detected_alpha_0p05": bool(usable and wald > chi2.ppf(.95, p))})
    coeff, groups = pd.DataFrame(coefficient_rows), pd.DataFrame(group_rows)
    cm = {**meta, "covariance_estimator": method}
    calibration = coefficient_summary(coeff, cm)
    group_summary = []
    for kind, f in groups.groupby("edge_group_type", sort=False):
        group_summary.append({**cm, "edge_group_type": kind, "n_groups": len(f),
            "group_coverage_95": float(f.D2_below_chi2_95_df_p.mean()),
            "mean_mahalanobis_D2": float(f.mahalanobis_D2.mean()),
            "median_mahalanobis_D2": float(f.mahalanobis_D2.median()),
            "mean_covariance_trace": float(f.group_covariance_trace.mean()),
            "min_covariance_eigenvalue": float(f.minimum_covariance_eigenvalue.min()),
            "max_covariance_eigenvalue": float(f.maximum_covariance_eigenvalue.max()),
            "finite_covariance_fraction": float(f.covariance_usable.mean()),
            "PSD_covariance_fraction": float(f.raw_PSD.mean())})
    detection = {**cm, **compute_confusion_metrics(groups.true_link, groups.detected_alpha_0p05),
        "finite_covariance_fraction": float(groups.covariance_usable.mean()),
        "inferential_center": "beta_db" if method.endswith("-db") else "A_VB",
        "primary_edge_test": method.endswith("-db") if method.startswith("M2") else True}
    if groups.covariance_usable.all():
        detection.update(ranking_metrics(groups.true_link, groups.Wald_statistic))
    else:
        detection["TPR_at_empirical_FPR_le_0p05"] = np.nan
    return {"coefficient_calibration": calibration, "group_calibration": group_summary,
            "edge_detection": [detection], "coefficient_details": coefficient_rows,
            "group_details": group_rows}


def compare_covariances(covariance, reference, ordinary, method, reference_name, meta,
                        pairs=None):
    m = covariance.shape[0]
    pairs = pairs if pairs is not None else [(i, j) for i in range(m) for j in range(m) if i != j]
    rows, a_se, b_se, inflation_a, inflation_b = [], [], [], [], []
    for i, j in pairs:
        a, b, vb = covariance[i, j], reference[i, j], ordinary[i, j]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        ea, eb = np.linalg.eigvalsh(a), np.linalg.eigvalsh(b)
        sa, sb = np.sqrt(np.diag(a)), np.sqrt(np.diag(b))
        loga, logb = np.linalg.slogdet(a), np.linalg.slogdet(b)
        rows.append({**meta, "covariance_estimator": method, "reference": reference_name,
            "target": i, "source": j, "relative_Frobenius_difference": relative(a, b),
            "trace_ratio": float(np.trace(a)/np.trace(b)),
            "trace_difference": float(np.trace(a)-np.trace(b)),
            "log_determinant_difference": float(loga[1]-logb[1]) if loga[0] > 0 and logb[0] > 0 else np.nan,
            "minimum_eigenvalue_ratio": float(ea[0]/eb[0]) if eb[0] > 0 else np.nan,
            "maximum_eigenvalue_ratio": float(ea[-1]/eb[-1]) if eb[-1] > 0 else np.nan,
            "coefficient_SE_ratio_median": float(np.median(sa/sb)),
            "interval_width_ratio_median": float(np.median(sa/sb)),
            "variance_ratio_median": float(np.median(np.diag(a)/np.diag(b)))})
        a_se.extend(sa); b_se.extend(sb)
        inflation_a.extend(np.diag(a)/np.diag(vb)); inflation_b.extend(np.diag(b)/np.diag(vb))
    summary = {**meta, "covariance_estimator": method, "reference": reference_name,
        "n_compared_groups": len(rows), "SE_spearman": correlation(a_se, b_se, True),
        "network_mean_SE_method": float(np.mean(a_se)) if rows else np.nan,
        "network_mean_SE_reference": float(np.mean(b_se)) if rows else np.nan,
        "SE_Pearson": correlation(a_se, b_se), "interval_width_correlation": correlation(a_se, b_se),
        "variance_inflation_Pearson": correlation(inflation_a, inflation_b),
        "variance_inflation_spearman": correlation(inflation_a, inflation_b, True),
        "variance_ratio_median": float(np.median((np.asarray(a_se)/np.asarray(b_se))**2)) if rows else np.nan,
        "relative_Frobenius_difference_mean": float(np.mean([r["relative_Frobenius_difference"] for r in rows])) if rows else np.nan}
    return rows, summary


def paired_network_bootstrap(a, b, metric, n_resamples=5000, seed=360099):
    """Strict network pairing. NaNs are reported, not silently dropped."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Paired network vectors must have identical 1D shapes")
    difference = a-b
    if not np.isfinite(difference).all() or not len(a):
        return {"metric": metric, "n_networks": len(a), "n_resamples": n_resamples,
                "status": "unusable_missing_network_metric", "paired_mean_difference": np.nan,
                "paired_median_difference": np.nan, "mean_CI95_lower": np.nan,
                "mean_CI95_upper": np.nan, "median_CI95_lower": np.nan, "median_CI95_upper": np.nan}
    rng = np.random.default_rng(seed)
    samples = difference[rng.integers(0, len(a), size=(n_resamples, len(a)))]
    mean_ci, median_ci = [np.quantile(v, [.025, .975]) for v in (
        samples.mean(axis=1), np.median(samples, axis=1))]
    return {"metric": metric, "n_networks": len(a), "n_resamples": n_resamples,
            "status": "success", "paired_mean_difference": float(difference.mean()),
            "paired_median_difference": float(np.median(difference)),
            "mean_CI95_lower": float(mean_ci[0]), "mean_CI95_upper": float(mean_ci[1]),
            "median_CI95_lower": float(median_ci[0]), "median_CI95_upper": float(median_ci[1])}


def method_network_metrics(calibration, groups, detection, split, method):
    c, g, d = [frame.loc[(frame.split == split)&(frame.covariance_estimator == method)]
               for frame in (calibration, groups, detection)]
    active = c.loc[c.coefficient_type == "offdiag_nonzero"].set_index("true_network_id")
    ag = g.loc[g.edge_group_type == "true_edge_group"].set_index("true_network_id")
    dg = d.set_index("true_network_id")
    result = active[["coverage_95", "SD_z", "finite_covariance_fraction"]].rename(
        columns={"coverage_95": "active_coverage", "SD_z": "active_zSD"})
    result["active_group_coverage"] = ag.group_coverage_95
    result["active_D2"] = ag.mean_mahalanobis_D2
    result["zero_FPR"] = dg.fpr
    result["finite_covariance_fraction"] = np.minimum(result.finite_covariance_fraction,
                                                       dg.finite_covariance_fraction)
    result["PSD_covariance_fraction"] = g.groupby("true_network_id").PSD_covariance_fraction.min()
    return result.sort_index()


def choose_development_scope(calibration, groups, detection, config, bread):
    """Freeze a loss-based choice, prefer simpler statistically tied scopes.

    Loss = |coverage-.95| + |zSD-1| + |group coverage-.95| + FPR.
    Choose the first eligible scope, upgrading only for a paired network
    loss improvement whose 95% bootstrap CI excludes zero. No ranking metric
    participates. This rule is fixed before confirmation data are processed.
    """
    records, metrics = [], {}
    for scope in ("A", "AB", "ABQ"):
        method = "M2-"+scope
        f = method_network_metrics(calibration, groups, detection, "development", method)
        db = method_network_metrics(calibration, groups, detection, "development", method+"-db")
        b = bread.loc[(bread.split == "development")&(bread.scope == scope)]
        raw_failure_fraction = float((b.row_minimum_eigenvalue <= 0).mean())
        solve_failure_fraction = float(((b.row_numerical_rank != b.row_dimension)
                                        | b.row_solve_status.str.startswith("failed")).mean())
        eligible = bool(f.active_coverage.mean() >= .85 and .75 <= f.active_zSD.mean() <= 1.5
                        and db.zero_FPR.mean() <= .07 and f.finite_covariance_fraction.min() == 1
                        and f.PSD_covariance_fraction.min() >= .99 and solve_failure_fraction == 0)
        loss = abs(f.active_coverage-.95)+abs(f.active_zSD-1)+abs(f.active_group_coverage-.95)+db.zero_FPR
        metrics[scope] = (f, loss)
        records.append({"scope": scope, "primary_HAC_bandwidth": config["primary_HAC_bandwidth"],
            "active_coverage": float(f.active_coverage.mean()), "active_zSD": float(f.active_zSD.mean()),
            "zero_FPR": float(db.zero_FPR.mean()), "active_group_coverage": float(f.active_group_coverage.mean()),
            "finite_covariance_fraction": float(f.finite_covariance_fraction.min()),
            "PSD_covariance_fraction": float(f.PSD_covariance_fraction.min()),
            "raw_indefinite_bread_fraction": raw_failure_fraction,
            "singular_or_failed_bread_fraction": solve_failure_fraction,
            "development_loss": float(loss.mean()), "development_gate_passed": eligible})
    eligible = [r["scope"] for r in records if r["development_gate_passed"]]
    # When no method passes, still freeze a candidate to measure its failure
    # prospectively; never mislabel this fallback as a successful development gate.
    selected = eligible[0] if eligible else min(records, key=lambda r: (
        np.nan_to_num(r["development_loss"], nan=np.inf), len(r["scope"])))["scope"]
    for scope in eligible[1:]:
        baseline = metrics[selected][1]
        candidate = metrics[scope][1].reindex(baseline.index)
        paired = paired_network_bootstrap(candidate, baseline, "development_loss",
                                           config["network_bootstrap_resamples"])
        next(r for r in records if r["scope"] == scope).update(paired)
        if paired["mean_CI95_upper"] < 0:
            selected = scope
    for scope, baseline_scope in (("AB", "A"), ("ABQ", "AB")):
        baseline = metrics[baseline_scope][1]
        candidate = metrics[scope][1].reindex(baseline.index)
        paired = paired_network_bootstrap(candidate, baseline, "nuisance_increment_development_loss",
                                           config["network_bootstrap_resamples"])
        row = next(r for r in records if r["scope"] == scope)
        row.update({"nuisance_increment_baseline": baseline_scope,
                    "nuisance_increment_paired_loss_difference": paired["paired_mean_difference"],
                    "nuisance_increment_loss_CI95_lower": paired["mean_CI95_lower"],
                    "nuisance_increment_loss_CI95_upper": paired["mean_CI95_upper"]})
    for row in records:
        row["selected"] = row["scope"] == selected
        row["selection_rule"] = "eligible_simple_scope; upgrade_only_if_paired_loss_CI_below_zero"
        row["truth_used_only_for_development_evaluation"] = True
    return selected, records, next(r["development_gate_passed"] for r in records if r["selected"])

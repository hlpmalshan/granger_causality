"""Frozen, paired coefficient and production spectral-GC diagnostics for 37A."""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2
from src.stats.edge_uq_reporting import correlation, ranking_metrics
from src.gc.spectral_varx_gc import (
    compute_pairwise_transfer_spectral_gc_diagonal_Q, integrate_spectral_score)


def rmse(value):
    return float(np.sqrt(np.mean(np.asarray(value)**2)))


def kernel_diagnostics(kernel, ell, rho):
    eigen = np.linalg.eigvalsh(kernel)
    corr = kernel/np.sqrt(np.outer(np.diag(kernel), np.diag(kernel)))
    return {"ell": ell, "rho": rho, "positive_definite": bool(eigen.min() > 0),
            "trace": float(np.trace(kernel)), "condition_number": float(eigen.max()/eigen.min()),
            **{f"eigenvalue_{k+1}": float(v) for k, v in enumerate(eigen)},
            **{f"correlation_{k+1}_{j+1}": float(corr[k, j])
               for k in range(len(kernel)) for j in range(k+1, len(kernel))}}


def coefficient_metrics(model, data, meta):
    truth, estimate = np.asarray(data["A"]), np.asarray(model.A_mean_matrices_)
    active = data["mask"]
    off = ~np.eye(model.n_states, dtype=bool)
    error = estimate-truth
    shape_errors = []
    edge_rows = []
    for target, source in zip(*np.where(off)):
        a, b = truth[:, target, source], estimate[:, target, source]
        shape_error = (float(np.linalg.norm(b/max(np.linalg.norm(b), 1e-30)-a/np.linalg.norm(a)))
                       if active[target, source] else np.nan)
        if active[target, source]:
            shape_errors.append(shape_error)
        edge_rows.append({**meta, "target": target, "source": source,
                          "true_active": bool(active[target, source]),
                          "edge_lag_vector_error": float(np.linalg.norm(b-a)),
                          "lag_shape_error": shape_error,
                          "lag_amplitude_error": float(abs(np.linalg.norm(b)-np.linalg.norm(a)))})
    recovery = {**meta, "A_relative_frobenius_error": float(np.linalg.norm(error)/np.linalg.norm(truth)),
                "active_RMSE": rmse(error[:, active]), "zero_RMSE": rmse(error[:, off & ~active]),
                "active_edge_lag_vector_RMSE": float(np.sqrt(np.mean(np.sum(error[:, active]**2, axis=0)))),
                "active_lag_shape_error": float(np.mean(shape_errors))}
    labels, scores = active[off], -np.log(model.alpha_mean_[off])
    ranking = {**meta, "score_type": "negative_log_alpha_mean", **ranking_metrics(labels, scores)}
    # These are descriptive ROC operating points, never a deployed threshold.
    points = []
    for threshold in np.r_[np.inf, np.unique(scores)[::-1]]:
        selected = scores >= threshold
        tp, fp = int(np.sum(selected & labels)), int(np.sum(selected & ~labels))
        fpr = fp/max(int(np.sum(~labels)), 1)
        if fpr <= .05:
            points.append((tp/max(int(labels.sum()), 1), tp/max(tp+fp, 1)))
    best_tpr = max(tpr for tpr, _ in points)
    ranking["precision_at_empirical_FPR_le_0p05"] = max(pr for tpr, pr in points if tpr == best_tpr)
    return recovery, ranking, edge_rows


def posterior_metrics(model, data, meta):
    errors, standardized, covered, d2, ranks, correlations = [], [], [], [], [], []
    for target, source in zip(*np.where(data["mask"])):
        cols = model._source_columns(source)
        cov = model.A_row_covariances_[target][np.ix_(cols, cols)]
        error = model._beta_means_[target, cols]-data["A"][:, target, source]
        std_error = error/np.sqrt(np.diag(cov))
        errors.extend(error)
        standardized.extend(std_error)
        covered.extend(abs(std_error) <= 1.959963984540054)
        d2.append(float(error@np.linalg.solve(cov, error)))
        eigen = np.linalg.eigvalsh(cov)
        probability = eigen/eigen.sum()
        ranks.append(float(np.exp(-np.sum(probability*np.log(probability)))))
        corr = cov/np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
        correlations.extend(corr[np.triu_indices(model.na, 1)])
    return {**meta, "active_coefficient_95_coverage": float(np.mean(covered)),
            "standardized_error_SD": float(np.std(standardized, ddof=1)),
            "five_lag_group_95_coverage": float(np.mean(np.asarray(d2) <= chi2.ppf(.95, model.na))),
            "mean_Mahalanobis_D2": float(np.mean(d2)),
            "mean_effective_covariance_rank": float(np.mean(ranks)),
            "mean_cross_lag_posterior_correlation": float(np.mean(correlations)),
            "interpretation": "descriptive Bayesian posterior calibration; not a frequentist validity claim"}


def production_spectra(A, Q, omega):
    return np.asarray([compute_pairwise_transfer_spectral_gc_diagonal_Q(A, Q, w) for w in omega])


def spectral_metrics(model, data, meta, omega, true_spectra=None):
    truth = production_spectra(data["A"], data["Q"], omega) if true_spectra is None else true_spectra
    estimate = production_spectra(model.A_mean_matrices_, data["Q"], omega)
    rows = []
    for target, source in zip(*np.where(data["mask"])):
        a, b = truth[:, target, source], estimate[:, target, source]
        ta, tb = integrate_spectral_score(omega, a), integrate_spectral_score(omega, b)
        peaks = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] > a[2:]))+1
        if a[0] > a[1]:
            peaks = np.r_[0, peaks]
        if a[-1] > a[-2]:
            peaks = np.r_[peaks, len(a)-1]
        # Frozen descriptive rule: one dominant peak; runner-up <90% of max.
        height = np.sort(a[peaks])
        unique_peak = bool(len(height) and height[-1] > 1e-12 and
                           (len(height) == 1 or height[-2] < .9*height[-1]))
        rows.append({**meta, "target": target, "source": source,
                     "spectral_gc_curve_NRMSE": rmse(b-a)/max(rmse(a), 1e-30),
                     "integrated_gc_error": tb["integral"]-ta["integral"],
                     "peak_gc_error": tb["peak"]-ta["peak"],
                     "meaningful_unique_peak": unique_peak,
                     "peak_frequency_error": abs(tb["peak_frequency"]-ta["peak_frequency"]) if unique_peak else np.nan,
                     "curve_correlation": correlation(a, b),
                     "spectral_definition": "production transfer_spectral_gc_diagQ; may include indirect paths"})
    summary = {**meta, "active_spectral_gc_NRMSE": float(np.mean([r["spectral_gc_curve_NRMSE"] for r in rows])),
               "integrated_gc_RMSE": rmse([r["integrated_gc_error"] for r in rows]),
               "peak_gc_RMSE": rmse([r["peak_gc_error"] for r in rows]),
               "mean_curve_correlation": float(np.nanmean([r["curve_correlation"] for r in rows])),
               "mean_peak_frequency_error": float(np.nanmean([r["peak_frequency_error"] for r in rows]))}
    return summary, rows, estimate


def paired_gate(ind_rows, gp_rows, confirmation=False, development=None):
    """Aggregate paired network means, with predeclared safety/benefit cutoffs."""
    if [r["network"] for r in ind_rows] != [r["network"] for r in gp_rows]:
        raise ValueError("Unpaired gate inputs")
    avg = lambda rows, key: float(np.mean([r[key] for r in rows]))
    reduction = lambda key: 1-avg(gp_rows, key)/max(avg(ind_rows, key), 1e-30)
    values = {"active_RMSE_reduction": reduction("active_RMSE"),
              "null_RMSE_increase": -reduction("zero_RMSE"),
              "AUPRC_increase": avg(gp_rows, "AUPRC")-avg(ind_rows, "AUPRC"),
              "TPR_increase": avg(gp_rows, "TPR_at_empirical_FPR_le_0p05")-avg(ind_rows, "TPR_at_empirical_FPR_le_0p05"),
              "spectral_gc_NRMSE_reduction": reduction("active_spectral_gc_NRMSE"),
              "unstable_fitted_system_count_increase": sum(r["unstable_raw_final_fit"] for r in gp_rows)-sum(r["unstable_raw_final_fit"] for r in ind_rows)}
    safety = bool(values["null_RMSE_increase"] <= .20 and values["TPR_increase"] >= -.05 and
                  values["unstable_fitted_system_count_increase"] <= 0)
    criteria = {"active_RMSE_reduction": .10, "AUPRC_increase": .05, "spectral_gc_NRMSE_reduction": .10}
    benefits = [key for key, limit in criteria.items() if values[key] >= limit]
    if confirmation:
        benefits = [key for key in development["material_benefits"] if values[key] > 0]
    return {**values, "safety_passed": safety, "material_benefits": benefits,
            "passed": bool(safety and benefits),
            "aggregation": "paired network arithmetic means; reductions are ratio of these means",
            "stability_rule": "no increase in final pre-projection unstable fit count"}

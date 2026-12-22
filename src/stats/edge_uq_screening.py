"""Predeclared development-only screening and oracle null diagnostics for 36A."""
import numpy as np
import pandas as pd
from scipy.stats import chi2
from src.stats.edge_uq_reporting import paired_network_bootstrap, ranking_metrics
from src.stats.scalable_debiased_varx_network import compute_confusion_metrics


def metrics(evaluation):
    active = next(r for r in evaluation["coefficient_calibration"] if r["coefficient_type"] == "offdiag_nonzero")
    group = next(r for r in evaluation["group_calibration"] if r["edge_group_type"] == "true_edge_group")
    detection = evaluation["edge_detection"][0]
    return {"active_coverage": active["coverage_95"], "active_zSD": active["SD_z"],
        "active_robust_z_scale": active["robust_z_scale"], "active_group_coverage": group["group_coverage_95"],
        "active_D2": group["mean_mahalanobis_D2"], "zero_FPR": detection["fpr"],
        "finite_PSD_fraction": min(r["finite_covariance_fraction"] for r in evaluation["group_calibration"])}


def screen_and_select(evaluations, bread):
    """Network-mean gates. Prefer simpler scopes unless paired loss CI improves."""
    networks = sorted(evaluations)
    baseline = [metrics(evaluations[n]["M1-Louis"]) for n in networks]
    rows, losses = [], {}
    for scope in ("A", "AB", "ABQ"):
        method = "M2-"+scope
        values = [metrics(evaluations[n][method]) for n in networks]
        db = [metrics(evaluations[n][method+"-db"]) for n in networks]
        avg = {key: float(np.mean([r[key] for r in values])) for key in values[0]}
        old = {key: float(np.mean([r[key] for r in baseline])) for key in baseline[0]}
        coverage = avg["active_coverage"]-old["active_coverage"] >= .10
        z_old = np.mean([abs(r["active_zSD"]-1) for r in baseline])
        z_new = np.mean([abs(r["active_zSD"]-1) for r in values])
        z = z_old > 0 and z_new <= .75*z_old
        groups = avg["active_group_coverage"]-old["active_group_coverage"] >= .10
        d_old = np.mean([abs(r["active_D2"]-5) for r in baseline])
        d_new = np.mean([abs(r["active_D2"]-5) for r in values])
        d2 = d_old > 0 and d_new <= .75*d_old
        bad = [r for n in networks for r in bread[n] if r["scope"] == scope
               and r["row_solve_status"].startswith("failed")]
        finite = min(r["finite_PSD_fraction"] for r in values)
        fpr = max(avg["zero_FPR"], np.mean([r["zero_FPR"] for r in db]))
        passed = not bad and finite >= .99 and fpr <= .10 and sum((coverage, z, groups, d2)) >= 2
        loss = np.array([abs(r["active_coverage"]-.95)+abs(r["active_zSD"]-1)
                        +abs(r["active_robust_z_scale"]-1)+abs(r["active_group_coverage"]-.95)
                        +dr["zero_FPR"] for r, dr in zip(values, db)])
        losses[scope] = loss
        rows.append({"scope": scope, **avg, "sandwich_screen_pass": bool(passed),
            "coverage_improvement_0p10": bool(coverage), "z_error_reduction_25pct": bool(z),
            "group_coverage_improvement_0p10": bool(groups), "D2_error_reduction_25pct": bool(d2),
            "improvement_criteria_met": int(sum((coverage, z, groups, d2))),
            "failed_bread_edges": len(bad), "screen_zero_FPR": float(fpr),
            "selection_loss": float(np.mean(loss)), "n_networks": len(networks)})
    eligible = [r["scope"] for r in rows if r["sandwich_screen_pass"]]
    selected = eligible[0] if eligible else min(rows, key=lambda r: np.nan_to_num(r["selection_loss"], nan=np.inf))["scope"]
    for scope in eligible[1:]:
        paired = paired_network_bootstrap(losses[scope], losses[selected], "screening_loss")
        next(r for r in rows if r["scope"] == scope).update(paired)
        if paired["mean_CI95_upper"] < 0:
            selected = scope
    for row in rows:
        row["selected"] = row["scope"] == selected
    return selected, rows, next(r["sandwich_screen_pass"] for r in rows if r["selected"])


def null_diagnostic(groups, network, split):
    null = np.array([r["Wald_statistic"] for r in groups if not r["true_link"]], float)
    finite = null[np.isfinite(null)]
    return {"true_network_id": network, "split": split, "n_zero_groups": len(null),
        "finite_fraction": len(finite)/max(len(null), 1),
        **{f"q{q}_W_null": float(np.percentile(finite, q)) if len(finite) else np.nan for q in (50, 90, 95, 99)},
        "FPR_chi2": float(np.mean(null > chi2.ppf(.95, 5))),
        "chi2_threshold": float(chi2.ppf(.95, 5)), "screening_diagnostic_only": True}


def threshold_metrics(groups, threshold, metadata):
    truth = np.array([r["true_link"] for r in groups], bool)
    w = np.array([r["Wald_statistic"] for r in groups])
    return {**metadata, **compute_confusion_metrics(truth, w > threshold),
        "finite_fraction": float((np.isfinite(w)&np.isfinite(threshold)).mean()),
        "TPR_at_empirical_FPR_le_0p05": ranking_metrics(truth, w)["TPR_at_empirical_FPR_le_0p05"]
            if np.isfinite(w).all() else np.nan}

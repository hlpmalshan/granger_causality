"""Common 37B coefficient, five-lag Wald and posterior-GC evaluation."""
from types import SimpleNamespace
import numpy as np
from scipy.stats import chi2
from src.stats.gp_ard_diagnostics import coefficient_metrics, spectral_metrics
from src.stats.edge_uq_reporting import ranking_metrics
from src.stats.gp_nonvar_gc import select_posterior_draws, posterior_gc


def evaluate_posterior(data, fit, meta):
    m, p = len(data["Q"]), len(data["A"])
    if "mean" not in fit or fit.get("covariance") is None:
        return {"recovery": {**meta, **{k: np.nan for k in ("active_RMSE", "zero_RMSE", "active_lag_shape_error")}},
            "ranking": {**meta, "AUPRC": np.nan, "TPR_at_empirical_FPR_le_0p05": np.nan},
            "spectral": {**meta, "active_spectral_gc_NRMSE": np.nan}, "coefficients": [], "groups": [],
            "spectral_edges": [], "gc_posterior": [], "diagnostics": fit["diagnostics"],
            "execution_status": "NUMERICAL_QUALIFICATION_FAILED"}
    mean = fit["mean"]
    A = mean.reshape(m, p, m).transpose(1, 0, 2)
    adapter = SimpleNamespace(n_states=m, na=p, A_mean_matrices_=A, alpha_mean_=np.ones((m, m)))
    recovery, _, _ = coefficient_metrics(adapter, data, meta)
    spectral, spectral_edges, _ = spectral_metrics(adapter, data, meta, np.linspace(0, np.pi, 128))
    flat = fit["draws"].reshape(-1, m, p*m)
    lower, upper = np.quantile(flat, (.025, .975), axis=0)
    coefficients, groups = [], []
    for target in range(m):
        for source in range(m):
            if source == target:
                continue
            idx = np.arange(p)*m+source
            covariance = fit["covariance"][target][np.ix_(idx, idx)]
            error = mean[target, idx]-data["A"][:, target, source]
            sd = np.sqrt(np.diag(covariance))
            active = bool(data["mask"][target, source])
            for lag, col in enumerate(idx):
                coefficients.append({**meta, "target": target, "source": source, "lag": lag+1, "active": active,
                    "truth": data["A"][lag, target, source], "posterior_mean": mean[target, col], "posterior_SD": sd[lag],
                    "standardized_error": error[lag]/sd[lag], "lower95": lower[target, col], "upper95": upper[target, col],
                    "covered95": bool(lower[target, col] <= data["A"][lag, target, source] <= upper[target, col])})
            D2 = float(error@np.linalg.solve(covariance, error))
            mu = mean[target, idx]
            W = float(mu@np.linalg.solve(covariance, mu))
            groups.append({**meta, "target": target, "source": source, "active": active, "D2": D2,
                "group_covered95": D2 <= chi2.ppf(.95, p), "Wald": W, "detected": W > chi2.ppf(.95, p)})
    ranking = {**meta, "score_type": "common five-lag posterior Wald statistic",
               **ranking_metrics([r["active"] for r in groups], [r["Wald"] for r in groups])}
    posterior = None
    gc_rows = []
    if fit["diagnostics"].get("convergence_passed", False):
        samples = select_posterior_draws(fit["draws"], 200)[0]
        posterior = posterior_gc(samples, data["Q"], data["mask"])
        truth_beta = data["A"].transpose(1, 0, 2).reshape(m, p*m)
        truth_gc = posterior_gc(truth_beta[None], data["Q"], data["mask"])
        for g, (target, source) in enumerate(zip(posterior["targets"], posterior["sources"])):
            values = posterior["integrated"][:, g]
            true = truth_gc["integrated"][0, g]
            lo, hi = np.quantile(values, (.025, .975))
            gc_rows.append({**meta, "target": int(target), "source": int(source), "true_integrated_GC": true,
                "posterior_mean_integrated_GC": values.mean(), "posterior_SD_integrated_GC": values.std(ddof=1),
                "lower95": lo, "upper95": hi, "covered95": bool(lo <= true <= hi),
                "standardized_error": (values.mean()-true)/values.std(ddof=1), "posterior_draws": 200})
    return {"recovery": recovery, "coefficients": coefficients, "groups": groups, "ranking": ranking,
            "spectral": spectral, "spectral_edges": spectral_edges, "gc_posterior": gc_rows,
            "posterior_gc_draws": posterior, "diagnostics": fit["diagnostics"]}


def summarize_calibration(evaluations, method):
    coeff = [r for e in evaluations for r in e["coefficients"] if r["active"]]
    groups = [r for e in evaluations for r in e["groups"]]
    active = [r for r in groups if r["active"]]
    null = [r for r in groups if not r["active"]]
    gc = [r for e in evaluations for r in e["gc_posterior"]]
    tp, fp = sum(r["detected"] for r in active), sum(r["detected"] for r in null)
    precision, tpr = tp/max(tp+fp, 1), tp/len(active) if active else np.nan
    average = lambda values: float(np.mean(values)) if values else np.nan
    spread = lambda values: float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
    return {"method": method, "datasets": len(evaluations), "active_coefficients": len(coeff),
        "active_groups": len(active), "null_groups": len(null),
        "active_marginal_coverage95": average([r["covered95"] for r in coeff]),
        "active_zSD": spread([r["standardized_error"] for r in coeff]),
        "group_coverage95": average([r["group_covered95"] for r in active]),
        "mean_D2": average([r["D2"] for r in active]), "FPR": fp/len(null) if null else np.nan, "TPR": tpr,
        "precision": precision, "F1": 2*precision*tpr/max(precision+tpr, 1e-30),
        "spectral_GC_coverage95": average([r["covered95"] for r in gc]),
        "spectral_GC_zSD": spread([r["standardized_error"] for r in gc]),
        "numerically_qualified": all(e["diagnostics"].get("convergence_passed", False) and
                                    e["diagnostics"].get("posterior_stability_qualified", False) for e in evaluations)}

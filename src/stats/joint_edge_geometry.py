"""36B: cross-lag covariance geometry, projected prior scores and HAC audits.

All covariances are inference-only. The saved A_VB and beta_db are never changed.
Likelihood information excludes ARD curvature; the prior gradient uses the same
fixed likelihood nuisance projection as the observed score.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve, subspace_angles
from scipy.stats import chi2

from src.stats.edge_orthogonal_uq import sym, numerical_psd, hac_meat, conditioning
from src.stats.edge_uq_reporting import evaluate_method, paired_network_bootstrap

BASE = "M2-A-UNCENTERED-db"
CENTERED = "M2-A-CENTERED-db"
PENBAL = "M2-A-PENBAL-db"
DIAG = "M2-A-DIAG-db"
ORACLE = "ORACLE-SIM-CAL"


def correlation_matrix(covariance):
    se = np.sqrt(np.diag(covariance))
    return covariance/np.outer(se, se)


def eigen_geometry(covariance, error=None):
    """Descending eigenvalue order; narrowest directions are numbered 5, then 4."""
    v = sym(np.asarray(covariance, float))
    if not np.isfinite(v).all():
        return {"usable": False}
    eigen, vectors = np.linalg.eigh(v)
    eigen, vectors = eigen[::-1], vectors[:, ::-1]
    if eigen[-1] <= 0:
        return {"usable": False, "minimum_eigenvalue": float(eigen[-1])}
    fraction = eigen/eigen.sum()
    corr = correlation_matrix(v)
    result = {"usable": True, "trace": float(eigen.sum()), "determinant": float(np.prod(eigen)),
        "log_determinant": float(np.log(eigen).sum()), "condition_number": float(eigen[0]/eigen[-1]),
        "effective_rank": float(np.exp(-np.sum(fraction*np.log(fraction)))),
        "lambda_min_fraction": float(fraction[-1]), "lambda_max_fraction": float(fraction[0]),
        "max_abs_correlation": float(np.max(abs(corr-np.eye(len(v)))))}
    for k in range(len(v)):
        result.update({f"eigenvalue_{k+1}": float(eigen[k]), f"eigen_fraction_{k+1}": float(fraction[k]),
                       f"variance_{k+1}": float(v[k, k]), f"SE_{k+1}": float(np.sqrt(v[k, k]))})
        for l in range(len(v)):
            result[f"correlation_{k+1}_{l+1}"] = float(corr[k, l])
    if error is not None:
        projected = vectors.T @ error
        z = projected/np.sqrt(eigen)
        components = z*z
        d2 = components.sum()
        result["D2"] = float(d2)
        result["D2_fraction_smallest"] = float(components[-1]/d2) if d2 > 0 else 0.
        result["D2_fraction_smallest_two"] = float(components[-2:].sum()/d2) if d2 > 0 else 0.
        for k in range(len(v)):
            result.update({f"error_projection_{k+1}": float(projected[k]), f"z_eig_{k+1}": float(z[k]),
                f"D2_component_{k+1}": float(components[k]),
                f"D2_fraction_{k+1}": float(components[k]/d2) if d2 > 0 else 0.})
    return result


def geometry_difference(a, b):
    ea, ua = np.linalg.eigh(sym(a))
    eb, ub = np.linalg.eigh(sym(b))
    norm = max(np.linalg.norm(b), 1e-30)
    out = {"trace_ratio": float(np.trace(a)/np.trace(b)),
        "covariance_Frobenius_ratio": float(np.linalg.norm(a)/norm),
        "relative_Frobenius_difference": float(np.linalg.norm(a-b)/norm),
        "narrowest_two_principal_angle_degrees": float(np.degrees(subspace_angles(ua[:, :2], ub[:, :2])).max()),
        "minimum_eigenvalue_a": float(ea[0]), "minimum_eigenvalue_b": float(eb[0]),
        "condition_number_a": float(np.linalg.cond(a)), "condition_number_b": float(np.linalg.cond(b))}
    gap_a = float(np.min(np.diff(ea))/max(np.max(abs(ea)),1e-30))
    gap_b = float(np.min(np.diff(eb))/max(np.max(abs(eb)),1e-30))
    out.update(minimum_relative_eigen_gap_a=gap_a,minimum_relative_eigen_gap_b=gap_b,
               individual_eigenvector_angles_identifiable=bool(min(gap_a,gap_b)>1e-6))
    if np.all(np.diag(a) > 0) and np.all(np.diag(b) > 0):
        out["correlation_Frobenius_difference"] = float(np.linalg.norm(correlation_matrix(a)-correlation_matrix(b)))
    for k in range(len(a)):
        out[f"eigenvalue_ratio_{k+1}"] = float(ea[-1-k]/eb[-1-k]) if eb[-1-k] != 0 else np.nan
        out[f"eigenvector_angle_{k+1}_degrees"] = float(np.degrees(np.arccos(np.clip(abs(ua[:, -1-k] @ ub[:, -1-k]), 0, 1))))
        out[f"diagonal_variance_ratio_{k+1}"] = float(a[k, k]/b[k, k]) if b[k, k] != 0 else np.nan
    return out


def shrink_correlation(covariance, rho):
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0,1]")
    result = (1-rho)*np.array(covariance, copy=True)
    diagonal = np.arange(result.shape[-1])
    result[..., diagonal, diagonal] = np.asarray(covariance)[..., diagonal, diagonal]
    return result


def floor_covariance(covariance, epsilon):
    eigen, vectors = np.linalg.eigh(sym(covariance))
    floor = epsilon*eigen.sum(axis=-1, keepdims=True)/eigen.shape[-1]
    adjusted = np.maximum(eigen, floor)
    return sym((vectors*adjusted[..., None, :]) @ vectors.swapaxes(-1, -2))


def apply_oracle(covariance, calibration):
    root = np.linalg.cholesky(covariance)
    return sym(root @ calibration @ root.swapaxes(-1, -2))


def row_inverse(h):
    h = sym(h)
    if conditioning(h)["numerical_rank"] != len(h):
        raise np.linalg.LinAlgError("Raw local likelihood information is rank deficient")
    return cho_solve(cho_factor(h, lower=True), np.eye(len(h))) if np.linalg.eigvalsh(h)[0] > 0 else solve(h, np.eye(len(h)), assume_a="sym")


def row_prior_gradient(model, target):
    beta = model._pack_A()[target]
    precision = np.tile(model.alpha_mean_[target], model.na)
    precision[np.arange(model.na)*model.n_states+target] = model.diagonal_prior_precision
    return -precision*beta


def score_hac_audit(bundle, bandwidth=10):
    """Reuse row solves/HAC sums; exact congruence to each edge Schur system."""
    model = bundle["model"]
    p, m = model.na, model.n_states
    d = p*m
    original = bundle["methods"]["M2-A"]["covariance"]
    covariances = {BASE: original.copy(), CENTERED: np.full_like(original, np.nan), PENBAL: np.full_like(original, np.nan)}
    score_rows, stationarity, comparisons, stabilization, systems = [], [], [], [], {}
    for i in range(m):
        h = bundle["inference"]["information"][i, :d, :d]
        scores = bundle["inference"]["moments"]["scores"][i, :, :d]
        w = row_inverse(h)
        prior = row_prior_gradient(model, i)
        T = len(scores)
        sequences = {BASE: scores, CENTERED: scores-scores.mean(axis=0), PENBAL: scores+prior/T}
        meat = {key: hac_meat(s, bandwidth) for key, s in sequences.items()}
        rowcov = {key: sym(w @ j @ w.T) for key, j in meat.items()}
        gram = scores.T @ scores
        for j in range(m):
            columns = np.arange(p)*m+j
            heff = sym(np.linalg.solve(w[np.ix_(columns, columns)], np.eye(p)))
            projection = heff @ w[columns]
            like = projection @ scores.sum(axis=0)
            prior_eff = projection @ prior
            jitter_eff = projection @ (-model.posterior_jitter*model._pack_A()[i])
            mean = like/T
            rms2 = float(np.trace(projection @ gram @ projection.T)/T)
            raw_j = {key: sym(projection @ v @ projection.T) for key, v in meat.items()}
            for key in (CENTERED, PENBAL):
                cov, diag = numerical_psd(rowcov[key][np.ix_(columns, columns)])
                covariances[key][i, j] = cov
                stabilization.append({"target": i, "source": j, "method": key, **diag})
            reconstructed, _ = numerical_psd(rowcov[BASE][np.ix_(columns, columns)])
            relative_error = np.linalg.norm(reconstructed-original[i, j])/max(np.linalg.norm(original[i, j]), 1e-30)
            if relative_error > 1e-6:
                raise ValueError(f"Stored sandwich reconstruction failed at ({i},{j}): {relative_error}")
            if i == j:
                continue
            active = bool(bundle["data"]["mask"][i, j])
            meta = {"target": i, "source": j, "true_link": active}
            score_rows.append({**meta, "mean_score_norm": float(np.linalg.norm(mean)),
                "score_RMS_norm": float(np.sqrt(rms2)), "mean_score_fraction": float(mean @ mean/max(rms2, 1e-30)),
                "T_eff": T, "stored_covariance_reconstruction_relative_error": float(relative_error)})
            residual = np.linalg.norm(like+prior_eff)/max(np.linalg.norm(like)+np.linalg.norm(prior_eff), 1e-30)
            stationarity.append({**meta, "likelihood_score_norm": float(np.linalg.norm(like)),
                "prior_score_norm": float(np.linalg.norm(prior_eff)), "relative_stationarity_residual": float(residual),
                "jitter_gradient_norm": float(np.linalg.norm(jitter_eff)),
                "relative_stationarity_residual_with_jitter": float(np.linalg.norm(like+prior_eff+jitter_eff)
                    /max(np.linalg.norm(like)+np.linalg.norm(prior_eff+jitter_eff), 1e-30)),
                **{f"S_like_{k+1}": float(like[k]) for k in range(p)},
                **{f"S_prior_{k+1}": float(prior_eff[k]) for k in range(p)}})
            weight = T+2*sum((1-lag/(bandwidth+1))*(T-lag) for lag in range(1, min(bandwidth,T-1)+1))
            rank_one = weight*np.outer(mean, mean)
            diff = raw_j[BASE]-raw_j[CENTERED]
            comparisons.append({**meta, **geometry_difference(raw_j[BASE], raw_j[CENTERED]),
                "trace_J_uncentered": float(np.trace(raw_j[BASE])), "trace_J_centered": float(np.trace(raw_j[CENTERED])),
                "mean_rank_one_trace": float(np.trace(rank_one)),
                "rank_one_approximation_relative_error": float(np.linalg.norm(diff-rank_one)/max(np.linalg.norm(diff),1e-30)),
                "penalty_centered_meat_relative_difference": float(np.linalg.norm(raw_j[PENBAL]-raw_j[CENTERED])
                    /max(np.linalg.norm(raw_j[CENTERED]), 1e-30))})
            # Small systems only; no time series retained per edge in final artifacts.
            systems[i, j] = {"effective_information": heff, "projection": projection,
                             "raw_group_information": h[np.ix_(columns, columns)]}
    return covariances, score_rows, stationarity, comparisons, stabilization, systems


def evaluate_covariance(bundle, covariance, method):
    return evaluate_method(bundle["data"], np.asarray(bundle["model"].A_mean_matrices_), covariance,
                           bundle["methods"]["M2-A-db"]["center"], method, bundle["meta"])


def network_metrics(evaluation, geometry=None):
    a = next(r for r in evaluation["coefficient_calibration"] if r["coefficient_type"] == "offdiag_nonzero")
    g = next(r for r in evaluation["group_calibration"] if r["edge_group_type"] == "true_edge_group")
    d = evaluation["edge_detection"][0]
    group_values = [r["mahalanobis_D2"] for r in evaluation["group_details"] if r["true_link"]]
    components = [abs(g["group_coverage_95"]-.95), abs(g["mean_mahalanobis_D2"]/5-1),
                  abs(a["coverage_95"]-.95), abs(a["SD_z"]-1), abs(d["fpr"]-.05)]
    return {"active_marginal_coverage": a["coverage_95"], "active_zSD": a["SD_z"],
        "active_robust_z": a["robust_z_scale"], "active_interval_width": a["mean_interval_width"],
        "active_median_interval_width": a["median_interval_width"],
        "active_group_coverage": g["group_coverage_95"], "active_D2": g["mean_mahalanobis_D2"],
        "active_median_D2": float(np.median(group_values)), "active_q90_D2": float(np.quantile(group_values,.9)),
        "zero_FPR": d["fpr"], "TPR": d["tpr"], "precision": d["precision"], "F1": d["f1"],
        "active_covariance_trace": g["mean_covariance_trace"], "loss": float(sum(components)),
        **{f"loss_component_{k+1}": value for k,value in enumerate(components)}}


def select_ordered(candidates, baseline, n_resamples=5000):
    """Smaller correction wins unless a paired network loss CI excludes zero."""
    rows, losses = [], {}
    for value, metrics in candidates:
        loss = np.array([r["loss"] for r in metrics])
        eligible = all(r["zero_FPR"] <= .10 and np.isfinite(r["loss"])
                       and r["active_median_interval_width"] <= 2*b["active_median_interval_width"]
                       for r,b in zip(metrics, baseline))
        marginal_guard = (.90 <= np.mean([r["active_marginal_coverage"] for r in metrics]) <= .98
                          and .8 <= np.mean([r["active_zSD"] for r in metrics]) <= 1.2)
        eligible = eligible and marginal_guard
        losses[value] = loss
        rows.append({"parameter": value, "eligible": bool(eligible), "marginal_guard_pass":bool(marginal_guard),
                     "mean_loss": float(loss.mean())})
    eligible = [r["parameter"] for r in rows if r["eligible"]]
    selected = eligible[0] if eligible else candidates[0][0]
    for candidate in eligible[1:]:
        paired = paired_network_bootstrap(losses[candidate], losses[selected], "diagnostic_loss", n_resamples)
        next(r for r in rows if r["parameter"] == candidate).update(paired)
        if paired["mean_CI95_upper"] < 0:
            selected = candidate
    for row in rows:
        row["selected"] = row["parameter"] == selected
    return selected, rows


def pilot_covariance(draws, shrinkage="oas"):
    """Raw ddof=1; shrinkage companion on the SAME scale.

    OAS uses full finite-p Eq.23 of Chen et al., arXiv:0907.4698;
    retains 2/p terms (p=5), unlike the large-p simplification in sklearn.
    The OAS coefficient uses B draws; its covariance is rescaled to ddof=1,
    so scale comparisons with the raw covariance do not mix normalizations.
    This is a rough pilot geometry reference, never a calibration target.
    """
    draws = np.asarray(draws)
    n, p = draws.shape
    raw = np.cov(draws, rowvar=False, ddof=1)
    if shrinkage == "diag25":
        return raw, shrink_correlation(raw, .25), .25
    trace = np.trace(raw)
    square = np.sum(raw*raw)
    denominator = (n+1-2/p)*(square-trace*trace/p)
    alpha = 1. if denominator <= 0 else float(np.clip(((1-2/p)*square+trace*trace)/denominator,0,1))
    shrunk = sym((1-alpha)*raw+alpha*(trace/p)*np.eye(p))
    return raw, shrunk, alpha

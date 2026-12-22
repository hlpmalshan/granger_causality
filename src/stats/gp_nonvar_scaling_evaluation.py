"""37B large-system point metrics and the predeclared posterior-statistic screen."""
from types import SimpleNamespace
import numpy as np
from src.ssm.gp_ard_smoother_cache import CachedGPGroupARDLatent
from src.ssm.meg_observation_geometry import information_geometry
from src.stats.gp_ard_diagnostics import coefficient_metrics, spectral_metrics
from src.stats.edge_uq_reporting import ranking_metrics
from src.stats.gp_nonvar_support import old_configuration


def point_evaluation(data, fit, meta):
    p, m = len(data["A"]), len(data["Q"])
    A = fit["mean"].reshape(m, p, m).transpose(1, 0, 2)
    adapter = SimpleNamespace(n_states=m, na=p, A_mean_matrices_=A, alpha_mean_=np.ones((m, m)))
    recovery, _, edges = coefficient_metrics(adapter, data, meta)
    spectral, spectral_edges, _ = spectral_metrics(adapter, data, meta, np.linspace(0, np.pi, 128))
    labels, scores = [], []
    for target in range(m):
        for source in range(m):
            if target == source:
                continue
            idx = np.arange(p)*m+source
            covariance = fit["covariance"][target][np.ix_(idx, idx)]
            mean = fit["mean"][target, idx]
            if np.all(covariance == 0) and np.all(mean == 0):
                score = 0.  # The screened model fixes this entire group at zero.
            else:
                score = float(mean@np.linalg.solve(covariance, mean))
            labels.append(bool(data["mask"][target, source]))
            scores.append(score)
    ranking = {**meta, "score_type": "five-lag posterior Wald; unselected groups fixed at zero",
               **ranking_metrics(labels, scores)}
    _, observability, _ = information_geometry(data["C"], data["R"])
    order = np.argsort(observability, kind="stable")
    quartile = np.empty(m, int)
    quartile[order] = 1+np.arange(m)*4//m
    source_rows = []
    for q in range(1, 5):
        chosen = np.flatnonzero(quartile == q)
        selected = [e for e in edges if e["source"] in chosen and e["true_active"]]
        source_rows.append({**meta, "observability_quartile": q, "source_count": len(chosen),
            "active_edge_count": len(selected), "observability_mean": float(np.mean(observability[chosen])),
            "active_edge_vector_RMSE": float(np.sqrt(np.mean([e["edge_lag_vector_error"]**2 for e in selected]))) if selected else np.nan,
            "active_lag_shape_error": float(np.mean([e["lag_shape_error"] for e in selected])) if selected else np.nan})
    return {"row": {**recovery, **ranking, **spectral}, "observability": source_rows,
            "spectral_edges": spectral_edges, "edges": edges}


def screen_sources(data, model=None):
    """Common IND posterior statistics; the score never reads true A or x."""
    cfg = old_configuration()
    fitted = model is not None
    if model is None:
        model = CachedGPGroupARDLatent(na=5, nb=3, C=data["C"], B_matrices=data["B"], Q=data["Q"], R=data["R"], kernel=None,
            **{key: cfg[key] for key in ("max_iter", "tol_A_change", "tol_alpha_change", "tol_objective",
                                        "a0", "b0", "diagonal_prior_precision", "posterior_jitter")})
    elif not model.converged_:
        raise ValueError("The selected converged IND screening anchor did not converge")
    anchor_A = model.A_mean_matrices_ if fitted else model._initial_A()
    smoothed = model.smooth(data["y"], data["u"], anchor_A)
    stats = model._compute_posterior_sufficient_statistics(smoothed, data["u"])
    m, p = len(data["Q"]), 5
    sources, scores = [], np.zeros((m, m))
    for target in range(m):
        for source in range(m):
            idx = np.arange(p)*m+source
            scores[target, source] = np.linalg.norm(stats["S_zx"][idx, target])/np.sqrt(
                np.trace(stats["S_zz"][np.ix_(idx, idx)])+1e-12)
        off = [source for source in range(m) if source != target]
        selected = sorted(off, key=lambda source: (-scores[target, source], source))[:24]
        sources.append([target, *selected])
    sources = np.asarray(sources, int)
    retained = np.zeros((m, m), bool)
    retained[np.arange(m)[:, None], sources] = True
    # Truth enters only after the common score and retained set are fixed.
    active = data["mask"]
    recall = float(np.sum(retained & active)/np.sum(active))
    return {"sources": sources, "scores": scores, "retained": retained, "active_recall": recall,
        "screening_passed": bool(recall >= .95), "offdiag_groups_per_target": 24,
        "maximum_row_dimension": int(5*sources.shape[1]),
        "posterior_anchor": "converged IND-MOMENT" if fitted else "common IND initial smoother",
        "truth_used_in_scores": False}

"""Read-only parameter and edge stability summaries for latent VARX checkpoints."""
import numpy as np
from scipy.stats import rankdata, spearmanr


def relative_change(current, previous):
    return float(np.linalg.norm(current-previous)/max(np.linalg.norm(previous), 1e-12))


def parameter_changes(A, previous_A, B, previous_B, truth_B):
    """B is (input lag, latent source, input channel); A is (lag, target, source)."""
    m = A.shape[1]
    off = ~np.eye(m, dtype=bool)
    diagonal = ~off
    delta_A, delta_B = A-previous_A, B-previous_B
    total_A = float(np.sum(delta_A**2))
    total_B = float(np.sum(delta_B**2))
    summary = {}
    for label, mask in (("offdiag_A", off), ("self_A", diagonal)):
        summary.update({label+"_relative_change": relative_change(A[:, mask], previous_A[:, mask]),
                        label+"_change_RMS": float(np.sqrt(np.mean(delta_A[:, mask]**2))),
                        label+"_fraction_of_A_change_SSE": float(np.sum(delta_A[:, mask]**2)/max(total_A, 1e-30))})
    sources = []
    for source in range(m):
        change = delta_B[:, source, :]
        sources.append(dict(source=source,
            B_relative_change=relative_change(B[:, source, :], previous_B[:, source, :]),
            B_change_L2=float(np.linalg.norm(change)),
            B_change_RMS=float(np.sqrt(np.mean(change**2))),
            B_RMSE=float(np.sqrt(np.mean((B[:, source, :]-truth_B[:, source, :])**2))),
            fraction_of_B_change_SSE=float(np.sum(change**2)/max(total_B, 1e-30))))
    values = [s['B_relative_change'] for s in sources]
    summary.update(B_relative_change=relative_change(B, previous_B),
                   B_source_relative_change_median=float(np.median(values)),
                   B_source_relative_change_p90=float(np.quantile(values, .9)),
                   B_source_relative_change_max=float(max(values)))
    return summary, sources


def edge_stability(current, previous, off, top_k):
    """Global ranking; equal scores use row-major (target, source) order for top K."""
    a, b = current[off], previous[off]
    top_a = set(np.argsort(-a, kind='stable')[:top_k])
    top_b = set(np.argsort(-b, kind='stable')[:top_k])
    overlap = len(top_a & top_b)
    return dict(Spearman=float(spearmanr(a, b).statistic),
                mean_absolute_rank_change=float(np.mean(abs(rankdata(-a)-rankdata(-b)))),
                top_k=top_k, top_k_overlap=overlap,
                top_k_Jaccard=overlap/len(top_a | top_b))


def support_stability(current, previous, off):
    a, b = current & off, previous & off
    return dict(screen_edges=int(a.sum()), screen_added=int(np.sum(a & ~b)),
                screen_removed=int(np.sum(b & ~a)),
                screen_Jaccard=float(np.sum(a & b)/max(int(np.sum(a | b)), 1)),
                screen_targets_changed=int(np.sum(np.any(a != b, axis=1))))

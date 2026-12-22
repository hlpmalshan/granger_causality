"""37B posterior propagation through the unchanged production spectral score."""
import numpy as np
from src.gc.spectral_varx_gc import compute_pairwise_transfer_spectral_gc_diagonal_Q


def select_posterior_draws(draws, count=200):
    chains, n = draws.shape[:2]
    per_chain = count//chains
    index = np.linspace(0, n-1, per_chain, dtype=int)
    return draws[:, index].reshape(count, *draws.shape[2:]), index


def posterior_gc(draws, Q, mask, p=5, n_frequencies=128):
    m = len(mask)
    targets, sources = np.where(mask)
    omega = np.linspace(0, np.pi, n_frequencies)
    curves = np.empty((len(draws), n_frequencies, len(targets)))
    for n, beta in enumerate(draws):
        A = beta.reshape(m, p, m).transpose(1, 0, 2)
        for k, frequency in enumerate(omega):
            curves[n, k] = compute_pairwise_transfer_spectral_gc_diagonal_Q(A, Q, frequency)[targets, sources]
    integrated = np.trapezoid(curves, omega, axis=1)
    return {"omega": omega, "curves": curves, "integrated": integrated, "peak": np.max(curves, axis=1),
            "targets": targets, "sources": sources}


def gc_fidelity(candidate, reference):
    rows = []
    for g, (target, source) in enumerate(zip(candidate["targets"], candidate["sources"])):
        a, b = candidate["integrated"][:, g], reference["integrated"][:, g]
        standardized = abs(a.mean()-b.mean())/max(b.std(ddof=1), 1e-30)
        ratio = a.var(ddof=1)/max(b.var(ddof=1), 1e-30)
        rows.append({"target": int(target), "source": int(source),
            "integrated_GC_mean_error_in_reference_SD": float(standardized),
            "integrated_GC_variance_ratio": float(ratio),
            "passed": bool(standardized <= .5 and .5 <= ratio <= 2)})
    return rows

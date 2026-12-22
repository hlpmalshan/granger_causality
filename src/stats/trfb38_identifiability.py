"""Centered posterior/observed local self-history versus TRF design geometry."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular, svdvals


def local_geometry(moments, self_means, phi, m, p=5, geometry='posterior'):
    """Mean rows must match the exact moment transition indices."""
    n = moments['N_eff']
    if len(self_means) != n or len(phi) != n:
        raise ValueError('Geometry means and posterior moment indices disagree')
    mean = np.r_[self_means.mean(axis=0), phi.mean(axis=0)]
    full = np.block([[moments['S_XX'], moments['S_XU']],
                     [moments['S_XU'].T, moments['S_UU']]])/n - np.outer(mean, mean)
    result = []
    for source in range(m):
        indices = np.r_[np.arange(p)*m+source, np.arange(p*m, len(full))]
        gram = full[np.ix_(indices, indices)]
        variance = np.diag(gram)
        if np.any(variance <= 0) or not np.all(np.isfinite(gram)):
            raise FloatingPointError('Invalid centered predictor variance')
        gram = gram/np.sqrt(np.outer(variance, variance))
        eigen, vectors = np.linalg.eigh(.5*(gram+gram.T))
        left = cholesky(gram[:p, :p], lower=True)
        right = cholesky(gram[p:, p:], lower=True)
        cross = solve_triangular(left, gram[:p, p:], lower=True)
        whitened = solve_triangular(right, cross.T, lower=True).T
        rho = float(svdvals(whitened)[0])
        if rho > 1+1e-8:
            raise FloatingPointError('Canonical correlation exceeds one beyond roundoff')
        result.append(dict(source=source, geometry=geometry, canonical_correlation=min(rho, 1.),
            condition_number=float(eigen[-1]/eigen[0]) if eigen[0] > 0 else float('inf'),
            minimum_eigenvalue=float(eigen[0]), maximum_eigenvalue=float(eigen[-1]),
            ridge_vector_self_fraction=float(np.sum(vectors[:p, 0]**2)),
            ridge_vector_TRF_fraction=float(np.sum(vectors[p:, 0]**2)), centered=True))
    return result

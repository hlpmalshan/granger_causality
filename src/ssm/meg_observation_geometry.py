"""Geometry-only MEG patch reduction and noise-weighted qualification.

No dynamics, recovery scores, edge truth, or fitted ARD quantities enter source
selection. Relative physical source sensitivities are never normalized away.
"""
import numpy as np
from scipy.linalg import solve_triangular


def whiten(C, R):
    return solve_triangular(np.linalg.cholesky(R), C, lower=True)


def farthest_points(positions, count):
    """Deterministic Euclidean farthest sampling; ties use input index.

    Initial point is farthest from the centroid, a geometry-only rule.
    """
    xyz = np.asarray(positions, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Finite physical XYZ positions are required")
    if not 1 <= count <= len(xyz):
        raise ValueError("Insufficient positions")
    selected = [int(np.argmax(np.linalg.norm(xyz-xyz.mean(axis=0), axis=1)))]
    distance = np.linalg.norm(xyz-xyz[selected[0]], axis=1)
    while len(selected) < count:
        distance[selected] = -np.inf
        next_index = int(np.argmax(distance))
        selected.append(next_index)
        distance = np.minimum(distance, np.linalg.norm(xyz-xyz[next_index], axis=1))
    return np.asarray(selected)


def patch_modes(gain, positions, hemispheres, patch_labels=None, patches_per_hemi=30):
    """Use supplied anatomical/patch labels, else spatial Voronoi cortical patches.

    Each hemisphere is clustered separately. A patch's first singular mode is
    sigma_1*u_1, with its largest-magnitude sensor entry positive.
    """
    gain, xyz, hemi = np.asarray(gain), np.asarray(positions), np.asarray(hemispheres)
    if gain.shape[1] != len(xyz) or len(hemi) != len(xyz):
        raise ValueError("Fixed-normal gain columns must match cortical coordinates")
    if set(hemi) != {"lh", "rh"}:
        raise ValueError("Both cortical hemispheres must be identified explicitly")
    groups = []
    for side in ("lh", "rh"):
        index = np.flatnonzero(hemi == side)
        if patch_labels is not None:
            labels = np.asarray(patch_labels)[index]
            assignments = [(str(label), index[labels == label]) for label in sorted(set(labels))
                           if str(label) not in ("", "unknown", "-1")]
        else:
            centers = farthest_points(xyz[index], min(patches_per_hemi, len(index)))
            distances = np.linalg.norm(xyz[index, None]-xyz[index[centers]][None], axis=2)
            labels = distances.argmin(axis=1)
            assignments = [(f"spatial_{k:03}", index[labels == k]) for k in range(len(centers))]
        groups.extend((side, name, members) for name, members in assignments if len(members))
    columns, records, membership = [], [], []
    for patch_id, (side, name, members) in enumerate(groups):
        U, s, _ = np.linalg.svd(gain[:, members], full_matrices=False)
        column = U[:, 0]*s[0]
        column *= 1 if column[np.argmax(abs(column))] >= 0 else -1
        centroid = xyz[members].mean(axis=0)
        columns.append(column)
        records.append({"patch_id": patch_id, "hemisphere": side, "label": name,
            "n_dipoles": len(members), "x_m": centroid[0], "y_m": centroid[1], "z_m": centroid[2],
            "dominant_mode_energy_fraction": float(s[0]**2/np.sum(s*s)) if s[0] > 0 else 0.,
            "raw_column_norm": float(np.linalg.norm(column)),
            "patch_definition": "supplied_labels" if patch_labels is not None else "deterministic_spatial_Voronoi"})
        membership.extend({"patch_id": patch_id, "gain_column_index": int(k)} for k in members)
    return np.column_stack(columns), records, membership


def information_geometry(C, R):
    cw = whiten(C, R)
    J = cw.T @ cw
    singular = np.linalg.svd(cw, compute_uv=False)
    eigen = singular**2
    fractions = eigen/eigen.sum()
    obs = np.diag(J)
    coherence = J/np.sqrt(np.outer(obs, obs))
    pair = abs(coherence[np.triu_indices(len(obs), 1)])
    rank = int(np.linalg.matrix_rank(cw))
    determinant_sign, logdet = np.linalg.slogdet(J)
    summary = {"rank": rank, "condition_number": float(singular[0]/singular[-1]) if singular[-1] > 0 else np.inf,
        "entropy_effective_rank": float(np.exp(-np.sum(fractions[fractions > 0]*np.log(fractions[fractions > 0])))),
        "effective_rank_definition": "entropy of normalized squared whitened singular values",
        "stable_rank": float(eigen.sum()/eigen[0]), "trace_information": float(np.trace(J)),
        "gain": float(np.trace(J)/C.shape[1]),
        "log_determinant_information": float(logdet) if rank == C.shape[1] and determinant_sign > 0 else np.nan,
        "determinant_information": float(np.exp(logdet)) if rank == C.shape[1] and -700 < logdet < 700 else np.nan,
        "max_abs_coherence": float(pair.max()), "median_abs_coherence": float(np.median(pair)),
        "q90_abs_coherence": float(np.quantile(pair, .9))}
    summary.update({f"singular_value_{k+1}": float(v) for k, v in enumerate(singular)})
    return summary, obs, coherence


def select_patches(candidate, patches, R, count=20):
    """Exactly floor(.2*n_valid) lowest-observability candidates are excluded.

    Hemisphere quotas are 10/10 when count=20. Sampling restarts from scratch
    at .99 only if .98 cannot produce all 20; neither selection uses truth.
    """
    cw = whiten(candidate, R)
    obs = np.sum(cw*cw, axis=0)
    valid = np.isfinite(candidate).all(axis=0) & np.isfinite(obs) & (obs > np.finfo(float).tiny)
    index = np.flatnonzero(valid)
    order = sorted(index, key=lambda k: (obs[k], k))
    excluded = set(order[:int(np.floor(.2*len(order)))])
    eligible = [k for k in order if k not in excluded]
    percentile = {k: (r+1)/len(order) for r, k in enumerate(order)}
    for k, patch in enumerate(patches):
        patch.update(valid_mode=bool(valid[k]), observability=float(obs[k]),
            log_observability=float(np.log(obs[k])) if valid[k] else np.nan,
            observability_percentile=percentile.get(k, np.nan), bottom_20_percent_excluded=k in excluded)
    xyz = np.array([[v[key] for key in ("x_m", "y_m", "z_m")] for v in patches])
    if len(eligible) < count:
        raise ValueError("Not enough nonzero patches after the bottom-20% exclusion")
    denominator = np.sqrt(np.outer(obs, obs))
    mu = np.divide(cw.T @ cw, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    quotas = {"lh": count//2, "rh": count-count//2}
    available = {side:sum(patches[k]["hemisphere"]==side for k in eligible) for side in quotas}
    for side, other in (("lh","rh"),("rh","lh")):
        if available[side] < quotas[side]:
            quotas[other] += quotas[side]-available[side]
            quotas[side] = available[side]
    for threshold in (.98, .99):
        selected, counts = [], {"lh": 0, "rh": 0}
        while len(selected) < count:
            pool = [k for k in eligible if k not in selected and counts[patches[k]["hemisphere"]] < quotas[patches[k]["hemisphere"]]
                    and (not selected or np.max(abs(mu[k, selected])) <= threshold)]
            if not pool:
                break
            if not selected:
                center = xyz[eligible].mean(axis=0)
                score = {k: np.linalg.norm(xyz[k]-center) for k in pool}
            else:
                score = {k: np.linalg.norm(xyz[k]-xyz[selected], axis=1).min() for k in pool}
            chosen = min(pool, key=lambda k: (-score[k], k))
            selected.append(chosen)
            counts[patches[chosen]["hemisphere"]] += 1
        if len(selected) == count:
            return np.asarray(selected), threshold
    raise ValueError("Cannot select balanced 20-patch positive control at coherence <= .99")


def scale_global(candidate, R, development_gaussian_gains):
    reference = float(np.median(development_gaussian_gains))
    raw_gain = float(np.sum(whiten(candidate, R)**2)/candidate.shape[1])
    gamma = float(np.sqrt(reference/raw_gain))
    return gamma*candidate, gamma, reference


def dynamic_observability(A, C, R, horizons=(5, 10, 20)):
    from src.ssm.ssm_varx_p_simulator import build_var_companion_matrix
    F = build_var_companion_matrix(A)
    H = np.zeros((C.shape[0], len(F)))
    H[:, :C.shape[1]] = whiten(C, R)
    W, power, records = np.zeros_like(F), np.eye(len(F)), []
    for horizon in range(1, max(horizons)+1):
        hp = H @ power
        W += hp.T @ hp
        power = power @ F
        if horizon not in horizons:
            continue
        eigen = np.linalg.eigvalsh((W+W.T)/2)[::-1]
        threshold = eigen[0]*len(F)*np.finfo(float).eps
        usable = eigen[eigen > threshold]
        prob = usable/usable.sum()
        records.append({"horizon": horizon, "rank": len(usable),
            "entropy_effective_rank": float(np.exp(-np.sum(prob*np.log(prob)))),
            "condition_non_negligible": float(usable[0]/usable[-1]),
            "minimum_non_negligible_eigenvalue": float(usable[-1]), "maximum_eigenvalue": float(eigen[0]),
            **{f"eigenvalue_{k+1}": float(v) for k, v in enumerate(eigen)},
            **{f"current_source_{k}_observability": float(W[k, k]) for k in range(C.shape[1])}})
    return records


def realistic_noise(raw, R0):
    """Reject physical negative eigenvalues; floor only numerical near-zero modes."""
    matrix = (np.asarray(raw)+np.asarray(raw).T)/2
    if matrix.shape != R0.shape or not np.isfinite(matrix).all():
        raise ValueError("Noise covariance must match the selected sensors")
    eig, U = np.linalg.eigh(matrix)
    scale = float(np.max(abs(eig)))
    if scale <= 0 or eig[0] < -1e-10*scale:
        raise ValueError("Empirical noise covariance is not PSD")
    floor = np.finfo(float).eps*len(eig)*scale
    adjusted = np.maximum(eig, floor)
    matrix = (U*adjusted) @ U.T
    alpha = float(np.trace(R0)/np.trace(matrix))
    return matrix*alpha, {"raw_minimum_eigenvalue": float(eig[0]), "numerical_floor": floor,
        "floored_eigenvalues": int((eig < floor).sum()), "global_noise_scale_alpha": alpha,
        "relative_floor_change": float(np.linalg.norm(adjusted-eig)/np.linalg.norm(eig))}

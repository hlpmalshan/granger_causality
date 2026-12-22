"""37B repeated-sampling truth: only the requested support count changes."""
import numpy as np
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data, var_companion_spectral_radius
from src.varx.varx_generator import generate_colored_input


def repeated_truth(seed):
    """Copy 37A's coefficient draws/scaling, with exactly three active pairs."""
    m, p = 4, 5
    rng = np.random.default_rng(seed)
    A = np.zeros((p, m, m))
    A[0] += np.diag(rng.uniform(.25, .45, m))
    A[1] += np.diag(rng.uniform(-.12, -.04, m))
    pairs = [(source, target) for source in range(m) for target in range(m) if source != target]
    selected = rng.choice(len(pairs), 3, replace=False)
    mask = np.zeros((m, m), bool)
    for index in selected:
        source, target = pairs[index]
        sign = rng.choice((-1., 1.))
        A[0, target, source] = sign*rng.uniform(.08, .16)
        A[1, target, source] = sign*rng.uniform(.03, .09)
        mask[target, source] = True
    extra_rng = np.random.default_rng(seed+37)
    for lag in range(2, p):
        A[lag][mask] = np.sign(A[1][mask])*extra_rng.uniform(.03, .09, int(mask.sum()))
    before = var_companion_spectral_radius(A)
    scale = 1.
    if before > .82:
        lo, hi = 0., 1.
        for _ in range(50):
            mid = (lo+hi)/2
            if var_companion_spectral_radius(A*mid) <= .82:
                lo = mid
            else:
                hi = mid
        scale = lo
        A *= scale
    rng_B = np.random.default_rng(seed+19)
    B = np.array([rng_B.normal(0, size=(4, 1))*s for s in (.45, .25, .15)])
    C = np.random.default_rng(seed+100).normal(0, 1/np.sqrt(8), (8, 4))
    C /= np.median(np.linalg.norm(C, axis=0))
    u = generate_colored_input(1300, .95, 1., random_seed=seed+200)
    return {"A": A, "mask": mask, "B": B, "C": C, "Q": .5*np.eye(4), "R": .6*np.eye(8), "u_full": u,
            "generation": {"spectral_radius_before_scaling": before, "stability_scale": scale,
                           "spectral_radius": var_companion_spectral_radius(A), "active_edges": int(mask.sum())}}


def repeated_dataset(truth, noise_seed):
    simulated = generate_ssm_varx_p_data(truth["A"], truth["B"], truth["u_full"], truth["Q"], truth["R"],
        C=truth["C"], burn_in=300, random_seed=noise_seed, return_augmented=True)
    return {**{key: truth[key] for key in ("A", "B", "C", "Q", "R", "mask")},
            **{key: simulated[key] for key in ("x", "y", "u")}}

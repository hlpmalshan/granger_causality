"""37A truth: exact copies of 36A generalized_network and simulate_network.

Copied from the closest p=5 controlled-Gaussian experiment. This isolates
changes to the estimator and avoids importing historical UQ workflow code.
"""
import numpy as np
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data, var_companion_spectral_radius
from src.varx.varx_generator import generate_colored_input


def generalized_network(m, seed, p, extension, target_radius=.82):
    """Copy canonical support/first-two-lag draws exactly; explicit new lag rule."""
    if extension is None:
        raise ValueError("Choose the lag-3:5 simulation rule before running networks")
    rng = np.random.default_rng(seed)
    A = np.zeros((p, m, m))
    A[0] += np.diag(rng.uniform(.25, .45, m))
    A[1] += np.diag(rng.uniform(-.12, -.04, m))
    pairs = [(source, target) for source in range(m) for target in range(m) if source != target]
    selected = rng.choice(len(pairs), max(1, round(.05*m*(m-1))), replace=False)
    mask = np.zeros((m, m), bool)
    for index in selected:
        source, target = pairs[index]; sign = rng.choice((-1., 1.))
        A[0, target, source] = sign*rng.uniform(.08, .16)
        A[1, target, source] = sign*rng.uniform(.03, .09)
        mask[target, source] = True
    extra_rng = np.random.default_rng(seed+37)
    for lag in range(2, p):
        if extension == "repeat_lag2_range":
            A[lag][mask] = np.sign(A[1][mask])*extra_rng.uniform(.03, .09, int(mask.sum()))
        else:
            A[lag][mask] = A[1][mask]*(.5**(lag-1))
    before = var_companion_spectral_radius(A)
    scale = 1.
    if before > target_radius:
        # VAR(p) radius is not linear in coefficient scale. Validate the actual
        # companion radius after bisection, instead of using radius ratios.
        lo, hi = 0., 1.
        for _ in range(50):
            mid = (lo+hi)/2
            if var_companion_spectral_radius(A*mid) <= target_radius:
                lo = mid
            else:
                hi = mid
        scale = lo; A *= scale
    radius = var_companion_spectral_radius(A)
    if radius >= 1:
        raise ValueError("Unstable generated companion matrix")
    return A, mask, {"spectral_radius_before_scaling": before,
                    "spectral_radius": radius, "stability_scale": scale}


def simulate_network(cfg, network):
    A, mask, diagnostics = generalized_network(cfg["M_x"], network, cfg["p"], cfg["lag_extension"])
    rng = np.random.default_rng(network+19)
    B = np.asarray([rng.normal(0, scale, (cfg["M_x"], 1)) for scale in cfg["B_scales"]])
    rng_C = np.random.default_rng(network+100)
    C = rng_C.normal(0, 1/np.sqrt(cfg["M_y"]), (cfg["M_y"], cfg["M_x"]))
    C /= np.median(np.linalg.norm(C, axis=0))
    Q, R = cfg["Q_true_scalar"]*np.eye(cfg["M_x"]), cfg["R_true_scalar"]*np.eye(cfg["M_y"])
    u = generate_colored_input(cfg["T"]+cfg["burn_in"], cfg["input_AR_coefficient"],
                              cfg["input_noise_std"], random_seed=network+200)
    simulated = generate_ssm_varx_p_data(A, B, u, Q, R, C=C,
        burn_in=cfg["burn_in"], random_seed=network+300, return_augmented=True)
    data = {"A": A, "B": B, "C": C, "Q": Q, "R": R, "mask": mask,
            "x": simulated["x"], "y": simulated["y"], "u": simulated["u"]}
    return data, diagnostics

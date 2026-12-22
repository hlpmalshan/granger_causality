"""37B reduced latent sampler execution and posterior summaries."""
from __future__ import annotations

import time
import numpy as np
import jax
import jax.numpy as jnp
from scipy.linalg import block_diag
from scipy.special import softmax

from src.ssm.gp_nonvar_core import (
    kernel_bank, gaussian_rows, initial_beta, physical_from_white, white_from_physical,
    update_alpha, theta_log_probabilities, gibbs_transition)
from src.ssm.gp_nonvar_jax import kalman_loglik, latent_potential, white_beta
from src.ssm.gp_nonvar_nuts import LatentNUTS
from src.ssm.gp_nonvar_ess import elliptical_slice
from src.ssm.gp_group_ard import oracle_statistics
from src.ssm.gp_group_ard_reference import input_offsets
from src.stats.gp_nonvar_oracle import seed_for, metric_in_white
from src.stats.gp_nonvar_diagnostics import active_columns, posterior_moments, mcmc_diagnostics, stability
from src.stats.gp_nonvar_support import ROOT, checkpoint_load, checkpoint_save, atomic_csv


def validate_gradient(data, anchor, output):
    m = data["Q"].shape[0]
    kernel = jnp.asarray(kernel_bank("GP-FIXED")[0])
    args = tuple(map(jnp.asarray, (data["y"], input_offsets(data["u"], data["B"]), data["C"], data["Q"], data["R"])))
    alpha = jnp.full((m, m), 1000.).at[jnp.arange(m), jnp.arange(m)].set(1.)
    beta = initial_beta(m, 5)
    # Epsilon is measured in unit physical-A directions, avoiding arbitrary
    # multiplication of the validation step by the 100-SD self-history prior.
    position = jnp.asarray(beta.reshape(-1))
    def physical_potential(flat):
        b = flat.reshape(m, -1)
        z = white_beta(b, alpha, kernel)
        return .5*jnp.vdot(z, z)-kalman_loglik(b, *args)
    potential = jax.jit(physical_potential)
    gradient = np.asarray(jax.grad(potential)(position))
    rng = np.random.default_rng(seed_for("gradient", anchor, "NUTS", "GP-FIXED"))
    rows = []
    for direction_id in range(5):
        direction = rng.normal(size=position.shape)
        direction /= np.linalg.norm(direction)
        derivative = float(gradient@direction)
        for epsilon in (1e-4, 3e-5, 1e-5):
            fd = (float(potential(position+epsilon*direction))-float(potential(position-epsilon*direction)))/(2*epsilon)
            error = abs(fd-derivative)/max(abs(fd), abs(derivative), 1e-12)
            rows.append({"anchor": anchor, "direction": direction_id, "epsilon": epsilon,
                         "AD_directional_derivative": derivative, "finite_difference": fd,
                         "relative_error": error, "coordinate_convention": "unit physical A direction", "passed": error <= 1e-6})
    atomic_csv(rows, output)
    if not all(r["passed"] for r in rows):
        raise RuntimeError("Reduced Kalman posterior gradient validation failed; NUTS remains closed")
    return rows


def run_latent_sampler(data, anchor, prior, method, config, digest, stage="1"):
    name = f"{stage}_{anchor}_{prior}_{method}"
    path = ROOT/"checkpoints"/(name+".pkl")
    m, p, chains = data["Q"].shape[0], config["p"], 4
    d = m*p
    kernels = kernel_bank(prior)
    offsets = input_offsets(data["u"], data["B"])
    settings = config["NUTS" if method == "NUTS" else "ESS" if method == "ESS" else "GIBBS"]
    burn = settings.get("warmup", settings.get("burn_in"))
    state = checkpoint_load(path, digest)
    if state is None:
        rng = np.random.default_rng(seed_for(stage, anchor, method, prior))
        beta = np.array([initial_beta(m, p)+rng.normal(0, .01, (m, d)) for _ in range(chains)])
        alpha = np.full((chains, m, m), 1000.)
        for a in alpha:
            np.fill_diagonal(a, 1.)
        state = {"beta": beta, "alpha": alpha, "indices": np.array([0, 3, 6, 9]) if len(kernels) > 1 else np.zeros(4, int),
            "rng_state": rng.bit_generator.state, "completed_transitions": 0,
            "draws": np.empty((chains, 0, m, d)), "alpha_draws": np.empty((chains, 0, m, m)),
            "theta": np.empty((chains, 0), int), "energies": np.empty((chains, 0)),
            "steps": np.empty((chains, 0), int), "diverging": np.empty((chains, 0), bool),
            "wall_seconds": 0., "CPU_seconds": 0., "likelihood_evaluations": 0, "slice_shrinks": 0}
    if method == "NUTS":
        engine = LatentNUTS(burn)
        data_args = tuple(map(jnp.asarray, (data["y"], offsets, data["C"], data["Q"], data["R"])))
        # Observation-only numerical metric; no oracle x or VI covariance is used.
        proxy = data["y"]@np.linalg.pinv(data["C"]).T
        stats = oracle_statistics(proxy, data["u"], data["B"], p)
        _, covariance = gaussian_rows(stats, state["alpha"][0], kernels[0], np.diag(data["Q"]))
        metric = block_diag(*metric_in_white(state["alpha"][0], kernels[0], covariance))
        z = np.array([white_from_physical(b, a, kernels[k]).reshape(-1)
                      for b, a, k in zip(state["beta"], state["alpha"], state["indices"])])
        keys = jax.random.split(jax.random.PRNGKey(seed_for(stage, anchor, method, prior)), 8)
        initial = engine.initialize(jnp.asarray(z), jnp.asarray(state["alpha"]), jnp.asarray(state["indices"]),
                                     jnp.asarray(kernels), data_args, jnp.asarray(metric), keys[:4])
        if "nuts_state" not in state:
            state["nuts_state"], state["hyper_keys"] = jax.device_get(initial), np.asarray(keys[4:])
    elif method == "ESS":
        likelihood = jax.jit(lambda b: kalman_loglik(b, *map(jnp.asarray,
            (data["y"], offsets, data["C"], data["Q"], data["R"]))))
        if "current_loglik" not in state:
            state["current_loglik"] = np.array([float(likelihood(b)) for b in state["beta"]])
    retained = state["draws"].shape[1]
    target = min(settings["maximum_retained"], settings["initial_retained"]+
        max(0, (retained-settings["initial_retained"]+settings["extension"]-1)//settings["extension"])*settings["extension"])
    while True:
        while state["completed_transitions"] < burn+target:
            before = state["completed_transitions"]
            count = min(config["checkpoint_transitions"], burn+target-before)
            if before < burn:
                count = min(count, burn-before)
            wall, cpu = time.perf_counter(), time.process_time()
            if method == "NUTS":
                carry, output = jax.device_get(engine.chunk(jax.tree.map(jnp.asarray, state["nuts_state"]),
                    jnp.asarray(state["alpha"]), jnp.asarray(state["indices"]), jnp.asarray(state["hyper_keys"]),
                    jnp.asarray(kernels), data_args, count=count))
                state["nuts_state"], state["alpha"], state["indices"], state["hyper_keys"] = carry
                samples, alpha_samples, theta, diagnostic = output
                samples, alpha_samples, theta = samples.transpose(1, 0, 2, 3), alpha_samples.transpose(1, 0, 2, 3), theta.T
                state["beta"] = samples[:, -1].copy()
                energy, steps, divergent, _ = diagnostic
                state["likelihood_evaluations"] += int(np.sum(steps)+count*4)
                if before >= burn:
                    for key, value in (("energies", energy), ("steps", steps), ("diverging", divergent)):
                        state[key] = np.concatenate((state[key], value.T), axis=1)
            else:
                rng = np.random.default_rng()
                rng.bit_generator.state = state["rng_state"]
                samples, alpha_samples, theta = [], [], []
                for _ in range(count):
                    for chain in range(chains):
                        beta, alpha, index = state["beta"][chain], state["alpha"][chain], state["indices"][chain]
                        if method == "GIBBS":
                            beta, alpha, index = gibbs_transition(beta, alpha, index, kernels, data, rng, offsets=offsets)
                        else:
                            for row in range(m):
                                for self_block in (True, False):
                                    cols = np.array([lag*m+source for lag in range(p) for source in range(m)
                                                     if (source == row) == self_block])
                                    z = np.zeros_like(beta)
                                    z[row, cols] = rng.standard_normal(len(cols))
                                    nu = physical_from_white(z, alpha, kernels[index])[row, cols]
                                    def loglik(value):
                                        proposed = beta.copy()
                                        proposed[row, cols] = value
                                        return likelihood(proposed)
                                    value, ll, evaluations, shrinks = elliptical_slice(beta[row, cols], nu, loglik,
                                        state["current_loglik"][chain], rng)
                                    beta[row, cols] = value
                                    state["current_loglik"][chain] = ll
                                    state["likelihood_evaluations"] += evaluations
                                    state["slice_shrinks"] += shrinks
                            alpha = update_alpha(beta, kernels[index], rng)
                            if len(kernels) > 1:
                                index = int(rng.choice(len(kernels), p=softmax(theta_log_probabilities(beta, alpha, kernels))))
                        state["beta"][chain], state["alpha"][chain], state["indices"][chain] = beta, alpha, index
                    samples.append(state["beta"].copy())
                    alpha_samples.append(state["alpha"].copy())
                    theta.append(state["indices"].copy())
                state["rng_state"] = rng.bit_generator.state
                samples, alpha_samples, theta = np.array(samples).transpose(1, 0, 2, 3), np.array(alpha_samples).transpose(1, 0, 2, 3), np.array(theta).T
            if before >= burn:
                for key, value in (("draws", samples), ("alpha_draws", alpha_samples), ("theta", theta)):
                    state[key] = np.concatenate((state[key], value), axis=1)
            state["completed_transitions"] += count
            state["wall_seconds"] += time.perf_counter()-wall
            state["CPU_seconds"] += time.process_time()-cpu
            checkpoint_save(state, path, digest)
            print(f"37B {name} transitions={state['completed_transitions']} retained/chain={state['draws'].shape[1]}", flush=True)
        extra = {"energies": state["energies"], "num_steps": state["steps"], "diverging": state["diverging"]} if method == "NUTS" else {}
        diagnostics, rhat, bulk, tail = mcmc_diagnostics(state["draws"], active_columns(data["mask"], p), **extra)
        if diagnostics["convergence_passed"] or target >= settings["maximum_retained"]:
            break
        target = min(target+settings["extension"], settings["maximum_retained"])
    mean, covariance = posterior_moments(state["draws"])
    diagnostics.update(stability(state["draws"], mean, p))
    diagnostics["active_ESS_per_second"] = diagnostics["min_active_bulk_ESS"]/state["wall_seconds"]
    return {"draws": state["draws"], "alpha_draws": state["alpha_draws"], "theta": state["theta"],
            "mean": mean, "covariance": covariance, "diagnostics": diagnostics,
            "passed": diagnostics["convergence_passed"], "wall_seconds": state["wall_seconds"],
            "CPU_seconds": state["CPU_seconds"], "likelihood_evaluations": state["likelihood_evaluations"],
            "slice_shrinks": state["slice_shrinks"], "Rhat": rhat, "bulk_ESS": bulk, "tail_ESS": tail}

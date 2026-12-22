"""37B compact screened NUTS execution, with exact fixed-metric checkpoints."""
from __future__ import annotations
import time
import numpy as np
import jax
import jax.numpy as jnp
from scipy.linalg import block_diag, cho_factor, cho_solve
from src.ssm.gp_nonvar_active_nuts import ActiveNUTS
from src.ssm.gp_nonvar_core import kernel_bank, initial_beta
from src.ssm.gp_group_ard import oracle_statistics
from src.ssm.gp_group_ard_reference import input_offsets
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.stats.gp_nonvar_oracle import seed_for
from src.stats.gp_nonvar_diagnostics import mcmc_diagnostics
from src.stats.gp_nonvar_support import ROOT
from src.utils.gp_nonvar_fixed_metric_checkpoint import FixedMetricCheckpoints


def expand_compact(value, columns, m, p=5):
    output = np.zeros((*value.shape[:-2], m, p*m))
    for row in range(m):
        output[..., row, columns[row]] = value[..., row, :]
    return output


def active_metric(data, alpha, kernel, sources, columns):
    """The same observation-proxy regression preconditioner, restricted by row."""
    proxy = data["y"]@np.linalg.pinv(data["C"]).T
    stats = oracle_statistics(proxy, data["u"], data["B"], 5)
    ki = cho_solve(cho_factor(kernel, lower=True), np.eye(5))
    chol = np.linalg.cholesky(kernel)
    metric = {}
    for target, row_sources in enumerate(sources):
        prior = block_diag(*[1e-4*np.eye(5) if source == target else alpha[target, g]*ki
                             for g, source in enumerate(row_sources)])
        root = block_diag(*[100*np.eye(5) if source == target else chol/np.sqrt(alpha[target, g])
                            for g, source in enumerate(row_sources)])
        gram = stats["S_zz"][np.ix_(columns[target], columns[target])]/data["Q"][target, target]
        covariance = cho_solve(cho_factor(gram+prior, lower=True), np.eye(len(root)))
        white = np.linalg.solve(root, np.linalg.solve(root, covariance).T).T
        metric[(f"row_{target:03d}",)] = (white+white.T)/2
    return metric


def compact_stability(draws, mean, columns, p=5):
    m = len(mean)
    flat = draws.reshape(-1, *draws.shape[2:])
    unstable = 0
    for start in range(0, len(flat), 32):
        beta = expand_compact(flat[start:start+32], columns, m, p)
        F = np.zeros((len(beta), p*m, p*m))
        F[:, :m] = beta
        F[:, m:, :m*(p-1)] = np.eye(m*(p-1))
        unstable += int(np.sum(np.max(abs(np.linalg.eigvals(F)), axis=1) >= 1.))
    radius = var_companion_spectral_radius(mean.reshape(m, p, m).transpose(1, 0, 2))
    fraction = unstable/len(flat)
    return {"posterior_unstable_draw_fraction": fraction, "posterior_mean_spectral_radius": radius,
        "posterior_stability_qualified": bool(fraction <= .05 and radius < 1.),
        "stability_draw_count": len(flat)}


def run_active_nuts(data, network, prior, sources, config, digest, stage="3C"):
    name = f"{stage}_{network}_{prior}_NUTS"
    path = ROOT/"checkpoints"/(name+".pkl")
    codec = FixedMetricCheckpoints()
    sources = np.asarray(sources, dtype=int)
    m, count_groups = sources.shape
    settings, p = config["NUTS"], 5
    burn = settings["warmup"]
    engine = ActiveNUTS(sources, p=p, warmup=burn)
    columns = np.asarray(engine.columns)
    kernel = jnp.asarray(kernel_bank(prior)[0])
    args = tuple(map(jnp.asarray, (data["y"], input_offsets(data["u"], data["B"]), data["C"], data["Q"], data["R"])))
    state = codec.load(path, digest)
    if state is None:
        rng = np.random.default_rng(seed_for(stage, network, "NUTS", prior))
        full = np.array([initial_beta(m, p)+rng.normal(0, .01, (m, p*m)) for _ in range(4)])
        compact = np.array([[b[row, columns[row]] for row in range(m)] for b in full])
        alpha = np.broadcast_to(np.where(sources == np.arange(m)[:, None], 1., 1000.)[None],
                                (4, m, count_groups)).copy()
        state = {"beta": compact, "alpha": alpha, "completed_transitions": 0,
            "draws": np.empty((4, 0, m, p*count_groups)), "alpha_draws": np.empty((4, 0, m, count_groups)),
            "energies": np.empty((4, 0)), "steps": np.empty((4, 0), int), "diverging": np.empty((4, 0), bool),
            "wall_seconds": 0., "CPU_seconds": 0., "likelihood_evaluations": 0}
    if not np.array_equal(sources, state.get("sources", sources)):
        raise ValueError("Active-set checkpoint source groups changed")
    state["sources"] = sources
    z = jax.vmap(lambda b, a: engine.white(b.reshape(m, count_groups, p), a, kernel))(
        jnp.asarray(state["beta"]), jnp.asarray(state["alpha"]))
    metric = jax.tree.map(jnp.asarray, active_metric(data, state["alpha"][0], np.asarray(kernel), sources, columns))
    keys = jax.random.split(jax.random.PRNGKey(seed_for(stage, network, "NUTS", prior)), 8)
    initial = engine.initialize(z, jnp.asarray(state["alpha"]), kernel, args, metric, keys[:4])
    if "nuts_state" not in state:
        state["nuts_state"], state["hyper_keys"] = jax.device_get(initial), np.asarray(keys[4:])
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
            carry, output = jax.device_get(engine.chunk(jax.tree.map(jnp.asarray, state["nuts_state"]),
                jnp.asarray(state["alpha"]), jnp.asarray(state["hyper_keys"]), kernel, args, count=count))
            state["nuts_state"], state["alpha"], state["hyper_keys"] = carry
            beta, alpha, diagnostic = output
            beta, alpha = beta.transpose(1, 0, 2, 3), alpha.transpose(1, 0, 2, 3)
            state["beta"] = beta[:, -1].copy()
            energy, steps, divergent, _ = diagnostic
            state["likelihood_evaluations"] += int(np.sum(steps)+4*count)
            if before >= burn:
                for key, value in (("draws", beta), ("alpha_draws", alpha), ("energies", energy.T),
                                   ("steps", steps.T), ("diverging", divergent.T)):
                    state[key] = np.concatenate((state[key], value), axis=1)
            state["completed_transitions"] += count
            state["wall_seconds"] += time.perf_counter()-wall
            state["CPU_seconds"] += time.process_time()-cpu
            codec.save(state, path, digest)
            print(f"37B {name} transitions={state['completed_transitions']} retained/chain={state['draws'].shape[1]}", flush=True)
        active = np.repeat(data["mask"][np.arange(m)[:, None], sources], p, axis=1)
        diagnostics, rhat, bulk, tail = mcmc_diagnostics(state["draws"], active, energies=state["energies"],
                                                       num_steps=state["steps"], diverging=state["diverging"])
        if diagnostics["convergence_passed"] or target >= settings["maximum_retained"]:
            break
        target = min(target+settings["extension"], settings["maximum_retained"])
    flat = state["draws"].reshape(-1, m, count_groups*p)
    compact_mean = flat.mean(axis=0)
    mean = expand_compact(compact_mean, columns, m, p)
    covariance = []
    for row in range(m):
        full_cov = np.zeros((p*m, p*m))
        full_cov[np.ix_(columns[row], columns[row])] = np.cov(flat[:, row], rowvar=False)
        covariance.append(full_cov)
    diagnostics.update(compact_stability(state["draws"], mean, columns, p))
    diagnostics["active_ESS_per_second"] = diagnostics["min_active_bulk_ESS"]/state["wall_seconds"]
    index = np.linspace(0, state["draws"].shape[1]-1, 50, dtype=int)
    thinned = expand_compact(state["draws"][:, index].reshape(200, m, p*count_groups), columns, m, p)
    return {"mean": mean, "covariance": covariance, "draws": thinned[None],
        "compact_draws": state["draws"], "compact_alpha_draws": state["alpha_draws"],
        "sources": sources, "active_columns": columns, "Rhat": rhat, "bulk_ESS": bulk, "tail_ESS": tail,
        "diagnostics": diagnostics, "passed": diagnostics["convergence_passed"],
        "wall_seconds": state["wall_seconds"], "CPU_seconds": state["CPU_seconds"],
        "likelihood_evaluations": state["likelihood_evaluations"],
        "model_restriction": "all unselected coefficient groups fixed to zero; selected-group priors unchanged"}

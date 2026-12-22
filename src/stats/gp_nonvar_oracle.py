"""37B Stage 0A exact Gaussian sampler validation, with atomic chunk resume."""
from __future__ import annotations

import hashlib
import time
import numpy as np
import jax
import jax.numpy as jnp

from src.ssm.gp_nonvar_core import kernel_bank, gaussian_rows, white_from_physical
from src.ssm.gp_nonvar_nuts import OracleNUTS
from src.ssm.gp_nonvar_ess import oracle_ess_chunk
from src.ssm.gp_group_ard import oracle_statistics
from src.stats.gp_nonvar_diagnostics import (
    active_columns, posterior_moments, exact_gaussian_fidelity, mcmc_diagnostics, stability)
from src.stats.gp_nonvar_support import (
    ROOT, STAGES, oracle_data, frozen_alpha, stage_digest, work_unit,
    checkpoint_load, checkpoint_save, atomic_csv, atomic_json)


NUMERICAL_SOURCES = ["src/ssm/gp_nonvar_core.py", "src/ssm/gp_nonvar_jax.py",
    "src/ssm/gp_nonvar_nuts.py", "src/ssm/gp_nonvar_ess.py", "src/stats/gp_nonvar_diagnostics.py"]


def seed_for(stage, network, method, prior, chain=0):
    text = f"3700000000|{stage}|{network}|{method}|{prior}|{chain}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def prior_root(alpha_row, target, kernel):
    p, m = len(kernel), len(alpha_row)
    root = np.zeros((p*m, p*m))
    chol = np.linalg.cholesky(kernel)
    for source in range(m):
        idx = np.arange(p)*m+source
        root[np.ix_(idx, idx)] = 100*np.eye(p) if source == target else chol/np.sqrt(alpha_row[source])
    return root


def metric_in_white(alpha, kernel, covariance):
    values = []
    for target, cov in enumerate(covariance):
        root = prior_root(alpha[target], target, kernel)
        white_cov = np.linalg.solve(root, np.linalg.solve(root, cov).T).T
        values.append((white_cov+white_cov.T)/2)
    return np.array(values)


def _new_state(data, stats, alpha, kernel, method, network, prior, config, infer_alpha=False):
    mean, covariances = gaussian_rows(stats, alpha, kernel, np.diag(data["Q"]))
    rng = np.random.default_rng(seed_for("0B" if infer_alpha else "0A", network, method, prior))
    chains, m, d = 4, *mean.shape
    beta = np.array([[mean[i]+.1*np.linalg.cholesky(covariances[i])@rng.standard_normal(d)
                      for i in range(m)] for _ in range(chains)])
    return {"beta": beta, "alpha": np.repeat(alpha[None], chains, axis=0),
            "rng_state": rng.bit_generator.state, "completed_transitions": 0,
            "draws": np.empty((chains, 0, m, d)), "alpha_draws": np.empty((chains, 0, m, m)),
            "energies": np.empty((chains, 0, m)), "steps": np.empty((chains, 0, m), dtype=np.int64),
            "diverging": np.empty((chains, 0, m), dtype=bool),
            "slice_evaluations": 0, "slice_shrinks": 0, "wall_seconds": 0., "CPU_seconds": 0.}


def run_oracle_sampler(data, network, prior, method, config, digest, infer_alpha=False):
    stage = "0B" if infer_alpha else "0A"
    name = f"{stage}_{network}_{prior}_{method}"
    path = ROOT/"checkpoints"/(name+".pkl")
    kernel = kernel_bank(prior)[0]
    alpha = frozen_alpha(network, prior)
    stats = oracle_statistics(data["x"], data["u"], data["B"], config["p"])
    exact_mean, exact_covariance = gaussian_rows(stats, alpha, kernel, np.diag(data["Q"]))
    state = checkpoint_load(path, digest)
    if state is None:
        state = _new_state(data, stats, alpha, kernel, method, network, prior, config, infer_alpha)
    m, d = exact_mean.shape
    settings = config["NUTS" if method == "NUTS" else "ESS"]
    burn = settings.get("warmup", settings.get("burn_in"))
    if method == "NUTS":
        engine = OracleNUTS(burn, infer_alpha)
        z = np.array([white_from_physical(b, a, kernel) for b, a in zip(state["beta"], state["alpha"])])
        targets = jnp.tile(jnp.arange(m), 4)
        rhs = jnp.tile(stats["S_zx"].T, (4, 1))
        qdiag = jnp.tile(np.diag(data["Q"]), 4)
        metric = jnp.tile(metric_in_white(alpha, kernel, exact_covariance), (4, 1, 1))
        key = jax.random.PRNGKey(seed_for(stage, network, method, prior))
        keys = jax.random.split(key, 8*m)
        initial = engine.initialize(jnp.asarray(z.reshape(4*m, d)), jnp.asarray(state["alpha"].reshape(4*m, m)),
             targets, jnp.asarray(kernel), jnp.asarray(stats["S_zz"]), rhs, qdiag, metric, keys[:4*m])
        if "nuts_state" not in state:
            state["nuts_state"], state["hyper_keys"] = jax.device_get(initial), np.asarray(keys[4*m:])
    retained = state["draws"].shape[1]
    # Resume at the next original diagnostic boundary, never shift that grid.
    target_retained = min(settings["maximum_retained"], settings["initial_retained"]+
        max(0, (retained-settings["initial_retained"]+settings["extension"]-1)//settings["extension"])*settings["extension"])
    while True:
        limit = burn+target_retained
        while state["completed_transitions"] < limit:
            before = state["completed_transitions"]
            count = min(config["checkpoint_transitions"], limit-before)
            if before < burn:
                count = min(count, burn-before)
            wall, cpu = time.perf_counter(), time.process_time()
            if method == "NUTS":
                result = engine.chunk(jax.tree.map(jnp.asarray, state["nuts_state"]),
                    jnp.asarray(state["alpha"].reshape(4*m, m)), jnp.asarray(state["hyper_keys"]),
                    targets, jnp.asarray(kernel), jnp.asarray(stats["S_zz"]), rhs, qdiag, count=count)
                carry, output = jax.device_get(result)
                state["nuts_state"], final_alpha, state["hyper_keys"] = carry
                beta, alpha_samples, diagnostics = output
                samples = beta.reshape(count, 4, m, d).transpose(1, 0, 2, 3)
                alpha_samples = alpha_samples.reshape(count, 4, m, m).transpose(1, 0, 2, 3)
                state["beta"], state["alpha"] = samples[:, -1].copy(), final_alpha.reshape(4, m, m)
                energy, steps, divergent, _ = diagnostics
                if before >= burn:
                    for key_name, values in (("energies", energy), ("steps", steps), ("diverging", divergent)):
                        state[key_name] = np.concatenate((state[key_name], values.reshape(count, 4, m).transpose(1, 0, 2)), axis=1)
            else:
                rng = np.random.default_rng()
                rng.bit_generator.state = state["rng_state"]
                beta, alpha_final, samples, alpha_samples, evaluations, shrinks = oracle_ess_chunk(
                    state["beta"], state["alpha"], np.linalg.cholesky(kernel), stats["S_zz"], stats["S_zx"],
                    np.diag(data["Q"]), count, infer_alpha, rng)
                state["beta"], state["alpha"] = beta, alpha_final
                state["rng_state"] = rng.bit_generator.state
                samples, alpha_samples = samples.transpose(1, 0, 2, 3), alpha_samples.transpose(1, 0, 2, 3)
                state["slice_evaluations"] += int(evaluations.sum())
                state["slice_shrinks"] += int(shrinks.sum())
            if before >= burn:
                state["draws"] = np.concatenate((state["draws"], samples), axis=1)
                state["alpha_draws"] = np.concatenate((state["alpha_draws"], alpha_samples), axis=1)
            state["completed_transitions"] += count
            state["wall_seconds"] += time.perf_counter()-wall
            state["CPU_seconds"] += time.process_time()-cpu
            checkpoint_save(state, path, digest)
            if state["completed_transitions"] % 500 == 0:
                print(f"37B {name} transitions={state['completed_transitions']} retained/chain={state['draws'].shape[1]}", flush=True)
        active = active_columns(data["mask"], config["p"])
        extra = {"energies": state["energies"], "num_steps": state["steps"], "diverging": state["diverging"]} if method == "NUTS" else {}
        diagnostics, rhat, bulk, tail = mcmc_diagnostics(state["draws"], active, **extra)
        mean, covariance = posterior_moments(state["draws"])
        fidelity = exact_gaussian_fidelity(mean, covariance, exact_mean, exact_covariance, data["mask"], config["p"]) if not infer_alpha else {}
        passed = diagnostics["convergence_passed"] and (infer_alpha or fidelity["analytic_fidelity_passed"])
        print(f"37B {name} Rhat={diagnostics['max_active_Rhat']:.4f} ESSbulk={diagnostics['min_active_bulk_ESS']:.1f} passed={passed}", flush=True)
        if passed or target_retained >= settings["maximum_retained"]:
            break
        target_retained = min(target_retained+settings["extension"], settings["maximum_retained"])
    posterior_stability = stability(state["draws"], mean, config["p"])
    diagnostics.update(posterior_stability)
    return {"draws": state["draws"], "alpha_draws": state["alpha_draws"], "mean": mean, "covariance": covariance,
            "diagnostics": diagnostics, "exact_fidelity": fidelity, "passed": bool(passed),
            "wall_seconds": state["wall_seconds"], "CPU_seconds": state["CPU_seconds"],
            "slice_evaluations": state["slice_evaluations"], "slice_shrinks": state["slice_shrinks"],
            "exact_mean": exact_mean, "exact_covariance": exact_covariance,
            "Rhat": rhat, "bulk_ESS": bulk, "tail_ESS": tail}


def run_stage_0A(config):
    path = ROOT/STAGES[0]
    digest = stage_digest(config, NUMERICAL_SOURCES)
    atomic_json({"numerical_configuration": config, "work_unit_digest": digest}, path/"config.json")
    rows, references = [], []
    for network in config["oracle_networks"]:
        data = oracle_data(network)
        for prior in ("IND", "GP-FIXED"):
            for method in ("NUTS", "ESS"):
                result = work_unit(f"0A_{network}_{prior}_{method}", digest,
                    lambda: run_oracle_sampler(data, network, prior, method, config, digest))["value"]
                rows.append({"network": network, "prior": prior, "method": method,
                    **result["diagnostics"], **result["exact_fidelity"], "passed": result["passed"],
                    "wall_seconds": result["wall_seconds"], "CPU_seconds": result["CPU_seconds"],
                    "slice_evaluations": result["slice_evaluations"], "slice_shrinks": result["slice_shrinks"]})
                atomic_csv(rows, path/"fixed_alpha_sampler_validation.csv")
                if method == "NUTS":
                    for target in range(result["exact_mean"].shape[0]):
                        for col in range(result["exact_mean"].shape[1]):
                            references.append({"network": network, "prior": prior, "target": target, "row_column": col,
                                "exact_mean": result["exact_mean"][target, col],
                                "exact_variance": result["exact_covariance"][target][col, col]})
                del result  # Raw completed chains stay on disk while the next method runs.
            atomic_csv(references, path/"analytic_gaussian_reference.csv")
    qualified = {method: all(r["passed"] for r in rows if r["method"] == method) for method in ("NUTS", "ESS")}
    atomic_json({"phase": "0A", "qualified": qualified, "all_networks_required": True}, path/"stage_0_gate.json")
    atomic_csv(rows, path/"sampler_convergence.csv")
    return qualified, rows, digest

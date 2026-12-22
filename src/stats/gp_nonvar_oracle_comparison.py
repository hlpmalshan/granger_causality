"""37B Stage 0B: learned alpha with known states; Gibbs is the reference."""
from __future__ import annotations

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from src.ssm.gp_nonvar_core import kernel_bank, gaussian_rows
from src.ssm.gp_nonvar_gibbs import oracle_gibbs_chunk
from src.ssm.gp_nonvar_laplace import oracle_laplace
from src.ssm.gp_group_ard import oracle_statistics
from src.stats.gp_nonvar_oracle import NUMERICAL_SOURCES, run_oracle_sampler, _new_state, seed_for
from src.stats.gp_nonvar_diagnostics import (
    posterior_moments, posterior_fidelity, mcmc_diagnostics, active_columns, stability)
from src.stats.gp_nonvar_support import (
    ROOT, STAGES, oracle_data, frozen_alpha, stage_digest, work_unit,
    checkpoint_load, checkpoint_save, atomic_csv, atomic_json)


SOURCES = NUMERICAL_SOURCES+["src/ssm/gp_nonvar_gibbs.py", "src/ssm/gp_nonvar_laplace.py",
    "src/stats/gp_nonvar_oracle.py", "src/stats/gp_nonvar_oracle_comparison.py"]


def run_oracle_gibbs(data, network, prior, config, digest):
    name = f"0B_{network}_{prior}_GIBBS"
    path = ROOT/"checkpoints"/(name+".pkl")
    kernel = kernel_bank(prior)[0]
    alpha = frozen_alpha(network, prior)
    stats = oracle_statistics(data["x"], data["u"], data["B"], config["p"])
    state = checkpoint_load(path, digest)
    if state is None:
        state = _new_state(data, stats, alpha, kernel, "GIBBS", network, prior, config, True)
    settings = config["GIBBS"]
    burn = settings["burn_in"]
    retained = state["draws"].shape[1]
    target = min(settings["maximum_retained"], settings["initial_retained"]+
        max(0, (retained-settings["initial_retained"]+settings["extension"]-1)//settings["extension"])*settings["extension"])
    kernel_chol = np.linalg.cholesky(kernel)
    ki = cho_solve(cho_factor(kernel, lower=True), np.eye(len(kernel)))
    while True:
        while state["completed_transitions"] < burn+target:
            before = state["completed_transitions"]
            count = min(config["checkpoint_transitions"], burn+target-before)
            if before < burn:
                count = min(count, burn-before)
            wall, cpu = time.perf_counter(), time.process_time()
            rng = np.random.default_rng()
            rng.bit_generator.state = state["rng_state"]
            beta, alpha, samples, alpha_samples = oracle_gibbs_chunk(state["beta"], state["alpha"],
                kernel_chol, ki, stats["S_zz"], stats["S_zx"], np.diag(data["Q"]), count, rng)
            state["beta"], state["alpha"], state["rng_state"] = beta, alpha, rng.bit_generator.state
            if before >= burn:
                state["draws"] = np.concatenate((state["draws"], samples.transpose(1, 0, 2, 3)), axis=1)
                state["alpha_draws"] = np.concatenate((state["alpha_draws"], alpha_samples.transpose(1, 0, 2, 3)), axis=1)
            state["completed_transitions"] += count
            state["wall_seconds"] += time.perf_counter()-wall
            state["CPU_seconds"] += time.process_time()-cpu
            checkpoint_save(state, path, digest)
            if state["completed_transitions"] % 500 == 0:
                print(f"37B {name} transitions={state['completed_transitions']}", flush=True)
        diagnostics, rhat, bulk, tail = mcmc_diagnostics(state["draws"], active_columns(data["mask"], config["p"]))
        if diagnostics["convergence_passed"] or target >= settings["maximum_retained"]:
            break
        target = min(target+settings["extension"], settings["maximum_retained"])
    mean, covariance = posterior_moments(state["draws"])
    diagnostics.update(stability(state["draws"], mean, config["p"]))
    return {"draws": state["draws"], "alpha_draws": state["alpha_draws"], "mean": mean, "covariance": covariance,
            "diagnostics": diagnostics, "passed": diagnostics["convergence_passed"],
            "wall_seconds": state["wall_seconds"], "CPU_seconds": state["CPU_seconds"],
            "Rhat": rhat, "bulk_ESS": bulk, "tail_ESS": tail}


def run_stage_0B(config, qualified_0A):
    path = ROOT/STAGES[0]
    digest = stage_digest(config, SOURCES)
    rows, group_rows, optimizer_rows = [], [], []
    for network in config["oracle_networks"]:
        data = oracle_data(network)
        for prior in ("IND", "GP-FIXED"):
            reference = work_unit(f"0B_{network}_{prior}_GIBBS", digest,
                lambda: run_oracle_gibbs(data, network, prior, config, digest))["value"]
            rows.append({"network": network, "prior": prior, "method": "GIBBS", "passed": reference["passed"],
                         **reference["diagnostics"], "wall_seconds": reference["wall_seconds"]})
            for method in ("NUTS", "ESS", "LAPLACE"):
                if method != "LAPLACE" and not qualified_0A[method]:
                    rows.append({"network": network, "prior": prior, "method": method, "passed": False,
                                 "execution_status": "NOT_ADVANCED", "reason": "Stage0A sampler gate failed"})
                    continue
                def calculate():
                    if method != "LAPLACE":
                        return run_oracle_sampler(data, network, prior, method, config, digest, infer_alpha=True)
                    stats = oracle_statistics(data["x"], data["u"], data["B"], config["p"])
                    kernel = kernel_bank(prior)[0]
                    initial, _ = gaussian_rows(stats, frozen_alpha(network, prior), kernel, np.diag(data["Q"]))
                    fit = oracle_laplace(stats, kernel, initial, np.diag(data["Q"]))
                    if fit["passed"]:
                        rng = np.random.default_rng(seed_for("0B", network, method, prior))
                        draws = np.array([fit["mean"][row]+rng.standard_normal((200, len(initial[row])))
                            @np.linalg.cholesky(covariance).T for row, covariance in enumerate(fit["covariance"])])
                        fit["draws"] = draws.transpose(1, 0, 2)[None]
                        fit["posterior_stability"] = stability(fit["draws"], fit["mean"], config["p"])
                    return fit
                result = work_unit(f"0B_{network}_{prior}_{method}", digest, calculate)["value"]
                if method == "LAPLACE":
                    optimizer_rows.extend({"network": network, "prior": prior, **r} for r in result["diagnostics"])
                    converged = result["passed"]
                    wall = sum(r["wall_seconds"] for r in result["diagnostics"])
                    numeric_diagnostics = result.get("posterior_stability", {})
                else:
                    converged, wall = result["passed"], result["wall_seconds"]
                    numeric_diagnostics = result["diagnostics"]
                comparisons = (posterior_fidelity(result["mean"], result["covariance"], reference["mean"],
                    reference["covariance"], data["mask"], config["p"]) if converged and reference["passed"] else [])
                passed = bool(converged and reference["passed"] and comparisons and all(r["passed"] for r in comparisons))
                rows.append({"network": network, "prior": prior, "method": method, "passed": passed,
                             "numerically_qualified": converged, "wall_seconds": wall, **numeric_diagnostics})
                group_rows.extend({"network": network, "prior": prior, "method": method, **r} for r in comparisons)
                atomic_csv(rows, path/"inferred_alpha_sampler_validation.csv")
                atomic_csv(group_rows, path/"posterior_covariance_comparison.csv")
                atomic_csv(group_rows, path/"posterior_mean_comparison.csv")
                atomic_csv(optimizer_rows, path/"laplace_diagnostics.csv")
                del result
            del reference
    qualified = {method: all(r["passed"] for r in rows if r["method"] == method)
                 for method in ("NUTS", "ESS", "LAPLACE")}
    atomic_json({"phase": "0B", "qualified_0A": qualified_0A, "qualified_0B": qualified,
                 "all_networks_and_priors_required": True}, path/"stage_0_gate.json")
    atomic_csv(rows, path/"inferred_alpha_sampler_validation.csv")
    atomic_csv(group_rows, path/"posterior_covariance_comparison.csv")
    atomic_csv(group_rows, path/"posterior_mean_comparison.csv")
    atomic_csv(optimizer_rows, path/"laplace_diagnostics.csv")
    return qualified, rows, digest

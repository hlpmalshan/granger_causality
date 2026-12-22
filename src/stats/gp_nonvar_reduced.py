"""37B reduced posterior comparisons, fixed/integrated kernel and selection."""
from __future__ import annotations

import json
import time
import numpy as np
import jax.numpy as jnp
from scipy.special import softmax
from src.ssm.gp_nonvar_core import kernel_bank, initial_beta
from src.ssm.gp_nonvar_laplace import latent_objective, optimize_mode
from src.ssm.gp_group_ard import KERNEL_GRID
from src.ssm.gp_group_ard_reference import input_offsets
from src.stats.gp_nonvar_oracle import seed_for, NUMERICAL_SOURCES
from src.stats.gp_nonvar_latent import run_latent_sampler, validate_gradient
from src.stats.gp_nonvar_diagnostics import (
    active_columns, posterior_moments, mcmc_diagnostics, posterior_fidelity, stability)
from src.stats.gp_nonvar_gc import select_posterior_draws, posterior_gc, gc_fidelity
from src.stats.gp_nonvar_support import (
    ROOT, OLD, STAGES, reduced_data, old_unit, stage_digest, file_hash, work_unit,
    checkpoint_load, atomic_csv, atomic_json)
from src.stats.gp_nonvar_worker import run_job


SOURCES = NUMERICAL_SOURCES+["src/ssm/gp_nonvar_laplace.py", "src/stats/gp_nonvar_latent.py",
    "src/stats/gp_nonvar_gc.py", "src/stats/gp_nonvar_reduced.py", "src/stats/gp_nonvar_worker.py",
    "src/stats/gp_nonvar_oracle.py"]


def old_theta_reference(anchor, data):
    chains = old_unit(f"joint_reference_chains_{anchor}", reference=True)
    draws = np.array([s["A_rows"] for s in chains])
    theta = np.array([s["theta_indices"] for s in chains])
    diag, rhat, bulk, tail = mcmc_diagnostics(draws, active_columns(data["mask"], 5))
    mean, covariance = posterior_moments(draws)
    diag.update(stability(draws, mean, 5))
    if not diag["convergence_passed"]:
        raise RuntimeError("Archived GP-THETA reference does not meet 37B bulk-ESS gates; no posterior comparison is authorized")
    return {"draws": draws, "theta": theta, "mean": mean, "covariance": covariance, "diagnostics": diag,
            "passed": True, "reused_37A": True, "wall_seconds": sum(s["wall_seconds"] for s in chains),
            "Rhat": rhat, "bulk_ESS": bulk, "tail_ESS": tail}


def latent_laplace(data, anchor, prior, digest, stage="1"):
    kernels = kernel_bank(prior)
    m, p = len(data["Q"]), 5
    base_args = tuple(map(jnp.asarray, (data["y"], input_offsets(data["u"], data["B"]), data["C"], data["Q"], data["R"])))
    results = []
    for k, kernel in enumerate(kernels):
        fit = work_unit(f"{stage}_{anchor}_{prior}_LAPLACE_component{k}", digest,
            lambda kernel=kernel: optimize_mode(latent_objective, initial_beta(m, p).reshape(-1),
                                                (jnp.asarray(kernel), *base_args)))["value"]
        results.append(fit)
    diagnostic = [{"component": k, **r["diagnostics"]} for k, r in enumerate(results)]
    if not all(r["diagnostics"]["converged"] for r in results):
        return {"passed": False, "optimizer_diagnostics": diagnostic, "diagnostics": {"convergence_passed": False},
                "wall_seconds": sum(r["diagnostics"]["wall_seconds"] for r in results)}
    log_evidence = np.array([-r["negative_log_posterior"]+m*m*p/2*np.log(2*np.pi)-.5*r["Hessian_logdet"]-np.log(len(kernels)) for r in results])
    weights = softmax(log_evidence)
    mean = sum(w*r["mean"] for w, r in zip(weights, results))
    covariance = sum(w*(r["covariance"]+np.outer(r["mean"]-mean, r["mean"]-mean)) for w, r in zip(weights, results))
    rng = np.random.default_rng(seed_for(stage, anchor, "LAPLACE", prior))
    indices = rng.choice(len(kernels), 200, p=weights)
    draws = np.empty((200, m*m*p))
    for k, result in enumerate(results):
        selected = np.where(indices == k)[0]
        draws[selected] = result["mean"]+rng.standard_normal((len(selected), m*m*p))@np.linalg.cholesky(result["covariance"]).T
    draws = draws.reshape(1, 200, m, m*p)
    row_covariance = [covariance[i*m*p:(i+1)*m*p, i*m*p:(i+1)*m*p] for i in range(m)]
    diag = {"convergence_passed": True, **stability(draws, mean.reshape(m, m*p), p)}
    return {"passed": True, "mean": mean.reshape(m, m*p), "covariance": row_covariance,
            "global_covariance": covariance, "draws": draws, "theta": indices[None], "theta_weights": weights,
            "optimizer_diagnostics": diagnostic, "diagnostics": diag,
            "wall_seconds": sum(r["diagnostics"]["wall_seconds"] for r in results)}


def load_vi(anchor):
    ref_config = json.loads((OLD/"stage_B_latent_uncertainty/joint_reference_config.json").read_text())
    return old_unit(f"B_reduced_{anchor}_GP-MOMENT", reference=True)["value"]


def kernel_decomposition(anchor, data, fixed, integrated):
    vi = load_vi(anchor)
    m, p = len(data["Q"]), 5
    rows = []
    for target, source in zip(*np.where(data["mask"])):
        idx = np.arange(p)*m+source
        a = fixed["covariance"][target][np.ix_(idx, idx)]
        b = integrated["covariance"][target][np.ix_(idx, idx)]
        v = vi.A_row_covariances_[target][np.ix_(idx, idx)]
        rtheta = float(np.median(np.diag(b)/np.diag(a)))
        etheta = float(np.linalg.norm(b-a)/np.linalg.norm(a))
        vi_fixed = float(np.median(np.diag(v)/np.diag(a)))
        vi_full = float(np.median(np.diag(v)/np.diag(b)))
        fixed_full = float(np.median(np.diag(a)/np.diag(b)))
        mechanism = ("MIXED_VARIANCE_GAP" if vi_fixed < .5 and fixed_full < .67 else
                     "VI_VARIANCE_GAP_DOMINATED_BY_LATENT_ARD_COUPLING" if vi_fixed < .5 else
                     "VI_VARIANCE_GAP_DOMINATED_BY_KERNEL_UNCERTAINTY" if fixed_full < .67 else "NO_FROZEN_DOMINANCE_RULE_MET")
        rows.append({"anchor": anchor, "target": target, "source": source, "integrated_fixed_variance_ratio": rtheta,
            "integrated_fixed_group_covariance_error": etheta, "KERNEL_UNCERTAINTY_MATERIAL": rtheta < .8 or rtheta > 1.25 or etheta >= .20,
            "VI_fixed_variance_ratio": vi_fixed, "VI_full_variance_ratio": vi_full,
            "Gibbs_fixed_full_variance_ratio": fixed_full, "variance_gap_mechanism": mechanism})
    return rows


def run_stage_1(config, qualified_0B):
    path = ROOT/STAGES[1]
    digest = stage_digest(config, SOURCES)
    atomic_json({"numerical_configuration": config, "work_unit_digest": digest,
        "production_prior": "GP-FIXED", "GP_THETA_role": "separate kernel-uncertainty target and variance-gap comparison"}, path/"config.json")
    summaries, fidelity, gc_rows, theta_rows, decomposition, manifests, optimizer = [], [], [], [], [], [], []
    for anchor in config["reduced_anchors"]:
        data = reduced_data(anchor)
        if qualified_0B.get("NUTS") or qualified_0B.get("LAPLACE"):
            validate_gradient(data, anchor, path/f"gradient_validation_{anchor}.csv")
        reference_by_prior = {}
        for prior in ("IND", "GP-FIXED", "GP-THETA"):
            if prior == "GP-THETA":
                reference = old_theta_reference(anchor, data)
                reference_memory = {"peak_RAM_bytes": None, "RAM_scope": "historical reference; no isolated method peak available"}
                source = OLD/"artifacts"/f"joint_reference_chains_{anchor}.pkl"
                manifests.append({"anchor": anchor, "prior": prior, "source": str(source), "SHA256": file_hash(source), "reused": True})
            else:
                reference_unit = run_job(f"1_{anchor}_{prior}_GIBBS", digest,
                    {"kind": "latent", "network": anchor, "prior": prior, "method": "GIBBS", "config": config})
                reference = reference_unit["value"]
                reference_memory = {"peak_RAM_bytes": reference_unit["process_lifetime_peak_RAM_bytes"],
                                    "RAM_scope": "isolated method process peak"}
                source = ROOT/"artifacts"/f"1_{anchor}_{prior}_GIBBS.pkl"
                manifests.append({"anchor": anchor, "prior": prior, "reused": False,
                    "source": str(source), "SHA256": file_hash(source), "work_unit_digest": digest})
            if not reference["passed"]:
                raise RuntimeError("A reduced Gibbs reference failed its frozen convergence budget; fidelity is unassessed")
            reference_by_prior[prior] = reference
            ref_draws, ref_indices = select_posterior_draws(reference["draws"], 200)
            reference_gc = work_unit(f"GC_1_{anchor}_{prior}_GIBBS", digest,
                lambda ref_draws=ref_draws: posterior_gc(ref_draws, data["Q"], data["mask"]))["value"]
            summaries.append({"anchor": anchor, "prior": prior, "method": "GIBBS", "posterior_faithful": True,
                "wall_seconds": reference["wall_seconds"], **reference_memory, **reference["diagnostics"]})
            if prior == "GP-THETA":
                probs = np.bincount(reference["theta"].ravel(), minlength=12)/reference["theta"].size
                theta_rows.extend({"anchor": anchor, "method": "GIBBS", "ell": pair[0], "rho": pair[1], "posterior_probability": prob}
                                  for pair, prob in zip(KERNEL_GRID, probs))
            for method in ("NUTS", "ESS", "LAPLACE"):
                if not qualified_0B[method]:
                    summaries.append({"anchor": anchor, "prior": prior, "method": method, "posterior_faithful": False,
                        "execution_status": "NOT_ADVANCED", "reason": "Stage0B qualification failed"})
                    continue
                result_unit = run_job(f"1_{anchor}_{prior}_{method}", digest,
                    {"kind": "latent", "network": anchor, "prior": prior, "method": method, "config": config})
                result = result_unit["value"]
                if method == "LAPLACE":
                    optimizer.extend({"anchor": anchor, "prior": prior, **r} for r in result["optimizer_diagnostics"])
                groups, gc_comparison = [], []
                if result["passed"]:
                    groups = posterior_fidelity(result["mean"], result["covariance"], reference["mean"], reference["covariance"], data["mask"], 5)
                    samples = result["draws"][0] if method == "LAPLACE" else select_posterior_draws(result["draws"], 200)[0]
                    candidate_gc = work_unit(f"GC_1_{anchor}_{prior}_{method}", digest,
                        lambda samples=samples: posterior_gc(samples, data["Q"], data["mask"]))["value"]
                    gc_comparison = gc_fidelity(candidate_gc, reference_gc)
                faithful = bool(result["passed"] and groups and all(r["passed"] for r in groups)
                                and gc_comparison and all(r["passed"] for r in gc_comparison))
                summaries.append({"anchor": anchor, "prior": prior, "method": method, "posterior_faithful": faithful,
                                  "wall_seconds": max(result_unit["wall_seconds"], result["wall_seconds"]),
                                  "numerical_wall_seconds": result["wall_seconds"],
                                  "isolated_job_wall_seconds": result_unit["wall_seconds"],
                                  "wall_scope": "isolated job including initialization, diagnostics and checkpoint writes; lower bounded by accumulated numerical time on resume",
                                  "peak_RAM_bytes": result_unit["process_lifetime_peak_RAM_bytes"],
                                  "RAM_scope": "isolated method process peak", **result["diagnostics"]})
                fidelity.extend({"anchor": anchor, "prior": prior, "method": method, **r} for r in groups)
                gc_rows.extend({"anchor": anchor, "prior": prior, "method": method, **r} for r in gc_comparison)
                if prior == "GP-THETA" and result["passed"]:
                    probs = result.get("theta_weights", np.bincount(result["theta"].ravel(), minlength=12)/result["theta"].size)
                    theta_rows.extend({"anchor": anchor, "method": method, "ell": pair[0], "rho": pair[1], "posterior_probability": prob}
                                      for pair, prob in zip(KERNEL_GRID, probs))
                write_tables(path, summaries, fidelity, gc_rows, theta_rows, manifests, optimizer)
        decomposition.extend(kernel_decomposition(anchor, data, reference_by_prior["GP-FIXED"], reference_by_prior["GP-THETA"]))
        atomic_csv(decomposition, path/"kernel_uncertainty_decomposition.csv")
        atomic_csv(decomposition, path/"vi_variance_gap_decomposition.csv")
        write_tables(path, summaries, fidelity, gc_rows, theta_rows, manifests, optimizer)
    eligible = [method for method in ("NUTS", "ESS", "LAPLACE") if
        all(r["posterior_faithful"] and r.get("posterior_stability_qualified", False) for r in summaries
            if r["method"] == method and r["prior"] in ("IND", "GP-FIXED"))]
    costs = {}
    for method in eligible:
        rows = [r for r in summaries if r["method"] == method and r["prior"] == "GP-FIXED"]
        costs[method] = {"median_wall_seconds": float(np.median([r["wall_seconds"] for r in rows])),
                         "minimum_active_ESS_per_second": min(r.get("min_active_bulk_ESS", 200)/r["wall_seconds"] for r in rows),
                         "median_peak_RAM_bytes": float(np.median([r["peak_RAM_bytes"] for r in rows]))}
    recorded_costs = costs.copy()
    ordered = []
    while costs:
        fastest = min(v["median_wall_seconds"] for v in costs.values())
        close = [m for m, v in costs.items() if v["median_wall_seconds"] <= 1.10*fastest]
        best = max(close, key=lambda m: (costs[m]["minimum_active_ESS_per_second"], -costs[m]["median_peak_RAM_bytes"]))
        ordered.append(best)
        del costs[best]
    selection = {"primary": ordered[0] if ordered else None, "runner_up": ordered[1] if len(ordered) > 1 else None,
                 "production_prior": "GP-FIXED", "posterior_faithful_candidates": eligible,
                 "costs": recorded_costs, "both_IND_and_GP_FIXED_required": True,
                 "rule": config["method_selection"]}
    atomic_json(selection, path/"stage_1_method_selection.json")
    atomic_json({"passed": bool(eligible), "primary": selection["primary"], "all_three_anchors_required": True}, path/"stage_1_gate.json")
    return selection, summaries, decomposition, digest


def write_tables(path, summaries, fidelity, gc_rows, theta_rows, manifests, optimizer):
    for name, rows in (("fixed_theta_method_summary", [r for r in summaries if r["prior"] != "GP-THETA"]),
                       ("theta_integrated_method_summary", [r for r in summaries if r["prior"] == "GP-THETA"]),
                       ("fixed_theta_posterior_fidelity", [r for r in fidelity if r["prior"] != "GP-THETA"]),
                       ("theta_posterior", theta_rows), ("mcmc_diagnostics", summaries),
                       ("laplace_diagnostics", optimizer), ("posterior_gc_comparison", gc_rows),
                       ("runtime_summary", summaries), ("memory_summary", summaries), ("reference_manifest", manifests)):
        atomic_csv(rows, path/(name+".csv"))

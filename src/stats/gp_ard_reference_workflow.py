"""Reduced joint Bayesian reference: frozen diagnostics, incremental chains."""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from src.ssm.gp_group_ard import KERNEL_GRID
from src.ssm.gp_ard_simulation import simulate_network
from src.ssm.gp_group_ard_reference import initialize_chain, gibbs_chunk, input_offsets
from src.stats.gp_ard_workflow import STAGES, work_unit, file_hash
from src.stats.gp_ard_latent_workflow import latent_fit
from src.stats.gp_ard_diagnostics import spectral_metrics
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_ard_io import atomic_csv, atomic_json, checkpoint_load, checkpoint_save


def chain_statistics(draws):
    """Split rank-normalized Rhat and Geyer initial-monotone multichain ESS."""
    draws = np.asarray(draws)
    chains, n = draws.shape[:2]
    values = draws.reshape(chains, n, -1)
    half = n//2
    split = np.concatenate((values[:, :half], values[:, -half:]), axis=0)
    rank = rankdata(split.reshape(-1, split.shape[-1]), axis=0)
    ranked = norm.ppf((rank-.375)/(len(rank)+.25)).reshape(split.shape)
    def rhat(a):
        count = a.shape[1]
        within = np.mean(np.var(a, axis=1, ddof=1), axis=0)
        between = count*np.var(np.mean(a, axis=1), axis=0, ddof=1)
        return np.sqrt(((count-1)*within/count+between/count)/within)
    folded = abs(split-np.median(split, axis=(0, 1)))
    fold_rank = rankdata(folded.reshape(-1, split.shape[-1]), axis=0)
    folded_norm = norm.ppf((fold_rank-.375)/(len(fold_rank)+.25)).reshape(split.shape)
    Rhat = np.maximum(rhat(ranked), rhat(folded_norm))
    # ESS on raw A coefficients directly targets posterior mean precision.
    centered = split-np.mean(split, axis=1, keepdims=True)
    fft_n = 1 << (2*half-1).bit_length()
    transformed = np.fft.rfft(centered, n=fft_n, axis=1)
    acov = np.fft.irfft(abs(transformed)**2, n=fft_n, axis=1)[:, :half]/half
    W = np.mean(np.var(split, axis=1, ddof=1), axis=0)
    B = half*np.var(np.mean(split, axis=1), axis=0, ddof=1)
    var_plus = (half-1)/half*W+B/half
    rho = 1-(W[None]-np.mean(acov, axis=0))/var_plus[None]
    rho[0] = 1.
    pairs = rho[:2*(half//2)].reshape(-1, 2, values.shape[-1]).sum(axis=1)
    sums = np.zeros(values.shape[-1])
    alive = np.ones(values.shape[-1], bool)
    previous = np.full(values.shape[-1], np.inf)
    for pair in pairs:
        alive &= pair > 0
        monotone = np.minimum(previous, pair)
        sums += np.where(alive, monotone, 0.)
        previous = monotone
    ess = chains*2*half/np.maximum(-1+2*sums, 1/np.log10(max(chains*2*half, 10)))
    return Rhat.reshape(draws.shape[2:]), ess.reshape(draws.shape[2:])


def reference_config(B_config):
    return {"stage_B_digest": configuration_digest(B_config), "M_x": 4, "M_y": 8, "p": 5, "T": 1000,
            "anchor_networks": [371100, 371101, 371102], "chains": 4, "burn_in": 500,
            "minimum_retained_per_chain": 1000, "chunk_iterations": 500, "maximum_retained_per_chain": 8000,
            "chain_seed_rule": "anchor*100 + chain index; kernel starting indices 0,3,6,9",
            "theta_prior": "uniform on the original 12-point grid; exact GP log determinant included",
            "A_stability_constraint": "none: no projection or rejection in Gaussian Gibbs conditional",
            "trajectory_sampler": "exact banded Gaussian simulation smoother; production companion initial law; validated against Kalman/RTS",
            "cutoffs": B_config["reference_cutoffs"], "cutoff_rationale": B_config["reference_cutoff_rationale"],
            "sampler_SHA256": file_hash("src/ssm/gp_group_ard_reference.py")}


def reference_anchor(root, cfg, selection, refcfg, anchor):
    digest = configuration_digest(refcfg)
    reduced = {**cfg, "M_x": 4, "M_y": 8}
    data = work_unit(root, digest, f"joint_truth_{anchor}", lambda: simulate_network(reduced, anchor))["value"][0]
    vi = latent_fit(root, digest, reduced, data, anchor, "GP-MOMENT", selection, "B_reduced")["value"]
    offsets = input_offsets(data["u"], data["B"])
    states = []
    for chain in range(refcfg["chains"]):
        path = root/"checkpoints"/f"Gibbs_{anchor}_chain{chain}.pkl"
        state = checkpoint_load(path, digest)
        if state is None:
            state = initialize_chain(data, anchor*100+chain, initial_kernel_index=3*chain)
            state["wall_seconds"] = 0.
        states.append(state)
    active = np.zeros_like(states[0]["beta"], dtype=bool)
    for target, source in zip(*np.where(data["mask"])):
        active[target, vi._source_columns(source)] = True
    while True:
        retained = len(states[0]["draws"])
        if retained >= refcfg["minimum_retained_per_chain"]:
            draws = np.array([s["draws"] for s in states])
            rhat, ess = chain_statistics(draws)
            mixed = bool(np.max(rhat) < refcfg["cutoffs"]["Rhat_max"] and
                         np.min(ess[active]) > refcfg["cutoffs"]["active_coefficient_ESS_min"])
            print(f"37A joint anchor={anchor} retained/chain={retained} max Rhat={rhat.max():.4f} min active ESS={ess[active].min():.1f} qualified={mixed}", flush=True)
            if mixed:
                break
            if retained >= refcfg["maximum_retained_per_chain"]:
                raise RuntimeError("Joint reference is not mixed at the frozen cap; no authoritative VI adequacy decision permitted")
        for chain, state in enumerate(states):
            started = time.perf_counter()
            gibbs_chunk(state, data, offsets, refcfg["chunk_iterations"], refcfg["burn_in"])
            state["wall_seconds"] += time.perf_counter()-started
            checkpoint_save(state, root/"checkpoints"/f"Gibbs_{anchor}_chain{chain}.pkl", digest)
            print(f"37A joint anchor={anchor} chain={chain+1}/4 iteration={state['iterations']}", flush=True)
    flat = draws.reshape(-1, *draws.shape[2:])
    mean = np.mean(flat, axis=0)
    row_covariances = [np.cov(flat[:, i], rowvar=False) for i in range(4)]
    comparison, diagnostic_rows = [], []
    for i in range(4):
        for j in range(4):
            cols = vi._source_columns(j)
            a = vi.A_row_covariances_[i][np.ix_(cols, cols)]
            b = row_covariances[i][np.ix_(cols, cols)]
            delta = vi._beta_means_[i, cols]-mean[i, cols]
            group_active = bool(data["mask"][i, j])
            ca = a/np.sqrt(np.outer(np.diag(a), np.diag(a)))
            cb = b/np.sqrt(np.outer(np.diag(b), np.diag(b)))
            erank = lambda cov: float(np.exp(-np.sum((ev := np.linalg.eigvalsh(cov)/np.trace(cov))*np.log(ev))))
            comparison.append({"anchor": anchor, "target": i, "source": j, "true_active": group_active,
                "posterior_mean_RMSE_in_reference_SD": float(np.sqrt(np.mean(delta**2/np.diag(b)))),
                "VI_Gibbs_median_variance_ratio": float(np.median(np.diag(a)/np.diag(b))),
                "relative_Frobenius_group_covariance_error": float(np.linalg.norm(a-b)/np.linalg.norm(b)),
                "cross_lag_correlation_RMSE": float(np.sqrt(np.mean((ca-cb)**2))),
                "VI_effective_covariance_rank": erank(a), "Gibbs_effective_covariance_rank": erank(b)})
            for lag, col in enumerate(cols):
                diagnostic_rows.append({"anchor": anchor, "target": i, "source": j, "lag": lag+1,
                    "true_active": group_active, "chains": 4, "burn_in": refcfg["burn_in"],
                    "retained_per_chain": retained, "Rhat": float(rhat[i, col]), "ESS": float(ess[i, col]),
                    "VI_mean": float(vi._beta_means_[i, col]), "Gibbs_mean": float(mean[i, col]),
                    "VI_variance": float(a[lag, lag]), "Gibbs_variance": float(b[lag, lag])})
    selected = [r for r in comparison if r["true_active"]]
    mean_error = float(np.sqrt(np.mean([r["posterior_mean_RMSE_in_reference_SD"]**2 for r in selected])))
    ratio = float(np.median([r["VI_Gibbs_median_variance_ratio"] for r in selected]))
    covariance_error = float(np.median([r["relative_Frobenius_group_covariance_error"] for r in selected]))
    limits = refcfg["cutoffs"]
    adequate = bool(mean_error <= limits["mean_standardized_RMSE_max"] and
                    limits["median_active_variance_ratio_min"] <= ratio <= limits["median_active_variance_ratio_max"] and
                    covariance_error <= limits["median_active_group_relative_Frobenius_covariance_error_max"])
    summary = {"anchor": anchor, "well_mixed": mixed, "VI_adequate": adequate,
               "active_mean_standardized_RMSE": mean_error, "median_active_variance_ratio": ratio,
               "median_active_group_covariance_error": covariance_error,
               "max_Rhat": float(rhat.max()), "min_active_ESS": float(ess[active].min())}
    theta = np.array([s["theta"] for s in states]).ravel()
    theta_rows = [{"anchor": anchor, "ell": pair[0], "rho": pair[1],
                   "posterior_probability": float(np.mean(theta == k))} for k, pair in enumerate(KERNEL_GRID)]
    omega = np.linspace(0, np.pi, cfg["n_freqs"])
    spec_vi, _, _ = spectral_metrics(vi, data, {"anchor": anchor, "method": "GP-MOMENT"}, omega)
    from copy import copy
    reference = copy(vi)
    reference._beta_means_ = mean
    reference.A_mean_matrices_ = reference._unpack_A(mean)
    reference.A_row_covariances_ = row_covariances
    spec_joint, _, _ = spectral_metrics(reference, data, {"anchor": anchor, "method": "JOINT-GIBBS"}, omega)
    return {"summary": summary, "comparison": comparison, "diagnostics": diagnostic_rows,
            "theta": theta_rows, "spectral": [spec_vi, spec_joint],
            "mean": mean, "row_covariances": row_covariances,
            "chain_wall_seconds": [s["wall_seconds"] for s in states]}


def run_reference(root, cfg, selection, B_config):
    refcfg = reference_config(B_config)
    path = root/STAGES[1]
    location = path/"joint_reference_config.json"
    if location.exists() and json.loads(location.read_text()) != refcfg:
        raise ValueError("Frozen reference configuration changed")
    atomic_json(refcfg, location)
    digest = configuration_digest(refcfg)
    results = []
    for anchor in refcfg["anchor_networks"]:
        result = work_unit(root, digest, f"joint_reference_{anchor}",
                           lambda anchor=anchor: reference_anchor(root, cfg, selection, refcfg, anchor))["value"]
        results.append(result)
        for key, name in (("diagnostics", "joint_reference_chain_diagnostics"),
                          ("theta", "joint_reference_theta_posterior"), ("comparison", "VI_vs_joint_reference"),
                          ("spectral", "joint_reference_spectral_gc")):
            atomic_csv([row for r in results for row in r[key]], path/(name+".csv"))
        atomic_csv([r["summary"] for r in results], path/"joint_reference_adequacy_summary.csv")
    return results

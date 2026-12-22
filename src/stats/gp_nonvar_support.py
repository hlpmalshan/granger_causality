"""37B provenance, frozen configuration and atomic/resumable work units."""
from __future__ import annotations

import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import time

import numpy as np
from src.utils.edge_uq_experiment_support import configuration_digest, peak_ram_bytes
from src.utils.gp_nonvar_io import atomic_csv, atomic_json, checkpoint_load, checkpoint_save


ROOT = Path("results/experiment_37b_nonvariational_gp_latent_varx")
OLD = Path("results/experiment_37a_gp_structured_group_ard")
STAGES = ("stage_0_oracle_validation", "stage_1_reduced_latent_comparison",
          "stage_2_repeated_sampling", "stage_3_realistic_meg_scaling")


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def numerical_configuration():
    return {"experiment": "37B_nonvariational_gp_latent_varx", "p": 5, "nb": 3,
        "fixed_parameters": ["B", "Q", "C", "R"], "a0": .001, "b0": .001,
        "self_precision": 1e-4, "fixed_kernel": [4., .6], "kernel_jitter": 1e-8,
        "kernel_grid": [[ell, rho] for ell in (.5, 1., 2., 4.) for rho in (.6, .8, 1.)],
        "theta_prior": "uniform", "posterior_stability_constraint": None,
        "oracle_networks": [370100, 370101, 370102], "reduced_anchors": [371100, 371101, 371102],
        "confirmation_networks": [370106, 370107, 370108],
        "NUTS": {"chains": 4, "warmup": 1000, "initial_retained": 2000, "extension": 1000,
            "maximum_retained": 8000, "target_acceptance": .9, "maximum_tree_depth": 10,
            "divergence_fraction_max": .005, "tree_depth_fraction_max": .01, "E_BFMI_min": .30,
            "metric": "fixed dense conditional-Gaussian row metric; latent metric from observation-pseudoinverse regression, no truth or VI covariance",
            "mass_adaptation": False, "step_size_adaptation": True,
            "energy_convention": "joint noncentered posterior plus kinetic, measured before Gamma/kernel Gibbs update"},
        "ESS": {"chains": 4, "burn_in": 500, "initial_retained": 2000, "extension": 1000,
            "maximum_retained": 8000, "oracle_blocks": "self group and joint off-diagonal coefficients per target row",
            "latent_blocks": "self group and joint off-diagonal coefficients per target row"},
        "GIBBS": {"chains": 4, "burn_in": 500, "initial_retained": 1000, "extension": 500,
            "maximum_retained": 8000},
        "diagnostics": {"Rhat_max": 1.05, "active_bulk_ESS_min": 200,
            "unstable_draw_fraction_max": .05, "posterior_mean_radius_max": 1.},
        "oracle_exact_limits": {"mean_norm_over_sqrt_trace_max": .10, "median_variance_ratio_min": .90,
            "median_variance_ratio_max": 1.10, "median_active_group_covariance_error_max": .10},
        "fidelity_limits": {"active_mean_standardized_RMSE_max": .5, "variance_ratio_min": .5,
            "variance_ratio_max": 2., "group_covariance_error_max": .5,
            "GC_mean_error_in_reference_SD_max": .5, "GC_variance_ratio_min": .5, "GC_variance_ratio_max": 2.},
        "LAPLACE": {"gradient_inf_max": 1e-6, "relative_objective_change_max": 1e-9,
            "maximum_iterations": 2000, "substantive_negative_eigenvalue_relative": 1e-6,
            "roundoff_negative_replacement_relative": 1e-10},
        "gradient_validation": {"epsilon": [1e-4, 3e-5, 1e-5], "relative_error_max": 1e-6, "directions": 5},
        "posterior_GC_draws": 200, "n_frequencies": 128,
        "posterior_GC_definition": "existing production diagonal-Q innovation transfer; includes indirect paths",
        "kernel_materiality": {"variance_ratio_lower": .8, "variance_ratio_upper": 1.25, "covariance_error_min": .20},
        "variance_gap": {"VI_fixed_lower": .5, "fixed_full_lower": .67},
        "stage_2": {"M_x": 4, "M_y": 8, "T": 1000, "truth_seeds": list(range(372100, 372110)),
            "active_edges_per_network": 3, "replicates": 3, "Gibbs_sentinels": [[k, 0] for k in range(6)],
            "noise_seed_rule": "373000+100*network_index+replicate; process and observation draws from the inherited simulator",
            "coverage": [.90, .98], "zSD": [.8, 1.2], "group_coverage_min": .85,
            "mean_D2": [3.5, 7.5], "FPR": [.02, .08], "TPR_loss_max": .10,
            "null_RMSE_increase_max": .20, "TPR_at_FPR05_loss_max": .05,
            "active_RMSE_reduction_min": .10, "spectral_NRMSE_reduction_min": .10,
            "lag_shape_error_reduction_min": .15},
        "stage_3": {"controlled": [20, 40], "large": [80, 100], "T": 1000,
            "point_error_ratio_vs_GP_MOMENT_max": 1.05, "MEG_gain_retention_min": .5,
            "screened_offdiag_groups": 24, "screen_recall_min": .95,
            "wall_seconds_per_network_max": 43200, "peak_RAM_bytes_max": 16*1024**3,
            "time_ratio_vs_GP_MOMENT_max": 20., "RAM_ratio_vs_GP_MOMENT_max": 4.,
            "geometry_seeds": [374301, 374302, 374303, 374304], "large_truth_seeds": [374100, 374101, 374102]},
        "method_selection": "posterior fidelity on all anchors, then median wall time; within10% minimum active ESS/sec, then RAM",
        "seed_namespace": 3700000000, "checkpoint_transitions": 100, "inner_threads": 1,
        "Stage0_routing": "qualify samplers individually; failed methods do not advance; do not average failed networks",
        "Stage0B_routing": "every candidate/prior must pass all three oracle networks before corresponding latent testing"}


def stage_digest(config, files):
    return configuration_digest({"numerical": config, "sources": {p: file_hash(p) for p in files}})


def old_configuration():
    return json.loads((OLD/"experiment_config.json").read_text())


def old_unit(name, reference=False):
    config = (json.loads((OLD/"stage_B_latent_uncertainty/joint_reference_config.json").read_text())
              if reference else old_configuration())
    path = OLD/"artifacts"/(name+".pkl")
    expected = historical_37A_hashes().get(path.as_posix())
    if expected is not None and file_hash(path) != expected:
        raise ValueError(f"Historical 37A input changed: {path}")
    unit = checkpoint_load(path, configuration_digest(config))
    if unit is None:
        raise FileNotFoundError(name)
    return unit


@lru_cache(maxsize=1)
def historical_37A_hashes():
    path = ROOT/"historical_inventory.json"
    return json.loads(path.read_text())["all_37A_result_SHA256"] if path.exists() else {}


def oracle_data(network):
    return old_unit(f"truth_{network}")["value"][0]


def reduced_data(anchor):
    return old_unit(f"joint_truth_{anchor}", reference=True)["value"][0]


def frozen_alpha(network, prior):
    name = f"A_{network}_IND" if prior == "IND" else f"A_{network}_GP_ell4_rho0.6"
    alpha = old_unit(name)["value"].alpha_mean_.copy()
    np.fill_diagonal(alpha, 1.)
    return alpha


def work_unit(name, digest, calculate):
    path = ROOT/"artifacts"/(name+".pkl")
    saved = checkpoint_load(path, digest)
    if saved is not None:
        return saved
    wall, cpu = time.perf_counter(), time.process_time()
    value = calculate()
    saved = {"value": value, "wall_seconds": time.perf_counter()-wall,
             "CPU_seconds": time.process_time()-cpu, "process_lifetime_peak_RAM_bytes": peak_ram_bytes()}
    checkpoint_save(saved, path, digest)
    return saved


def inventory():
    sources, results, old_hashes = {"AGENTS.md": file_hash("AGENTS.md")}, {}, {}
    for folder in ("src", "experiments", "tests", "docs"):
        for path in Path(folder).rglob("*"):
            if path.suffix not in (".py", ".md") or "gp_nonvar" in path.name or "experiment_37b" in path.name:
                continue
            sources[path.as_posix()] = file_hash(path)
    for parent, dirs, files in os.walk("results"):
        if Path(parent).resolve() == ROOT.resolve():
            dirs[:] = []
            continue
        for name in files:
            path = Path(parent)/name
            stat = path.stat()
            results[path.as_posix()] = [stat.st_size, stat.st_mtime_ns]
            if path.is_relative_to(OLD):
                old_hashes[path.as_posix()] = file_hash(path)
    return {"historical_source_SHA256": sources, "historical_result_size_mtime_ns": results,
            "all_37A_result_SHA256": old_hashes}


def initialize():
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT/"experiment_config.json"
    config = numerical_configuration()
    if path.exists() and configuration_digest(json.loads(path.read_text())) != configuration_digest(config):
        raise ValueError("37B numerical configuration mismatch; original checkpoints preserved")
    atomic_json(config, path)
    for name in (*STAGES, "artifacts", "checkpoints", "plots"):
        (ROOT/name).mkdir(exist_ok=True)
    if not (ROOT/"historical_inventory.json").exists():
        atomic_json(inventory(), ROOT/"historical_inventory.json")
    return config

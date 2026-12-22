"""37D provenance, frozen settings and reuse of completed 37C artifacts."""
from __future__ import annotations
import copy
import json
import os
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from src.stats.gp_moment_meg_support import file_hash, filesystem_path, unit, atomic_json, atomic_csv, GEOMETRY
from src.utils.edge_uq_experiment_support import configuration_digest

ROOT = Path("results/experiment_37d_hybrid_ind_support_gp_refit")
PARENT = Path("results/experiment_37c_gp_moment_realistic_meg_scale")
STAGES = {"D1": "stage_D1_meg_20x40_development", "D2": "stage_D2_meg_20x40_confirmation", "D3": "stage_D3_scale_80x100"}
DENSE_MAP = {"IND-DENSE": "IND-MOMENT", "GP-DENSE": "GP-MOMENT"}
SMALL_METHODS = ("IND-DENSE", "GP-DENSE", "IND-HARD-REFIT", "HYBRID-GP")
LARGE_METHODS = ("IND-24", "IND-16-REFIT", "HYBRID-GP-16")
REFERENCES = {"active_RMSE_reduction": .1813787471, "lag_shape_error_reduction": .3089211378,
              "spectral_gc_NRMSE_reduction": .1150169248, "null_RMSE_increase": .3473540249,
              "alpha_TPR_difference": -.07602339181}


def parent_configuration():
    return json.loads((PARENT/"experiment_config.json").read_text())


def configuration():
    inherited = parent_configuration()
    files = {Path(p) for p in inherited["implementation_hashes"]}
    files |= {p for folder in ("src", "experiments") for p in Path(folder).rglob("*.py")
              if p.name.startswith(("hybrid_gp_", "experiment_37d_"))}
    return {"experiment": "37D_hybrid_ind_support_gp_refit", "point_estimation_only": True,
        "known": ["B", "Q", "C", "R"], "p": 5, "nb": 3, "T": 1000, "Q_scalar": .5, "R_scalar": .6,
        "a0": .001, "b0": .001, "self_precision": 1e-4, "posterior_jitter": 1e-8,
        "kernel": inherited["kernel"], "tolerance": 1e-4, "initial_iteration_budget": 600, "maximum_iterations": 1200,
        "stability": inherited["stability"], "inherited": inherited["inherited"],
        "D1_networks": inherited["C1_development"], "D2_networks": inherited["C1_confirmation"],
        "C1_noise": inherited["C1_noise"], "C2_noise": inherited["C2_noise"],
        "D3_development": inherited["C2_development"], "D3_confirmation": inherited["C2_confirmation"],
        "geometry_candidates": inherited["geometry_candidates"], "geometry_limits": inherited["geometry_limits"],
        "geometry_seed_mapping": inherited["geometry_seed_mapping"], "source_selection_coherence_limit": .85,
        "geometry_global_gain": inherited["geometry_global_gain"], "large_seed_rule": inherited["large_seed_rule"],
        "coarse_offdiag_per_target": 24, "support_fraction": .20,
        "support_score": "converged IND negative_log_alpha_mean; ascending source index resolves ties",
        "initialization": "both refits use the same pruned converged IND A and selected IND alpha means; full Kalman/RTS refitting",
        "support_limits": {"aggregate_recall_min": .90, "per_network_recall_min": .85,
                           "coarse_aggregate_recall_min": .95, "coarse_per_network_recall_min": .90},
        "safety": {"null_RMSE_increase_max": .10, "A_norm_TPR_difference_min": -.03,
            "GC_TPR_difference_min": -.05, "latent_correlation_difference_min": -.01, "latent_MSE_ratio_max": 1.05,
            "D1_D2_spectral_gc_ratio_max": 1., "unstable_count_increase_max": 0},
        "benefit": {"active_RMSE_reduction_min": .10, "lag_shape_error_reduction_min": .15,
                    "small_spectral_gc_reduction_min": .075, "large_spectral_gc_reduction_min": .10, "minimum_criteria": 2},
        "incremental": {"active_RMSE_reduction_min": .05, "lag_shape_error_reduction_min": .10,
                        "spectral_gc_reduction_min": .05, "minimum_criteria": 1},
        "null_repair": {"ratio_vs_IND_max": 1.10, "ratio_vs_GP_DENSE_max": .85},
        "limits": {"wall_seconds": 43200., "RAM_bytes": 16*1024**3, "runtime_ratio_max": 2.5, "RAM_ratio_max": 2.5},
        "bootstrap_samples": 5000, "bootstrap_seed": 3769000, "n_frequencies": 128, "inner_threads": 1,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "numerical_failure_policy": "require all requested primary paired fits to converge; otherwise keep checkpoints and report INCOMPLETE, without silently dropping datasets or changing gates",
        "D2_GP_DENSE": "fit diagnostic GP-DENSE for the requested four-way null-leakage mechanism comparison",
        "ranking": "M0 alpha retained; restricted primary scores are A norm and production integrated GC with unselected ranking scores zero; physical GC curves retain the production definition",
        "aggregation": "paired arithmetic means before relative gains; per-network support pools observation replicates",
        "reproduction_rtol": 1e-8, "reproduction_atol": 1e-10,
        "implementation_hashes": {p.as_posix(): file_hash(p) for p in sorted(files)}}


def check_parent():
    from src.stats.gp_moment_meg_support import configuration as current
    saved = parent_configuration()
    if current() != saved:
        raise ValueError("37C source/configuration hashes no longer match its published experiment")
    marker = json.loads((PARENT/"_COMPLETED.json").read_text())
    if not marker["historical_noninterference_passed"]:
        raise ValueError("37C historical noninterference was not verified")
    if file_hash(GEOMETRY) != json.loads((PARENT/"historical_input_hashes.json").read_text())[GEOMETRY.as_posix()]:
        raise ValueError("Canonical 36C geometry changed")
    return saved, configuration_digest(saved)


def historical_inputs():
    saved, digest = check_parent()
    protected = json.loads((PARENT/"historical_input_hashes.json").read_text())
    for name, expected in protected.items():
        if file_hash(name) != expected:
            raise ValueError(f"Historical 37C input changed: {name}")
    files = [PARENT/p for p in ("experiment_config.json", "_COMPLETED.json", "source_manifest.csv", "execution_report.md")]
    stage = PARENT/"stage_C1_meg_20x40"
    files += list(stage.glob("*.csv"))+[stage/"development_gate.json"]
    for network in saved["C1_development"]:
        for rep in range(3):
            names = [f"C1_data_{network}_{rep}", f"C1_truth_spectrum_{network}"]
            names += [f"C1_{network}_{rep}_{m}" for m in DENSE_MAP.values()]
            for name in names:
                for suffix in (".pkl", ".sha256.json"):
                    path = PARENT/"artifacts"/(name+suffix)
                    if path.exists():
                        files.append(path)
            for method in DENSE_MAP.values():
                path = PARENT/"logs"/f"C1_{network}_{rep}_{method}_resources.json"
                if path.exists():
                    files.append(path)
    protected.update({str(p): file_hash(p) for p in sorted(set(files))})
    protected.update(saved["implementation_hashes"])
    return protected


def inventory(root):
    sources, results = {"AGENTS.md": file_hash("AGENTS.md")}, {}
    for folder in ("src", "experiments", "tests", "docs"):
        for p in Path(folder).rglob("*"):
            if p.suffix in (".py", ".md") and not p.name.startswith(("hybrid_gp_", "test_hybrid_gp_", "experiment_37d_")):
                sources[p.as_posix()] = file_hash(p)
    walk_root = filesystem_path("results")
    excluded = os.path.normcase(str(filesystem_path(root)))
    for parent, dirs, files in os.walk(walk_root):
        if os.path.normcase(str(parent)) == excluded:
            dirs[:] = []
            continue
        for name in files:
            p = Path(parent)/name
            stat = p.stat()
            results[(Path("results")/os.path.relpath(p, walk_root)).as_posix()] = [stat.st_size, stat.st_mtime_ns]
    return {"source_SHA256": sources, "result_size_mtime_ns": results}


def initialize(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    config = configuration()
    path = root/"experiment_config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("37D numerical/source configuration mismatch; existing work preserved")
    if not path.exists():
        atomic_json(config, path)
    for folder in ("checkpoints", "artifacts", "logs", "plots", *STAGES.values()):
        (root/folder).mkdir(exist_ok=True)
    if not (root/"historical_inventory.json").exists():
        atomic_json(inventory(root), root/"historical_inventory.json")
    protected = historical_inputs()
    path = root/"historical_input_hashes.json"
    if path.exists() and json.loads(path.read_text()) != protected:
        raise ValueError("37D historical input hashes changed; no fits recomputed")
    atomic_json(protected, path)
    atomic_json(REFERENCES, root/"historical_reference_metrics.json")
    for name in STAGES.values():
        atomic_json(config, root/name/"config.json")
    return config, configuration_digest(config)


def small_dataset(network, rep, config, stage):
    name = f"C1_data_{network}_{rep}"
    old = unit(PARENT, configuration_digest(parent_configuration()), name)
    if old is not None:
        manifest = pd.read_csv(PARENT/"stage_C1_meg_20x40/dataset_manifest.csv")
        entry = manifest[(manifest.network == network)&(manifest.replicate == rep)]
        path = PARENT/"artifacts"/(name+".pkl")
        if len(entry) != 1 or file_hash(path) != entry.iloc[0].SHA256:
            raise ValueError("37C dataset manifest/hash mismatch")
        return {"data": old["data"], "audit": {**old["audit"], "source": str(path), "source_SHA256": file_hash(path), "reused_37C": True}}
    if stage == "D1":
        raise ValueError("Exact saved 37C development dataset is unavailable; no replacement trajectory generated")
    from src.stats.gp_moment_meg_data import c1_data
    data, audit = c1_data(network, config["C1_noise"][str(network)][rep])
    return {"data": data, "audit": {**audit, "reused_37C": False, "construction": "unchanged 37C generator from verified 37A trajectory"}}


def adapt_evaluation(original, method, meta=None):
    result = copy.deepcopy(original)
    replacement = {"method": method, **(meta or {})}
    for key, value in result.items():
        if isinstance(value, dict):
            value.update(replacement)
        elif isinstance(value, list):
            for row in value:
                if isinstance(row, dict):
                    row.update(replacement)
    result["row"].update(A_norm_TPR=result["ranking_A"]["TPR_at_empirical_FPR_le_0p05"],
        GC_TPR=result["gc_ranking"]["TPR_at_empirical_FPR_le_0p05"],
        A_norm_AUPRC=result["ranking_A"]["AUPRC"], GC_AUPRC=result["gc_ranking"]["AUPRC"])
    return result


def archived_evaluation(network, rep, method):
    old_method = DENSE_MAP[method]
    stage = PARENT/"stage_C1_meg_20x40"
    mapping = {"A_recovery": "A_recovery", "latent": "latent_recovery", "ranking_alpha": "edge_ranking_alpha",
        "ranking_A": "edge_ranking_A_norm", "gc_ranking": "spectral_gc_edge_ranking", "spectral": "spectral_gc_recovery",
        "fit": "fit_summary"}
    values = {}
    for key, name in mapping.items():
        frame = pd.read_csv(stage/(name+".csv"))
        selected = frame[(frame.network == network)&(frame.replicate == rep)&(frame.method == old_method)]
        if len(selected) != 1:
            return None
        values[key] = selected.iloc[0].to_dict()
    fit = values.pop("fit")
    values.update(edges=[], gc_edges=[], observability=[])
    values["row"] = {**values["A_recovery"], **values["latent"], **values["ranking_alpha"], **values["spectral"],
        "converged": bool(fit["converged"]), "n_iter": fit["n_iter"],
        "unstable_raw_final_fit": fit["spectral_radius_before_projection"] >= 1., "final_radius": fit["final_radius"]}
    values["archived_fit_summary"] = fit
    return adapt_evaluation(values, method)


def reused_dense(network, rep, method, data, meta):
    cfg, digest = check_parent()
    name = f"C1_{network}_{rep}_{DENSE_MAP[method]}"
    saved = unit(PARENT, digest, name)
    resource_path = PARENT/"logs"/(name+"_resources.json")
    if saved is None:
        return None, None, {"method": method, "network": network, "replicate": rep, "reused": False, "reason": "saved estimator state unavailable"}
    model = saved.get("model")
    if model is None or not saved["converged"]:
        return None, None, {"method": method, "network": network, "replicate": rep, "reused": False, "reason": "no converged reusable estimator state"}
    for name, value in (("C", data["C"]), ("Q", data["Q"]), ("R", data["R"]), ("B_matrices", data["B"])):
        if not np.array_equal(np.asarray(getattr(model, name)), value):
            raise ValueError("37C known-parameter mismatch in reusable dense baseline")
    if model.active_sources is not None or model.max_iter != 1200 or model.tol_A_change != 1e-4 or model.tol_alpha_change != 1e-4 or model.tol_objective != 1e-4:
        raise ValueError("37C dense baseline numerical configuration mismatch")
    old_meta = saved["evaluation"]["row"]
    if old_meta["network"] != network or old_meta["replicate"] != rep:
        raise ValueError("37C dense baseline dataset identity mismatch")
    result = {**saved, "evaluation": adapt_evaluation(saved["evaluation"], method, meta)}
    resources = json.loads(resource_path.read_text())
    path = PARENT/"artifacts"/f"C1_{network}_{rep}_{DENSE_MAP[method]}.pkl"
    audit = {"method": method, "network": network, "replicate": rep, "reused": True, "source": str(path),
        "source_SHA256": file_hash(path), "parent_configuration_digest": digest, "model_state_reused": True}
    return result, resources, audit


def verify_reproduced(current, archived, config):
    if archived is None:
        raise ValueError("Missing archived metrics required to validate the reproduced 37C baseline")
    keys = ("A_relative_frobenius_error", "active_RMSE", "zero_RMSE", "active_lag_shape_error",
            "active_spectral_gc_NRMSE", "global_correlation", "smoothed_state_MSE", "AUPRC")
    mismatches = [key for key in keys if not np.isclose(current["row"][key], archived["row"][key],
        rtol=config["reproduction_rtol"], atol=config["reproduction_atol"], equal_nan=True)]
    if mismatches:
        raise ValueError(f"Reproduced IND baseline does not match archived 37C metrics: {mismatches}")

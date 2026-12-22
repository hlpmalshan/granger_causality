"""37C frozen settings, exact historical lineage and resumable work units."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_io import atomic_csv, atomic_json, checkpoint_load, checkpoint_save
from src.utils.checkpoint_long_path_compat import windows_checkpoint_path

ROOT = Path("results/experiment_37c_gp_moment_realistic_meg_scale")
OLD = Path("results/experiment_37a_gp_structured_group_ard")
PREVIOUS = Path("results/experiment_37b_nonvariational_gp_latent_varx")
GEOMETRY = Path("results/experiment_36c_synthetic_meg_geometry/continuation_1200/C_synthetic_meg.npy")
STAGES = {"C1": "stage_C1_meg_20x40", "C2": "stage_C2_scale_80x100"}
METHODS = ("IND-MOMENT", "GP-MOMENT")
REFERENCES = {"active_RMSE_reduction": .2030952516, "spectral_gc_NRMSE_reduction": .1300446227,
              "TPR_difference": -.01754385965, "null_RMSE_increase": .1824967074}


def filesystem_path(path):
    return Path(windows_checkpoint_path(path)) if os.name == "nt" else Path(path)


def file_hash(path):
    value = hashlib.sha256()
    with filesystem_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def configuration():
    inherited = json.loads((OLD/"experiment_config.json").read_text())
    files = [p for folder in ("src", "experiments") for p in Path(folder).rglob("*.py")
             if p.name.startswith(("gp_moment_", "experiment_37c_"))]
    files += [Path(p) for p in (
        "src/ssm/gp_group_ard.py", "src/ssm/gp_group_ard_latent.py", "src/ssm/gp_ard_smoother_cache.py",
        "src/ssm/gp_ard_kalman.py", "src/ssm/vb_ard_varx_ssm.py", "src/ssm/kalman_varx_p.py",
        "src/ssm/em_varx_p_known_c_l1_mstep.py", "src/ssm/gp_ard_simulation.py",
        "src/ssm/ssm_varx_p_simulator.py", "src/varx/varx_generator.py", "src/gc/spectral_varx_gc.py",
        "src/ssm/synthetic_meg_geometry.py", "src/ssm/meg_observation_geometry.py",
        "src/stats/gp_ard_diagnostics.py", "src/stats/edge_uq_reporting.py",
        "src/utils/gp_nonvar_io.py", "src/utils/gp_nonvar_model_checkpoint.py",
        "src/utils/edge_uq_experiment_support.py", "src/utils/checkpoint_long_path_compat.py", "src/stats/gp_nonvar_resource.py")]
    return {"experiment": "37C_gp_moment_realistic_meg_scale", "point_estimation_only": True,
        "known": ["B", "Q", "C", "R"], "p": 5, "nb": 3, "T": 1000,
        "a0": .001, "b0": .001, "self_precision": 1e-4, "posterior_jitter": 1e-8,
        "kernel": {"ell": 4., "rho": .6, "trace_before_jitter": 5., "jitter": 1e-8},
        "tolerance": 1e-4, "initial_iteration_budget": 600, "maximum_iterations": 1200,
        "initialization": "37A: diagonal A1=.35, A2=-.05, remaining coefficients zero; alpha=a0/b0",
        "stability": "37A: radius>=.98 invokes historical target-.90 scaling",
        "C1_development": [370100, 370101, 370102], "C1_confirmation": [370106, 370107, 370108],
        "C1_noise": {"370100": [3751000, 3751001, 3751002], "370101": [3751100, 3751101, 3751102],
            "370102": [3751200, 3751201, 3751202], "370106": [3752000, 3752001, 3752002],
            "370107": [3752100, 3752101, 3752102], "370108": [3752200, 3752201, 3752202]},
        "C2_development": [374100, 374101, 374102], "C2_confirmation": [374106, 374107, 374108],
        "C2_noise": {str(n): n+400 for n in (374100, 374101, 374102, 374106, 374107, 374108)},
        "geometry_candidates": [374301, 374302, 374303, 374304],
        "geometry_seed_mapping": "sensor=s, positions=s+1, depths=s+2, orientations=s+3; 37B first-candidate construction",
        "geometry_limits": {"rank": 80, "condition_number_max": 25., "entropy_effective_rank_min": 32.,
            "stable_rank_min": 12., "max_abs_coherence_max": .85},
        "source_selection_coherence_limit": .85,
        "geometry_global_gain": "one gain setting the median selected column norm to one, as in 37A/37B; no individual column normalization",
        "screen": {"lambda_trace_factor": 1e-3, "offdiag_per_row": 24,
            "aggregate_recall_min": .95, "per_network_recall_min": .90, "denominator_epsilon": 1e-12,
            "proxy": "known-C/R ridge reconstruction; no truth or fitted GP/IND posterior"},
        "limits": {"null_RMSE_increase_max": .20, "TPR_difference_min": -.05,
            "latent_correlation_difference_min": -.01, "C1_latent_MSE_ratio_max": 1.05,
            "spectral_gc_ratio_max": 1.05, "C1_min_converged_per_method": 8, "C1_min_valid_pairs": 8,
            "C1_active_reduction_min": .1015, "C1_lag_reduction_min": .15, "C1_GC_reduction_min": .065,
            "C2_active_reduction_min": .10, "C2_lag_reduction_min": .15, "C2_GC_reduction_min": .10,
            "runtime_ratio_max": 2.5, "RAM_ratio_max": 2.5, "wall_seconds": 43200., "RAM_bytes": 16*1024**3},
        "bootstrap_samples": 5000, "bootstrap_seed": 3759000, "n_frequencies": inherited["n_freqs"],
        "inherited": {key: inherited[key] for key in ("lag_extension", "link_density", "B_scales", "burn_in", "input_AR_coefficient", "input_noise_std")},
        "large_seed_rule": "truth=n, extra lags=n+37, B=n+19, input=n+200, process=n+300; independent observation seed from C2_noise",
        "aggregate": "paired arithmetic means; relative gains are ratios of means; no averaging percentages",
        "screen_cost": "shared screen time reported separately and charged identically to each C2 method for ratios",
        "inner_threads": 1, "implementation_hashes": {p.as_posix(): file_hash(p) for p in sorted(set(files))}}


def unit(root, digest, name, calculate=None):
    path = Path(root)/"artifacts"/(name+".pkl")
    checksum = path.with_suffix(".sha256.json")
    if path.exists():
        if not checksum.exists() or json.loads(checksum.read_text())["SHA256"] != file_hash(path):
            raise ValueError(f"Artifact integrity failed: {path}; preserved for inspection")
        return checkpoint_load(path, digest)
    if calculate is None:
        return None
    value = calculate()
    checkpoint_save(value, path, digest)
    atomic_json({"SHA256": file_hash(path)}, checksum)
    return value


def historical_inputs():
    record = json.loads((PREVIOUS/"historical_inventory.json").read_text())
    hashes = record["all_37A_result_SHA256"]
    names = [OLD/"experiment_config.json", OLD/"execution_report.md"]
    names += [OLD/"artifacts"/f"truth_{n}.pkl" for n in (370100, 370101, 370102, 370106, 370107, 370108)]
    for path in names:
        expected = hashes.get(path.as_posix())
        if expected is None or not path.exists() or file_hash(path) != expected:
            raise ValueError(f"37A_TRUTH_LINEAGE_MISSING: {path}")
    previous = json.loads((PREVIOUS/"_COMPLETED.json").read_text())
    if not previous["historical_noninterference_passed"]:
        raise ValueError("37A_TRUTH_LINEAGE_MISSING: 37B did not verify historical inputs")
    old = json.loads((OLD/"experiment_config.json").read_text())
    expected = old["historical_input_hashes"][GEOMETRY.as_posix()]
    if file_hash(GEOMETRY) != expected:
        raise ValueError("Canonical 36C geometry hash mismatch")
    geometry_config = GEOMETRY.parent/"experiment_config.json"
    if file_hash(geometry_config) != old["historical_input_hashes"][geometry_config.as_posix()]:
        raise ValueError("Canonical 36C geometry configuration hash mismatch")
    names += [GEOMETRY, geometry_config]
    names += [OLD/"stage_B_latent_uncertainty"/p for p in ("development_gate.json", "A_recovery_summary.csv",
        "spectral_gc_recovery.csv", "edge_ranking_summary.csv", "latent_recovery_summary.csv")]
    names = [p for p in names if p.exists()]
    names += [PREVIOUS/"_COMPLETED.json", PREVIOUS/"execution_report.md", Path("src/gc/spectral_varx_gc.py")]
    return {p.as_posix(): file_hash(p) for p in names}


def inventory(root):
    sources, results = {}, {}
    for folder in ("src", "experiments", "tests", "docs"):
        for path in Path(folder).rglob("*"):
            if path.suffix in (".py", ".md") and not path.name.startswith(("gp_moment_", "test_gp_moment_", "experiment_37c_")):
                sources[path.as_posix()] = file_hash(path)
    sources["AGENTS.md"] = file_hash("AGENTS.md")
    walk_root = filesystem_path("results")
    excluded_root = os.path.normcase(str(filesystem_path(root)))
    for parent, dirs, files in os.walk(walk_root):
        if os.path.normcase(str(parent)) == excluded_root:
            dirs[:] = []
            continue
        for name in files:
            path = Path(parent)/name
            info = path.stat()
            logical = Path("results")/os.path.relpath(path, walk_root)
            results[logical.as_posix()] = [info.st_size, info.st_mtime_ns]
    return {"source_SHA256": sources, "result_size_mtime_ns": results}


def initialize(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    config = configuration()
    path = root/"experiment_config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("37C configuration/source mismatch; existing work preserved")
    if not path.exists():
        atomic_json(config, path)
    for folder in ("artifacts", "checkpoints", "logs", "plots", *STAGES.values()):
        (root/folder).mkdir(exist_ok=True)
    if not (root/"historical_inventory.json").exists():
        atomic_json(inventory(root), root/"historical_inventory.json")
    protected = historical_inputs()
    existing = root/"historical_input_hashes.json"
    if existing.exists() and json.loads(existing.read_text()) != protected:
        raise ValueError("Reused historical inputs changed; existing work preserved")
    atomic_json(protected, existing)
    atomic_json(REFERENCES, root/"historical_reference_metrics.json")
    for stage in STAGES.values():
        atomic_json(config, root/stage/"config.json")
    return config, configuration_digest(config)

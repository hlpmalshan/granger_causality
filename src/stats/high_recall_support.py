"""37E frozen provenance; Phase 1 loads development IND states and never fits."""
from __future__ import annotations
import json
import os
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from src.stats.gp_moment_meg_support import file_hash, filesystem_path, unit, atomic_json, atomic_csv, GEOMETRY
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.high_recall_screens import candidate_rules

ROOT = Path("results/experiment_37e_high_recall_hybrid_screen")
PARENT = Path("results/experiment_37d_hybrid_ind_support_gp_refit")
CANONICAL = Path("results/experiment_37c_gp_moment_realistic_meg_scale")
STAGES = {"P1": "phase_1_screen_audit", "DEV": "phase_2_development_refit", "CONF": "phase_2_confirmation"}
METHODS = ("IND-DENSE", "IND-HARD-REFIT", "HYBRID-GP")


def parent_configuration():
    return json.loads((PARENT/"experiment_config.json").read_text())


def configuration():
    old = parent_configuration()
    files = {Path(p) for p in old["implementation_hashes"]}
    files |= {p for folder in ("src", "experiments") for p in Path(folder).rglob("*.py")
              if p.name.startswith(("high_recall_", "experiment_37e_"))}
    return {"experiment": "37E_high_recall_hybrid_screen", "point_estimation_only": True,
        "phases": ["zero_refit_development_audit", "restricted_refit_development_and_confirmation"],
        "M_x": 20, "M_y": 40, "T": 1000, "p": 5, "nb": 3, "known": ["B", "Q", "C", "R"],
        "a0": .001, "b0": .001, "self_precision": 1e-4, "posterior_jitter": 1e-8,
        "Q_scalar": .5, "R_scalar": .6, "kernel": old["kernel"], "inherited": old["inherited"],
        "initial_iteration_budget": 600, "maximum_iterations": 1200, "tolerance": 1e-4, "stability": old["stability"],
        "development_networks": old["D1_networks"], "confirmation_networks": old["D2_networks"], "C1_noise": old["C1_noise"],
        "candidate_rules": candidate_rules(), "support_size_max": 8, "recall_min": .95, "network_recall_min": .90,
        "winner_selection": ["minimum mean off-diagonal support size, tied within 1e-12", "maximum minimum-network recall",
            "maximum pooled recall", "maximum pooled precision", "lexicographically smallest rule ID"],
        "safety": old["safety"], "benefit": {"active": .10, "lag_shape": .15, "spectral_gc": .075, "required": 2},
        "incremental": {"active": .05, "lag_shape": .10, "spectral_gc": .05, "required": 1},
        "limits": old["limits"], "efficiency_scope": "median paired refit ratios separately in development and confirmation; both must pass for final validation",
        "confirmation_routing": "development scientific gates open confirmation; relative efficiency is reported separately and required for final success",
        "bootstrap_samples": 5000, "bootstrap_seeds": {"DEV": 3779000, "CONF": 3779001}, "n_frequencies": 128,
        "inner_threads": 1, "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__},
        "numerical_failure_policy": old["numerical_failure_policy"],
        "phase_1_execution": "saved development IND states only; no filter, smoother, fitting or production GC calls",
        "confirmation_truth_policy": "load only after development passes; freeze each confirmation support before truth evaluation",
        "scale_up": "not part of 37E; defer to 37F",
        "implementation_hashes": {p.as_posix(): file_hash(p) for p in sorted(files)}}


def check_parent():
    cfg = parent_configuration()
    marker = json.loads((PARENT/"_COMPLETED.json").read_text())
    if not marker["historical_noninterference_passed"]:
        raise ValueError("37D historical integrity was not verified")
    for name, expected in cfg["implementation_hashes"].items():
        if file_hash(name) != expected:
            raise ValueError(f"Historical 37D implementation changed: {name}")
    return cfg, configuration_digest(cfg)


def _recorded_hash(mapping, path):
    return mapping.get(str(path), mapping.get(path.as_posix()))


def load_selector(network, rep):
    """This API intentionally accepts development IDs only; no refit fallback."""
    cfg, digest = check_parent()
    if network not in cfg["D1_networks"] or rep not in range(3):
        raise ValueError("Phase 1 cannot access confirmation models or truth")
    fit_name, data_name = f"D1_{network}_{rep}_IND-DENSE", f"D1_data_{network}_{rep}"
    fit, data = unit(PARENT, digest, fit_name), unit(PARENT, digest, data_name)
    fit_path, data_path = PARENT/"artifacts"/(fit_name+".pkl"), PARENT/"artifacts"/(data_name+".pkl")
    resources_path = PARENT/"logs"/(fit_name+"_resources.json")
    if fit is None or data is None:
        recorded = json.loads((PARENT/"historical_input_hashes.json").read_text())
        ccfg = json.loads((CANONICAL/"experiment_config.json").read_text())
        for kind, name in (("fit", f"C1_{network}_{rep}_IND-MOMENT"), ("data", f"C1_data_{network}_{rep}")):
            if (kind == "fit" and fit is not None) or (kind == "data" and data is not None):
                continue
            path = CANONICAL/"artifacts"/(name+".pkl")
            expected = _recorded_hash(recorded, path)
            if expected is None or not path.exists() or file_hash(path) != expected:
                raise ValueError("Saved converged development IND state/data unavailable; 37E Phase 1 will not refit")
            value = unit(CANONICAL, configuration_digest(ccfg), name)
            if kind == "fit":
                fit, fit_path = value, path
                resources_path = CANONICAL/"logs"/(name+"_resources.json")
            else:
                data, data_path = value, path
    if fit is None or data is None or not fit["converged"] or fit.get("model") is None:
        raise ValueError("Saved converged IND-DENSE selector required; no fitting is allowed in Phase 1")
    model = fit["model"]
    for key, value in (("C", data["data"]["C"]), ("Q", data["data"]["Q"]), ("R", data["data"]["R"]), ("B_matrices", data["data"]["B"])):
        if not np.array_equal(np.asarray(getattr(model, key)), value):
            raise ValueError("Historical selector/data known-parameter mismatch")
    if model.n_states != 20 or model.na != 5 or model.nb != 3 or model.active_sources is not None:
        raise ValueError("Phase 1 requires the saved dense 20-source IND selector")
    audit = {"network": network, "replicate": rep, "fit_source": str(fit_path), "fit_SHA256": file_hash(fit_path),
             "data_source": str(data_path), "data_SHA256": file_hash(data_path), "new_fit": False}
    return {"fit": fit, "data": data["data"], "audit": audit, "resources": json.loads(resources_path.read_text())}


def historical_inputs():
    cfg, digest = check_parent()
    paths = [PARENT/p for p in ("experiment_config.json", "_COMPLETED.json", "source_manifest.csv", "execution_report.md")]
    paths += [PARENT/"stage_D1_meg_20x40_development/development_gate.json", GEOMETRY]
    for n in cfg["D1_networks"]:
        for rep in range(3):
            for name in (f"D1_data_{n}_{rep}", f"D1_{n}_{rep}_IND-DENSE"):
                for suffix in (".pkl", ".sha256.json"):
                    p = PARENT/"artifacts"/(name+suffix)
                    if p.exists():
                        paths.append(p)
            p = PARENT/"logs"/f"D1_{n}_{rep}_IND-DENSE_resources.json"
            if p.exists():
                paths.append(p)
            if any(not (PARENT/"artifacts"/(name+".pkl")).exists() for name in
                   (f"D1_data_{n}_{rep}", f"D1_{n}_{rep}_IND-DENSE")):
                fallback = load_selector(n, rep)
                for key in ("fit_source", "data_source"):
                    path = Path(fallback["audit"][key])
                    paths.extend((path, path.with_suffix(".sha256.json")))
    # Only development payloads are hashed/read here. Confirmation truth is
    # neither loaded nor analyzed during the audit or its preflight.
    result = {str(p): file_hash(p) for p in sorted(set(paths))}
    result.update(cfg["implementation_hashes"])
    prior = json.loads((PARENT/"historical_input_hashes.json").read_text())
    expected = _recorded_hash(prior, GEOMETRY)
    if expected is None or file_hash(GEOMETRY) != expected:
        raise ValueError("Canonical MEG geometry mismatch")
    return result


def inventory(root):
    sources, results = {"AGENTS.md": file_hash("AGENTS.md")}, {}
    for folder in ("src", "experiments", "tests", "docs"):
        for p in Path(folder).rglob("*"):
            if p.suffix in (".py", ".md") and not p.name.startswith(("high_recall_", "test_high_recall_", "experiment_37e_")):
                sources[p.as_posix()] = file_hash(p)
    walk_root, excluded = filesystem_path("results"), os.path.normcase(str(filesystem_path(root)))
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
    cfg = configuration()
    path = root/"experiment_config.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("37E numerical/source configuration mismatch; frozen work preserved")
    if not path.exists():
        atomic_json(cfg, path)
    for name in ("artifacts", "checkpoints", "logs", "plots", *STAGES.values()):
        (root/name).mkdir(exist_ok=True)
    if not (root/"historical_inventory.json").exists():
        atomic_json(inventory(root), root/"historical_inventory.json")
    protected = historical_inputs()
    path = root/"historical_input_hashes.json"
    if path.exists() and json.loads(path.read_text()) != protected:
        raise ValueError("37E reused input hashes changed")
    atomic_json(protected, path)
    old = json.loads((PARENT/"stage_D1_meg_20x40_development/development_gate.json").read_text())
    atomic_json({"37D_support": old["support"], "37D_checks": old["checks"], "37D_values": old["values"],
        "37D_GP_incremental": old["incremental"], "37D_method_means": old["method_means"]}, root/"historical_reference_metrics.json")
    for stage in STAGES.values():
        atomic_json(cfg, root/stage/"config.json")
    return cfg, configuration_digest(cfg)

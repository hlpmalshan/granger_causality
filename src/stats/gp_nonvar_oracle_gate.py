"""37B section 19 aggregation: oracle medians; Stage 1 stays per edge."""
import numpy as np
import pandas as pd
from src.stats.gp_nonvar_support import ROOT, STAGES, file_hash, atomic_json, atomic_csv


def aggregate_oracle_fidelity(groups):
    if not groups:
        return {"posterior_fidelity_passed": False}
    values = {"active_mean_standardized_RMSE": float(np.sqrt(np.mean([g["mean_standardized_RMSE"]**2 for g in groups]))),
        "median_active_variance_ratio": float(np.median([g["median_variance_ratio"] for g in groups])),
        "median_active_group_covariance_error": float(np.median([g["group_relative_covariance_error"] for g in groups]))}
    values["posterior_fidelity_passed"] = bool(values["active_mean_standardized_RMSE"] <= .5 and
        .5 <= values["median_active_variance_ratio"] <= 2 and values["median_active_group_covariance_error"] <= .5)
    return values


def apply_oracle_gate(config, qualified_A, rows, digest):
    """Qualify immutable raw fits using section 19's explicit median rule."""
    path = ROOT/STAGES[0]
    comparisons = pd.read_csv(path/"posterior_covariance_comparison.csv")
    references = {(r["network"], r["prior"]): r["passed"] for r in rows if r["method"] == "GIBBS"}
    for row in rows:
        if row["method"] == "GIBBS":
            continue
        selected = comparisons[(comparisons.network == row["network"]) & (comparisons.prior == row["prior"]) &
                               (comparisons.method == row["method"])] if "network" in comparisons else pd.DataFrame()
        summary = aggregate_oracle_fidelity(selected.to_dict("records"))
        row.update(summary)
        row["passed"] = bool(row.get("numerically_qualified", False) and
            references.get((row["network"], row["prior"]), False) and summary["posterior_fidelity_passed"])
        row["aggregation"] = "active standardized RMS mean error; median active-group variance ratios and covariance errors"
    required = {(network, prior) for network in config["oracle_networks"] for prior in ("IND", "GP-FIXED")}
    qualified = {}
    for method in ("NUTS", "ESS", "LAPLACE"):
        values = [row for row in rows if row["method"] == method]
        qualified[method] = ({(r["network"], r["prior"]) for r in values} == required and all(r["passed"] for r in values))
    atomic_csv(rows, path/"inferred_alpha_sampler_validation.csv")
    atomic_json({"phase": "0B", "qualified_0A": qualified_A, "qualified_0B": qualified,
        "all_networks_and_priors_required": True, "fidelity_aggregation": "section 19 median active-group covariance error; Stage 1 retains all per-edge gates",
        "raw_method_digest": digest, "gate_source_SHA256": file_hash(__file__)}, path/"stage_0_gate.json")
    atomic_json({"correction": "Section 19 explicitly uses median group covariance error; initial collection code used section 23's all-per-edge rule",
        "thresholds_unchanged": True, "raw_draws_and_fits_unchanged": True, "methods_refitted": False,
        "Stage1_per_edge_requirement_unchanged": True, "gate_source_SHA256": file_hash(__file__)}, ROOT/"stage_0B_aggregation_correction.json")
    return qualified, rows

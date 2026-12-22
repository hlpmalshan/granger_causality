"""37F retains 37D point/scientific gates and raises only screen recall limits."""
import numpy as np
from src.stats.hybrid_gp_metrics import evaluate, production_spectra, bootstrap, compare as inherited_compare, support_gate, panels


def compare(evaluations, support_rows, config, runtime, historical_gp_null=None):
    result = inherited_compare(evaluations, support_rows, config, large=False, expected=9)
    support = support_gate(support_rows, .95, .90)
    result["support"] = support
    result["checks"]["support_recall"] = support["passed"]
    result["passed"] = bool(all(result["checks"].values()))
    paired, _ = panels(evaluations, expected=9)
    resources = {(r["network"], r["replicate"], r["method"]): r for r in runtime}
    tr, mr = [], []
    for pair in paired:
        row = pair["IND-DENSE"]["row"]
        key = row["network"], row["replicate"]
        a, b = resources[(*key, "IND-HARD-REFIT")], resources[(*key, "HYBRID-GP")]
        tr.append(b["wall_seconds"]/max(a["wall_seconds"], 1e-30))
        mr.append(b["peak_RAM_bytes"]/max(a["peak_RAM_bytes"], 1))
    result["resources"] = {"median_runtime_ratio": float(np.median(tr)), "median_RAM_ratio": float(np.median(mr)),
        "runtime_passed": bool(np.median(tr) <= 2.5), "memory_passed": bool(np.median(mr) <= 2.5),
        "absolute_resources_passed": all(r["resource_status"] == "WITHIN_CAPS" for r in runtime),
        "aggregation": "nine paired dataset ratios within this split; not three network-level records"}
    result["efficiency_passed"] = bool(all(result["resources"][k] for k in ("runtime_passed", "memory_passed", "absolute_resources_passed")))
    if historical_gp_null is not None:
        values = result["method_means"]
        null_h, null_i = values["HYBRID-GP"]["zero_RMSE"], values["IND-DENSE"]["zero_RMSE"]
        result["historical_dense_GP_null_ratio"] = null_h/historical_gp_null
        result["null_leakage_repaired"] = bool(null_h <= 1.10*null_i and null_h <= .85*historical_gp_null)
    return result


def development_status(result):
    if not result["checks"]["support_recall"]:
        raise ValueError("DEVELOPMENT_SUPPORT_REPRODUCTION_FAILURE")
    if not result["safety_checks"]["null_RMSE"]:
        return "MULTISCORE_SCREEN_FOUND_BUT_HYBRID_NULL_CONTROL_FAILS"
    if not result["checks"]["safety"] or not result["checks"]["material_benefit"]:
        return "MULTISCORE_SCREEN_FOUND_BUT_HYBRID_GAIN_LOST"
    if not result["checks"]["GP_incremental_value"]:
        return "MULTISCORE_SCREEN_FOUND_BUT_GP_ADDS_NO_VALUE"
    return None

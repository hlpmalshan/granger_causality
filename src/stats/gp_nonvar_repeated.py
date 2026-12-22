"""37B frozen thirty-dataset repeated-sampling calibration and GP benefit gate."""
import numpy as np
from src.stats.gp_nonvar_simulation import repeated_truth, repeated_dataset
from src.stats.gp_nonvar_evaluation import evaluate_posterior, summarize_calibration
from src.stats.gp_nonvar_reduced import SOURCES as REDUCED_SOURCES
from src.stats.gp_nonvar_support import (
    ROOT, STAGES, stage_digest, work_unit, checkpoint_load, checkpoint_save, atomic_json, atomic_csv, file_hash)
from src.stats.gp_nonvar_worker import run_job


SOURCES = REDUCED_SOURCES+["src/stats/gp_nonvar_simulation.py", "src/stats/gp_nonvar_evaluation.py",
    "src/stats/gp_nonvar_moment.py", "src/stats/gp_nonvar_repeated.py"]


def paired_benefit(evaluations):
    gp, ind = evaluations["GP-FIXED"], evaluations["IND"]
    avg = lambda values, kind, key: np.mean([e[kind][key] for e in values])
    reduction = lambda kind, key: float(1-avg(gp, kind, key)/max(avg(ind, kind, key), 1e-30))
    result = {"active_RMSE_reduction": reduction("recovery", "active_RMSE"),
        "null_RMSE_increase": -reduction("recovery", "zero_RMSE"),
        "lag_shape_error_reduction": reduction("recovery", "active_lag_shape_error"),
        "spectral_GC_NRMSE_reduction": reduction("spectral", "active_spectral_gc_NRMSE"),
        "TPR_at_FPR05_increase": float(avg(gp, "ranking", "TPR_at_empirical_FPR_le_0p05")-
                                      avg(ind, "ranking", "TPR_at_empirical_FPR_le_0p05")),
        "AUPRC_increase": float(avg(gp, "ranking", "AUPRC")-avg(ind, "ranking", "AUPRC"))}
    result["safety_passed"] = result["null_RMSE_increase"] <= .20 and result["TPR_at_FPR05_increase"] >= -.05
    result["benefit_passed"] = (result["active_RMSE_reduction"] >= .10 or
        result["spectral_GC_NRMSE_reduction"] >= .10 or result["lag_shape_error_reduction"] >= .15)
    result["passed"] = bool(result["safety_passed"] and result["benefit_passed"])
    result["aggregation"] = "paired dataset arithmetic means; relative gains are ratios of means"
    return result


def write_tables(path, evaluations, runtime, truths, datasets, sentinel):
    all_e = [e for values in evaluations.values() for e in values]
    for name, rows in (("truth_network_manifest", truths), ("dataset_manifest", datasets),
        ("coefficient_recovery", [e["recovery"] for e in all_e]),
        ("marginal_calibration", [r for e in all_e for r in e["coefficients"]]),
        ("group_calibration", [r for e in all_e for r in e["groups"] if r["active"]]),
        ("null_edge_inference", [r for e in all_e for r in e["groups"] if not r["active"]]),
        ("edge_ranking", [e["ranking"] for e in all_e]),
        ("spectral_gc_point_recovery", [e["spectral"] for e in all_e]),
        ("spectral_gc_posterior_calibration", [r for e in all_e for r in e["gc_posterior"]]),
        ("gibbs_sentinel_comparison", sentinel), ("runtime_summary", runtime)):
        atomic_csv(rows, path/(name+".csv"))


def run_stage_2(config, selection, parent_digest):
    if selection["primary"] is None:
        raise ValueError("Stage 2 requires a posterior-faithful selected method")
    digest = stage_digest(config, SOURCES)
    path = ROOT/STAGES[2]
    atomic_json({"numerical_configuration": config, "work_unit_digest": digest, "selection": selection,
        "parent_digest": parent_digest, "no_tuning": True, "primary_posterior": "GP-FIXED",
        "sampling_design": "10 independent networks, 3 independent process/observation realizations per network",
        "intervals": "equal-tailed 2.5% and 97.5% posterior quantiles; standardized errors use posterior mean and SD",
        "ranking_score": "common five-lag posterior Wald statistic"}, path/"config.json")
    evaluations = {key: [] for key in ("GP-FIXED", "IND", "GIBBS-GP", "GP-MOMENT")}
    truths, datasets, runtime, sentinel = [], [], [], []
    for network_index, seed in enumerate(config["stage_2"]["truth_seeds"]):
        truth = work_unit(f"2_truth_{seed}", digest, lambda seed=seed: repeated_truth(seed))["value"]
        truths.append({"network_index": network_index, "truth_seed": seed, **truth["generation"]})
        for replicate in range(3):
            network = 100*seed+replicate
            noise = 373000+100*network_index+replicate
            data_path = ROOT/"artifacts"/f"2_data_{network}.pkl"
            saved = checkpoint_load(data_path, digest)
            if saved is None:
                saved = {"data": repeated_dataset(truth, noise)}
                checkpoint_save(saved, data_path, digest)
            data = saved["data"]
            datasets.append({"network_index": network_index, "truth_seed": seed, "replicate": replicate,
                "noise_seed": noise, "dataset": network, "path": str(data_path), "SHA256": file_hash(data_path),
                "active_edges": int(data["mask"].sum()), "T": len(data["y"])})
            labels = ["GP-FIXED", "IND", "GP-MOMENT"]
            if network_index < 6 and replicate == 0:
                labels.append("GIBBS-GP")
            current = {}
            for label in labels:
                method = "GIBBS" if label == "GIBBS-GP" else "GP-MOMENT" if label == "GP-MOMENT" else selection["primary"]
                prior = "IND" if label == "IND" else "GP-FIXED"
                name = f"2_{network}_{label}_{method}"
                unit = run_job(name, digest, {"kind": "moment" if label == "GP-MOMENT" else "latent",
                    "network": network, "prior": prior, "method": method, "config": config, "stage": "2",
                    "data_path": str(data_path), "data_digest": digest})
                fit = unit["value"]
                meta = {"network_index": network_index, "truth_seed": seed, "replicate": replicate,
                        "dataset": network, "method": label, "algorithm": method,
                        "posterior_role": "descriptive baseline" if label == "GP-MOMENT" else "nonvariational"}
                evaluation = work_unit(f"evaluation_{name}", digest,
                    lambda: evaluate_posterior(data, fit, meta))["value"]
                evaluations[label].append(evaluation)
                current[label] = evaluation
                runtime.append({**meta, "wall_seconds": fit.get("wall_seconds", unit["wall_seconds"]),
                    "CPU_seconds": fit.get("CPU_seconds", unit["CPU_seconds"]),
                    "peak_RAM_bytes": unit["process_lifetime_peak_RAM_bytes"],
                    "likelihood_evaluations": fit.get("likelihood_evaluations"),
                    "RAM_scope": "isolated method process peak", **fit["diagnostics"]})
                del fit, unit
                write_tables(path, evaluations, runtime, truths, datasets, sentinel)
            if "GIBBS-GP" in current:
                def tpr(e):
                    values = [g["detected"] for g in e["groups"] if g["active"]]
                    return float(np.mean(values))
                sentinel.append({"dataset": network, "network_index": network_index, "replicate": replicate,
                    "candidate_TPR": tpr(current["GP-FIXED"]), "Gibbs_TPR": tpr(current["GIBBS-GP"]),
                    "TPR_difference": tpr(current["GP-FIXED"])-tpr(current["GIBBS-GP"])})
                write_tables(path, evaluations, runtime, truths, datasets, sentinel)
    calibration = [summarize_calibration(values, label) for label, values in evaluations.items()]
    primary = calibration[0]
    loss = float(np.mean([r["Gibbs_TPR"]-r["candidate_TPR"] for r in sentinel]))
    benefit = paired_benefit(evaluations)
    gates = {"all_30_numerical_and_stability": primary["numerically_qualified"] and primary["datasets"] == 30,
        "IND_comparator_numerical_and_stability": calibration[1]["numerically_qualified"] and calibration[1]["datasets"] == 30,
        "six_sentinel_references_qualified": calibration[2]["numerically_qualified"] and calibration[2]["datasets"] == 6,
        "coefficient_coverage": .90 <= primary["active_marginal_coverage95"] <= .98,
        "coefficient_zSD": .8 <= primary["active_zSD"] <= 1.2,
        "group_coverage": primary["group_coverage95"] >= .85, "mean_D2": 3.5 <= primary["mean_D2"] <= 7.5,
        "null_FPR": .02 <= primary["FPR"] <= .08, "sentinel_TPR_loss": loss <= .10,
        "spectral_GC_coverage": .90 <= primary["spectral_GC_coverage95"] <= .98,
        "spectral_GC_zSD": .8 <= primary["spectral_GC_zSD"] <= 1.2,
        "GP_scientific_safety_and_benefit": benefit["passed"]}
    result = {"passed": bool(all(gates.values())), "gates": gates, "calibration": calibration,
              "sentinel_TPR_loss": loss, "GP_versus_IND": benefit, "work_unit_digest": digest}
    atomic_csv(calibration, path/"calibration_summary.csv")
    atomic_json(result, path/"stage_2_gate.json")
    write_tables(path, evaluations, runtime, truths, datasets, sentinel)
    return result

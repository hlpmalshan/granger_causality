"""37B controlled/MEG scaling, opened only after repeated-sampling calibration."""
from __future__ import annotations
import json
import numpy as np
from src.ssm.synthetic_meg_geometry import geometry_summary
from src.stats.gp_nonvar_repeated import SOURCES as REPEATED_SOURCES, paired_benefit
from src.stats.gp_nonvar_resource import run_capped_job
from src.stats.gp_nonvar_scaling_data import historical_point_fit, meg20_data, meg80_geometry, large_dataset
from src.stats.gp_nonvar_scaling_evaluation import point_evaluation
from src.stats.gp_nonvar_support import (
    ROOT, STAGES, oracle_data, stage_digest, work_unit, checkpoint_load, checkpoint_save,
    atomic_json, atomic_csv, file_hash)


SOURCES = REPEATED_SOURCES+["src/stats/gp_nonvar_resource.py", "src/stats/gp_nonvar_scaling.py",
    "src/stats/gp_nonvar_scaling_data.py", "src/stats/gp_nonvar_scaling_evaluation.py",
    "src/stats/gp_nonvar_scaling_job.py", "src/stats/gp_nonvar_active.py", "src/ssm/gp_nonvar_active_nuts.py",
    "src/utils/gp_nonvar_fixed_metric_checkpoint.py", "src/utils/gp_nonvar_model_checkpoint.py"]
TABLES = {"control_geometry": "C20_controlled_summary", "MEG_geometry": "C20_meg_summary",
    "point20": "Mx20_point_recovery", "posterior20": "Mx20_posterior_summary", "runtime20": "Mx20_runtime",
    "observability20": "Mx20_observability_stratified", "geometry80": "C80_geometry_summary",
    "screening": "Mx80_screening", "recall": "Mx80_active_set_recall", "point80": "Mx80_point_recovery",
    "spectral80": "Mx80_spectral_gc", "runtime80": "Mx80_runtime", "memory80": "Mx80_memory"}


def write_tables(tables):
    for key, name in TABLES.items():
        if tables[key]:
            atomic_csv(tables[key], ROOT/STAGES[3]/(name+".csv"))


def cached_data(name, digest, factory):
    path = ROOT/"artifacts"/(name+".pkl")
    saved = checkpoint_load(path, digest)
    if saved is None:
        data, metadata = factory()
        saved = {"data": data, "metadata": metadata}
        checkpoint_save(saved, path, digest)
    return saved["data"], saved["metadata"], path


def infer(data_path, digest, stage, network, prior, method, config, kind="latent", **extra):
    name = f"{stage}_{network}_{prior}_{method}"
    job = {"kind": kind, "network": network, "prior": prior, "method": method, "config": config,
           "stage": stage, "data_path": str(data_path), "data_digest": digest, **extra}
    if kind == "moment":
        job["clock_checkpoint_name"] = f"{stage}_{network}_GP-MOMENT_iteration"
    limit = extra.pop("wall_limit", config["stage_3"]["wall_seconds_per_network_max"])
    job.pop("wall_limit", None)
    return run_capped_job(name, digest, job, limit, config["stage_3"]["peak_RAM_bytes_max"],
                          module="src.stats.gp_nonvar_scaling_job")


def runtime_row(unit, meta):
    fit = unit["value"]
    return {**meta, "wall_seconds": max(unit["wall_seconds"], fit.get("wall_seconds", 0.)),
        "CPU_seconds": fit.get("CPU_seconds", unit.get("CPU_seconds")),
        "peak_RAM_bytes": unit["process_lifetime_peak_RAM_bytes"],
        "RAM_scope": unit.get("RAM_scope", "isolated inference process peak"),
        "likelihood_evaluations": fit.get("likelihood_evaluations"),
        "Kalman_passes": fit.get("likelihood_evaluations"),
        "Kalman_count_scope": "recorded leapfrog likelihood/gradient calls and Gamma cache refresh; initialization excluded",
        "resource_status": fit.get("resource_status", "WITHIN_CAPS"), **fit.get("diagnostics", {})}


def qualified(unit, require_stability=True):
    value = unit["value"]
    return bool(value["passed"] and not value.get("resource_reason") and
                (not require_stability or value["diagnostics"].get("posterior_stability_qualified", False)))


def preservation(rows):
    gp = [r for r in rows if r["prior"] == "GP-FIXED"]
    baseline = [r for r in rows if r["prior"] == "GP-MOMENT"]
    ratios = {}
    for key in ("active_RMSE", "active_spectral_gc_NRMSE"):
        ratios[key+"_ratio_vs_GP_MOMENT"] = float(np.mean([r[key] for r in gp])/max(np.mean([r[key] for r in baseline]), 1e-30))
    return {**ratios, "passed": bool(all(v <= 1.05 for v in ratios.values())),
            "aggregation": "paired network arithmetic means; development and confirmation gated separately"}


def benefit(rows):
    evaluations = {prior: [{"recovery": row, "spectral": row, "ranking": row} for row in rows if row["prior"] == prior]
                   for prior in ("GP-FIXED", "IND")}
    return paired_benefit(evaluations)


def run_stage_3(config, selection, repeated):
    if not repeated["passed"] or not selection["primary"]:
        raise ValueError("Scaling is closed until reduced fidelity and repeated-sampling gates pass")
    path = ROOT/STAGES[3]
    digest = stage_digest(config, SOURCES)
    method = selection["primary"]
    tables = {key: [] for key in TABLES}
    result = {"passed": False, "primary_status": None, "controlled": {}, "MEG": {}, "large": {},
              "all_substages_executed": False, "work_unit_digest": digest}
    atomic_json({"numerical_configuration": config, "work_unit_digest": digest, "selection": selection,
        "repeated_sampling_gate_digest": repeated["work_unit_digest"],
        "resource_unit": "one method and prior on one network; screening cost included in the 80-source deployment budget",
        "primary_prior": "GP-FIXED", "active_model": "unselected coefficient groups fixed at zero"}, path/"config.json")
    def stop(status, stage, reason):
        result["primary_status"] = status
        result["stop_stage"], result["stop_reason"] = stage, reason
        write_tables(tables)
        atomic_json(result, path/"stage_3_gate.json")
        return result
    control_rows = []
    for split, networks in (("development", config["oracle_networks"]), ("confirmation", config["confirmation_networks"])):
        split_rows = []
        for network in networks:
            data, metadata, data_path = cached_data(f"3A_data_{network}", digest,
                lambda network=network: (oracle_data(network), {"historical_truth": network}))
            summary, _, _ = geometry_summary(data["C"], data["R"])
            tables["control_geometry"].append({"network": network, "split": split, **summary})
            for prior in ("GP-FIXED", "IND", "GP-MOMENT"):
                baseline = prior == "GP-MOMENT"
                meta = {"network": network, "stage": "3A", "split": split, "prior": prior,
                        "method": "GP-MOMENT" if baseline else method}
                unit = historical_point_fit(network, data) if baseline else None
                if unit is None:
                    unit = infer(data_path, digest, "3A", network, "GP-FIXED" if baseline else prior,
                                 "GP-MOMENT" if baseline else method, config, kind="moment" if baseline else "latent")
                tables["runtime20"].append(runtime_row(unit, meta))
                tables["posterior20"].append({**meta, **unit["value"].get("diagnostics", {})})
                write_tables(tables)
                if not qualified(unit, require_stability=not baseline):
                    return stop("NONVAR_BAYES_STATISTICALLY_VALID_BUT_NOT_SCALABLE", "3A", {**meta,
                        "resource_reason": unit["value"].get("resource_reason"), "numerical_or_stability_failure": not unit["value"].get("resource_reason")})
                evaluation = work_unit(f"evaluation_3A_{network}_{prior}", digest,
                    lambda: point_evaluation(data, unit["value"], meta))["value"]
                row = evaluation["row"]
                split_rows.append(row)
                control_rows.append(row)
                tables["point20"].append(row)
                tables["observability20"].extend(evaluation["observability"])
                write_tables(tables)
                del unit
        gate = preservation(split_rows)
        result["controlled"][split] = gate
        atomic_json({**result, "execution_status": "IN_PROGRESS"}, path/"stage_3_gate.json")
        if not gate["passed"]:
            return stop("NONVAR_UQ_VALID_BUT_POINT_ESTIMATION_DEGRADED", "3A", {"split": split, **gate})
    result["controlled"]["passed"] = True
    control_gain = benefit(control_rows)
    result["controlled"]["GP_versus_IND"] = control_gain
    meg_rows = []
    C_path = "results/experiment_36c_synthetic_meg_geometry/continuation_1200/C_synthetic_meg.npy"
    for network in [*config["oracle_networks"], *config["confirmation_networks"]]:
        data, metadata, data_path = cached_data(f"3B_data_{network}", digest, lambda network=network: meg20_data(network))
        summary, _, _ = geometry_summary(data["C"], data["R"])
        tables["MEG_geometry"].append({"network": network, "C_source": C_path, **metadata, **summary})
        for prior in ("GP-FIXED", "IND"):
            meta = {"network": network, "stage": "3B", "prior": prior, "method": method}
            unit = infer(data_path, digest, "3B", network, prior, method, config)
            tables["runtime20"].append(runtime_row(unit, meta))
            tables["posterior20"].append({**meta, **unit["value"].get("diagnostics", {})})
            write_tables(tables)
            if not qualified(unit):
                return stop("NONVAR_BAYES_STATISTICALLY_VALID_BUT_NOT_SCALABLE", "3B", {**meta,
                    "resource_reason": unit["value"].get("resource_reason"), "numerical_or_stability_failure": not unit["value"].get("resource_reason")})
            evaluation = work_unit(f"evaluation_3B_{network}_{prior}", digest,
                lambda: point_evaluation(data, unit["value"], meta))["value"]
            tables["point20"].append(evaluation["row"])
            meg_rows.append(evaluation["row"])
            tables["observability20"].extend(evaluation["observability"])
            write_tables(tables)
            del unit
    meg_gain = benefit(meg_rows)
    keys = ("active_RMSE_reduction", "lag_shape_error_reduction", "spectral_GC_NRMSE_reduction")
    retention = {key: meg_gain[key]/control_gain[key] if control_gain[key] > 0 else None for key in keys}
    preserved = any(value is not None and value >= .5 for value in retention.values())
    result["MEG"] = {"GP_versus_IND": meg_gain, "gain_retention": retention,
                     "passed": bool(preserved and meg_gain["safety_passed"])}
    if not result["MEG"]["passed"]:
        return stop("NONVAR_GP_GAIN_FAILS_REALISTIC_MEG", "3B", result["MEG"])
    return run_stage_3C(config, selection, digest, result, tables, stop)


def run_stage_3C(config, selection, parent_digest, result, tables, stop):
    path = ROOT/STAGES[3]
    choice_path = ROOT/"screen_anchor_selection.json"
    choice = json.loads(choice_path.read_text()).get("anchor") if choice_path.exists() else None
    if choice not in ("initial_IND", "converged_IND"):
        result["execution_status"] = "WAITING_FOR_SCREENING_ANCHOR_CLARIFICATION"
        result["large"] = {"opened": False, "required_choice": "posterior sufficient-statistic anchor in section 50"}
        atomic_json(result, path/"stage_3_gate.json")
        return result
    if selection["primary"] != "NUTS":
        return stop("NONVAR_BAYES_STATISTICALLY_VALID_BUT_NOT_SCALABLE", "3C",
                    "Selected inference implementation does not support the prescribed restricted coefficient structure")
    digest = stage_digest({**config, "stage_3C_screening_anchor": choice}, SOURCES)
    atomic_json({"work_unit_digest": digest, "parent_digest": parent_digest, "screening_anchor": choice,
        "retained_offdiag_groups": 24, "row_dimension": 125, "sources_shared_by_GP_and_IND": True,
        "time_ratios_include_screening_preparation": True}, path/"stage_3C_config.json")
    geometry = work_unit("3C_geometry", digest, lambda: meg80_geometry(config))["value"]
    tables["geometry80"].append(geometry["summary"])
    write_tables(tables)
    if geometry["summary"]["rank"] != 80:
        return stop("NONVAR_BAYES_STATISTICALLY_VALID_BUT_NOT_SCALABLE", "3C", "The frozen large lead field is not rank 80")
    rows, time_ratios, RAM_ratios, attempted = [], [], [], []
    result["large"] = {"required_networks": config["stage_3"]["large_truth_seeds"], "attempted_networks": attempted,
                       "screening_anchor": choice, "selected_model": "unselected coefficient groups fixed to zero"}
    for network in config["stage_3"]["large_truth_seeds"]:
        attempted.append(network)
        data, metadata, data_path = cached_data(f"3C_data_{network}", digest, lambda network=network: large_dataset(network, geometry))
        screen_name = f"3C_{network}_IND_SCREEN"
        screen_job = {"kind": "screen", "network": network, "prior": "IND", "method": "SCREEN", "stage": "3C",
            "config": config, "screen_anchor": choice, "data_path": str(data_path), "data_digest": digest,
            "clock_checkpoint_name": f"3C_SCREEN_{network}_IND-MOMENT_iteration"}
        screen_unit = run_capped_job(screen_name, digest, screen_job, config["stage_3"]["wall_seconds_per_network_max"],
            config["stage_3"]["peak_RAM_bytes_max"], module="src.stats.gp_nonvar_scaling_job")
        screen = screen_unit["value"]
        if screen.get("resource_reason") or screen.get("numerical_qualification_failed"):
            return stop("NONVAR_BAYES_STATISTICALLY_VALID_BUT_NOT_SCALABLE", "3C", {"network": network,
                "step": "screening posterior preparation", "resource_reason": screen.get("resource_reason"),
                "numerical_qualification_failed": screen.get("numerical_qualification_failed", False)})
        for target in range(80):
            for source in range(80):
                if source != target:
                    tables["screening"].append({"network": network, "target": target, "source": source,
                        "screening_score": screen["scores"][target, source], "retained": bool(screen["retained"][target, source]),
                        "true_active": bool(data["mask"][target, source])})
        tables["recall"].append({"network": network, "active_recall": screen["active_recall"],
            "offdiag_groups_per_target": 24, "maximum_row_dimension": screen["maximum_row_dimension"],
            "screening_passed": screen["screening_passed"], "posterior_anchor": screen["posterior_anchor"], **metadata})
        write_tables(tables)
        if not screen["screening_passed"]:
            return stop("NONVAR_ACTIVE_SET_SCREENING_FAILED", "3C", {"network": network, "active_recall": screen["active_recall"]})
        if screen["maximum_row_dimension"] != 125:
            raise ValueError("The frozen 24-offdiag-plus-self screening dimension changed")
        baseline = infer(data_path, digest, "3C", network, "GP-FIXED", "GP-MOMENT", config, kind="moment")
        if not qualified(baseline, require_stability=False):
            return stop("NONVAR_BAYES_STATISTICALLY_VALID_BUT_NOT_SCALABLE", "3C",
                        {"network": network, "step": "GP-MOMENT computational reference", "resource_reason": baseline["value"].get("resource_reason")})
        baseline_wall = max(baseline["wall_seconds"], baseline["value"]["wall_seconds"])
        baseline_RAM = baseline["process_lifetime_peak_RAM_bytes"]
        baseline_meta = {"network": network, "stage": "3C", "prior": "GP-MOMENT", "method": "GP-MOMENT",
                         "posterior_role": "descriptive point/computation reference only"}
        baseline_evaluation = work_unit(f"evaluation_3C_{network}_GP-MOMENT", digest,
            lambda: point_evaluation(data, baseline["value"], baseline_meta))["value"]
        tables["point80"].append(baseline_evaluation["row"])
        tables["spectral80"].extend(baseline_evaluation["spectral_edges"])
        tables["runtime80"].append(runtime_row(baseline, {"network": network, "prior": "GP-MOMENT", "method": "GP-MOMENT"}))
        tables["memory80"].append({"network": network, "prior": "GP-MOMENT", "peak_RAM_bytes": baseline_RAM})
        screen_wall = max(screen_unit["wall_seconds"], screen.get("wall_seconds", 0.))
        available = config["stage_3"]["wall_seconds_per_network_max"]-screen_wall
        if available <= 0:
            return stop("NONVAR_BAYES_STATISTICALLY_VALID_BUT_NOT_SCALABLE", "3C", "Screening exhausted the deployment time budget")
        screen_path = ROOT/"artifacts"/(screen_name+".pkl")
        for prior in ("GP-FIXED", "IND"):
            meta = {"network": network, "stage": "3C", "prior": prior, "method": "NUTS"}
            unit = infer(data_path, digest, "3C", network, prior, "NUTS", config, kind="active",
                screen_path=str(screen_path), screen_SHA256=file_hash(screen_path), wall_limit=available)
            runtime = runtime_row(unit, meta)
            runtime["screening_wall_seconds"] = screen_wall
            runtime["deployment_wall_seconds"] = screen_wall+runtime["wall_seconds"]
            runtime["deployment_peak_RAM_bytes"] = max(screen_unit["process_lifetime_peak_RAM_bytes"], unit["process_lifetime_peak_RAM_bytes"])
            runtime["time_ratio_vs_GP_MOMENT"] = runtime["deployment_wall_seconds"]/baseline_wall
            runtime["RAM_ratio_vs_GP_MOMENT"] = runtime["deployment_peak_RAM_bytes"]/baseline_RAM
            tables["runtime80"].append(runtime)
            tables["memory80"].append({**meta, "peak_RAM_bytes": runtime["deployment_peak_RAM_bytes"],
                                      "RAM_ratio_vs_GP_MOMENT": runtime["RAM_ratio_vs_GP_MOMENT"]})
            write_tables(tables)
            if not qualified(unit):
                return stop("NONVAR_BAYES_STATISTICALLY_VALID_BUT_NOT_SCALABLE", "3C", {**meta,
                    "resource_reason": unit["value"].get("resource_reason"), "numerical_or_stability_failure": not unit["value"].get("resource_reason")})
            evaluation = work_unit(f"evaluation_3C_{network}_{prior}", digest,
                lambda: point_evaluation(data, unit["value"], meta))["value"]
            rows.append(evaluation["row"])
            tables["point80"].append(evaluation["row"])
            tables["spectral80"].extend(evaluation["spectral_edges"])
            if prior == "GP-FIXED":
                time_ratios.append(runtime["time_ratio_vs_GP_MOMENT"])
                RAM_ratios.append(runtime["RAM_ratio_vs_GP_MOMENT"])
            write_tables(tables)
            del unit
        del baseline, screen_unit
    science = benefit(rows)
    computation = {"median_time_ratio": float(np.median(time_ratios)), "median_RAM_ratio": float(np.median(RAM_ratios))}
    computation["passed"] = bool(computation["median_time_ratio"] <= 20 and computation["median_RAM_ratio"] <= 4)
    result["large"].update(GP_versus_IND=science, computation=computation, passed=bool(science["passed"] and computation["passed"]))
    result["all_substages_executed"] = True
    if not science["passed"]:
        return stop("NONVAR_GP_GAIN_FAILS_REALISTIC_MEG", "3C", science)
    if not computation["passed"]:
        return stop("NONVAR_BAYES_STATISTICALLY_VALID_BUT_NOT_SCALABLE", "3C", computation)
    result.update(passed=True, primary_status="NONVAR_GP_VALIDATED_READY_FOR_37C")
    write_tables(tables)
    atomic_json(result, path/"stage_3_gate.json")
    return result

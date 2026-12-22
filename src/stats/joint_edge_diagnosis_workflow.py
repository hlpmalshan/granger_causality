"""36B orchestration: read-only reuse of 36A, development freeze, confirmation.

Expensive audits are conditional. A worker receives paths, not a serialized
500 MB fitted model. Atomic network/direction checkpoints are retained.
"""
from pathlib import Path
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from src.utils.edge_uq_experiment_support import (
    atomic_csv, atomic_json, checkpoint_load, checkpoint_save, configuration_digest,
    initialize_directory, measured)
from src.utils.research_progress import Progress
from src.stats.edge_uq_staged_workflow import _bundle_location, _plan, _jobs, _stop
from src.stats.edge_uq_reporting import evaluate_method, paired_network_bootstrap
from src.stats.edge_orthogonal_uq import numerical_psd
from src.stats.joint_edge_geometry import (
    BASE, CENTERED, PENBAL, DIAG, ORACLE, eigen_geometry, geometry_difference,
    shrink_correlation, floor_covariance, apply_oracle, score_hac_audit,
    network_metrics, select_ordered, pilot_covariance)
from src.stats.joint_edge_curvature import diagnostic_panel, group_bread_audit, innovations_group_audit

REQUIRED = ["source_36a_manifest", "reproduction_check", "covariance_eigen_geometry",
    "covariance_effective_rank_summary", "covariance_correlation_summary", "eigen_direction_error_summary",
    "mahalanobis_component_summary", "score_mean_summary", "prior_score_stationarity", "hac_centering_comparison",
    "centered_hac_calibration", "penalty_balanced_hac_calibration", "correlation_shrinkage_development",
    "correlation_shrinkage_confirmation", "eigenvalue_floor_development", "eigenvalue_floor_confirmation",
    "whitened_error_development", "oracle_calibration_matrix", "oracle_calibration_confirmation",
    "parametric_bootstrap_geometry_pilot", "bread_validation", "network_bootstrap_summary",
    "runtime_summary", "mechanism_summary", "decision_summary"]


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def sources(root):
    root = Path(root)
    if not (root/"_REVISED_COMPLETED.json").exists():
        raise ValueError("36B requires the completed revised 36A run")
    original = json.loads((root/"experiment_config.json").read_text())
    if any(original[k] != v for k,v in {"M_x":20,"M_y":40,"T":1000,"p":5,"nb":3}.items()):
        raise ValueError("36A scientific design does not match the specified 36B source")
    plan = _plan(root,original)  # Validates numerical sources, including 360111 addendum.
    rows = []
    with Progress("Validate/read-only fingerprint 36A sources",12) as progress:
        for split in ("development","confirmation"):
            for n in original[split+"_network_ids"]:
                path,digest,_ = _bundle_location(root,original,n,split,configuration_digest(plan))
                stat = path.stat()
                rows.append({"true_network_id":n,"split":split,"artifact":str(path),
                    "configuration_digest":digest,"sha256":sha256(path),
                    "size_bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns})
                progress.update()
    return original,rows


def _pack(bundle):
    return {"data":{"A":bundle["data"]["A"],"mask":bundle["data"]["mask"]},
            "point":np.asarray(bundle["model"].A_mean_matrices_).copy(),
            "center":bundle["methods"]["M2-A-db"]["center"].copy(),
            "meta":{**bundle["meta"],"experiment_name":"36B_joint_edge_covariance_diagnosis","source_experiment":"36A"}}


def evaluate(pack,covariance,name):
    e = evaluate_method(pack["data"],pack["point"],covariance,pack["center"],name,pack["meta"])
    metric = network_metrics(e)
    active = covariance[pack["data"]["mask"]]
    eigen = np.linalg.eigvalsh(active)
    fraction = eigen/eigen.sum(axis=-1,keepdims=True)
    metric["active_effective_rank_median"] = float(np.median(np.exp(-np.sum(fraction*np.log(fraction),axis=-1))))
    metric["active_determinant_median"] = float(np.median(np.linalg.det(active)))
    metric["active_log_determinant_mean"] = float(np.mean(np.linalg.slogdet(active)[1]))
    metric.update(true_network_id=pack["meta"]["true_network_id"],split=pack["meta"]["split"],method=name)
    return metric


def reproduction_job(path,source_digest,network,output,digest):
    target = Path(output)/"checkpoints"/f"reproduction_{network}.pkl"
    cached = checkpoint_load(target,digest)
    if cached is not None:
        return cached
    bundle = checkpoint_load(path,source_digest)
    if not bundle["model"].converged_:
        raise ValueError(f"Source network {network} is not converged")
    result = evaluate(_pack(bundle),bundle["methods"]["M2-A"]["covariance"],BASE)
    checkpoint_save(result,target,digest)
    return result


def reproduce(source_root,results):
    root = Path(source_root)
    coefficient = pd.read_csv(root/"local_uq_screening_summary.csv")
    group = pd.read_csv(root/"revised_group_calibration.csv")
    detect = pd.read_csv(root/"revised_edge_detection.csv")
    rows = []
    for metric in sorted(results,key=lambda x:x["true_network_id"]):
        n = metric["true_network_id"]
        c = coefficient.loc[(coefficient.true_network_id==n)&(coefficient.covariance_estimator=="M2-A-db")
                            &(coefficient.coefficient_type=="offdiag_nonzero")].iloc[0]
        g = group.loc[(group.true_network_id==n)&(group.covariance_estimator=="M2-A-db")
                      &(group.edge_group_type=="true_edge_group")].iloc[0]
        d = detect.loc[(detect.true_network_id==n)&(detect.covariance_estimator=="M2-A-db")].iloc[0]
        stored = {"active_marginal_coverage":c.coverage_95,"active_zSD":c.SD_z,
            "active_robust_z":c.robust_z_scale,"active_interval_width":c.mean_interval_width,
            "active_group_coverage":g.group_coverage_95,"active_D2":g.mean_mahalanobis_D2,"zero_FPR":d.fpr}
        for key,value in stored.items():
            actual = metric[key]
            rows.append({"true_network_id":n,"metric":key,"stored_36a":value,"reproduced_36b":actual,
                         "absolute_difference":abs(actual-value),
                         "pass":bool(np.isclose(value,actual,rtol=1e-10,atol=1e-12))})
    return rows


def _geometry(pack,covariances):
    rows = []
    m = pack["point"].shape[1]
    for name,covariance in covariances.items():
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                error = pack["center"][:,i,j]-pack["data"]["A"][:,i,j]
                rows.append({**pack["meta"],"method":name,"target":i,"source":j,
                    "true_link":bool(pack["data"]["mask"][i,j]),**eigen_geometry(covariance[i,j],error)})
    return rows


def analysis_job(path,source_digest,network,output,digest,config,freeze=None):
    target = Path(output)/"artifacts"/f"network_{network}.pkl"
    cached = checkpoint_load(target,digest)
    if cached is not None:
        return str(target)
    bundle = checkpoint_load(path,source_digest)
    point = np.asarray(bundle["model"].A_mean_matrices_).copy()
    pack = _pack(bundle)
    with measured("score_prior_and_HAC_geometry",true_network_id=network,split=pack["meta"]["split"]) as timing:
        cov,score,prior,meat,stabilization,_ = score_hac_audit(bundle,10)
        cov[DIAG] = shrink_correlation(cov[BASE],1.)
        rhos = config["rho_grid"] if freeze is None else [freeze["rho"]]
        floors = config["epsilon_grid"] if freeze is None else [freeze["epsilon"]]
        for rho in rhos:
            cov[f"M2-A-RHO-{rho:g}-db"] = shrink_correlation(cov[BASE],rho)
        for eps in floors:
            cov[f"M2-A-FLOOR-{eps:g}-db"] = floor_covariance(cov[BASE],eps)
        if freeze is not None:
            cov[ORACLE] = apply_oracle(cov[BASE],np.array(freeze["C_white_dev"]))
        metrics = {name:evaluate(pack,v,name) for name,v in cov.items()}
        geom = _geometry(pack,{k:v for k,v in cov.items() if k in (BASE,CENTERED,PENBAL,DIAG)
                               or freeze is not None})
        white = []
        for i,j in zip(*np.where(pack["data"]["mask"])):
            z = np.linalg.solve(np.linalg.cholesky(cov[BASE][i,j]),pack["center"][:,i,j]-pack["data"]["A"][:,i,j])
            white.append(z)
        white = np.asarray(white)
        C = white.T @ white/len(white)
    if not np.array_equal(point,np.asarray(bundle["model"].A_mean_matrices_)):
        raise AssertionError("36B changed the production A estimate")
    meta = {"true_network_id":network,"split":pack["meta"]["split"]}
    result = {"pack":pack,"covariances":cov,"metrics":metrics,"geometry":geom,
        "scores":[{**meta,**r} for r in score],"stationarity":[{**meta,**r} for r in prior],
        "meat":[{**meta,**r} for r in meat],"stabilization":[{**meta,**r} for r in stabilization],
        "C_white":C,"white_errors":white,"runtime":[timing]}
    checkpoint_save(result,target,digest)
    return str(target)


def freeze_development(analysis,config,digest):
    baseline = [r["metrics"][BASE] for r in analysis]
    rho, rho_selection = select_ordered([(v,[r["metrics"][f"M2-A-RHO-{v:g}-db"] for r in analysis])
                                        for v in config["rho_grid"]],baseline)
    epsilon, floor_selection = select_ordered([(v,[r["metrics"][f"M2-A-FLOOR-{v:g}-db"] for r in analysis])
                                              for v in config["epsilon_grid"]],baseline)
    names = [BASE,CENTERED,PENBAL,f"M2-A-RHO-{rho:g}-db",f"M2-A-FLOOR-{epsilon:g}-db"]
    selected, selection = select_ordered([(name,[r["metrics"][name] for r in analysis]) for name in names],baseline)
    raw = np.mean([r["C_white"] for r in analysis],axis=0)
    calibration,projection = numerical_psd(raw)
    return {"configuration_digest":digest,"rho":rho,"epsilon":epsilon,"selected_simple_repair":selected,
        "C_white_dev":calibration.tolist(),"C_white_raw":raw.tolist(),"C_white_projection":projection,
        "rho_selection":rho_selection,"epsilon_selection":floor_selection,"method_selection":selection,
        "development_networks":config["development_network_ids"],"confirmation_used_for_tuning":False,
        "oracle_calibration_truth_trained":True,"oracle_calibration_deployable":False,
        "calibration_matrix_definition":"network-balanced mean of uncentered Cholesky-whitened error outer products"}


def promising(records,baseline):
    avg = {k:float(np.mean([r[k] for r in records])) for k in records[0] if isinstance(records[0][k],(int,float,np.floating))}
    width = np.median([r["active_median_interval_width"]/b["active_median_interval_width"] for r,b in zip(records,baseline)])
    return bool(.90 <= avg["active_marginal_coverage"] <= .98 and .8 <= avg["active_zSD"] <= 1.2
        and avg["active_group_coverage"] >= .85 and 3.5 <= avg["active_D2"] <= 7.5
        and .02 <= avg["zero_FPR"] <= .08 and width <= 2)


def geometry_pilot(config,source_rows,analysis,freeze):
    root = Path(config["source_directory"])
    first = config["development_network_ids"][0]
    source_digest = next(r["configuration_digest"] for r in source_rows if r["true_network_id"]==first)
    files = sorted((root/"artifacts/bootstrap"/f"network_{first}").glob("replicate_*.pkl"),
                   key=lambda p:int(p.stem.split("_")[-1]))
    if len(files) != 16:
        raise ValueError("36B expects the preserved original 16-refit pilot")
    successful = [r for p in files if (r:=checkpoint_load(p,source_digest))["record"]["success"]]
    rows = []
    records = np.array([r["A"] for r in successful])
    covs = analysis["covariances"]
    methods = (BASE,CENTERED,PENBAL,f"M2-A-RHO-{freeze['rho']:g}-db",f"M2-A-FLOOR-{freeze['epsilon']:g}-db")
    raw_covs = {}
    for i,j in zip(*np.where(analysis["pack"]["data"]["mask"])):
        raw,shrunk,alpha = pilot_covariance(records[:,:,i,j],config["pilot_shrinkage"])
        raw_covs[i,j] = raw
        for reference,boot in (("raw_ddof1",raw),("shrunk_ddof1",shrunk)):
            bg = eigen_geometry(boot)
            stable = bg["usable"] and bg["condition_number"] < 1e8
            for method in methods:
                cov = covs[method][i,j]
                geom = eigen_geometry(cov)
                rows.append({"true_network_id":first,"target":i,"source":j,"method":method,
                    "reference":reference,"successful_pilot_refits":len(successful),"shrinkage_alpha":alpha,
                    "sufficiently_stable_reference":stable,"label":"pilot_bootstrap_geometry_only",
                    **geometry_difference(cov,boot),"sandwich_effective_rank":geom["effective_rank"],
                    "pilot_effective_rank":bg.get("effective_rank",np.nan),
                    "sandwich_max_abs_correlation":geom["max_abs_correlation"],
                    "pilot_max_abs_correlation":bg.get("max_abs_correlation",np.nan),
                    **{f"pilot_R_{a+1}_{b+1}":float(boot[a,b]/np.sqrt(boot[a,a]*boot[b,b]))
                       for a in range(5) for b in range(5)}})
    return rows,raw_covs


def innovation_task(path,source_digest,network,i,j,output,digest):
    target = Path(output)/"innovations"/f"group_{i}_{j}_summary.pkl"
    saved = checkpoint_load(target,digest)
    if saved is None:
        saved = innovations_group_audit(checkpoint_load(path,source_digest),i,j,output,digest)
        for row in saved:
            row["true_network_id"] = network
        checkpoint_save(saved,target,digest)
    return str(target)


def run(config):
    original, source_rows = sources(config["source_directory"])
    config["source_artifacts"] = source_rows
    root,digest = initialize_directory(config)
    if (root/"_COMPLETED.json").exists() and os.environ.get("EXPERIMENT_36B_RUN_LRVB_AUDIT","0") != "1":
        print(f"36B already complete: {root}",flush=True)
        return
    _stop(root)
    atomic_csv(source_rows,root/"source_36a_manifest.csv")
    workers = config["workers"]
    reproduction = []
    jobs = [(r["artifact"],r["configuration_digest"],r["true_network_id"],str(root),digest)
            for r in source_rows if r["split"]=="confirmation"]
    with Progress("Stage 0: reproduce saved 36A confirmation",len(jobs)) as progress:
        for result in _jobs(jobs,reproduction_job,workers,progress,root):
            reproduction.append(result)
    reproduction_rows = reproduce(config["source_directory"],reproduction)
    atomic_csv(reproduction_rows,root/"reproduction_check.csv")
    if not all(r["pass"] for r in reproduction_rows):
        raise RuntimeError("Stage-0 36A reproduction failed; no new covariance variants evaluated")
    print("36B exact 36A reproduction passed",flush=True)
    development = {}
    jobs = [(r["artifact"],r["configuration_digest"],r["true_network_id"],str(root),digest,config)
            for r in source_rows if r["split"]=="development"]
    with Progress("Development: geometry, score means, independent repair grids",len(jobs)) as progress:
        for path in _jobs(jobs,analysis_job,workers,progress,root):
            value = checkpoint_load(path,digest)
            development[value["pack"]["meta"]["true_network_id"]] = value
    development = [development[n] for n in config["development_network_ids"]]
    freeze = freeze_development(development,config,digest)
    freeze_path = root/"development_frozen_repairs.json"
    if freeze_path.exists() and configuration_digest(json.loads(freeze_path.read_text())) != configuration_digest(freeze):
        raise ValueError("Frozen development repair changed; confirmation cannot be retuned")
    atomic_json(freeze,freeze_path)
    print(f"36B frozen rho={freeze['rho']}, epsilon={freeze['epsilon']}, simple repair={freeze['selected_simple_repair']}",flush=True)
    confirmation = {}
    jobs = [(r["artifact"],r["configuration_digest"],r["true_network_id"],str(root),digest,config,freeze)
            for r in source_rows if r["split"]=="confirmation"]
    with Progress("Frozen confirmation covariance evaluation",len(jobs)) as progress:
        for path in _jobs(jobs,analysis_job,workers,progress,root):
            value = checkpoint_load(path,digest)
            confirmation[value["pack"]["meta"]["true_network_id"]] = value
    confirmation = [confirmation[n] for n in config["confirmation_network_ids"]]
    pilot,raw_pilot = geometry_pilot(config,source_rows,development[0],freeze)
    atomic_csv(pilot,root/"parametric_bootstrap_geometry_pilot.csv")
    baseline = [r["metrics"][BASE] for r in confirmation]
    selected = [r["metrics"][freeze["selected_simple_repair"]] for r in confirmation]
    simple_pass = promising(selected,baseline)
    bread_rows, bread_runtime = [], []
    if not simple_pass:
        jobs = []
        for source in [r for r in source_rows if r["split"]=="development"][:2]:
            bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
            for i,j in diagnostic_panel(bundle,source["true_network_id"]+360200):
                jobs.append((source["artifact"],source["configuration_digest"],source["true_network_id"],i,j,str(root),digest))
            del bundle
        with Progress("Conditional bread audit (8 groups, 3 epsilons each)",len(jobs)) as progress:
            for path in _jobs(jobs,group_bread_audit,workers,progress,root):
                for result in checkpoint_load(path,digest):
                    bread_rows.append(result["record"])
                    bread_runtime.extend(result["runtime"])
    else:
        bread_rows = [{"status":"skipped_frozen_simple_repair_passed","bread_validation_pass":None}]
    atomic_csv(bread_rows,root/"bread_validation.csv")
    fd_rows = [r for r in bread_rows if "epsilon" in r and r["epsilon"]==3e-5]
    bread_pass = bool(fd_rows and all(r["adjacent_epsilon_relative_difference"] <= 1e-3 for r in fd_rows)
                      and np.median([r["relative_Frobenius_difference"] for r in fd_rows]) <= .25) if fd_rows else None
    innovation_rows = []
    if not simple_pass and bread_pass:
        source = next(r for r in source_rows if r["split"]=="development")
        bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
        panel = diagnostic_panel(bundle,source["true_network_id"]+360200)
        del bundle
        jobs = [(source["artifact"],source["configuration_digest"],source["true_network_id"],i,j,str(root),digest)
                for i,j in panel]
        with Progress("Conditional innovations time-score audit",len(jobs)) as progress:
            for path in _jobs(jobs,innovation_task,workers,progress,root):
                innovation_rows.extend(checkpoint_load(path,digest))
        atomic_csv(innovation_rows,root/"innovations_score_audit.csv")
    from src.stats.joint_edge_diagnosis_reporting import finish
    finish(root,config,digest,development,confirmation,freeze,pilot,reproduction_rows,
           bread_rows,bread_runtime,bread_pass,innovation_rows,source_rows,raw_pilot)
    for source in source_rows:
        stat = Path(source["artifact"]).stat()
        if (stat.st_size,stat.st_mtime_ns) != (source["size_bytes"],source["mtime_ns"]):
            raise RuntimeError("A 36A source artifact changed during 36B; completion not certified")
    for name in REQUIRED:
        pd.read_csv(root/(name+".csv"))
    atomic_json({"experiment":"36B","status":"completed","stage0_reproduction_pass":True,
        "configuration_digest":digest,"n_networks_reused":12,"n_new_base_fits":0,
        "source_36a_artifacts_unchanged":True},root/"_COMPLETED.json")
    print(f"36B complete: {root}",flush=True)

"""Frozen-source, resumable orchestration for Experiment 36D.

Extends the 36C stage/checkpoint pattern. Primary inference finishes before any
secondary estimator is fitted. Historical files are opened read-only.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from src.ssm.meg_leadfield_assets import file_hash, array_hash
from src.stats.edge_orthogonal_uq import (fisher_row_moments, joint_ffbs_cached,
    complete_row_scores, local_louis_information, conditioning, sym)
from src.stats.edge_uq_reporting import evaluate_method, point_recovery, relative, correlation, ranking_metrics
from src.stats.joint_edge_geometry import eigen_geometry, geometry_difference, network_metrics
from src.stats.meg_leadfield_qualification import paired_observations
from src.stats.observed_information_fd import (EPSILONS, cached, check_stop, row_information,
    certify_information, direction_audit, profile_information, profile_sandwich, relative_error,
    GRADIENT_TOLERANCE, CANCEL_REQUESTED)
from src.utils.edge_uq_experiment_support import (configuration_digest, initialize_directory,
    checkpoint_load, checkpoint_save, atomic_json, atomic_csv, measured)
from src.utils.experiment_live_progress import Progress

SOURCE = Path("results/experiment_36c_synthetic_meg_geometry/continuation_1200")
OUTPUT = Path("results/experiment_36d_observed_information_repair")
METHODS = ("M0-VB", "M1-Louis", "M2-A-db", "M2-HFD-db")
BRANCHES = {"BQ-BASE": (0., .25), "BQ-BRIDGE": (1., .25),
            "BQ-QSTRONG": (0., .5), "BQ-BOTH": (1., .5)}


def source_files():
    """Bind the actual continuation lineage, including the reused 360100 fit."""
    config = json.loads((SOURCE/"experiment_config.json").read_text())
    digest = configuration_digest(config)
    completion = json.loads((SOURCE/"_COMPLETED.json").read_text())
    if completion.get("status") != "completed" or completion["configuration_digest"] != digest:
        raise ValueError("36D requires the completed, configuration-matching 36C continuation")
    qualification = pd.read_csv(SOURCE/"decision_summary.csv").iloc[0]
    if not bool(qualification.synthetic_meg_positive_control_qualified):
        raise ValueError("36C synthetic positive control is not qualified")
    geometry_hashes = json.loads((SOURCE/"C_hashes.json").read_text())
    if array_hash(np.load(SOURCE/"C_synthetic_meg.npy")) != geometry_hashes["C_MEG"]:
        raise ValueError("Frozen 36C C array hash mismatch")
    R0 = np.load(SOURCE/"R0.npy")
    if array_hash(R0) != geometry_hashes["R0"] or not np.array_equal(R0,.6*np.eye(40)):
        raise ValueError("Frozen R must equal the exact 36C isotropic 0.6I")
    files = {str(SOURCE/name) for name in ("experiment_config.json", "_COMPLETED.json",
        "decision_summary.csv", "confirmation_fit_summary.csv", "C_synthetic_meg.npy", "R0.npy",
        "C_hashes.json", "selected_source_geometry.csv")}
    rows = []
    for source in config["source_artifacts"]:
        if source.get("source_experiment") != "36A":
            continue
        n = source["true_network_id"]
        if n not in config["development_network_ids"]+config["confirmation_network_ids"]:
            continue
        artifact = SOURCE/"artifacts"/f"synthetic_meg_R0_{n}.pkl"
        summary = checkpoint_load(artifact, digest)
        usable = not summary.get("failed_fit", False) and bool(summary["convergence"]["converged"])
        record = {**source, "usable": usable, "summary_path": str(artifact), "source_digest": digest,
                  "exclusion_reason": None if usable else "36C baseline did not converge at frozen 1200 cap"}
        files.add(str(artifact)); files.add(source["artifact"])
        if usable:
            for key in ("base", "uq"):
                path = SOURCE/"checkpoints"/f"synthetic_meg_R0_{n}"/(key+".pkl")
                folder, source_digest = SOURCE, digest
                if not path.exists():
                    folder = Path(config["continuation_lineage"]["source_directory"])
                    source_digest = config["continuation_lineage"]["source_configuration_digest"]
                    path = folder/"checkpoints"/f"synthetic_meg_R0_{n}"/(key+".pkl")
                if not path.exists():
                    raise FileNotFoundError(f"Required preserved 36C {key}: {path}")
                record[key+"_path"], record[key+"_digest"] = str(path), source_digest
                files.add(str(path))
        rows.append(record)
    if sorted(r["true_network_id"] for r in rows) != [360100,360101,360102,360106,360107,360108]:
        raise ValueError("36C source set differs from the frozen six-network design")
    # Validate the numerical code lineage already bound by the historical runs.
    for historical in (config, config["base_estimator_configuration"],
                       json.loads(Path("results/experiment_36b_joint_edge_covariance_diagnosis/experiment_config.json").read_text())):
        for path, expected in historical.get("source_hashes", {}).items():
            # Same orchestration exception as the historical 36A _plan.
            # Its script gained resume support after the original config.
            # Numerical modules stay strict; 36D binds the current script hash
            # and also requires exact saved-fixture reproduction.
            if historical is config["base_estimator_configuration"] and Path(path).name == "experiment_36a_scalable_edge_uq.py":
                files.add(path)
                continue
            if file_hash(path) != expected:
                raise ValueError(f"Historical implementation changed: {path}")
            files.add(path)
    with Progress("36D: verify frozen data hashes",len(rows)) as progress:
        for source in rows:
            if file_hash(source["artifact"]) != source["sha256"]:
                raise ValueError(f"Frozen original data artifact changed: {source['artifact']}")
            progress.update()
    return config, rows, files


def configuration(workers=1, resume_precision=False):
    c, sources, files = source_files()
    panel_path = Path("results/experiment_36b_joint_edge_covariance_diagnosis/bread_validation.csv")
    panel = pd.read_csv(panel_path)[["true_network_id", "target", "source", "true_link"]].drop_duplicates()
    panel = panel.loc[panel.true_network_id.isin([360100,360101])]
    if len(panel) != 8:
        raise ValueError("Historical eight-edge 36B panel is missing")
    files.add(str(panel_path))
    for name in ("experiments/experiment_34d_vb_ard_B_ridge_convergence_calibration.py",
                 "experiments/experiment_34f_vb_ard_Q_estimation_shrinkage.py",
                 "src/ssm/vb_ard_varx_ssm_b_controls.py", "src/ssm/vb_ard_varx_ssm_bq_controls.py",
                 "results/experiment_34d/B_ridge_summary.csv", "results/experiment_34f/Q_recovery_summary.csv"):
        files.add(name)
    new_files = ["experiments/experiment_36d_observed_information_repair.py",
        "src/stats/observed_information_fd.py", "src/stats/observed_information_workflow.py",
        "src/stats/observed_information_reporting.py", "tests/test_observed_information_repair.py"]
    if resume_precision:
        new_files += ["src/utils/observed_information_precision_resume.py",
            "src/stats/likelihood_curvature_diagnostic.py","tests/test_observed_information_precision_resume.py"]
    files.update(new_files)
    checked_hashes = {s["artifact"]:s["sha256"] for s in sources}
    hashes = {}
    with Progress("36D: verify source lineage",len(files)) as progress:
        for path in sorted(files):
            hashes[path] = checked_hashes[path] if path in checked_hashes else file_hash(path)
            progress.update()
    result = {"experiment": "36D_observed_information_repair", "results_directory": str(OUTPUT),
        "source_36c": str(SOURCE), "sources": sources,
        "source_hashes":hashes,
        "M_x":20, "M_y":40, "T":1000, "p":5, "nb":3, "R_scalar":.6,
        "development_network_ids":[360100,360101,360102], "confirmation_network_ids":[360106,360107,360108],
        "audit_panel":panel.to_dict("records"), "secondary_panel_network_ids":[360100,360101],
        "nuisance_scope":"A", "local_dimension":100, "HAC_bandwidth":10,
        "epsilons":list(EPSILONS), "production_epsilon":1e-4, "all_row_stability_epsilon":3e-5,
        "historical_gradient_tolerance":1e-4, "historical_adjacent_epsilon_tolerance":1e-3,
        "historical_scalar_curvature_tolerance":5e-5,
        "asymmetry_policy":"antisymmetric norm within measured adjacent-step uncertainty plus floating-point bound",
        "covariance_policy":"symmetrize; only roundoff-negative eigenvalues clipped to zero; no positive floor",
        "primary_center":"exact saved 36C M2-A-db beta_db", "production_center":"unchanged A_VB",
        "FFBS_samples":[50,200,500], "FFBS_seed_offset":700, "FFBS_common_seed_not_nested":True,
        "BQ_branches":BRANCHES, "BQ_initialization":"cold; no warm-start solution comparison required",
        "BQ_iteration_cap":c["continuation_limit"], "BQ_checkpoint_iterations":50,
        "BQ_candidate_rule":"at least 25% B/Q error improvement; preserve A/latent/spectral/UQ within frozen 36C 25%-relative / 0.10-absolute guardrails; all development fits converged",
        "base_estimator_configuration":c["base_estimator_configuration"],
        "materiality":c["materiality"], "network_bootstrap_resamples":5000,
        "historical_primary_eligibility":{"marginal_coverage":[.90,.98], "z_SD":[.8,1.2],
            "group_coverage_min":.85, "D2":[3.5,7.5], "FPR":[.02,.08], "median_width_ratio_max":2.},
        "TPR_preservation_absolute_drop_max":.10,
        "workers":workers, "inner_threads":1, "execution_device":"CPU float64",
        "new_networks":False, "Gaussian_refits":False, "R1":False, "scaleup_run":False}
    if resume_precision:
        from src.utils.observed_information_precision_resume import precision_configuration
        result = precision_configuration(result,OUTPUT)
    return result


def assert_sources(config):
    for path, expected in config["source_hashes"].items():
        if file_hash(path) != expected:
            raise ValueError(f"Frozen source changed: {path}")


def load_source(source):
    original = checkpoint_load(source["artifact"], source["configuration_digest"])
    data = paired_observations(original["data"], np.load(SOURCE/"C_synthetic_meg.npy"))
    meta = {**original["meta"], "experiment_name":"36D_observed_information_repair", "branch":"PRIMARY",
            "C_family":"synthetic_meg_geometry"}
    del original
    base = checkpoint_load(source["base_path"], source["base_digest"])
    model = base["model"]
    uq = checkpoint_load(source["uq_path"], source["uq_digest"])
    if not model.converged_ or model.n_iter_ > 1200:
        raise ValueError("Primary source model is not a usable frozen 36C fit")
    if not np.array_equal(model.C, data["C"]) or not np.array_equal(model.R, .6*np.eye(40)):
        raise ValueError("Frozen C or isotropic R mismatch")
    summary = checkpoint_load(source["summary_path"],source["source_digest"])
    if not np.array_equal(np.asarray(model.A_mean_matrices_),summary["point"]):
        raise ValueError("36C model A differs from the completed summary")
    expected = summary["evaluations"]["M2-A-db"]["coefficient_details"]
    center = uq["methods"]["M2-A-db"]["center"]
    if any(center[r["lag"]-1,r["target"],r["source"]] != r["inferential_center"] for r in expected):
        raise ValueError("Saved 36C beta_db center does not match its final evaluated artifact")
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    return {"data":data, "model":model, "methods":uq["methods"], "meta":meta,
            "base_runtime":base["runtime"], "baseline_summary":summary}


def old_information(bundle, root, digest, label):
    def calculate():
        model, data = bundle["model"], bundle["data"]
        with measured("old_Louis_50", true_network_id=bundle["meta"]["true_network_id"], branch=label) as timing:
            moments = fisher_row_moments(model.smooth_result_, data["u"], model.A_mean_matrices_, model.B_matrices, model.Q)
            draws, sampling = joint_ffbs_cached(model.smooth_result_, model.F, 50, bundle["meta"]["true_network_id"]+700)
            complete = complete_row_scores(draws, data["u"], model.A_mean_matrices_, model.B_matrices, model.Q)
            information, _ = local_louis_information(moments, complete)
        return {"information":information, "scores":moments["scores"],
                "complete_information":moments["complete_information"], "runtime":timing, "sampling":sampling}
    n = bundle["meta"]["true_network_id"]
    return cached(root/"checkpoints"/label/f"network_{n}"/"old_information.pkl", digest, calculate, root)


def fitted_data(bundle):
    model = bundle["model"]
    return {**bundle["data"], "A":np.asarray(model.A_mean_matrices_, dtype=np.float64),
            "B":np.asarray(model.B_matrices, dtype=np.float64), "Q":np.asarray(model.Q, dtype=np.float64)}


def calculate_row(bundle, old, target, root, digest, label, audit_groups=(), progress=None,
                  likelihood_arithmetic="total"):
    model, meta = bundle["model"], bundle["meta"]
    p, m = model.na, model.n_states
    folder = root/"checkpoints"/label/f"network_{meta['true_network_id']}"/f"row_{target}"
    inherited = checkpoint_load(folder/"inherited_validation.pkl",digest)
    precision_context = {}
    def inherited_checks(source, profile=False):
        if inherited is None:
            return None
        return tuple([r for r in inherited[key] if r["source"] == source and bool(r.get("profile_tangent")) == profile]
                     for key in ("curvature","gradient"))
    data = fitted_data(bundle)
    estimates = {eps:row_information(data, target, eps, folder, digest, progress, root)
                 for eps in (EPSILONS if audit_groups else (1e-4,3e-5))}
    validation = certify_information(estimates)
    score = old["scores"][target, :, :p*m]
    gradient_errors = [relative_error(estimates[eps]["likelihood_gradient"],score.sum(axis=0))
                       for eps in estimates]
    validation["whole_row_gradient_relative_error"] = gradient_errors[-1]
    validation["whole_row_gradient_stable"] = any(
        gradient_errors[k] <= GRADIENT_TOLERANCE and gradient_errors[k+1] <= GRADIENT_TOLERANCE
        for k in range(len(gradient_errors)-1))
    validation["valid"] &= validation["whole_row_gradient_stable"]
    curvature, gradient = [], []
    for source in audit_groups:
        group = np.arange(p)*m+source
        cc, gg = direction_audit(data, target, group, estimates, score.sum(axis=0),
            folder/"likelihood", digest, root,likelihood_arithmetic=likelihood_arithmetic,
            inherited=inherited_checks(source),precision_context=precision_context)
        extra = {**meta, "target":target, "source":source, "true_link":bool(bundle["data"]["mask"][target,source])}
        curvature.extend({**extra, **r} for r in cc)
        gradient.extend({**extra, **r} for r in gg)
    if audit_groups:
        validation["valid"] &= all(r["stable_curvature"] for r in curvature) and all(r["stable_gradient"] for r in gradient)
    # Independently audit the Schur geometry along its least-favourable tangent.
    # All nuisance coordinates move using the NEW HFD blocks, never old Louis.
    if audit_groups and validation["valid"]:
        for source in audit_groups:
            group = np.arange(p)*m+source
            try:
                hp, projection, nuisance = profile_information(sym(estimates[1e-4]["raw"]),group)
                _, vectors = np.linalg.eigh(hp)
                supplied = []
                for name, v in [("profile_narrow",vectors[:,0]),("profile_wide",vectors[:,-1])]:
                    full = np.zeros(p*m); full[group] = v; full[nuisance] = -projection.T @ v
                    full /= np.linalg.norm(full)
                    supplied.append((name,full))
                cc,gg = direction_audit(data,target,np.arange(p*m),estimates,score.sum(axis=0),
                    folder/f"profile_likelihood_{source}",digest,root,supplied_directions=supplied,
                    likelihood_arithmetic=likelihood_arithmetic,inherited=inherited_checks(source,True),
                    precision_context=precision_context)
                extra = {**meta,"target":target,"source":source,"profile_tangent":True}
                curvature.extend({**extra,**r} for r in cc)
                gradient.extend({**extra,**r} for r in gg)
                validation["valid"] &= all(r["stable_curvature"] for r in cc) and all(r["stable_gradient"] for r in gg)
            except np.linalg.LinAlgError as error:
                validation.update(valid=False,profile_validation_failure=str(error))
    matrices = {eps:value["raw"] for eps,value in estimates.items()}
    row = {"target":target, "validation":{**meta, "target":target, **validation},
        "raw_information":matrices, "curvature":curvature, "gradient":gradient,
        "profiles":[], "eigengeometry":[], "edge_results":{},
        "runtime":[r for value in estimates.values() for r in value["runtime"]]}
    for r in curvature:
        row["runtime"].append(r["runtime"])
    h = sym(estimates[1e-4]["raw"])
    old_h = old["information"][target, :p*m, :p*m]
    for method, matrix in (("M2-A-db",old_h),("M2-HFD-db",h)):
        row["eigengeometry"].append({**meta, "target":target, "matrix":"full_local_A",
            "covariance_estimator":method, **conditioning(matrix),
            **{f"eigenvalue_{k+1}":v for k,v in enumerate(np.linalg.eigvalsh(sym(matrix))[::-1])}})
    if validation["valid"]:
        for source in range(m):
            group = np.arange(p)*m+source
            record = {**meta, "target":target, "source":source, "status":"success"}
            raw_old,raw_new = old_h[np.ix_(group,group)],h[np.ix_(group,group)]
            record.update(raw_group_old_min_eigenvalue=float(np.linalg.eigvalsh(raw_old)[0]),
                raw_group_HFD_min_eigenvalue=float(np.linalg.eigvalsh(raw_new)[0]),
                raw_group_old_to_HFD_relative_error=relative_error(raw_old,raw_new))
            try:
                edge = profile_sandwich(score, h, group)
                nuisance = edge["nuisance"]
                for prefix, matrix in (("nuisance",h[np.ix_(nuisance,nuisance)]), ("profile",edge["profile"])):
                    record.update({prefix+"_"+k:v for k,v in conditioning(matrix).items()})
                    eigen = np.linalg.eigvalsh(matrix)
                    record.update({f"{prefix}_eigenvalue_{k+1}":v for k,v in enumerate(eigen[::-1])})
                record.update({"profile_"+k:v for k,v in eigen_geometry(edge["profile"]).items()})
                try:
                    old_profile, _, _ = profile_information(old_h, group)
                    record.update({"old_vs_HFD_"+k:v for k,v in geometry_difference(old_profile,edge["profile"]).items()})
                    for k,v in enumerate(np.linalg.eigvalsh(old_profile)[::-1]):
                        record[f"old_profile_eigenvalue_{k+1}"] = v
                except np.linalg.LinAlgError as error:
                    record["old_profile_comparison_failure"] = str(error)
                record["covariance_roundoff_clipped"] = edge["roundoff_clipped"]
                row["edge_results"][source] = {k:edge[k] for k in ("covariance","profile","raw_covariance")}
            except (np.linalg.LinAlgError, ValueError) as error:
                record.update(status="failed", reason=str(error))
            row["profiles"].append(record)
    checkpoint_save(row, folder/"row_result.pkl", digest)
    return row


def evaluate_bundle(bundle, row_results, pairs=None):
    point, data = np.asarray(bundle["model"].A_mean_matrices_), bundle["data"]
    p,m = point.shape[:2]
    methods = {k:bundle["methods"][k] for k in METHODS if k != "M2-HFD-db"}
    covariance = np.full((m,m,p,p),np.nan)
    for row in row_results:
        for source, edge in row["edge_results"].items():
            covariance[row["target"],source] = edge["covariance"]
    methods["M2-HFD-db"] = {"covariance":covariance, "center":bundle["methods"]["M2-A-db"]["center"]}
    evaluations, geometry, metrics = {}, [], []
    for name, method in methods.items():
        evaluation = evaluate_method(data, point, method["covariance"], method["center"],name,bundle["meta"],evaluated_pairs=pairs)
        evaluations[name] = evaluation
        metrics.append({**bundle["meta"], "covariance_estimator":name, **network_metrics(evaluation)})
        for i,j in (pairs if pairs is not None else [(i,j) for i in range(m) for j in range(m) if i != j]):
            geometry.append({**bundle["meta"], "covariance_estimator":name, "target":i, "source":j,
                "true_link":bool(data["mask"][i,j]),
                "A_group_RMSE":float(np.sqrt(np.mean((point[:,i,j]-data["A"][:,i,j])**2))),
                **eigen_geometry(method["covariance"][i,j],
                    method["center"][:,i,j]-data["A"][:,i,j])})
    return {"evaluations":evaluations, "geometry":geometry, "metrics":metrics,
            "point":point.copy(), "center":methods["M2-A-db"]["center"].copy()}


def primary_network(source, config, root, digest, audit_only=False):
    started = time.perf_counter()
    n = source["true_network_id"]
    label = "PRIMARY"
    artifact = root/"artifacts"/f"primary_{n}.pkl"
    if not audit_only:
        saved = checkpoint_load(artifact,digest)
        if saved is not None:
            return saved
    bundle = load_source(source)
    before = {key:array_hash(value) for key,value in bundle["data"].items() if isinstance(value,np.ndarray)}
    old = old_information(bundle,root,digest,label)
    groups = {}
    for record in config["audit_panel"]:
        if record["true_network_id"] == n:
            groups.setdefault(record["target"],[]).append(record["source"])
    targets = sorted(groups) if audit_only else list(range(config["M_x"]))
    results = {}
    pending = []
    for target in targets:
        path = root/"checkpoints"/label/f"network_{n}"/f"row_{target}"/"row_result.pkl"
        result = checkpoint_load(path,digest)
        if result is None:
            pending.append(target)
        else:
            results[target] = result
    total = sum(100*(3 if target in groups else 2) for target in pending)
    completed_directions = sum((root/"checkpoints"/label/f"network_{n}"/f"row_{target}"/
        f"eps_{eps:g}_column_{column}.pkl").exists() for target in pending
        for eps in (EPSILONS if target in groups else (1e-4,3e-5)) for column in range(100))
    if pending:
        with Progress(f"36D {n}: HFD directions", total, initial=completed_directions,heartbeat=False) as progress:
            progress.reuse_counted = True
            with ThreadPoolExecutor(max_workers=config["workers"]) as executor:
                futures = [executor.submit(calculate_row,bundle,old,target,root,digest,label,
                                          groups.get(target,()),progress,config.get("likelihood_arithmetic","total")) for target in pending]
                try:
                    for future in as_completed(futures):
                        row = future.result(); results[row["target"]] = row
                except BaseException:
                    CANCEL_REQUESTED.set()
                    progress.cancel_requested = True
                    for future in futures:
                        future.cancel()
                    raise
    rows = [results[target] for target in targets]
    unchanged = all(array_hash(bundle["data"][key]) == value for key,value in before.items())
    if not unchanged:
        raise AssertionError("Frozen data mutated")
    if audit_only:
        return rows
    pack = evaluate_bundle(bundle,rows)
    pack.update(meta=bundle["meta"], rows=rows, base_runtime=bundle["base_runtime"],
                old_runtime=old["runtime"], frozen_arrays_unchanged=unchanged,
                baseline_summary=bundle["baseline_summary"],
                network_elapsed_this_invocation_seconds=time.perf_counter()-started)
    checkpoint_save(pack,artifact,digest)
    return pack


def louis_diagnostic(source, config, root, digest):
    n = source["true_network_id"]
    panel = [r for r in config["audit_panel"] if r["true_network_id"] == n]
    if not panel:
        return []
    bundle = load_source(source)
    old = old_information(bundle,root,digest,"PRIMARY")
    model,data = bundle["model"],bundle["data"]
    rows = []
    with Progress(f"36D {n}: Louis K diagnostics",3) as progress:
        for count in config["FFBS_samples"]:
            def calculate():
                with measured("Louis_MC_diagnostic",true_network_id=n,FFBS_samples=count) as timing:
                    if count == 50:
                        information = old["information"]
                    else:
                        draws,_ = joint_ffbs_cached(model.smooth_result_,model.F,count,n+700)
                        complete = complete_row_scores(draws,data["u"],model.A_mean_matrices_,model.B_matrices,model.Q)
                        information,_ = local_louis_information({"complete_information":old["complete_information"]},complete)
                return {"information":information,"runtime":timing}
            value = cached(root/"checkpoints"/"Louis"/f"network_{n}_K_{count}.pkl",digest,calculate,root)
            for edge in panel:
                i,j = edge["target"],edge["source"]
                direct = checkpoint_load(root/"checkpoints"/"PRIMARY"/f"network_{n}"/f"row_{i}"/"row_result.pkl",digest)
                hfd = sym(direct["raw_information"][1e-4])
                louis = value["information"][i,:100,:100]
                record = {**edge,"FFBS_samples":count,"seed":n+700,"common_seed_not_nested":True,
                    **geometry_difference(louis,hfd),"runtime_seconds":value["runtime"]["wall_seconds"]}
                try:
                    lp,_,_ = profile_information(louis,np.arange(5)*20+j)
                    hp,_,_ = profile_information(hfd,np.arange(5)*20+j)
                    record.update({"profile_"+k:v for k,v in geometry_difference(lp,hp).items()})
                except np.linalg.LinAlgError as error:
                    record["profile_failure"] = str(error)
                rows.append(record)
            progress.update()
    return rows


def bq_model(config, data, network, branch, max_iter=50):
    """Use the exact historical class; only the two requested settings vary."""
    from src.ssm.vb_ard_varx_ssm_bq_controls import HybridVBARDVARXSSMKnownCWithBQControls
    c = config["base_estimator_configuration"]
    ridge,rho = config["BQ_branches"][branch]
    tol = c["fit_tolerance"]
    return HybridVBARDVARXSSMKnownCWithBQControls(c["p"],c["nb"],data["C"],data["Q"],data["R"],
        B_update_mode="ridge" if ridge else "free",B_ridge_lambda=ridge,base_B_ridge=0.,ridge_B_multiplier=1.,
        estimate_Q=True,Q_update_mode="diag_shrink_scalar",Q_shrinkage_rho=rho,Q_update_damping=.5,
        include_A_posterior_uncertainty_in_Q=True,max_iter=max_iter,tol_objective=tol,tol_A_change=tol,
        tol_B_change=tol,tol_Q_change=tol,tol_alpha_change=tol,a0=c["a0"],b0=c["b0"],
        diagonal_prior_precision=c["diagonal_prior_precision"],posterior_jitter=c["posterior_jitter"],random_state=network+500)


def recovery(bundle, runtime_seconds=0.):
    model,data,meta = bundle["model"],bundle["data"],bundle["meta"]
    a,b,q,latent = point_recovery(model,data,meta)
    b["B_energy_ratio"] = float(np.sum(np.asarray(model.B_matrices)**2)/np.sum(data["B"]**2))
    q.update(Q_diagonal_relative_error=relative(np.diag(model.Q),np.diag(data["Q"])),
        Q_diagonal_MAE=float(np.mean(abs(np.diag(model.Q)-np.diag(data["Q"])))),
        Q_trace_ratio=float(np.trace(model.Q)/np.trace(data["Q"])),Q_condition_number=float(np.linalg.cond(model.Q)))
    record = {**a,**b,**q,**latent,"converged":bool(model.converged_),"n_iter":model.n_iter_,
              "runtime_seconds":runtime_seconds,"observed_log_likelihood":float(model.objective_history_[-1]),
              "ELBO_status":"canonical estimator records innovations likelihood, not a validated ELBO"}
    # Preserve the established 36A spectral GC definition and 128 frequency grid.
    from experiments.experiment_36a_scalable_edge_uq import compute_pairwise_transfer_spectral_gc_diagonal_Q
    omega = np.linspace(0,np.pi,128)
    estimated = np.array([compute_pairwise_transfer_spectral_gc_diagonal_Q(model.A_mean_matrices_,model.Q,w) for w in omega])
    truth = np.array([compute_pairwise_transfer_spectral_gc_diagonal_Q(data["A"],data["Q"],w) for w in omega])
    record["spectral_GC_relative_error"] = relative(estimated,truth)
    record["integrated_GC_correlation"] = correlation(np.trapezoid(estimated,omega,axis=0),np.trapezoid(truth,omega,axis=0))
    off = ~np.eye(len(model.Q),dtype=bool)
    integrated,reference = np.trapezoid(estimated,omega,axis=0)[off],np.trapezoid(truth,omega,axis=0)[off]
    record["relative_spectral_score_error"] = relative(integrated,reference)
    record["spectral_score_correlation"] = correlation(integrated,reference)
    record.update({"spectral_"+k:v for k,v in ranking_metrics(data["mask"][off],integrated).items()})
    return record


def secondary_network(source, config, root, digest, primary):
    from src.ssm.vb_ard_bq_continuation import continue_vb_ard_bq_fit
    from src.stats.meg_leadfield_qualification import local_uq
    n = source["true_network_id"]
    results = []
    for branch in config["BQ_branches"]:
        final = root/"artifacts"/f"{branch}_{n}.pkl"
        saved = checkpoint_load(final,digest)
        if saved is not None:
            results.append(saved); continue
        bundle = load_source(source)
        bundle["meta"] = {**bundle["meta"],"branch":branch}
        folder = root/"checkpoints"/branch/f"network_{n}"
        times = []
        if branch != "BQ-BASE":
            def initial():
                with measured("BQ_cold_fit",true_network_id=n,branch=branch) as timing:
                    model = bq_model(config,bundle["data"],n,branch).fit(bundle["data"]["y"],bundle["data"]["u"])
                return {"model":model,"runtime":[timing],"initialization":"cold", "source_sha256":config["source_hashes"][source["artifact"]]}
            base = cached(folder/"base.pkl",digest,initial,root)
            model = base["model"]
            with Progress(f"36D {branch} {n}: iterations",config["BQ_iteration_cap"],initial=model.n_iter_) as progress:
                while not model.converged_ and model.n_iter_ < config["BQ_iteration_cap"]:
                    check_stop(root)
                    previous = model.n_iter_
                    with measured("BQ_fit_continuation",true_network_id=n,branch=branch) as timing:
                        continue_vb_ard_bq_fit(model,bundle["data"]["y"],bundle["data"]["u"],min(previous+50,config["BQ_iteration_cap"]))
                    base["runtime"].append(timing)
                    checkpoint_save(base,folder/"base.pkl",digest)
                    progress.update(model.n_iter_-previous)
            bundle["model"] = model
            times = base["runtime"]
            if model.converged_:
                uq = cached(folder/"uq.pkl",digest,lambda:local_uq(model,bundle["data"],config["base_estimator_configuration"],n,bundle["meta"]),root)
                bundle["methods"] = uq["methods"]
        record = recovery(bundle,sum(t["wall_seconds"] for t in times))
        record.update(initialization="reused_frozen_baseline" if branch == "BQ-BASE" else "cold",
            baseline_initialization_source_sha256=config["source_hashes"][source["base_path"]],
            B_ridge_lambda=config["BQ_branches"][branch][0],Q_shrinkage_rho=config["BQ_branches"][branch][1])
        saved = {"recovery":record,"runtime":times,"panel":None,"rows":[]}
        panel = [e for e in config["audit_panel"] if e["true_network_id"] == n]
        if panel and bundle["model"].converged_:
            if branch == "BQ-BASE":
                rows = [copy.deepcopy(row) for row in primary["rows"] if row["target"] in {e["target"] for e in panel}]
                for row in rows:
                    for key in ("validation",):
                        row[key]["branch"] = branch
                    for key in ("curvature","gradient","profiles","eigengeometry"):
                        for record in row[key]:
                            record["branch"] = branch
            else:
                old = old_information(bundle,root,digest,branch)
                groups = {}
                for edge in panel:
                    groups.setdefault(edge["target"],[]).append(edge["source"])
                rows = []
                with Progress(f"36D {branch} {n}: panel HFD",len(groups)*300) as progress:
                    for target, sources in groups.items():
                        row = cached(folder/f"row_{target}"/"row_result.pkl",digest,
                            lambda:calculate_row(bundle,old,target,root,digest,branch,sources,progress,
                                config.get("likelihood_arithmetic","total")),root)
                        rows.append(row)
            saved["panel"] = evaluate_bundle(bundle,rows,[(e["target"],e["source"]) for e in panel])
            saved["rows"] = rows
        checkpoint_save(saved,final,digest)
        results.append(saved)
    return results


def run(config, verify_only=False, primary_only=False, validate_only=False):
    from src.stats.observed_information_reporting import finish
    CANCEL_REQUESTED.clear()
    root,digest = initialize_directory(config)
    if config.get("precision_lineage"):
        from src.utils.observed_information_precision_resume import import_compatible_work
        import_compatible_work(root,digest,config)
    if (root/"_COMPLETED.json").exists():
        print(f"36D already complete: {root}",flush=True); return
    verification = verify_implementation()
    atomic_json(verification,root/"implementation_verification.json")
    if not verification["passed"]:
        raise RuntimeError("36D implementation verification failed; expensive work prohibited")
    atomic_csv(config["sources"],root/"source_manifest.csv")
    if not (root/"progress.json").exists():
        finish(root,config,[],[],[],status="verified_not_started")
    if verify_only:
        print(f"36D verification passed ({verification['tests_run']} tests). No production calculations run.",flush=True)
        return
    primary,secondary,louis = [],[],[]
    try:
        # Independent development validation precedes ANY full-network evaluation.
        audit = []
        for source in config["sources"]:
            if source["usable"] and source["true_network_id"] in (360100,360101):
                audit.extend(primary_network(source,config,root,digest,audit_only=True))
        atomic_csv([row["validation"] for row in audit],root/"development_numerical_gate.csv")
        if not audit or not all(row["validation"]["valid"] for row in audit):
            finish(root,config,[],[],[],status="stopped_development_numerical_validation",audit=audit)
            atomic_json({"status":"stopped_development_numerical_validation"},root/"_STOPPED.json")
            print("36D stopped: numerical validation failed; see development_numerical_gate.csv. This is not completion.",flush=True)
            return
        atomic_json({"passed":True,"configuration_digest":digest,"rows_validated":len(audit)},root/"_VALIDATION_PASSED.json")
        if validate_only:
            finish(root,config,[],[],[],status="development_numerical_validation_passed",audit=audit)
            print(f"36D complete development audit passed ({len(audit)} rows); no full-network work started.",flush=True)
            return
        for split in ("development","confirmation"):
            for source in config["sources"]:
                if source["usable"] and source["split"] == split:
                    primary.append(primary_network(source,config,root,digest))
                    finish(root,config,primary,secondary,louis,status="primary_in_progress")
        atomic_json({"status":"complete","configuration_digest":digest,"baseline_untouched":True},root/"_PRIMARY_COMPLETED.json")
        finish(root,config,primary,secondary,louis,status="primary_completed")
        if primary_only:
            return
        for source in config["sources"]:
            if source["usable"] and source["true_network_id"] in (360100,360101):
                louis.extend(louis_diagnostic(source,config,root,digest))
        for source in config["sources"]:
            if source["usable"] and source["split"] == "development":
                pack = next(p for p in primary if p["meta"]["true_network_id"] == source["true_network_id"])
                secondary.extend(secondary_network(source,config,root,digest,pack))
                finish(root,config,primary,secondary,louis,status="secondary_in_progress")
        assert_sources(config)
        finish(root,config,primary,secondary,louis,status="completed")
        atomic_json({"status":"completed","configuration_digest":digest,"historical_sources_unchanged":True},root/"_COMPLETED.json")
    except (KeyboardInterrupt,InterruptedError):
        atomic_json({"status":"interrupted","reason":"User interrupt or STOP; completed directions/rows/fits preserved"},root/"_STOPPED.json")
        print("\n36D stopped. Rerun the same command to resume (remove STOP first if present).",flush=True)


def verify_implementation():
    import io
    import unittest
    from contextlib import redirect_stdout,redirect_stderr
    suite = unittest.defaultTestLoader.discover("tests",pattern="test_observed_information*.py")
    suite.addTests(unittest.defaultTestLoader.discover("tests",pattern="test_likelihood_curvature_diagnostic.py"))
    stream = io.StringIO()
    with measured("implementation_verification") as timing:
        with redirect_stdout(stream),redirect_stderr(stream):
            result = unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    return {"passed":result.wasSuccessful(),"tests_run":result.testsRun,
            "failures":[str(name) for name,_ in result.failures],"errors":[str(name) for name,_ in result.errors],
            "test_log":stream.getvalue(),"runtime":timing}

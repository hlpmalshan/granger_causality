"""36C controlled observation-model bridge, preserving completed 36A/B work.

The canonical 36A fitter and UQ functions are imported unchanged. Only C is
changed in primary observations; saved noise is reused as a paired control.
"""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd

from src.ssm.meg_leadfield_assets import (file_hash, array_hash, discover, choose_asset, load_noise,construct_spherical_proxy)
from src.ssm.meg_observation_geometry import (farthest_points, patch_modes, select_patches,
    information_geometry, scale_global, dynamic_observability, realistic_noise)
from src.stats.edge_uq_reporting import (point_recovery, evaluate_method, covariance_groups, correlation)
from src.stats.joint_edge_geometry import eigen_geometry, network_metrics
from src.stats.edge_uq_staged_workflow import _jobs
from src.stats.edge_uq_validation import smooth_at
from src.ssm.vb_ard_bq_continuation import continue_vb_ard_bq_fit
from src.utils.edge_uq_experiment_support import (atomic_json, atomic_csv, atomic_pickle,
    checkpoint_load, checkpoint_save, configuration_digest, initialize_directory, measured)
from src.utils.research_progress import Progress


def atomic_npy(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def source_manifest(config):
    a = Path(config["source_36a"])
    b = Path(config["source_36b"])
    original = json.loads((a/"experiment_config.json").read_text())
    prior = json.loads((b/"experiment_config.json").read_text())
    complete = json.loads((b/"_COMPLETED.json").read_text())
    if complete["configuration_digest"] != configuration_digest(prior):
        raise ValueError("Completed 36B configuration mismatch")
    if any(original[k] != v for k, v in {"M_x":20, "M_y":40, "p":5, "T":1000, "nb":3}.items()):
        raise ValueError("36C requires the unchanged canonical 36A design")
    # Completed 36B bound the numerical 36A code and these source artifacts.
    for name, expected in prior["source_hashes"].items():
        if file_hash(name) != expected:
            raise ValueError(f"Completed source code changed: {name}")
    for name, expected in prior["source_summary_hashes"].items():
        if file_hash(a/name) != expected:
            raise ValueError(f"36A summary changed: {name}")
    ids = config["development_network_ids"]+config["confirmation_network_ids"]
    rows = []
    with Progress("Hash exact 36A/B source artifacts", len(ids)) as progress:
        for n in ids:
            row = dict(next(r for r in prior["source_artifacts"] if r["true_network_id"] == n))
            stat = Path(row["artifact"]).stat()
            if file_hash(row["artifact"]) != row["sha256"]:
                raise ValueError(f"Source artifact changed: {n}")
            row.update(source_experiment="36A", size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
            rows.append(row)
            progress.update()
    rows.extend({"source_experiment":"36B", "artifact":str(b/name), "sha256":file_hash(b/name),
                 "size_bytes":(b/name).stat().st_size, "mtime_ns":(b/name).stat().st_mtime_ns}
                for name in ("experiment_config.json", "_COMPLETED.json", "decision_summary.csv"))
    return original, rows


def paired_observations(source_data, C, R=None):
    """Reuse exact latent paths and saved sensor noise; no latent simulation."""
    noise = source_data["y"]-source_data["x"] @ source_data["C"].T
    selected_R = source_data["R"] if R is None else R
    if R is not None:
        standard = np.linalg.solve(np.linalg.cholesky(source_data["R"]), noise.T).T
        noise = standard @ np.linalg.cholesky(R).T
    return {**source_data, "C":C.copy(), "R":selected_R.copy(),
            "y":source_data["x"] @ C.T+noise}


def latent_metrics(estimate, truth):
    per_source = np.array([correlation(estimate[:, j], truth[:, j]) for j in range(truth.shape[1])])
    return {"global_correlation":correlation(estimate, truth),
        "smoothed_state_MSE":float(np.mean((estimate-truth)**2)),
        "median_source_correlation":float(np.median(per_source)),
        "q10_source_correlation":float(np.quantile(per_source,.1)),
        "minimum_source_correlation":float(per_source.min())}, per_source


def true_smoother_gate(metrics):
    return bool(metrics["global_correlation"] >= .85 and metrics["median_source_correlation"] >= .80
                and metrics["q10_source_correlation"] >= .50)


def geometry_checkpoint(root, digest, asset, source_rows, config):
    target = root/"checkpoints/frozen_geometry.pkl"
    cached = checkpoint_load(target, digest)
    if cached is not None:
        # Frozen construction is never silently rerun using a changed asset.
        if cached["hashes"]["forward"] != asset["asset_sha256"]:
            raise ValueError("A resumed run cannot change the lead field")
        if (cached["hashes"]["provenance"] != asset["provenance"]["provenance_sha256"]
                or cached["hashes"]["physical_assets"] != asset["provenance"]["physical_assets"]):
            raise ValueError("Frozen physical-model provenance changed")
        for name in ("C_leadfield_raw", "C_leadfield_scaled"):
            if array_hash(np.load(root/(name+".npy"))) != cached["hashes"][name]:
                raise ValueError("Frozen C file changed")
        return cached
    sensor_type, eligible = None, None
    bad = set(asset.get("bad_channels", []))
    for family in ("mag", "grad"):
        index = [k for k, kind in enumerate(asset["channel_types"])
                 if kind == family and asset["channel_names"][k] not in bad
                 and np.isfinite(asset["sensor_positions"][k]).all()
                 and np.linalg.norm(asset["sensor_positions"][k]) > 0]
        if len(index) >= config["M_y"]:
            sensor_type, eligible = family, np.asarray(index)
            break
    if eligible is None:
        raise ValueError("No homogeneous MEG sensor type has 40 usable physical channels")
    sensors = eligible[farthest_points(asset["sensor_positions"][eligible], config["M_y"])]
    sensor_records = [{"selected_index":r, "forward_channel_index":int(k),
        "channel_name":str(asset["channel_names"][k]), "sensor_type":sensor_type,
        **dict(zip(("x_m", "y_m", "z_m"), asset["sensor_positions"][k]))} for r, k in enumerate(sensors)]
    candidate, patches, membership = patch_modes(asset["gain"][sensors], asset["source_positions"],
        asset["hemispheres"], asset["patch_labels"], config["patches_per_hemisphere"])
    gains, R0 = [], None
    for source in [r for r in source_rows if r.get("split") == "development"]:
        bundle = checkpoint_load(source["artifact"], source["configuration_digest"])
        R = bundle["data"]["R"]
        if not np.allclose(R, np.eye(config["M_y"])*config["R_true_scalar"], rtol=0, atol=1e-14):
            raise ValueError("Primary noise must be the exact saved isotropic R0")
        if R0 is not None and not np.array_equal(R, R0):
            raise ValueError("Saved R0 differs across networks")
        R0 = R.copy()
        gains.append(information_geometry(bundle["data"]["C"], R)[0]["gain"])
        del bundle
    selection, coherence_limit = select_patches(candidate, patches, R0, config["M_x"])
    raw = candidate[:, selection]
    scaled, gamma, reference = scale_global(raw, R0, gains)
    summary, obs, coherence = information_geometry(scaled, R0)
    selected = [{**patches[k], "latent_source_index":j, "scaled_observability":float(obs[j]),
                 "coherence_exposure":float(np.max(abs(coherence[j]-np.eye(len(selection))[j])))}
                for j, k in enumerate(selection)]
    static_pass = bool(summary["rank"] == config["M_x"] and summary["max_abs_coherence"] <= .99
                       and not any(p["bottom_20_percent_excluded"] for p in selected))
    summary.update(branch="leadfield_R0", gamma=gamma, development_gaussian_reference_gain=reference,
        static_geometry_gate_passed=static_pass,
        leadfield_geometry_warning=bool(summary["condition_number"] > 1e4 or summary["entropy_effective_rank"] < 8))
    hashes = {"forward":asset["asset_sha256"], "provenance":asset["provenance"]["provenance_sha256"],
        "physical_assets":asset["provenance"]["physical_assets"],
        "sensors":array_hash(sensors), "selected_patch_ids":array_hash(selection),
        "patch_membership":configuration_digest({"membership":membership}),
        "patch_modes":array_hash(candidate), "C_leadfield_raw":array_hash(raw),
        "C_leadfield_scaled":array_hash(scaled), "R0":array_hash(R0)}
    result = {"C":scaled, "raw":raw, "R0":R0, "obs":obs, "coherence":coherence,
        "selected":selected, "patches":patches, "sensors":sensor_records, "summary":summary,
        "provenance":asset["provenance"], "hashes":hashes,
        "n_candidate_sensors":len(eligible), "sensor_type":sensor_type}
    atomic_csv(sensor_records, root/"selected_sensors.csv")
    atomic_csv(patches, root/"candidate_patches.csv")
    atomic_csv(selected, root/"selected_patches.csv")
    atomic_csv(patches, root/"patch_mode_summary.csv")
    atomic_csv(membership, root/"patch_definitions.csv")
    atomic_npy(root/"candidate_patch_modes.npy", candidate)
    atomic_npy(root/"C_leadfield_raw.npy", raw)
    atomic_npy(root/"C_leadfield_scaled.npy", scaled)
    atomic_npy(root/"R0.npy", R0)
    atomic_json(hashes, root/"C_leadfield_hash.json")
    atomic_csv(selected, root/"static_observability.csv")
    atomic_csv([{"source_i":i, "source_j":j, "coherence":coherence[i,j]}
                for i in range(len(obs)) for j in range(len(obs))], root/"leadfield_coherence.csv")
    checkpoint_save(result, target, digest)
    return result


def summarize_bundle(bundle, branch):
    data, model = bundle["data"], bundle["model"]
    meta = {**bundle["meta"], "branch":branch, "experiment_name":"36C_meg_leadfield_qualification"}
    a, b, q, _ = point_recovery(model, data, meta)
    latent, per_source = latent_metrics(model.smoothed_state_mean_, data["x"])
    a["group_norm_RMSE"] = float(np.sqrt(np.mean((np.linalg.norm(model.A_mean_matrices_,axis=0)
                                                -np.linalg.norm(data["A"],axis=0))**2)))
    cov = bundle["methods"]["M2-A"]["covariance"]
    center = bundle["methods"]["M2-A-db"]["center"]
    geometry = []
    for i in range(len(data["Q"])):
        for j in range(len(data["Q"])):
            if i != j:
                geometry.append({**meta, "target":i, "source":j, "true_link":bool(data["mask"][i,j]),
                    **eigen_geometry(cov[i,j], center[:,i,j]-data["A"][:,i,j])})
    evaluations = {name:evaluate_method(data, np.asarray(model.A_mean_matrices_), method["covariance"],
        method["center"], name, meta) for name, method in bundle["methods"].items()
        if name in ("M0-VB", "M1-Louis", "M2-A", "M2-A-db")}
    primary = network_metrics(evaluations["M2-A-db"])
    active = [r for r in geometry if r["true_link"] and r["usable"]]
    for key in ("effective_rank", "lambda_min_fraction", "max_abs_correlation", "D2_fraction_smallest", "D2_fraction_smallest_two"):
        primary[key] = float(np.mean([r[key] for r in active])) if active else np.nan
    primary["lambda_smallest_two_fraction"] = float(np.mean([r["eigen_fraction_4"]+r["eigen_fraction_5"] for r in active])) if active else np.nan
    primary["M2_finite"] = bool(np.isfinite(cov).all())
    primary["M2_usable_fraction"] = float(np.mean([r["usable"] for r in geometry]))
    convergence = {"converged":bool(model.converged_), "n_iter":int(model.n_iter_),
        **{f"residual_{key}":float(getattr(model, key+"_change_history_")[-1]) for key in ("A","B","Q","alpha")},
        "residual_loglike":float(model.loglike_relative_change_history_[-1])}
    return {"meta":meta, "A":a, "B":b, "Q":q, "latent":{**meta, **latent},
        "source_recovery":[{**meta,"source":j,"correlation":v} for j,v in enumerate(per_source)],
        "geometry":geometry, "evaluations":evaluations, "primary":{**meta, **primary},
        "convergence":{**meta, **convergence}, "alpha":np.asarray(model.alpha_mean_).copy(),
        "point":np.asarray(model.A_mean_matrices_).copy(), "truth":data["A"],
        "C_geometry":{**meta, **information_geometry(data["C"],data["R"])[0]},
        "runtime":bundle.get("runtime", [])}


def baseline_job(source, output, digest):
    path = Path(output)/"artifacts"/f"gaussian_{source['true_network_id']}.pkl"
    if checkpoint_load(path, digest) is None:
        bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
        checkpoint_save(summarize_bundle(bundle, "gaussian_R0"), path, digest)
    return str(path)


def local_uq(model, data, cfg, network, meta):
    """Canonical 36A computations; no covariance-repair variants are introduced."""
    from experiments.experiment_36a_scalable_edge_uq import (fisher_row_moments, joint_ffbs_cached,
        complete_row_scores, local_louis_information, stabilized_louis_covariance, all_edge_sandwich)
    moments = fisher_row_moments(model.smooth_result_,data["u"],model.A_mean_matrices_,model.B_matrices,model.Q)
    draws, sampling = joint_ffbs_cached(model.smooth_result_,model.F,cfg["N_FFBS_SAMPLES"],network+700)
    complete = complete_row_scores(draws,data["u"],model.A_mean_matrices_,model.B_matrices,model.Q)
    info, missing = local_louis_information(moments,complete)
    del draws, complete
    p, m = cfg["p"], cfg["M_x"]
    Louis = [stabilized_louis_covariance(np.linalg.solve(vb,np.eye(len(vb))), missing[i,:p*m,:p*m],
             cfg["Louis_eta"],cfg["Louis_tau"])[0] for i,vb in enumerate(model.A_row_covariances_)]
    result, diagnostics, scores, timing = all_edge_sandwich(moments["scores"],info,model._pack_A(),p,m,
        np.hstack(model.B_matrices).shape[1],"A",[10],"numpy")
    covariance = np.array([[result[i,j,10]["covariance"] for j in range(m)] for i in range(m)])
    center = np.stack([[result[i,j,10]["debiased_center"] for j in range(m)] for i in range(m)]).transpose(2,0,1)
    point = np.asarray(model.A_mean_matrices_).copy()
    methods = {"M0-VB":{"covariance":covariance_groups(model.A_row_covariances_,p,m),"center":point},
        "M1-Louis":{"covariance":covariance_groups(Louis,p,m),"center":point},
        "M2-A":{"covariance":covariance,"center":point},"M2-A-db":{"covariance":covariance,"center":center}}
    return {"methods":methods,"diagnostics":diagnostics,"scores":scores,"sampling":sampling,"timing":timing}


def fit_job(source, output, digest, cfg, geometry, branch="leadfield_R0", R1=None):
    from experiments.experiment_36a_scalable_edge_uq import fit_model
    root = Path(output)
    network = source["true_network_id"]
    final = root/"artifacts"/f"{branch}_{network}.pkl"
    if checkpoint_load(final,digest) is not None:
        return str(final)
    folder = root/"checkpoints"/f"{branch}_{network}"
    source_bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
    data = paired_observations(source_bundle["data"],geometry["C"],R1)
    meta = {**source_bundle["meta"],"experiment_name":"36C_meg_leadfield_qualification","C_family":"leadfield_positive_control"}
    del source_bundle
    base_path = folder/"base.pkl"
    base = checkpoint_load(base_path,digest)
    if base is None:
        with measured("leadfield_base_fit",true_network_id=network,branch=branch) as timing:
            model = fit_model(cfg,data,network+500,max_iter=min(50,cfg["VB_MAX_ITER"]))
        base = {"model":model,"runtime":[timing],"original_limit":cfg["VB_MAX_ITER"],"continuation_used":False}
        checkpoint_save(base,base_path,digest)
    model = base["model"]
    limit = cfg["VB_MAX_ITER"]
    while not model.converged_ and model.n_iter_ < limit:
        boundary = min(model.n_iter_+50,limit)
        with measured("leadfield_fit_continuation",true_network_id=network,branch=branch,
                      starting_iteration=model.n_iter_,iteration_cap=boundary) as timing:
            continue_vb_ard_bq_fit(model,data["y"],data["u"],boundary)
        base["runtime"].append(timing)
        checkpoint_save(base,base_path,digest)
        print(f"36C {branch} network={network} saved iteration {model.n_iter_}/{limit}; converged={model.converged_}",flush=True)
    # Beyond the inherited budget requires an explicitly recorded, single extension.
    extension = cfg.get("continuation_limit")
    if not model.converged_ and extension and not base["continuation_used"]:
        base.update(continuation_used=True,continuation_limit=extension,continuation_reason=cfg["continuation_reason"])
        checkpoint_save(base,base_path,digest)
    if not model.converged_ and base["continuation_used"]:
        while not model.converged_ and model.n_iter_ < extension:
            with measured("documented_budget_extension",true_network_id=network,branch=branch,
                          original_limit=limit,continuation_limit=extension) as timing:
                continue_vb_ard_bq_fit(model,data["y"],data["u"],min(model.n_iter_+50,extension))
            base["runtime"].append(timing)
            checkpoint_save(base,base_path,digest)
    if not model.converged_:
        result = {"meta":{**meta,"branch":branch},"failed_fit":True,"convergence":{
            **meta,"branch":branch,"converged":False,"n_iter":model.n_iter_,
            "original_limit":limit,"continuation_limit":extension,"continuation_reason":cfg.get("continuation_reason"),
            **{f"residual_{k}":float(getattr(model,k+"_change_history_")[-1]) for k in ("A","B","Q","alpha")}},
            "runtime":base["runtime"]}
        checkpoint_save(result,final,digest)
        return str(final)
    uq_path = folder/"uq.pkl"
    uq = checkpoint_load(uq_path,digest)
    if uq is None:
        with measured("leadfield_canonical_UQ",true_network_id=network,branch=branch) as timing:
            uq = local_uq(model,data,cfg,network,meta)
        uq["runtime"] = [timing]
        checkpoint_save(uq,uq_path,digest)
    result = summarize_bundle({"data":data,"model":model,"meta":meta,"methods":uq["methods"],
                               "runtime":base["runtime"]+uq["runtime"]},branch)
    result["convergence"].update(original_limit=limit,continuation_limit=extension,
        continuation_used=base["continuation_used"],continuation_reason=cfg.get("continuation_reason"))
    result["UQ_diagnostics"] = uq["diagnostics"]
    checkpoint_save(result,final,digest)
    return str(final)


def development_gate(leadfield, baseline):
    if len(leadfield) != 3 or any(r.get("failed_fit") for r in leadfield):
        return False
    paired = {r["meta"]["true_network_id"]:r for r in baseline}
    refs = [paired[r["meta"]["true_network_id"]] for r in leadfield]
    return bool(all(r["convergence"]["converged"] for r in leadfield)
        and np.median([r["latent"]["global_correlation"] for r in leadfield]) >= .75
        and np.median([r["A"]["active_RMSE"] for r in leadfield]) <= 2*np.median([r["A"]["active_RMSE"] for r in refs])
        and np.median([r["A"]["A_offdiag_relative_frobenius_error"] for r in leadfield]) <= 2*np.median([r["A"]["A_offdiag_relative_frobenius_error"] for r in refs])
        and max(r["primary"]["zero_FPR"] for r in leadfield) <= .15
        and all(r["primary"]["M2_finite"] and r["primary"]["M2_usable_fraction"] == 1 for r in leadfield))


def verify_sources(rows):
    for row in rows:
        stat = Path(row["artifact"]).stat()
        if (stat.st_size,stat.st_mtime_ns) != (row["size_bytes"],row["mtime_ns"]):
            raise ValueError("A completed 36A/B artifact changed during 36C")


def run(config):
    original, manifest = source_manifest(config)
    config["source_artifacts"] = manifest
    config["base_estimator_configuration"] = original
    root,digest = initialize_directory(config)
    if (root/"_COMPLETED.json").exists():
        print(f"36C already complete: {root}")
        return
    atomic_csv(manifest,root/"source_36ab_manifest.csv")
    discovery_path = root/"checkpoints/asset_discovery.pkl"
    discovery = checkpoint_load(discovery_path,digest)
    if discovery is None:
        with measured("local_leadfield_asset_discovery") as timing:
            discovery = {"rows":discover(config["asset_search_roots"]),"runtime":[timing]}
        checkpoint_save(discovery,discovery_path,digest)
    candidates = list(discovery["rows"])
    asset = choose_asset(candidates,config.get("forward_path"),config.get("provenance_path"))
    if asset is None and config.get("spherical_recipe"):
        try:
            asset = construct_spherical_proxy(config["spherical_recipe"],root/"physical_proxy")
            candidates.append({"path":asset["asset_path"],"kind":"forward_validation","status":"validated_spherical_proxy",
                               "tier":3,"sha256":asset["asset_sha256"]})
        except (OSError,ImportError,ValueError,KeyError,RuntimeError) as exc:
            candidates.append({"path":config["spherical_recipe"],"kind":"forward_validation","status":"rejected","reason":str(exc)})
    if asset is None and config["allow_mne_download"]:
        import mne
        # Explicit opt-in only. Keep dataset and MNE config writes under 36C.
        sample = Path(mne.datasets.sample.data_path(path=root/"downloads",update_path=False,download=True))
        fwd = sample/"MEG/sample/sample_audvis-meg-eeg-oct-6-fwd.fif"
        p = {"forward_method":"BEM","dataset":"MNE sample","real_meg_sensor_geometry":True,
             "cortical_source_space":True,"validated_sample_or_fsaverage":True,"subject_specific":True,
             "physical_asset_paths":[str(fwd.resolve())]}
        sidecar = root/"downloaded_sample_forward_provenance.json"
        atomic_json(p,sidecar)
        asset = choose_asset(candidates,str(fwd),str(sidecar))
    atomic_csv(candidates,root/"leadfield_asset_manifest.csv")
    from src.stats.meg_leadfield_reporting import stop_report, final_report
    if asset is None:
        decision = {"leadfield_asset_found":False,"leadfield_asset_unavailable":True,
            "downloads_enabled":config["allow_mne_download"],"n_development_fits_completed":0,
            "n_confirmation_fits_completed":0,"stop_reason":"no_valid_local_MEG_forward_asset",
            "primary_R_for_future_experiments":"known isotropic R0 for controlled methodological work",
            "ready_for_36D_covariance_repair":False,"ready_for_Mx80_My100_scaleup":False}
        atomic_json(decision,root/"leadfield_asset_decision.json")
        stop_report(root,decision,discovery["runtime"],"Asset discovery stopped before observation construction or fitting.")
        verify_sources(manifest)
        return
    config_asset = {"leadfield_asset_found":True,"asset_path":asset["asset_path"],"sha256":asset["asset_sha256"],
        "tier":asset["provenance"]["tier"],"provenance":asset["provenance"]}
    asset_decision = root/"leadfield_asset_decision.json"
    if asset_decision.exists():
        previous = json.loads(asset_decision.read_text())
        if previous.get("leadfield_asset_found") and previous.get("sha256") != asset["asset_sha256"]:
            raise ValueError("Frozen physical forward changed")
    atomic_json(config_asset,asset_decision)
    try:
        geometry = geometry_checkpoint(root,digest,asset,manifest,config)
    except ValueError as exc:
        stop_report(root,{**config_asset,"stop_reason":"geometry_construction_failed","reason":str(exc)},
                    discovery["runtime"],str(exc))
        verify_sources(manifest)
        return
    if not geometry["summary"]["static_geometry_gate_passed"]:
        stop_report(root,{**config_asset,"stop_reason":"static_geometry_gate_failed"},discovery["runtime"],
                    "No fitting: static positive-control requirements failed.")
        verify_sources(manifest)
        return
    sources = [r for r in manifest if r.get("source_experiment") == "36A"]
    baseline = []
    with Progress("Reuse six Gaussian baselines; no fits",len(sources)) as progress:
        for path in _jobs([(s,str(root),digest) for s in sources],baseline_job,config["workers"],progress,root):
            baseline.append(checkpoint_load(path,digest))
    dynamic = []
    with Progress("Noise-weighted dynamic observability",len(sources)) as progress:
        for source in sources:
            path = root/"checkpoints"/f"dynamic_{source['true_network_id']}.pkl"
            records = checkpoint_load(path,digest)
            if records is None:
                bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
                records = [{"true_network_id":source["true_network_id"],"split":source["split"],"branch":branch,**r}
                    for branch,C in (("gaussian_R0",bundle["data"]["C"]),("leadfield_R0",geometry["C"]))
                    for r in dynamic_observability(bundle["data"]["A"],C,geometry["R0"])]
                checkpoint_save(records,path,digest)
                del bundle
            dynamic.extend(records)
            progress.update()
    atomic_csv(dynamic,root/"dynamic_observability_summary.csv")
    source = next(s for s in sources if s["true_network_id"] == 360100)
    true_path = root/"checkpoints/true_smoother_360100.pkl"
    truth = checkpoint_load(true_path,digest)
    if truth is None:
        bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
        data = paired_observations(bundle["data"],geometry["C"])
        del bundle
        with measured("true_parameter_smoother",true_network_id=360100) as timing:
            sm = smooth_at(data)
            metrics, per_source = latent_metrics(sm["smoother"]["x_smooth"][:,:config["M_x"]],data["x"])
        truth = {"metrics":metrics,"per_source":per_source,"runtime":[timing],"gate_passed":true_smoother_gate(metrics)}
        checkpoint_save(truth,true_path,digest)
        del sm,data
    atomic_csv([{"true_network_id":360100,**truth["metrics"],"gate_passed":truth["gate_passed"]}],root/"true_smoother_qualification.csv")
    atomic_csv([{"source":j,"correlation":v,"observability":geometry["obs"][j],
        "dynamic_observability_L20":next(r for r in dynamic if r["true_network_id"]==360100 and r["branch"]=="leadfield_R0" and r["horizon"]==20)[f"current_source_{j}_observability"]}
        for j,v in enumerate(truth["per_source"])],root/"true_smoother_source_recovery.csv")
    if not truth["gate_passed"]:
        stop_report(root,{**config_asset,"true_smoother_gate_passed":False,
            "leadfield_setting":"realistic_geometry_stress_not_positive_control","stop_reason":"true_smoother_gate_failed"},
            discovery["runtime"]+truth["runtime"],"True-parameter smoother failed: no VB fits were run.")
        verify_sources(manifest)
        return
    if config.get("confirmation_recovery_limits") is None:
        stop_report(root,{**config_asset,"stop_reason":"confirmation_recovery_limits_not_specified"},
                    discovery["runtime"]+truth["runtime"],"Freeze final recovery limits before any lead-field fits.")
        verify_sources(manifest)
        return
    fit_cfg = {**original, "continuation_limit":config.get("continuation_limit"),
               "continuation_reason":config.get("continuation_reason")}
    fitted = []
    for split in ("development","confirmation"):
        with Progress(f"Lead-field {split} fits and unchanged UQ",3) as progress:
            jobs = [(s,str(root),digest,fit_cfg,geometry) for s in sources if s["split"]==split]
            for path in _jobs(jobs,fit_job,config["workers"],progress,root):
                fitted.append(checkpoint_load(path,digest))
        atomic_csv([r["convergence"] for r in fitted if r["meta"]["split"]==split],root/f"{split}_fit_summary.csv")
        if split == "development" and not development_gate(fitted,baseline):
            final_report(root,config,digest,geometry,baseline,fitted,truth,dynamic,False,[],discovery["runtime"])
            verify_sources(manifest)
            return
    # Genuine R is inspected only after the entire primary C+R0 comparison.
    noise_rows, noise_pilots, R1 = [], [], None
    for row in candidates:
        if row["kind"] != "noise_covariance":
            continue
        try:
            raw, noise_meta = load_noise(row["path"],[s["channel_name"] for s in geometry["sensors"]],asset)
            noise_matrix, diagnostics = realistic_noise(raw,geometry["R0"])
            noise_rows.append({**noise_meta,**diagnostics})
            if R1 is None:
                R1 = noise_matrix
        except (OSError,ValueError,KeyError,ImportError) as exc:
            noise_rows.append({"path":row["path"],"status":"rejected","reason":str(exc)})
    atomic_csv(noise_rows,root/"realistic_R_asset_manifest.csv")
    if R1 is not None:
        noise_hash = root/"R_realistic_hash.json"
        if noise_hash.exists() and json.loads(noise_hash.read_text())["R1"] != array_hash(R1):
            raise ValueError("A resumed run cannot change the empirical R1 covariance")
        atomic_npy(root/"R_realistic.npy",R1)
        atomic_json({"R1":array_hash(R1),"C":geometry["hashes"]["C_leadfield_scaled"]},root/"R_realistic_hash.json")
        atomic_csv([{**information_geometry(geometry["C"],R1)[0],"branch":"leadfield_R1"}],root/"R_realistic_diagnostics.csv")
        noise_smoothers = []
        for source in [s for s in sources if s["true_network_id"] in (360100,360101)]:
            path = root/"checkpoints"/f"true_smoother_R1_{source['true_network_id']}.pkl"
            saved = checkpoint_load(path,digest)
            if saved is None:
                bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
                data = paired_observations(bundle["data"],geometry["C"],R1)
                del bundle
                with measured("R1_true_parameter_smoother",true_network_id=source["true_network_id"]) as timing:
                    sm = smooth_at(data)
                    recovery,_ = latent_metrics(sm["smoother"]["x_smooth"][:,:config["M_x"]],data["x"])
                saved = {"true_network_id":source["true_network_id"],**recovery,"runtime":timing}
                checkpoint_save(saved,path,digest)
                del data,sm
            noise_smoothers.append(saved)
        atomic_csv([{k:v for k,v in row.items() if k != "runtime"} for row in noise_smoothers],root/"realistic_R_true_smoother.csv")
        jobs = [(s,str(root),digest,fit_cfg,geometry,"leadfield_R1",R1) for s in sources if s["true_network_id"] in (360100,360101)]
        with Progress("Secondary genuine-noise pilot; two networks only",2) as progress:
            for path in _jobs(jobs,fit_job,config["workers"],progress,root):
                result = checkpoint_load(path,digest)
                noise_pilots.append(result)
        atomic_csv([{**r["primary"],**r["latent"],**r["A"]} for r in noise_pilots if not r.get("failed_fit")],root/"realistic_R_pilot.csv")
        atomic_csv([{**r["primary"],**r["latent"],**r["A"]} for r in fitted+noise_pilots
                    if r["meta"]["true_network_id"] in (360100,360101) and not r.get("failed_fit")],root/"realistic_R_paired_comparison.csv")
    final_report(root,config,digest,geometry,baseline,fitted,truth,dynamic,True,noise_pilots,discovery["runtime"])
    verify_sources(manifest)
    atomic_json({"experiment":"36C","status":"completed","configuration_digest":digest,
        "source_36AB_artifacts_unchanged":True,"new_Gaussian_fits":0,"n_primary_LF_fit_attempts":6},root/"_COMPLETED.json")
    if (root/"_STOPPED.json").exists():
        (root/"_STOPPED.json").unlink()

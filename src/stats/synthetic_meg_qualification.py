"""36C synthetic C-only bridge, extending the previous gated 36C workflow.

No asset discovery, MNE invocation, download or latent simulation is performed.
The established 36A fit/UQ algorithms remain unchanged.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from src.ssm.synthetic_meg_geometry import (sensor_geometry,source_geometry,forward_kernel,
    candidate_observability,select_sources,geometry_summary,static_gate,correlated_sensor_noise)
from src.ssm.meg_observation_geometry import dynamic_observability,scale_global
from src.ssm.meg_leadfield_assets import array_hash,file_hash
from src.stats.meg_leadfield_qualification import (source_manifest,paired_observations,latent_metrics,
    true_smoother_gate,local_uq,summarize_bundle,development_gate,verify_sources,atomic_npy)
from src.stats.edge_uq_staged_workflow import _jobs
from src.stats.edge_uq_validation import smooth_at
from src.ssm.vb_ard_bq_continuation import continue_vb_ard_bq_fit
from src.utils.edge_uq_experiment_support import (atomic_csv,atomic_json,checkpoint_load,checkpoint_save,
    initialize_directory,measured)
from src.utils.experiment_live_progress import Progress
from src.utils.synthetic_meg_continuation import prepare_continuation


def stage(root,digest,name,calculate):
    path = Path(root)/"checkpoints"/(name+".pkl")
    saved = checkpoint_load(path,digest)
    if saved is None:
        with measured(name) as timing:
            value = calculate()
        saved = {"value":value,"runtime":timing}
        checkpoint_save(saved,path,digest)
    return saved["value"],saved["runtime"]


def relabel_summary(result,branch):
    """Update descriptive metadata only, preserving canonical numerical results."""
    meta = {**result["meta"],"experiment_name":"36C_synthetic_meg_geometry","branch":branch,
            "C_family":"gaussian_isotropic" if branch=="gaussian_R0" else "synthetic_meg_geometry"}
    result["meta"] = meta
    for key in ("A","B","Q","latent","primary","convergence","C_geometry"):
        result[key].update(meta)
    for field in ("source_recovery","geometry"):
        for row in result[field]:
            row.update(meta)
    for method in result["evaluations"].values():
        for rows in method.values():
            for row in rows:
                row.update(meta)
    return result


def prepare_baselines(root,digest,sources,config):
    summaries,truth_hashes,R0 = [],[],None
    with Progress("Verify saved latent truths and reuse Gaussian results",len(sources)) as progress:
        for source in sources:
            n = source["true_network_id"]
            path = root/"artifacts"/f"gaussian_{n}.pkl"
            saved = checkpoint_load(path,digest)
            if saved is None:
                bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
                data = bundle["data"]
                expected = {"A":(5,20,20),"B":(3,20,1),"Q":(20,20),"u":(1000,1),"x":(1000,20),"R":(40,40)}
                if any(np.shape(data[key])!=shape for key,shape in expected.items()):
                    raise ValueError("Saved latent truth does not match unchanged 36C design")
                if not np.array_equal(data["R"],np.eye(40)*config["R_true_scalar"]):
                    raise ValueError("Historical R0 is not the specified exact isotropic covariance")
                fingerprints = {key:array_hash(data[key]) for key in ("A","B","Q","u","x","R")}
                with measured("reuse_Gaussian_no_fit",true_network_id=n) as timing:
                    result = relabel_summary(summarize_bundle(bundle,"gaussian_R0"),"gaussian_R0")
                    result["C_geometry"].update(geometry_summary(data["C"],data["R"])[0])
                result["runtime"] = [timing]
                saved = {"summary":result,"truth_hashes":fingerprints,"R0":data["R"].copy()}
                checkpoint_save(saved,path,digest)
                del bundle,data
            if R0 is not None and not np.array_equal(R0,saved["R0"]):
                raise ValueError("R0 must be identical for all six networks")
            R0 = saved["R0"]
            summaries.append(saved["summary"])
            truth_hashes.append({"true_network_id":n,"split":source["split"],**saved["truth_hashes"],
                                 "truth_reused_exactly":True,"new_latent_simulation":False})
            progress.update()
    atomic_csv(truth_hashes,root/"latent_truth_hashes.csv")
    return summaries,R0


def build_geometry(root,digest,config,R0,development_gaussian_gains):
    seeds = config["geometry_seeds"]
    runtime = []
    sensors,t = stage(root,digest,"sensor_geometry",lambda:sensor_geometry(config["M_y"],seeds["sensor"]))
    runtime.append(t)
    positions,normals = sensors
    sensor_rows = [{"sensor":k,"sensor_type":"synthetic_magnetometer_like",
        **dict(zip(("x","y","z"),p)),**dict(zip(("normal_x","normal_y","normal_z"),normals[k]))}
        for k,p in enumerate(positions)]
    atomic_csv(sensor_rows,root/"sensor_geometry.csv")
    source,t = stage(root,digest,"candidate_source_geometry",lambda:source_geometry(config["candidate_count"],
        seeds["source_positions"],seeds["depths"],seeds["orientations"],config["source_radius_range"]))
    runtime.append(t)
    xyz,q,radii,angles = source
    rows = [{"candidate_source":k,"hemisphere":"lh" if p[0]<0 else "rh","radius":radii[k],
        "depth_below_sensor_shell":1-radii[k],"tangential_angle":angles[k],
        **dict(zip(("x","y","z"),p)),**dict(zip(("qx","qy","qz"),q[k]))} for k,p in enumerate(xyz)]
    atomic_csv(rows,root/"candidate_source_geometry.csv")
    candidate,t = stage(root,digest,"candidate_forward_matrix",lambda:forward_kernel(positions,normals,xyz,q))
    runtime.append(t)
    audit,t = stage(root,digest,"candidate_observability",lambda:candidate_observability(candidate,R0))
    runtime.append(t)
    atomic_csv([{**row,"observability":audit["observability"][k],
        "log_observability":float(np.log(audit["observability"][k])) if audit["valid"][k] else None,
        "observability_percentile":audit["percentile"][k],"valid":audit["valid"][k],
        "bottom_20_percent_excluded":audit["excluded"][k]} for k,row in enumerate(rows)],root/"source_observability.csv")
    atomic_npy(root/"C_candidate_raw.npy",candidate)
    selected,t = stage(root,digest,"source_selection",lambda:select_sources(xyz,audit,config["M_x"],config["coherence_limits"]))
    runtime.append(t)
    indices,limit,attempts = selected
    raw,t = stage(root,digest,"selected_raw_C",lambda:candidate[:,indices].copy())
    runtime.append(t)
    scaling,t = stage(root,digest,"global_gain_and_final_C",lambda:scale_global(raw,R0,development_gaussian_gains))
    runtime.append(t)
    C,gamma,reference = scaling
    static,t = stage(root,digest,"static_geometry_gate",lambda:geometry_summary(C,R0))
    runtime.append(t)
    summary,obs,coherence = static
    passed,warning = static_gate(summary,audit["percentile"][indices],config["M_x"])
    summary = {**summary,"C_family":"synthetic_meg_geometry","gamma":gamma,"Gaussian_reference_gain":reference,
               "static_gate_passed":passed,"geometry_warning":warning,"selected_coherence_limit":limit}
    selected_rows = [{**rows[k],"latent_source":j,"observability":obs[j],
        "candidate_observability_percentile":audit["percentile"][k],
        "coherence_exposure":float(np.max(abs(coherence[j]-np.eye(len(obs))[j])))} for j,k in enumerate(indices)]
    hashes = {"sensor_positions":array_hash(positions),"sensor_normals":array_hash(normals),
        "source_candidate_positions":array_hash(xyz),"source_orientations":array_hash(q),
        "selected_source_indices":array_hash(indices),"C_candidate_raw":array_hash(candidate),
        "C_raw":array_hash(raw),"C_MEG":array_hash(C),"R0":array_hash(R0)}
    paths = {"C_candidate_raw":("C_candidate_raw.npy",candidate),"C_raw":("C_selected_raw.npy",raw),
             "C_MEG":("C_synthetic_meg.npy",C),"R0":("R0.npy",R0)}
    for key,(name,matrix) in paths.items():
        path = root/name
        if path.exists() and array_hash(np.load(path))!=hashes[key]:
            raise ValueError(f"A frozen numerical matrix changed: {name}")
        atomic_npy(path,matrix)
    atomic_json(seeds,root/"geometry_seeds.json")
    atomic_json({"indices":indices.tolist(),"attempts":attempts,"coherence_limit":limit},root/"selected_source_indices.json")
    atomic_json(hashes,root/"C_hashes.json")
    atomic_csv(selected_rows,root/"selected_source_geometry.csv")
    atomic_csv([{"source_i":i,"source_j":j,"coherence":coherence[i,j]} for i in range(len(obs)) for j in range(len(obs))],root/"leadfield_coherence.csv")
    return {"C":C,"raw":raw,"R0":R0,"obs":obs,"coherence":coherence,"summary":summary,
        "sensors":positions,"normals":normals,"candidates":xyz,"orientations":q,"radii":radii,
        "selected_indices":indices,"selected":selected_rows,"hashes":hashes,"runtime":runtime}


def historical_geometry(root,config,R0,baseline,geometry):
    rows = [{**r["meta"],**r["C_geometry"],"comparison_label":"historical_geometry_comparison_only"} for r in baseline]
    rows.append({**geometry["summary"],"comparison_label":"historical_geometry_comparison_only"})
    path = Path("experiments/experiment_34r_stage1_rectangular_C_breakpoint.py")
    if path.exists():
        from experiments.experiment_34r_stage1_rectangular_C_breakpoint import make_C
        C = make_C(40,20,"leadfield_like_correlated",config["historical_geometry_seed"])
        rows.append({**geometry_summary(C,R0)[0],"C_family":"leadfield_like_correlated",
            "seed":config["historical_geometry_seed"],"comparison_label":"historical_geometry_comparison_only",
            "generator_sha256":file_hash(path),"model_fitted":False})
        atomic_csv(rows,root/"historical_leadfield_geometry_comparison.csv")
    atomic_csv(rows,root/"C_static_geometry_summary.csv")
    return rows


def synthetic_fit_job(source,output,digest,cfg,geometry,branch="synthetic_meg_R0",R1=None):
    """Canonical 36A fit/UQ, copied from the previous 36C to preserve its record."""
    from experiments.experiment_36a_scalable_edge_uq import fit_model
    root,n = Path(output),source["true_network_id"]
    final = root/"artifacts"/f"{branch}_{n}.pkl"
    if checkpoint_load(final,digest) is not None:
        return str(final)
    folder = root/"checkpoints"/f"{branch}_{n}"
    original = checkpoint_load(source["artifact"],source["configuration_digest"])
    data = paired_observations(original["data"],geometry["C"],R1)
    meta = {**original["meta"],"experiment_name":"36C_synthetic_meg_geometry","C_family":"synthetic_meg_geometry","branch":branch}
    del original
    base = checkpoint_load(folder/"base.pkl",digest)
    if base is None:
        with measured("synthetic_meg_initial_fit",true_network_id=n,branch=branch) as timing:
            model = fit_model(cfg,data,n+500,max_iter=min(50,cfg["VB_MAX_ITER"]))
        base = {"model":model,"runtime":[timing],"original_limit":cfg["VB_MAX_ITER"],"continuation_used":False}
        checkpoint_save(base,folder/"base.pkl",digest)
    model = base["model"]
    limit,extension = cfg["VB_MAX_ITER"],cfg.get("continuation_limit")
    previous_seconds = sum(float(row["wall_seconds"]) for row in base["runtime"])
    rate = previous_seconds/max(model.n_iter_,1)
    with Progress(f"{branch} network {n}: VB iterations",extension or limit,
                  initial=model.n_iter_,seconds_per_unit=rate) as progress:
        while not model.converged_ and model.n_iter_<limit:
            previous = model.n_iter_
            with measured("synthetic_meg_fit_continuation",true_network_id=n,branch=branch,
                          starting_iteration=previous,iteration_cap=min(previous+50,limit)) as timing:
                continue_vb_ard_bq_fit(model,data["y"],data["u"],min(previous+50,limit))
            base["runtime"].append(timing)
            checkpoint_save(base,folder/"base.pkl",digest)
            progress.update(model.n_iter_-previous)
        if not model.converged_ and extension:
            if not base["continuation_used"]:
                base.update(continuation_used=True,continuation_reason=cfg["continuation_reason"],continuation_limit=extension)
                checkpoint_save(base,folder/"base.pkl",digest)
            while not model.converged_ and model.n_iter_<extension:
                previous = model.n_iter_
                with measured("single_budget_extension",true_network_id=n,branch=branch,
                              original_limit=limit,continuation_limit=extension) as timing:
                    continue_vb_ard_bq_fit(model,data["y"],data["u"],min(previous+50,extension))
                base["runtime"].append(timing)
                checkpoint_save(base,folder/"base.pkl",digest)
                progress.update(model.n_iter_-previous)
    convergence = {**meta,"converged":bool(model.converged_),"n_iter":model.n_iter_,"original_limit":limit,
        "continuation_limit":extension,"continuation_used":base["continuation_used"],"continuation_reason":cfg.get("continuation_reason"),
        **{f"residual_{key}":float(getattr(model,key+"_change_history_")[-1]) for key in ("A","B","Q","alpha")},
        **{f"raw_residual_{key}":float(getattr(model,key+"_absolute_change_history_")[-1]) for key in ("A","B","Q","alpha")},
        "residual_loglike":float(model.loglike_relative_change_history_[-1])}
    if not model.converged_:
        saved = {"meta":meta,"failed_fit":True,"convergence":convergence,"runtime":base["runtime"]}
    else:
        point = np.asarray(model.A_mean_matrices_).copy()
        uq = checkpoint_load(folder/"uq.pkl",digest)
        if uq is None:
            with measured("unchanged_36A_UQ",true_network_id=n,branch=branch) as timing:
                uq = local_uq(model,data,cfg,n,meta)
            uq["runtime"] = [timing]
            checkpoint_save(uq,folder/"uq.pkl",digest)
        if not np.array_equal(point,np.asarray(model.A_mean_matrices_)):
            raise AssertionError("Inference changed the production point estimator")
        saved = relabel_summary(summarize_bundle({"data":data,"model":model,"meta":meta,"methods":uq["methods"],
            "runtime":base["runtime"]+uq["runtime"]},branch),branch)
        saved["convergence"] = convergence
        saved["UQ_diagnostics"] = uq["diagnostics"]
    checkpoint_save(saved,final,digest)
    return str(final)


def true_smoother_job(source,root,digest,geometry,branch="synthetic_meg_R0",R1=None):
    n = source["true_network_id"]
    path = Path(root)/"checkpoints"/f"true_smoother_{branch}_{n}.pkl"
    saved = checkpoint_load(path,digest)
    if saved is None:
        bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
        data = bundle["data"] if branch=="gaussian_R0" else paired_observations(bundle["data"],geometry["C"],R1)
        with measured("true_parameter_smoother",true_network_id=n,branch=branch) as timing:
            smooth = smooth_at(data)
            metrics,per_source = latent_metrics(smooth["smoother"]["x_smooth"][:,:len(data["Q"])],data["x"])
        saved = {"true_network_id":n,"split":source["split"],"branch":branch,"metrics":metrics,
                 "per_source":per_source,"runtime":timing,"gate_passed":true_smoother_gate(metrics)}
        checkpoint_save(saved,path,digest)
    return saved


def run(config,prepare_only=False):
    original,manifest = source_manifest(config)
    config["source_artifacts"] = manifest
    config["base_estimator_configuration"] = original
    config["R_true_scalar"] = original["R_true_scalar"]
    config = prepare_continuation(config)
    root,digest = initialize_directory(config)
    if prepare_only:
        print(f"Continuation prepared; no fits started. Results directory: {root}",flush=True)
        return
    if (root/"_COMPLETED.json").exists():
        print(f"Synthetic 36C already complete: {root}",flush=True)
        return
    atomic_csv(manifest,root/"source_36ab_manifest.csv")
    sources = [r for r in manifest if r.get("source_experiment")=="36A"]
    baseline,R0 = prepare_baselines(root,digest,sources,config)
    from src.stats.synthetic_meg_reporting import report
    try:
        geometry = build_geometry(root,digest,config,R0,[r["C_geometry"]["gain"] for r in baseline if r["meta"]["split"]=="development"])
    except ValueError as exc:
        report(root,config,digest,baseline,None,[],[],[],[],[],"source_selection_or_frozen_geometry_failure",str(exc))
        verify_sources(manifest)
        return
    comparisons = historical_geometry(root,config,R0,baseline,geometry)
    if not geometry["summary"]["static_gate_passed"]:
        report(root,config,digest,baseline,geometry,[],[],[],[],comparisons,"static_geometry_gate_failed")
        verify_sources(manifest)
        return
    dynamic = []
    with Progress("Dynamic observability of reused networks",len(sources)) as progress:
        for source in sources:
            def calculate(source=source):
                bundle = checkpoint_load(source["artifact"],source["configuration_digest"])
                return [{"true_network_id":source["true_network_id"],"split":source["split"],"branch":branch,**row}
                    for branch,C in (("gaussian_R0",bundle["data"]["C"]),("synthetic_meg_R0",geometry["C"]))
                    for row in dynamic_observability(bundle["data"]["A"],C,R0)]
            rows,timing = stage(root,digest,f"dynamic_{source['true_network_id']}",calculate)
            geometry["runtime"].append(timing)
            dynamic.extend(rows)
            progress.update()
    atomic_csv(dynamic,root/"dynamic_observability_summary.csv")
    first = next(s for s in sources if s["true_network_id"]==360100)
    with Progress("True-parameter primary smoother gate",1) as progress:
        primary = true_smoother_job(first,root,digest,geometry)
        progress.update()
    truth = [primary,true_smoother_job(first,root,digest,geometry,"gaussian_R0")]
    atomic_csv([{k:v for k,v in row.items() if k not in ("per_source","runtime","metrics")} | row["metrics"]
                for row in truth],root/"true_smoother_qualification.csv")
    if not primary["gate_passed"]:
        report(root,config,digest,baseline,geometry,truth,[],dynamic,[],comparisons,"true_smoother_gate_failed")
        verify_sources(manifest)
        return
    fit_cfg = {**original,"continuation_limit":config.get("continuation_limit"),"continuation_reason":config.get("continuation_reason")}
    fitted = []
    for split in ("development","confirmation"):
        with Progress(f"Synthetic-MEG {split} fit/UQ networks",3,heartbeat=False) as progress:
            jobs = [(source,str(root),digest,fit_cfg,geometry) for source in sources if source["split"]==split]
            for path in _jobs(jobs,synthetic_fit_job,config["workers"],progress,root):
                fitted.append(checkpoint_load(path,digest))
        atomic_csv([r["convergence"] for r in fitted if r["meta"]["split"]==split],root/f"{split}_fit_summary.csv")
        if split=="development" and not development_gate(fitted,baseline):
            report(root,config,digest,baseline,geometry,truth,fitted,dynamic,[],comparisons,"development_usability_gate_failed")
            verify_sources(manifest)
            return
    # Other true-smoother comparisons are descriptive, never selection criteria.
    with Progress("Paired true-smoother diagnostics",10) as progress:
        for source in sources:
            if source["true_network_id"]==360100:
                continue
            for branch in ("gaussian_R0","synthetic_meg_R0"):
                truth.append(true_smoother_job(source,root,digest,geometry,branch))
                progress.update()
    confirmation = [r for r in fitted if r["meta"]["split"]=="confirmation" and not r.get("failed_fit")]
    pilots = []
    # Secondary work is gated on usable completion of all three primary fits.
    if len(confirmation)==3 and all(r["primary"]["M2_finite"] and r["primary"]["M2_usable_fraction"]==1 for r in confirmation):
        noise,t = stage(root,digest,"R1_synthetic_noise",lambda:correlated_sensor_noise(geometry["sensors"],original["R_true_scalar"],config["R1_rho"]))
        R1,noise_meta = noise
        geometry["R1_runtime"] = [t]
        path = root/"R1_synthetic_noise.npy"
        if path.exists() and array_hash(np.load(path))!=array_hash(R1):
            raise ValueError("Frozen R1 changed")
        atomic_npy(path,R1)
        atomic_json({"R1":array_hash(R1),"C_MEG":geometry["hashes"]["C_MEG"]},root/"R1_hash.json")
        noise_geometry,_,_ = geometry_summary(geometry["C"],R1)
        atomic_csv([{**noise_meta,**{"whitened_C_"+k:v for k,v in noise_geometry.items()}}],root/"R1_geometry_summary.csv")
        with Progress("Secondary synthetic R1 pilot; two networks only",2,heartbeat=False) as progress:
            jobs = [(s,str(root),digest,fit_cfg,geometry,"synthetic_meg_R1",R1) for s in sources if s["true_network_id"] in config["R1_network_ids"]]
            for path in _jobs(jobs,synthetic_fit_job,config["workers"],progress,root):
                pilots.append(checkpoint_load(path,digest))
        for source in [s for s in sources if s["true_network_id"] in config["R1_network_ids"]]:
            truth.append(true_smoother_job(source,root,digest,geometry,"synthetic_meg_R1",R1))
    report(root,config,digest,baseline,geometry,truth,fitted,dynamic,pilots,comparisons,None)
    verify_sources(manifest)
    atomic_json({"experiment":"36C_synthetic_meg_geometry","status":"completed","configuration_digest":digest,
        "source_36ab_artifacts_unchanged":True,"Gaussian_refits":0,"new_latent_networks":0,
        "downloads":0,"n_primary_fit_attempts":6},root/"_COMPLETED.json")
    print(f"Synthetic 36C complete: {root}",flush=True)

"""Scale-only synthetic geometry and the unchanged 37G network/simulation laws."""
import numpy as np
from src.ssm.synthetic_meg_geometry import sensor_geometry,source_geometry,forward_kernel,candidate_observability,select_sources,geometry_summary
from src.ssm.meg_observation_geometry import whiten
from src.ssm.gp_ard_simulation import generalized_network
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.varx.varx_generator import generate_colored_input
from src.stats.scale84_support import GEOMETRY,unit,atomic_json,atomic_csv,file_hash


def geometry(config):
    cfg=config["geometry"]
    sensors,normals=sensor_geometry(cfg["n_sensors"],cfg["sensor_seed"])
    xyz,orientations,radii,phase=source_geometry(cfg["n_candidate_sources"],cfg["position_seed"],cfg["depth_seed"],cfg["orientation_seed"],tuple(cfg["source_radii"]))
    raw=forward_kernel(sensors,normals,xyz,orientations)
    R=.6*np.eye(cfg["n_sensors"])
    audit=candidate_observability(raw,R)
    base={"sensors":sensors,"normals":normals,"source_positions":xyz,"source_orientations":orientations,"radii":radii,"orientation_phase":phase,
        "candidate_forward":raw,"candidate_observability":audit,"candidate_pool_regenerated":False}
    try:
        chosen,limit,attempts=select_sources(xyz,audit,count=cfg["n_selected_sources"],thresholds=tuple(cfg["coherence_thresholds"]))
    except ValueError as error:
        return {**base,"qualified":False,"C":None,"summary":{"qualified":False,
            "reason":"Cannot select the requested source count under the declared coherence limits",
            "inherited_selection_detail":str(error),"declared_coherence_limits":str(cfg["coherence_thresholds"]),
            "candidate_count":len(xyz),"requested_source_count":cfg["n_selected_sources"],
            "coherence_selection_failed":True,"candidate_pool_regenerated":False}}
    reference=np.load(GEOMETRY,allow_pickle=False)
    reference_gain=float(np.median(np.linalg.norm(whiten(reference,.6*np.eye(len(reference))),axis=0)))
    unscaled=raw[:,chosen]
    new_gain=float(np.median(np.linalg.norm(whiten(unscaled,R),axis=0)))
    gamma=reference_gain/new_gain
    C=gamma*unscaled
    summary,obs,coherence=geometry_summary(C,R)
    pair=np.abs(coherence[np.triu_indices(len(chosen),1)])
    relaxed=limit>.85
    allowed=limit if cfg["relaxed_final_coherence_allowed"] else .85
    checks={"source_selection":True,"rank":summary["rank"]==84,"condition_number":summary["condition_number"]<=25,
        "entropy_effective_rank":summary["entropy_effective_rank"]>=34,"stable_rank":summary["stable_rank"]>=12,
        "coherence":summary["max_abs_coherence"]<=allowed}
    summary.update(qualified=bool(all(checks.values())),coherence_limit=limit,coherence_relaxed=relaxed,
        median_abs_column_coherence=float(np.median(pair)),q90_abs_column_coherence=float(np.quantile(pair,.90)),
        historical_median_whitened_gain=reference_gain,unscaled_new_median_whitened_gain=new_gain,global_gamma=gamma,
        scaled_new_median_whitened_gain=float(np.median(np.linalg.norm(whiten(C,R),axis=0))),columnwise_normalization=False)
    return {**base,"C":C,"R":R,"selected_sources":chosen,"selection_attempts":attempts,"checks":checks,"summary":summary,"qualified":summary["qualified"],
        "source_observability":obs,"coherence":coherence}


def network(config,seed,monitor):
    with monitor.stage("NETWORK_GENERATION",network=seed):
        A,mask,diagnostics=generalized_network(config["M_x"],seed,5,config["inherited"]["lag_extension"])
        rng=np.random.default_rng(seed+19)
        B=np.array([rng.normal(0,scale,(config["M_x"],1)) for scale in config["inherited"]["B_scales"]])
        degrees=mask.sum(axis=1)
        diagnostics.update(network=seed,active_offdiagonal_edges=int(mask.sum()),mean_active_in_degree=float(degrees.mean()),
            median_active_in_degree=float(np.median(degrees)),max_active_in_degree=int(degrees.max()),
            stability_rescalings=int(diagnostics["stability_scale"]!=1.),link_density=.05,B_seed=seed+19)
    return {"A":A,"mask":mask,"B":B,"Q":.5*np.eye(config["M_x"]),"audit":diagnostics}


def trajectory(config,seed,net,geometry_value,monitor):
    with monitor.stage("DATA_SIMULATION",network=seed):
        inherited=config["inherited"]
        u=generate_colored_input(config["T"]+inherited["burn_in"],inherited["input_AR_coefficient"],inherited["input_noise_std"],random_seed=seed+200)
        simulated=generate_ssm_varx_p_data(net["A"],net["B"],u,net["Q"],.6*np.eye(config["M_y"]),C=geometry_value["C"],
            burn_in=inherited["burn_in"],random_seed=seed+300)
    return {"x":simulated["x"],"u":simulated["u"],"input_seed":seed+200,"process_seed":seed+300}


def observation(config,seed,rep,net,latent,geometry_value,monitor):
    with monitor.stage("DATA_SIMULATION",network=seed,replicate=rep,dataset_id=f"{seed}-r{rep}"):
        noise_seed=config["observation_seeds"][str(seed)][rep]
        R=.6*np.eye(config["M_y"])
        noise=np.random.default_rng(noise_seed).multivariate_normal(np.zeros(config["M_y"]),R,config["T"])
        y=latent["x"]@geometry_value["C"].T+noise
    return {"data":{"A":net["A"],"mask":net["mask"],"B":net["B"],"Q":net["Q"],"R":R,"C":geometry_value["C"],
        "x":latent["x"],"u":latent["u"],"y":y},"audit":{"network":seed,"replicate":rep,"observation_seed":noise_seed,"trials":1,"T":config["T"]}}

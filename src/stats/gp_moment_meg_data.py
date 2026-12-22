"""Exact 37A trajectories, frozen observation replicates and 36C geometry."""
import json
import numpy as np
from src.stats.gp_moment_meg_support import OLD, PREVIOUS, GEOMETRY, file_hash
from src.utils.gp_nonvar_io import checkpoint_load
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.gp_ard_simulation import generalized_network
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.varx.varx_generator import generate_colored_input
from src.ssm.synthetic_meg_geometry import sensor_geometry, source_geometry, forward_kernel, candidate_observability, select_sources, geometry_summary
from src.ssm.gp_group_ard import oracle_statistics


def c1_data(network, observation_seed):
    cfg = json.loads((OLD/"experiment_config.json").read_text())
    path = OLD/"artifacts"/f"truth_{network}.pkl"
    expected = json.loads((PREVIOUS/"historical_inventory.json").read_text())["all_37A_result_SHA256"].get(path.as_posix())
    if expected is None or file_hash(path) != expected:
        raise ValueError(f"37A_TRUTH_LINEAGE_MISSING: {path}")
    saved = checkpoint_load(path, configuration_digest(cfg))
    data = saved["value"][0]
    C = np.load(GEOMETRY, allow_pickle=False)
    if C.shape != (40, 20) or np.linalg.matrix_rank(C) != 20:
        raise ValueError("Qualified 36C geometry dimensions/rank mismatch")
    noise = np.random.default_rng(observation_seed).multivariate_normal(np.zeros(40), data["R"], len(data["x"]))
    return {**data, "C": C, "y": data["x"]@C.T+noise}, {"truth_source": str(path), "truth_SHA256": expected,
        "latent_trajectory_regenerated": False, "observation_seed": observation_seed, "geometry_SHA256": file_hash(GEOMETRY)}


def geometry_candidate(seed):
    sensors, normals = sensor_geometry(100, seed)
    xyz, orientations, radii, phase = source_geometry(320, seed+1, seed+2, seed+3)
    raw = forward_kernel(sensors, normals, xyz, orientations)
    R = .6*np.eye(100)
    audit = candidate_observability(raw, R)
    selected, threshold, attempts = select_sources(xyz, audit, count=80, thresholds=(.85,))
    gain = 1/np.median(np.linalg.norm(raw[:, selected], axis=0))
    C = gain*raw[:, selected]
    summary, obs, coherence = geometry_summary(C, R)
    gates = {"rank": summary["rank"] == 80, "condition_number": summary["condition_number"] <= 25,
        "entropy_effective_rank": summary["entropy_effective_rank"] >= 32, "stable_rank": summary["stable_rank"] >= 12,
        "max_abs_coherence": summary["max_abs_coherence"] <= .85}
    return {"seed": seed, "C": C, "R": R, "sensors": sensors, "normals": normals, "positions": xyz,
        "orientations": orientations, "radii": radii, "orientation_phase": phase, "selected": selected,
        "observability": obs, "coherence": coherence, "attempts": attempts,
        "summary": {"seed": seed, **summary, "global_gain": gain, "individual_column_normalization": False,
                    "selection_coherence_limit": threshold, "passed": bool(all(gates.values()))}, "gates": gates}


def c2_data(network, geometry, config):
    cfg = config["inherited"]
    A, mask, audit = generalized_network(80, network, 5, cfg["lag_extension"])
    rng = np.random.default_rng(network+19)
    B = np.array([rng.normal(0, scale, (80, 1)) for scale in cfg["B_scales"]])
    Q, R = .5*np.eye(80), geometry["R"]
    u = generate_colored_input(config["T"]+cfg["burn_in"], cfg["input_AR_coefficient"], cfg["input_noise_std"], random_seed=network+200)
    simulated = generate_ssm_varx_p_data(A, B, u, Q, R, C=geometry["C"], burn_in=cfg["burn_in"], random_seed=network+300)
    noise_seed = config["C2_noise"][str(network)]
    noise = np.random.default_rng(noise_seed).multivariate_normal(np.zeros(100), R, len(simulated["x"]))
    data = {"A": A, "B": B, "Q": Q, "R": R, "C": geometry["C"], "mask": mask,
        "u": simulated["u"], "x": simulated["x"], "y": simulated["x"]@geometry["C"].T+noise}
    return data, {**audit, "truth_seed": network, "B_seed": network+19, "input_seed": network+200,
                  "process_seed": network+300, "observation_seed": noise_seed, "active_edges": int(mask.sum()),
                  "directed_offdiag_density": float(mask.sum()/(80*79))}


def screen_sources(data, count=24):
    """Frozen ridge proxy and score; truth is read only to audit final recall."""
    C, R = data["C"], data["R"]
    rinvC = np.linalg.solve(R, C)
    H = C.T@rinvC
    regularizer = 1e-3*np.trace(H)/len(H)
    proxy = data["y"]@np.linalg.solve(H+regularizer*np.eye(len(H)), rinvC.T).T
    stats = oracle_statistics(proxy, data["u"], data["B"], 5)
    m = len(H)
    if not 1 <= count < m:
        raise ValueError("Screened off-diagonal count must be between one and M-1")
    scores = np.zeros((m, m))
    selected = np.zeros((m, m), bool)
    sources = []
    for target in range(m):
        for source in range(m):
            idx = np.arange(5)*m+source
            scores[target, source] = np.linalg.norm(stats["S_zx"][idx, target])/np.sqrt(np.trace(stats["S_zz"][np.ix_(idx, idx)])+1e-12)
        order = sorted((s for s in range(m) if s != target), key=lambda s: (-scores[target, s], s))[:count]
        sources.append([target, *order])
        selected[target, sources[-1]] = True
    active = data["mask"]
    return {"sources": np.asarray(sources), "retained": selected, "scores": scores, "lambda_screen": float(regularizer),
        "active_retained": int(np.sum(selected&active)), "active_total": int(active.sum()),
        "active_recall": float(np.sum(selected&active)/active.sum()), "truth_used_in_screen": False,
        "offdiag_per_row": count, "maximum_row_dimension": 5*(count+1)}

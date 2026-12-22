"""37B immutable historical inputs and prospectively seeded scaling geometry."""
import json
import numpy as np
from src.ssm.synthetic_meg_geometry import sensor_geometry, source_geometry, forward_kernel, candidate_observability, select_sources, geometry_summary
from src.ssm.gp_ard_simulation import generalized_network
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.varx.varx_generator import generate_colored_input
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_nonvar_oracle import seed_for
from src.stats.gp_nonvar_support import ROOT, OLD, old_configuration, oracle_data, historical_37A_hashes, file_hash, checkpoint_load, checkpoint_save


def save_dataset(data, name, digest):
    path = ROOT/"artifacts"/(name+".pkl")
    old = checkpoint_load(path, digest)
    if old is None:
        checkpoint_save({"data": data}, path, digest)
    return path


def historical_point_fit(network, data):
    path = OLD/"artifacts"/f"B_{network}_GP-MOMENT.pkl"
    if not path.exists():
        return None
    expected = historical_37A_hashes().get(path.as_posix())
    if expected is None or file_hash(path) != expected:
        raise ValueError("Historical GP-MOMENT baseline is not an unchanged registered input")
    cfg = json.loads((OLD/"stage_B_latent_uncertainty/stage_B_config.json").read_text())
    unit = checkpoint_load(path, configuration_digest(cfg))
    model = unit["value"]
    for actual, wanted in ((model.C, data["C"]), (model.Q, data["Q"]), (model.R, data["R"]), (model.B_matrices, data["B"])):
        if not np.array_equal(np.asarray(actual), wanted):
            raise ValueError("Historical point baseline does not match the controlled dataset")
    return {"value": {"mean": model._beta_means_, "covariance": model.A_row_covariances_, "passed": model.converged_,
        "diagnostics": {"convergence_passed": model.converged_, "posterior_role": "historical point baseline only"},
        "wall_seconds": model.fit_wall_seconds_, "CPU_seconds": model.fit_CPU_seconds_},
        "wall_seconds": unit["wall_seconds"], "CPU_seconds": unit["CPU_seconds"],
        "process_lifetime_peak_RAM_bytes": unit["peak_RAM_bytes"], "RAM_scope": unit["RAM_scope"], "reused_37A": True}


def meg20_data(network):
    data = oracle_data(network)
    path = "results/experiment_36c_synthetic_meg_geometry/continuation_1200/C_synthetic_meg.npy"
    expected = old_configuration()["historical_input_hashes"][path]
    if file_hash(path) != expected:
        raise ValueError("Qualified 36C lead field changed")
    C = np.load(path, allow_pickle=False)
    if C.shape != (40, 20) or np.linalg.matrix_rank(C) != 20:
        raise ValueError("Qualified 36C lead field failed its fixed dimensional/rank requirements")
    noise_seed = seed_for("3B_observation", network, "NOISE", "MEG")
    rng = np.random.default_rng(noise_seed)
    y = data["x"]@C.T+rng.multivariate_normal(np.zeros(40), data["R"], len(data["x"]))
    return {**data, "C": C, "y": y}, {"observation_noise_seed": noise_seed, "C_source": path, "C_SHA256": expected}


def meg80_geometry(config):
    seeds = config["stage_3"]["geometry_seeds"]
    sensors, normals = sensor_geometry(100, seeds[0])
    positions, orientations, radii, phase = source_geometry(320, *seeds[1:])
    raw = forward_kernel(sensors, normals, positions, orientations)
    R = .6*np.eye(100)
    audit = candidate_observability(raw, R)
    selected, threshold, attempts = select_sources(positions, audit, count=80)
    gain = 1/np.median(np.linalg.norm(raw[:, selected], axis=0))
    C = gain*raw[:, selected]
    summary, obs, coherence = geometry_summary(C, R)
    return {"C": C, "R": R, "selected": selected, "sensors": sensors, "normals": normals,
        "candidate_positions": positions, "candidate_orientations": orientations,
        "candidate_radii": radii, "candidate_orientation_phase": phase,
        "observability": obs, "coherence": coherence, "selection_attempts": attempts,
        "summary": {**summary, "sensors": 100, "candidate_sources": 320, "selected_sources": 80,
                    "global_gain": gain, "coherence_limit_used": threshold, "individual_column_normalization": False}}


def large_dataset(network, geometry):
    cfg = old_configuration()
    A, mask, diagnostics = generalized_network(80, network, 5, cfg["lag_extension"])
    rng_B = np.random.default_rng(network+19)
    B = np.array([rng_B.normal(0, scale, (80, 1)) for scale in cfg["B_scales"]])
    Q = .5*np.eye(80)
    # These new streams are namespaced independently of the registered geometry
    # seeds; the old network+200 input rule would overlap geometry seed 374301.
    input_seed = seed_for("3C_data", network, "INPUT", "shared")
    noise_seed = seed_for("3C_data", network, "NOISE", "shared")
    u = generate_colored_input(1300, .95, 1., random_seed=input_seed)
    generated = generate_ssm_varx_p_data(A, B, u, Q, geometry["R"], C=geometry["C"], burn_in=300,
                                        random_seed=noise_seed, return_augmented=True)
    data = {"A": A, "mask": mask, "B": B, "Q": Q, "C": geometry["C"], "R": geometry["R"],
            **{key: generated[key] for key in ("x", "y", "u")}}
    return data, {**diagnostics, "truth_seed": network, "B_seed": network+19, "extra_lag_seed": network+37,
                  "input_seed": input_seed, "process_observation_seed": noise_seed}

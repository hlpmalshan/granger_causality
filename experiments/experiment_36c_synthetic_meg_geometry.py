"""36C: entirely synthetic MEG-geometry qualification; no external downloads.

Supersedes the asset-based 36C proposal. Historical 36A/B and asset-discovery
outputs are preserved. Run as a module from the repository root.
"""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS",
             "EXPERIMENT_36A_INNER_THREADS","EXPERIMENT_34R_INNER_THREADS"):
    os.environ[_key] = "1"
os.environ["EXPERIMENT_36C_ALLOW_MNE_DOWNLOAD"] = "0"

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from experiments.experiment_36c_meg_leadfield_qualification import memory_worker_limit
from src.ssm.meg_leadfield_assets import file_hash
from src.stats.synthetic_meg_qualification import run


def configuration(args):
    source = Path("results/experiment_36a_scalable_edge_uq/experiment_config.json")
    original = json.loads(source.read_text())
    if args.continuation_limit and (args.continuation_limit<=original["VB_MAX_ITER"] or not args.continuation_reason):
        raise ValueError("A single continuation needs a larger total limit and an explicit reason")
    paths = [Path(__file__),Path("src/ssm/synthetic_meg_geometry.py"),
        Path("src/stats/synthetic_meg_qualification.py"),Path("src/stats/synthetic_meg_reporting.py"),
        Path("src/ssm/meg_observation_geometry.py"),Path("src/ssm/meg_leadfield_assets.py"),
        Path("src/stats/meg_leadfield_qualification.py"),Path("src/stats/meg_leadfield_reporting.py"),
        Path("experiments/experiment_36c_meg_leadfield_qualification.py"),
        Path("src/ssm/vb_ard_bq_continuation.py"),Path("experiments/experiment_34r_stage1_rectangular_C_breakpoint.py"),
        Path("src/utils/experiment_live_progress.py"),Path("src/utils/synthetic_meg_continuation.py")]
    requested = int(os.environ.get("EXPERIMENT_36C_WORKERS","3"))
    if requested<1:
        raise ValueError("EXPERIMENT_36C_WORKERS must be positive")
    return {"experiment":"36C_synthetic_meg_geometry","C_family":"synthetic_meg_geometry",
        "results_directory":"results/experiment_36c_synthetic_meg_geometry",
        "source_36a":"results/experiment_36a_scalable_edge_uq",
        "source_36b":"results/experiment_36b_joint_edge_covariance_diagnosis",
        "source_hashes":{str(p):file_hash(p) for p in paths},
        "M_x":20,"M_y":40,"T":1000,"p":5,"nb":3,"candidate_count":80,
        "development_network_ids":[360100,360101,360102],"confirmation_network_ids":[360106,360107,360108],
        "geometry_seed":360300,"geometry_seeds":{"sensor":360301,"source_positions":360302,
            "depths":360303,"orientations":360304},
        "sensor_radius":1.,"source_radius_range":[.55,.75],"sensor_smoothing":False,
        "kernel":"n dot (q cross (s-r)) / norm(s-r)^3; synthetic physics-inspired, not Sarvas/BEM",
        "observability_excluded_fraction":.2,"coherence_limits":[.95,.98],
        "source_selection":"spatial greedy; hemisphere quotas preferred where feasible; no recovery or truth inputs",
        "column_normalization":False,"gain_matching":"median of three development Gaussian gains",
        "static_fail_min_effective_rank":7.,"static_target_effective_rank":10.,"static_fail_max_condition":1e4,
        "true_smoother_limits":{"global_correlation":.85,"median_source_correlation":.8,"q10_source_correlation":.5},
        "confirmation_recovery_limits":{"latent_correlation":.75,"relative_recovery_error":2.},
        "confirmation_limits_authorized_by_user":True,
        "materiality":{"relative_error_change":.25,"absolute_rate_or_correlation_change":.10,
                       "authorized_by_user":True,"interpretation":"descriptive, not a significance test"},
        "HAC_bandwidth":10,"N_FFBS_SAMPLES":original["N_FFBS_SAMPLES"],
        "fit_iteration_budget":original["VB_MAX_ITER"],"fit_checkpoint_iterations":50,
        "continuation_limit":args.continuation_limit,"continuation_reason":args.continuation_reason,
        "noise_pairing":"reuse exact saved sensor-noise realization; R1 uses same standardized noise",
        "R1_rho":.25,"R1_length_factor":1.5,"R1_network_ids":[360100,360101],
        "historical_geometry_seed":5880000,"network_bootstrap_resamples":5000,
        "downloads_allowed":False,"new_latent_networks_allowed":False,"Gaussian_refits_allowed":False,
        "covariance_repairs_allowed":False,"LRVB_allowed":False,"parametric_bootstrap_allowed":False,
        "scaleup_allowed":False,"workers":memory_worker_limit(requested),
        "python_version":sys.version.split()[0],"numpy_version":np.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuation-limit",type=int,help="Explicit single total iteration extension, not enabled by default")
    parser.add_argument("--continuation-reason")
    parser.add_argument("--prepare-continuation-only",action="store_true",help="Validate/import saved work without running any fits")
    args = parser.parse_args()
    config = configuration(args)
    print(f"36C synthetic geometry; CPU workers={config['workers']}; downloads prohibited",flush=True)
    run(config,prepare_only=args.prepare_continuation_only)


if __name__ == "__main__":
    main()

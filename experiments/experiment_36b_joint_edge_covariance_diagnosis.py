"""36B: diagnosis/repair of cross-lag edge covariance; read-only 36A reuse.

No new networks or base fits. Exact reproduction gates all diagnostics. Progress
includes elapsed time and ETA; expensive curvature/LRVB audits are conditional.
"""
import os
for _name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
from pathlib import Path
import sys

from src.stats.joint_edge_diagnosis_workflow import run,sha256

OUTPUT = Path("results/experiment_36b_joint_edge_covariance_diagnosis")
SOURCE = Path("results/experiment_36a_scalable_edge_uq")


def configuration(pilot_shrinkage="oas"):
    files = [Path(__file__),Path("src/stats/joint_edge_geometry.py"),
        Path("src/stats/joint_edge_curvature.py"),Path("src/stats/joint_edge_diagnosis_workflow.py"),
        Path("src/stats/joint_edge_diagnosis_reporting.py"),Path("src/stats/edge_orthogonal_uq.py"),
        Path("src/stats/edge_uq_reporting.py"),Path("src/stats/edge_uq_validation.py"),
        Path("src/ssm/kalman_varx_p.py"),Path("src/stats/lrvb_stageB_smoother_feedback.py"),
        Path("src/utils/research_progress.py"),Path("src/utils/edge_uq_experiment_support.py")]
    source_names = ["experiment_config.json","revised_experiment_plan.json","_REVISED_COMPLETED.json",
        "network_iteration_budget_extensions.json","local_uq_screening_summary.csv",
        "revised_group_calibration.csv","revised_edge_detection.csv"]
    return {"experiment":"36B_joint_edge_covariance_diagnosis","results_directory":str(OUTPUT),
        "source_directory":str(SOURCE),"source_hashes":{str(p):sha256(p) for p in files},
        "source_summary_hashes":{name:sha256(SOURCE/name) for name in source_names},
        "pilot_source_hashes":{str(p):sha256(p) for p in sorted((SOURCE/"artifacts/bootstrap/network_360100").glob("replicate_*.pkl"))},
        "development_network_ids":list(range(360100,360106)),"confirmation_network_ids":list(range(360106,360112)),
        "M_x":20,"M_y":40,"T":1000,"p":5,"nb":3,"HAC_bandwidth":10,
        "rho_grid":[0.,.25,.50,.75,1.],"epsilon_grid":[0.,.01,.025,.05,.10],
        "rho_and_epsilon_tuned_separately":True,"diagnostic_loss_weights":[1.,1.,1.,1.,1.],
        "selection":"eligible lower correction; upgrade only if paired network loss CI excludes zero",
        "correction_selection_max_FPR":.10,"maximum_interval_width_ratio":2.,
        "network_bootstrap_resamples":5000,"prior_stationarity_median_tolerance":.05,
        "prior_stationarity_q90_tolerance":.10,"bread_relative_error_tolerance":.25,
        "bread_adjacent_epsilon_tolerance":1e-3,"bread_epsilon_grid":[3e-4,1e-4,3e-5],
        "bread_panel_networks":2,"bread_groups_per_network":{"strong_active":2,"zero":2},
        "innovations_audit":"conditional CPU float64 per-time log-likelihood central differences; raw fixed-nuisance group",
        "innovations_total_gradient_tolerance":1e-6,"pilot_shrinkage":pilot_shrinkage,
        "pilot_shrinkage_reference":"Chen et al. finite-p OAS Eq.23; alpha uses B, covariance rescaled to ddof=1",
        "mechanism_material_coverage_gain":.10,"mechanism_material_D2_error_reduction":.25,
        "max_LRVB_directions":40,"LRVB_epsilon":1e-4,"LRVB_max_iter":30,"LRVB_rescue_max_iter":50,
        "LRVB_default_enabled":False,"new_network_generation_allowed":False,"new_base_fits_allowed":False,
        "new_parametric_bootstrap_allowed":False,"scaleup_allowed":False,
        "workers":max(1,int(os.environ.get("EXPERIMENT_36B_WORKERS",min(2,os.cpu_count() or 1)))),
        "python_version":sys.version.split()[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-shrinkage",choices=("oas","diag25"),default="oas")
    args = parser.parse_args()
    run(configuration(args.pilot_shrinkage))


if __name__ == "__main__":
    main()

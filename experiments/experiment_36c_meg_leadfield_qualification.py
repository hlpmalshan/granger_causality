"""36C: gated MEG lead-field bridge; no Gaussian refits or covariance repairs.

Run from the repository root with python -m experiments.experiment_36c_meg_leadfield_qualification.
An unavailable asset produces an explicit stop report, not a completion marker.
"""
import os
for _key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["EXPERIMENT_36A_INNER_THREADS"] = "1"

import argparse
import ctypes
import importlib.metadata
from pathlib import Path
import json
import shutil
import sys

from src.ssm.meg_leadfield_assets import default_search_roots,file_hash
from src.stats.meg_leadfield_qualification import run
from src.utils.edge_uq_experiment_support import configuration_digest,atomic_json

OUTPUT = Path("results/experiment_36c_meg_leadfield_qualification")


def memory_worker_limit(requested):
    if os.name != "nt":
        return max(1,min(requested,os.cpu_count() or 1))
    class Memory(ctypes.Structure):
        _fields_ = [("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(key,ctypes.c_ulonglong) for key in
            ("total_physical","available_physical","total_page","available_page","total_virtual","available_virtual","extended")]
    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        return 1
    # Conservative estimate: one large source bundle, fit/smoother and FFBS per worker.
    maximum = max(1,int((memory.available_physical-1.5*1024**3)/(2.2*1024**3)))
    return max(1,min(requested,maximum,os.cpu_count() or 1))


def configuration(args):
    original = json.loads(Path("results/experiment_36a_scalable_edge_uq/experiment_config.json").read_text())
    files = [Path(__file__),Path("src/ssm/meg_leadfield_assets.py"),Path("src/ssm/meg_observation_geometry.py"),
        Path("src/stats/meg_leadfield_qualification.py"),Path("src/stats/meg_leadfield_reporting.py"),
        Path("src/ssm/vb_ard_bq_continuation.py"),Path("experiments/experiment_36a_scalable_edge_uq.py")]
    requested = int(os.environ.get("EXPERIMENT_36C_WORKERS","3"))
    if requested < 1:
        raise ValueError("EXPERIMENT_36C_WORKERS must be positive")
    if args.continuation_limit is not None and (args.continuation_limit <= original["VB_MAX_ITER"] or not args.continuation_reason):
        raise ValueError("A single continuation needs a larger absolute limit and a documented reason")
    try:
        mne_version = importlib.metadata.version("mne")
    except importlib.metadata.PackageNotFoundError:
        mne_version = None
    return {"experiment":"36C_meg_leadfield_qualification","results_directory":str(OUTPUT),
        "source_36a":"results/experiment_36a_scalable_edge_uq",
        "source_36b":"results/experiment_36b_joint_edge_covariance_diagnosis",
        "source_hashes":{str(p):file_hash(p) for p in files},
        "M_x":20,"M_y":40,"p":5,"T":1000,"nb":3,"R_true_scalar":original["R_true_scalar"],
        "development_network_ids":[360100,360101,360102],"confirmation_network_ids":[360106,360107,360108],
        "asset_search_roots":default_search_roots(Path.cwd())+[str(Path(p).absolute()) for p in args.search_root],
        "forward_path":str(Path(args.forward).absolute()) if args.forward else None,
        "provenance_path":str(Path(args.provenance).absolute()) if args.provenance else None,
        "spherical_recipe":str(Path(args.spherical_recipe).absolute()) if args.spherical_recipe else None,
        "allow_mne_download":os.environ.get("EXPERIMENT_36C_ALLOW_MNE_DOWNLOAD","0")=="1",
        "patches_per_hemisphere":30,"patch_selection":"fixed hemisphere quotas; spatial farthest; coherence .98 then .99",
        "observability_excluded_fraction":.20,"column_normalization":False,"gain_matching":"development Gaussian median",
        "primary_observation_noise":"reuse saved Gaussian noise realization; same exact R0; no additional RNG",
        "R1_observation_noise":"same saved standardized sensor-noise realization transformed by R1 Cholesky",
        "dynamic_horizons":[5,10,20],"HAC_bandwidth":10,"FFBS_samples":original["N_FFBS_SAMPLES"],
        "fit_iteration_budget":original["VB_MAX_ITER"],"fit_checkpoint_iterations":50,
        "continuation_limit":args.continuation_limit,"continuation_reason":args.continuation_reason,
        "confirmation_recovery_limits":{"latent_correlation":.75,"relative_recovery_error":2.}
            if args.confirmation_limits == "development" else None,
        "confirmation_limits_authorization":args.confirmation_limits,
        "materiality_cutoffs":None,"no_covariance_repairs":True,"no_LRVB":True,"no_bootstrap_refits":True,
        "requested_workers":requested,"workers":memory_worker_limit(requested),
        "python_version":sys.version.split()[0],"mne_version":mne_version}


def prepare_preflight_revision(config):
    """Allow documented asset provisioning after an asset-unavailable stop only.

    Once geometry is frozen, ordinary strict configuration validation applies.
    Every superseded preflight report/config/checkpoint is preserved as history.
    """
    root = Path(config["results_directory"])
    path = root/"experiment_config.json"
    if not path.exists() or (root/"checkpoints/frozen_geometry.pkl").exists():
        return
    old = json.loads(path.read_text())
    if "preflight_revision" in old:
        config["preflight_revision"] = old["preflight_revision"]
    # Source hashes and manifest are checked again by run(), not weakened here.
    compare = dict(config)
    for key in ("source_artifacts","base_estimator_configuration"):
        if key in old:
            compare[key] = old[key]
    if configuration_digest(old) == configuration_digest(compare):
        return
    allowed = {"asset_search_roots","forward_path","provenance_path","spherical_recipe","allow_mne_download","mne_version",
               "confirmation_recovery_limits","confirmation_limits_authorization","requested_workers"}
    changed = {k for k in set(old)|set(compare) if k not in ("workers",) and old.get(k)!=compare.get(k)}
    if not changed.issubset(allowed) or not (root/"_STOPPED.json").exists():
        return  # initialize_directory reports the protected mismatch.
    archive = root/"preflight_history"/configuration_digest(old)
    archive.mkdir(parents=True,exist_ok=True)
    for name in ("experiment_config.json","leadfield_asset_manifest.csv","leadfield_asset_decision.json",
                 "decision_summary.csv","asset_discovery_report.md","runtime_summary.csv","_STOPPED.json"):
        source = root/name
        if source.exists():
            shutil.copy2(source,archive/name)
    discovery = root/"checkpoints/asset_discovery.pkl"
    if discovery.exists():
        shutil.copy2(discovery,archive/"asset_discovery.pkl")
    # Delete no work. A fresh discovery is requested explicitly in the new config.
    new = compare
    new["preflight_revision"] = {"previous_digest":configuration_digest(old),"changed_fields":sorted(changed)}
    atomic_json(new,path)
    config["preflight_revision"] = new["preflight_revision"]
    if discovery.exists():
        # Replace only the pre-fit discovery checkpoint with the same serialized
        # empty state convention; archived discovery remains reviewable.
        from src.utils.edge_uq_experiment_support import checkpoint_save
        checkpoint_save(None,discovery,configuration_digest(new))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward",help="Actual MEG *-fwd.fif or documented fixed-normal NPZ export")
    parser.add_argument("--provenance",help="Forward provenance JSON; default FORWARD_PATH.json")
    parser.add_argument("--spherical-recipe",help="Tier-3 proxy recipe with real Info/src/trans and explicit sphere geometry")
    parser.add_argument("--search-root",action="append",default=[],help="Additional local asset root")
    parser.add_argument("--continuation-limit",type=int,help="Opt-in single absolute extension beyond inherited 600")
    parser.add_argument("--continuation-reason",help="Scientific justification for the one extension")
    parser.add_argument("--confirmation-limits",choices=("unspecified","development"),default="development",
        help="Freeze final catastrophic-recovery limits before fitting; development means correlation .75 and paired errors <=2x")
    args = parser.parse_args()
    config = configuration(args)
    prepare_preflight_revision(config)
    print(f"36C CPU workers={config['workers']} (requested {config['requested_workers']}; memory capped); "
          f"MNE download enabled={config['allow_mne_download']}",flush=True)
    run(config)


if __name__ == "__main__":
    main()

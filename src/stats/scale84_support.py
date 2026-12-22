"""37H frozen 37G inputs, versioned work units and scale-only configuration."""
import contextlib
import io
import json
import os
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import psutil
from src.stats.gp_moment_meg_support import unit,file_hash,filesystem_path,atomic_json,atomic_csv,GEOMETRY
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.hybrid_gp_refit import array_hash

ROOT=Path("results/experiment_37h_nlgc_scale_84x155")
PARENT=Path("results/experiment_37g_kernel_tempered_hybrid_gp")
SCREEN_SHA="57990b4602700825178690e148eaf3b12bc2c3858eac735461082b6c7c7e83ec"
KERNEL_SHA="05647e0729b9cefa004aaa34b8ba12e33a264da39a2e8c69426a03d38a5a250b"
METHODS=("IND-DENSE","IND-HARD-REFIT","G2_TDC_025")
NETWORKS=(380100,380101,380102)
OBSERVATION_SEEDS={str(n):[3851000+100*i+r for r in range(3)] for i,n in enumerate(NETWORKS)}


def own_path(path):
    path=Path(path)
    return path.name.startswith(("scale84_","test_scale84_","experiment_37h_")) or path.as_posix() in (
        "src/utils/pipeline_resource_monitor.py","docs/pipeline_resource_monitoring.md","tests/test_pipeline_resource_monitor.py")


def frozen_inputs():
    marker=json.loads((PARENT/"_COMPLETED.json").read_text())
    if marker["primary_status"]!="KERNEL_TEMPERED_HYBRID_VALIDATED_READY_FOR_37H" or not marker["historical_noninterference_passed"]:
        raise ValueError("37H requires the completed, validated 37G pipeline")
    cfg=json.loads((PARENT/"experiment_config.json").read_text())
    screen=PARENT/"frozen_37f_screen_rule.json"
    kernel=PARENT/"phase_1b_full_development/selected_kernel.json"
    selected=json.loads(kernel.read_text())
    if file_hash(screen)!=SCREEN_SHA or selected["method_id"]!="G2_TDC_025" or selected["architecture"]!="global":
        raise ValueError("Frozen screen or winning architecture does not match 37H")
    if array_hash(np.asarray(selected["core_kernel"]))!=KERNEL_SHA or selected["kernel_SHA256"]!=KERNEL_SHA:
        raise ValueError("Frozen G2 kernel matrix/hash mismatch")
    if cfg["kernel_definitions"]["G2_TDC_025"]["core_kernel"]!=selected["core_kernel"]:
        raise ValueError("37G selected kernel and numerical configuration differ")
    return cfg,screen,kernel,selected


def configuration():
    old,_,_,selected=frozen_inputs()
    software={"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"pandas":pd.__version__}
    if software!=old["software"]:
        raise ValueError("Use the recorded 37G numerical Python/NumPy/SciPy/pandas environment")
    total=psutil.virtual_memory().total
    files={Path(p) for p in old["implementation_hashes"]}
    files|={p for folder in ("src","experiments","tests","docs") for p in Path(folder).rglob("*")
        if p.suffix in (".py",".md") and own_path(p)}
    return {"experiment":"37H_nlgc_scale_84x155","M_x":84,"M_y":155,"p":5,"T":1000,"trials_per_dataset":1,"nb":3,
        "known":["B","Q","C","R"],"a0":.001,"b0":.001,"self_precision":1e-4,"posterior_jitter":1e-8,
        "Q_scalar":.5,"R_scalar":.6,"initial_iteration_budget":600,"maximum_iterations":1200,"tolerance":1e-4,"n_frequencies":128,
        "inherited":old["inherited"],"stability":old["stability"],"screen_SHA256":SCREEN_SHA,"kernel_SHA256":KERNEL_SHA,
        "kernel_matrix":selected["core_kernel"],"methods":list(METHODS),"networks":list(NETWORKS),"observation_seeds":OBSERVATION_SEEDS,
        "geometry":{"n_sensors":155,"n_selected_sources":84,"n_candidate_sources":336,"sensor_seed":380301,
            "position_seed":380302,"depth_seed":380303,"orientation_seed":380304,"selection_seed_reserved":380305,
            "tie_break":"inherited ascending candidate index; no stochastic tie breaking","source_radii":[.55,.75],
            "coherence_thresholds":[.85,.90],"relaxed_final_coherence_allowed":True,
            "coherence_clarification":"user approved 0.90 only for the allowed same-pool selection relaxation, which must be flagged",
            "rank":84,"condition_max":25.,"entropy_rank_min":34.,"stable_rank_min":12.,"scale":"one global scalar matches historical median whitened gain"},
        "true_smoother_gate":{"global_correlation":.85,"median_source_correlation":.80,"q10_source_correlation":.50},
        "pilot":{"network":380100,"replicate":0,"continuation":"only numerical/computational feasibility; no scientific accuracy gate"},
        "limits":{"wall_seconds":86400,"RAM_bytes":min(32*2**30,int(.85*total)),"physical_RAM_bytes":total,
            "warning_wall_seconds":43200,"warning_RAM_bytes":16*2**30,"disk_reserve_bytes":2*2**30,
            "initial_disk_required_bytes":3*27*8*84*(84*5)**2+2*2**30},
        "monitor":{"sampling_interval":1.,"heartbeat_seconds":30.,"psutil_version":psutil.__version__,"process_tree":True},
        "workers":1,"worker_rationale":"serial pilot and scale evaluation preserve independent per-fit profiles and minimize memory pressure",
        "inner_threads":1,"bootstrap_samples":5000,"bootstrap_seed":3819000,"bootstrap_unit":"network, retaining all three observation replicates",
        "status_policy":"after nine finite converged datasets: SCREEN_DEGRADED if pooled recall<.90 or any network<.85; otherwise accuracy degradation if strong retention or 37G scientific checks fail; otherwise VALIDATED",
        "software":software,"implementation_hashes":{p.as_posix():file_hash(p) for p in sorted(files)}}


def inventory(root):
    sources={"AGENTS.md":file_hash("AGENTS.md")}
    results={}
    for folder in ("src","experiments","tests","docs"):
        for p in Path(folder).rglob("*"):
            if p.suffix in (".py",".md") and not own_path(p):
                sources[p.as_posix()]=file_hash(p)
    walk,excluded=filesystem_path("results"),os.path.normcase(str(filesystem_path(root)))
    for parent,dirs,files in os.walk(walk):
        if os.path.normcase(str(parent))==excluded:
            dirs[:]=[]
            continue
        for name in files:
            p=Path(parent)/name
            stat=p.stat()
            results[(Path("results")/os.path.relpath(p,walk)).as_posix()]=[stat.st_size,stat.st_mtime_ns]
    return {"source_SHA256":sources,"result_size_mtime_ns":results}


def software_versions():
    import shutil
    import subprocess
    buffer=io.StringIO()
    with contextlib.redirect_stdout(buffer):
        np.show_config()
    gpu="NOT_AVAILABLE"
    if shutil.which("nvidia-smi"):
        try:
            gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True,timeout=3,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0).strip()
        except (OSError,subprocess.SubprocessError):
            pass
    return {"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"pandas":pd.__version__,
        "psutil":psutil.__version__,"BLAS":buffer.getvalue(),"CPU_model":platform.processor(),"logical_CPU_count":psutil.cpu_count(),
        "physical_CPU_count":psutil.cpu_count(logical=False),"total_RAM_bytes":psutil.virtual_memory().total,
        "GPU_model":gpu,"platform":platform.platform()}


def initialize(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    cfg=configuration()
    path=root/"experiment_config.json"
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError("37H numerical/source configuration mismatch; saved work preserved")
    atomic_json(cfg,path)
    for name in ("artifacts","checkpoints","logs","plots","resources"):
        (root/name).mkdir(exist_ok=True)
    if not (root/"historical_inventory.json").exists():
        atomic_json(inventory(root),root/"historical_inventory.json")
    old,screen,kernel,selected=frozen_inputs()
    historical=dict(old["implementation_hashes"])
    historical.update(json.loads((PARENT/"historical_input_hashes.json").read_text()))
    names=[PARENT/name for name in ("experiment_config.json","method_specification.md","decision_summary.csv","execution_report.md",
        "historical_reference_metrics.json","_COMPLETED.json","source_manifest.csv")]+[screen,kernel,kernel.with_suffix(".sha256.json"),GEOMETRY]
    names += [PARENT/"phase_2_confirmation"/name for name in ("confirmation_gate.json","fit_summary.csv","latent_recovery.csv","A_recovery.csv",
        "network_ranking_A_norm.csv","network_ranking_GC.csv","spectral_gc.csv","support_recall.csv")]
    for p,h in historical.items():
        if file_hash(p)!=h:
            raise ValueError(f"Historical input/source changed: {p}")
    historical.update({str(p):file_hash(p) for p in names})
    path=root/"input_hashes.json"
    if path.exists() and json.loads(path.read_text())!=historical:
        raise ValueError("37H historical input lineage changed")
    atomic_json(historical,path)
    for source,target,expected in ((screen,root/"frozen_screen_rule.json",SCREEN_SHA),(kernel,root/"frozen_kernel.json",file_hash(kernel))):
        if target.exists() and file_hash(target)!=expected:
            raise ValueError("Copied frozen method artifact changed")
        if not target.exists():
            target.write_bytes(source.read_bytes())
    atomic_json({"rule_SHA256":SCREEN_SHA,"source":str(screen)},root/"screen_hash.json")
    atomic_json({"kernel_SHA256":KERNEL_SHA,"source_json_SHA256":file_hash(kernel),"method":"G2_TDC_025","matrix":selected["core_kernel"]},root/"kernel_hash.json")
    atomic_json(software_versions(),root/"software_versions.json")
    return cfg,configuration_digest(cfg)

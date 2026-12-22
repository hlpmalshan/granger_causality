"""37G immutable provenance, exact 37F support and reusable development fits."""
import json
import os
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from src.stats.gp_moment_meg_support import unit,file_hash,filesystem_path,atomic_json,atomic_csv,GEOMETRY
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.hybrid_gp_refit import array_hash
from src.ssm.tempered_kernels import METHODS,IDENTITY,CURRENT,kernel_definitions,provenance

ROOT=Path("results/experiment_37g_kernel_tempered_hybrid_gp")
PARENT=Path("results/experiment_37f_multiscore_sure_screen_hybrid_gp")
SCREEN_SHA256="57990b4602700825178690e148eaf3b12bc2c3858eac735461082b6c7c7e83ec"
SCREEN_PATH=PARENT/"phase_1b_complementary_union_audit/selected_screen_rule.json"
STAGES={"D0":"phase_0_leakage_diagnostic","T":"phase_1a_kernel_triage","DEV":"phase_1b_full_development","CONF":"phase_2_confirmation"}
REUSED={"IND-DENSE":"IND-DENSE",IDENTITY:"IND-HARD-REFIT",CURRENT:"HYBRID-GP"}


def parent_configuration():
    return json.loads((PARENT/"experiment_config.json").read_text())


def parent_digests():
    cfg=parent_configuration()
    base=configuration_digest(cfg)
    restricted=configuration_digest({"parent_configuration_digest":base,"selected_rule_SHA256":SCREEN_SHA256})
    if json.loads((PARENT/"phase_2_development_refit/config.json").read_text())["phase_2_digest"]!=restricted:
        raise ValueError("37F development configuration lineage mismatch")
    return cfg,base,restricted


def screen_rule():
    if file_hash(SCREEN_PATH)!=SCREEN_SHA256:
        raise ValueError("Exact frozen 37F screen SHA256 mismatch")
    rule=json.loads(SCREEN_PATH.read_text())
    if rule["scores"]!=["ALPHA","MOMENT"] or rule["budgets"]!=[8,8] or rule["fill_union"]:
        raise ValueError("Frozen screen definition changed")
    return rule


def configuration():
    old=parent_configuration()
    software={"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"pandas":pd.__version__}
    if software!=old["software"]:
        raise ValueError("37G exact historical reuse requires the recorded Python/NumPy/SciPy/Pandas versions")
    fields=("M_x","M_y","T","p","nb","known","a0","b0","self_precision","posterior_jitter","Q_scalar","R_scalar",
        "inherited","initial_iteration_budget","maximum_iterations","tolerance","stability","development_networks",
        "confirmation_networks","C1_noise","limits","software","inner_threads","n_frequencies","numerical_failure_policy")
    cfg={key:old[key] for key in fields}
    cfg.update(experiment="37G_kernel_tempered_hybrid_gp",point_estimation_only=True,screen_SHA256=SCREEN_SHA256,
        kernel_definitions=kernel_definitions(),kernel_methods=list(METHODS),identity_reference="exact I5; historical IND-HARD reused, as authorized",
        dominance="fraction >= .50 literally, including exact ties, as authorized",triage_replicate=0,triage_survivor_max=4,
        triage_null_ratio_max=1.15,triage_active_reduction_min=.08,triage_null_tie=1e-4,
        triage_fallback="if fewer than two strict survivors, replace by the best two minimally safe non-identity candidates",
        winner_null_tie_strict=.02,bootstrap_samples=5000,bootstrap_seed_base=3790000,
        method_index="zero-based section-32 order: G0=0 through P4=11",
        resource_scope="median nine paired winner/identity ratios separately in development and confirmation; both required for validation",
        scale_up="not part of 37G; defer to 37H")
    files={Path(p) for p in old["implementation_hashes"]}
    files|={p for folder in ("src","experiments") for p in Path(folder).rglob("*.py") if p.name.startswith(("tempered_","experiment_37g_"))}
    cfg["implementation_hashes"]={p.as_posix():file_hash(p) for p in sorted(files)}
    return cfg


def resources_for(network,rep,method):
    table=pd.read_csv(PARENT/"phase_2_development_refit/fit_summary.csv")
    selected=table[(table.network==network)&(table.replicate==rep)&(table.method==REUSED[method])]
    if len(selected)!=1:
        raise ValueError("Historical 37F resource/fit record missing")
    row=selected.iloc[0]
    return {"wall_seconds":float(row.wall_seconds),"CPU_seconds":float(row.CPU_seconds),"peak_RAM_bytes":int(row.peak_RAM_bytes),
        "resource_status":row.resource_status,"historical_method":REUSED[method],"reused_37F":True}


def load_development(network,rep,include_fits=True):
    cfg,base,digest=parent_digests()
    if network not in cfg["development_networks"] or rep not in range(3):
        raise ValueError("Development loader cannot access confirmation truth")
    screen_rule()
    data_name=f"DEV_data_{network}_{rep}"
    support_name=f"DEV_support_{network}_{rep}"
    data=unit(PARENT,digest,data_name)
    original=unit(PARENT,digest,support_name)
    values=unit(PARENT,base,f"DEV_scores_{network}_{rep}")
    if data is None or original is None or values is None:
        raise ValueError("Complete 37F development data, scores and support are required")
    support={**original["support"]}
    classes=provenance(values["ranks"],support["sources"])
    support.update(provenance=classes,provenance_SHA256=array_hash(classes))
    source_signature=file_hash(PARENT/"artifacts"/(support_name+".pkl"))
    if support["rule_SHA256"]!=SCREEN_SHA256:
        raise ValueError("37F support rule hash mismatch")
    truth=unit(PARENT,digest,f"DEV_truth_spectrum_{network}")
    result={"data":data["data"],"support":support,"scores":values,"truth_spectra":truth,
        "audit":{"network":network,"replicate":rep,"source_support_SHA256":source_signature,
                 "source_data_SHA256":file_hash(PARENT/"artifacts"/(data_name+".pkl")),"screen_SHA256":SCREEN_SHA256}}
    if include_fits:
        result["fits"]={}
        for method,old_method in REUSED.items():
            name=f"DEV_{network}_{rep}_{old_method}"
            fit=unit(PARENT,digest,name)
            if fit is None or not fit["converged"] or fit.get("model") is None:
                raise ValueError("Complete converged 37F reference fits required; Phase 0 never refits")
            model=fit["model"]
            for key,value in (("C",result["data"]["C"]),("Q",result["data"]["Q"]),("R",result["data"]["R"]),("B_matrices",result["data"]["B"])):
                if not np.array_equal(np.asarray(getattr(model,key)),value):
                    raise ValueError("Historical known-parameter mismatch")
            if method!="IND-DENSE":
                if fit["support_SHA256"]!=source_signature or model.initialization_hashes_!={
                    "A":support["initial_A_SHA256"],"alpha":support["initial_alpha_SHA256"]}:
                    raise ValueError("Historical support/common warm-start mismatch")
                expected=np.asarray(kernel_definitions()[method]["core_kernel"])
                if not np.array_equal(model.kernel,expected):
                    raise ValueError("Historical reference kernel does not match 37G")
            result["fits"][method]={"fit":fit,"resources":resources_for(network,rep,method),
                "source":str(PARENT/"artifacts"/(name+".pkl")),"SHA256":file_hash(PARENT/"artifacts"/(name+".pkl"))}
    return result


def historical_inputs():
    cfg,base,digest=parent_digests()
    if not json.loads((PARENT/"_COMPLETED.json").read_text())["historical_noninterference_passed"]:
        raise ValueError("37F historical noninterference was not verified")
    result=json.loads((PARENT/"historical_input_hashes.json").read_text())
    result.update(cfg["implementation_hashes"])
    paths=[PARENT/name for name in ("experiment_config.json","_COMPLETED.json","source_manifest.csv","execution_report.md")]
    paths += [SCREEN_PATH,SCREEN_PATH.with_suffix(".sha256.json")]
    paths += [PARENT/"phase_2_development_refit"/name for name in ("config.json","fit_summary.csv","development_gate.json","support_hash_check.json")]
    for n in cfg["development_networks"]:
        names=[f"DEV_truth_spectrum_{n}"]
        for rep in range(3):
            names += [f"DEV_data_{n}_{rep}",f"DEV_support_{n}_{rep}",f"DEV_scores_{n}_{rep}"]
            names += [f"DEV_{n}_{rep}_{method}" for method in REUSED.values()]
        paths += [PARENT/"artifacts"/(name+suffix) for name in names for suffix in (".pkl",".sha256.json")]
    for p,h in result.items():
        if file_hash(p)!=h:
            raise ValueError(f"Historical source/input changed: {p}")
    result.update({str(p):file_hash(p) for p in paths})
    return result


def inventory(root):
    sources={"AGENTS.md":file_hash("AGENTS.md")}
    results={}
    for folder in ("src","experiments","tests","docs"):
        for p in Path(folder).rglob("*"):
            if p.suffix in (".py",".md") and not p.name.startswith(("tempered_","test_tempered_","experiment_37g_")):
                sources[p.as_posix()]=file_hash(p)
    walk_root,excluded=filesystem_path("results"),os.path.normcase(str(filesystem_path(root)))
    for parent,dirs,files in os.walk(walk_root):
        if os.path.normcase(str(parent))==excluded:
            dirs[:]=[]
            continue
        for name in files:
            p=Path(parent)/name
            stat=p.stat()
            results[(Path("results")/os.path.relpath(p,walk_root)).as_posix()]=[stat.st_size,stat.st_mtime_ns]
    return {"source_SHA256":sources,"result_size_mtime_ns":results}


def initialize(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    cfg=configuration()
    path=root/"experiment_config.json"
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError("37G numerical/source configuration mismatch; saved work retained")
    atomic_json(cfg,path)
    for name in ("artifacts","checkpoints","logs","plots",*STAGES.values()):
        (root/name).mkdir(exist_ok=True)
    if not (root/"historical_inventory.json").exists():
        atomic_json(inventory(root),root/"historical_inventory.json")
    protected=historical_inputs()
    path=root/"historical_input_hashes.json"
    if path.exists() and json.loads(path.read_text())!=protected:
        raise ValueError("37G reused input hashes changed")
    atomic_json(protected,path)
    gate=json.loads((PARENT/"phase_2_development_refit/development_gate.json").read_text())
    atomic_json({"37F_gate":gate,"37F_rule":screen_rule(),"37F_primary_status":json.loads((PARENT/"_COMPLETED.json").read_text())["primary_status"]},root/"historical_reference_metrics.json")
    copy=root/"frozen_37f_screen_rule.json"
    if copy.exists() and file_hash(copy)!=SCREEN_SHA256:
        raise ValueError("Copied frozen screen changed")
    if not copy.exists():
        copy.write_bytes(SCREEN_PATH.read_bytes())
    for name in STAGES.values():
        if not (root/name/"config.json").exists():
            atomic_json(cfg,root/name/"config.json")
    return cfg,configuration_digest(cfg)

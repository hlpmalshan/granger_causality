"""37F provenance extends completed 37E; only development payloads are opened."""
import copy
import json
import os
from pathlib import Path
from src.stats.high_recall_support import load_selector, historical_inputs as old_inputs
from src.stats.gp_moment_meg_support import unit, file_hash, filesystem_path, atomic_json, atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.multiscore_screens import single_rules, ASYMMETRIC

ROOT=Path("results/experiment_37f_multiscore_sure_screen_hybrid_gp")
PARENT=Path("results/experiment_37e_high_recall_hybrid_screen")
D_ROOT=Path("results/experiment_37d_hybrid_ind_support_gp_refit")
STAGES={"P1A":"phase_1a_single_score_audit","P1B":"phase_1b_complementary_union_audit",
        "DEV":"phase_2_development_refit","CONF":"phase_2_confirmation"}
STAGES["P1"]=STAGES["P1B"]
METHODS=("IND-DENSE","IND-HARD-REFIT","HYBRID-GP")


def configuration():
    old=json.loads((PARENT/"experiment_config.json").read_text())
    cfg=copy.deepcopy(old)
    cfg.update(experiment="37F_multiscore_sure_screen_hybrid_gp",phases=["single_score_audit","complementary_union_audit","restricted_validation"],
        candidate_rules=single_rules(),support_size_max=16,bootstrap_seeds={"DEV":3789000,"CONF":3789001},
        complementarity={"median_absolute_Spearman_max":.90,"mean_Jaccard_8_max":.75,"operator":"OR"},
        symmetric_union_grid=[4,6,8],asymmetric_union_grid=[list(v) for v in ASYMMETRIC],maximum_phase1_reconstruction_passes=9,
        winner_selection=["minimum mean off-diagonal support size, tied within 1e-12","maximum minimum-network recall",
            "maximum pooled recall","maximum pooled precision","minimum maximum support size","lexicographically smallest rule ID"],
        phase_1_execution="saved IND fits; at most one final-moment Kalman/RTS reconstruction per development dataset; no iterative fits or new GC",
        scale_up="not part of 37F; defer to 37G",weak_compression={"mean_size_greater_than":12,"maximum_size_greater_than":14},
        score_numerics={"ridge_scale":1e-8,"negative_quadratic_clip_min":-1e-12,"fallback":"symmetric eigensolve with strictly positive eigenvalues; no pseudoinverse tolerance"})
    files={Path(p) for p in old["implementation_hashes"]}
    files|={p for folder in ("src","experiments") for p in Path(folder).rglob("*.py") if p.name.startswith(("multiscore_","experiment_37f_"))}
    cfg["implementation_hashes"]={p.as_posix():file_hash(p) for p in sorted(files)}
    return cfg


def historical_inputs():
    marker=json.loads((PARENT/"_COMPLETED.json").read_text())
    if not marker["historical_noninterference_passed"]:
        raise ValueError("37E historical integrity failed")
    cfg=json.loads((PARENT/"experiment_config.json").read_text())
    for p,h in cfg["implementation_hashes"].items():
        if file_hash(p)!=h:
            raise ValueError(f"Completed 37E source changed: {p}")
    result=old_inputs()
    result.update(cfg["implementation_hashes"])
    paths=[PARENT/n for n in ("experiment_config.json","_COMPLETED.json","source_manifest.csv","historical_reference_metrics.json","execution_report.md")]
    paths += [PARENT/"phase_1_screen_audit"/n for n in ("support_rule_aggregate_metrics.csv","selected_screen_rule.json","phase_1_gate.json")]
    for n in cfg["development_networks"]:
        for suffix in (".pkl",".sha256.json"):
            paths.append(D_ROOT/"artifacts"/(f"D1_truth_spectrum_{n}"+suffix))
    result.update({str(p):file_hash(p) for p in paths})
    return result


def inventory(root):
    sources={"AGENTS.md":file_hash("AGENTS.md")}
    results={}
    for folder in ("src","experiments","tests","docs"):
        for p in Path(folder).rglob("*"):
            if p.suffix in (".py",".md") and not p.name.startswith(("multiscore_","test_multiscore_","experiment_37f_")):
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
        raise ValueError("37F configuration/source mismatch; saved work preserved")
    atomic_json(cfg,path)
    for name in ("artifacts","checkpoints","logs","plots",*set(STAGES.values())):
        (root/name).mkdir(exist_ok=True)
    if not (root/"historical_inventory.json").exists():
        atomic_json(inventory(root),root/"historical_inventory.json")
    protected=historical_inputs()
    path=root/"historical_input_hashes.json"
    if path.exists() and json.loads(path.read_text())!=protected:
        raise ValueError("37F historical input hashes changed")
    atomic_json(protected,path)
    reference=json.loads((PARENT/"historical_reference_metrics.json").read_text())
    reference["37E_single_score_audit"]=str(PARENT/"phase_1_screen_audit/support_rule_aggregate_metrics.csv")
    atomic_json(reference,root/"historical_reference_metrics.json")
    for name in set(STAGES.values()):
        if not (root/name/"config.json").exists():
            atomic_json(cfg,root/name/"config.json")
    return cfg,configuration_digest(cfg)

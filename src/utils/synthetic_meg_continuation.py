"""Audited 36C continuation: preserve the stopped 600-iteration study in place.

Only the known orchestration/progress revision and the explicitly authorized
600->1200 continuation are accepted. Estimator, geometry and evaluation sources
must retain their recorded hashes. Original checkpoints are never rewritten.
"""
from pathlib import Path
import gc
import json
import os
import shutil

from src.ssm.meg_leadfield_assets import file_hash,array_hash
from src.utils.edge_uq_experiment_support import (atomic_json,checkpoint_load,checkpoint_save,
    configuration_digest,initialize_directory)

ROOT = Path("results/experiment_36c_synthetic_meg_geometry")
LEGACY = {
    "experiments/experiment_36c_synthetic_meg_geometry.py":"ba0bf19851153049a7b2cbdb0ff6760e48655500f5b929e73bc37bb28b4e9415",
    "src/stats/synthetic_meg_qualification.py":"8b66b242fbf15c08be2aa7dae6167fa5e47e6d432b3d7e42fbd76b53ede37274"}
ADDED = {"src/utils/experiment_live_progress.py","src/utils/synthetic_meg_continuation.py"}


def canonical(name):
    value = str(name).replace("\\","/")
    for relative in set(LEGACY)|ADDED:
        if value.lower().endswith(relative.lower()):
            return relative
    return value


def validate_configuration(old,new):
    if old["continuation_limit"] is not None or new["continuation_limit"]!=1200:
        raise ValueError("Only a single documented 600-to-1200 continuation is authorized")
    if old["fit_iteration_budget"]!=600 or not new.get("continuation_reason"):
        raise ValueError("Preserve the original 600 cap and record the extension reason")
    allowed = {"continuation_limit","continuation_reason","source_hashes","workers","results_directory"}
    changed = [k for k in set(old)|set(new) if k not in allowed and old.get(k)!=new.get(k)]
    if changed:
        raise ValueError(f"Continuation cannot change scientific settings: {changed}")
    before = {canonical(k):(k,v) for k,v in old["source_hashes"].items()}
    after = {canonical(k):(k,v) for k,v in new["source_hashes"].items()}
    if set(after)!=set(before)|ADDED:
        raise ValueError("Unexpected source additions/removals during continuation")
    for name,(path,expected) in before.items():
        if name in LEGACY:
            if expected!=LEGACY[name]:
                raise ValueError(f"Unrecognized previous orchestration source: {name}")
        elif file_hash(path)!=expected or after[name][1]!=expected:
            raise ValueError(f"Scientific numerical source changed: {name}")


def prepare_continuation(config,source_root=None):
    source_root = Path(source_root) if source_root is not None else ROOT
    source_config = source_root/"experiment_config.json"
    if not source_config.exists() or config.get("continuation_limit") is None:
        return config
    old = json.loads(source_config.read_text())
    validate_configuration(old,config)
    if (source_root/"_COMPLETED.json").exists():
        raise ValueError("Cannot extend a completed 36C study")
    marker = json.loads((source_root/"_STOPPED.json").read_text())
    if marker.get("reason")!="development_usability_gate_failed":
        raise ValueError("Expected the documented development-convergence stop")
    old_digest = configuration_digest(old)
    resumed_ids = [360101,360102]
    import_paths = []
    for path in sorted((source_root/"checkpoints").rglob("*.pkl")):
        relative = path.relative_to(source_root)
        if relative.parts[1].startswith("synthetic_meg_R"):
            if len(relative.parts)==3 and relative.name=="base.pkl" and relative.parts[1] in {
                f"synthetic_meg_R0_{n}" for n in resumed_ids}:
                import_paths.append(relative)
        else:
            import_paths.append(relative)
    for path in sorted((source_root/"artifacts").glob("*.pkl")):
        if path.stem.startswith("gaussian_") or path.stem=="synthetic_meg_R0_360100":
            import_paths.append(path.relative_to(source_root))
    for n in resumed_ids:
        relative = Path(f"checkpoints/synthetic_meg_R0_{n}/base.pkl")
        if relative not in import_paths:
            raise ValueError(f"Missing original iteration-600 checkpoint: {n}")
        saved = checkpoint_load(source_root/relative,old_digest)
        if saved["model"].n_iter_!=600 or saved["model"].converged_ or saved.get("continuation_used"):
            raise ValueError("Only the preserved unconverged iteration-600 state may be extended")
        del saved
        gc.collect()
    hashes = json.loads((source_root/"C_hashes.json").read_text())
    matrices = {"C_candidate_raw.npy":"C_candidate_raw","C_selected_raw.npy":"C_raw",
                "C_synthetic_meg.npy":"C_MEG","R0.npy":"R0"}
    import numpy as np
    for name,key in matrices.items():
        if array_hash(np.load(source_root/name))!=hashes[key]:
            raise ValueError(f"Original frozen matrix changed: {name}")
    lineage = {"source_directory":str(source_root),"source_configuration_digest":old_digest,
        "source_config_sha256":file_hash(source_config),"source_C_hashes_sha256":file_hash(source_root/"C_hashes.json"),
        "resumed_network_ids":resumed_ids,"resume_after_iteration":600,"total_cap":1200,
        "converged_network_360100_reused":True,"scientific_tolerances_unchanged":True,
        "imported_checkpoints":[{"path":str(p),"sha256":file_hash(source_root/p)} for p in import_paths]}
    revised = {**config,"results_directory":str(source_root/"continuation_1200"),"continuation_lineage":lineage}
    target,digest = initialize_directory(revised)
    journal = {**lineage,"configuration_digest":digest,"status":"preparing"}
    atomic_json(journal,target/"continuation_import_manifest.json")
    for relative in import_paths:
        path = target/relative
        if path.exists():
            # Never reset work that has already continued beyond iteration 600.
            current = checkpoint_load(path,digest)
            del current
        else:
            saved = checkpoint_load(source_root/relative,old_digest)
            checkpoint_save(saved,path,digest)
            del saved
        gc.collect()
    for name in list(matrices)+["C_hashes.json"]:
        path = target/name
        if path.exists():
            if file_hash(path)!=file_hash(source_root/name):
                raise ValueError(f"Imported frozen matrix changed: {name}")
        else:
            temporary = path.with_suffix(path.suffix+".tmp")
            shutil.copy2(source_root/name,temporary)
            os.replace(temporary,path)
    atomic_json({**journal,"status":"ready_to_continue_from_600"},target/"continuation_import_manifest.json")
    return revised

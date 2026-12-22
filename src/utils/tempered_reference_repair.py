"""Audited metadata-only migration for 37G's archived-baseline compatibility fix."""
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path
from src.stats.tempered_support import ROOT,STAGES,configuration,configuration_digest,atomic_json,atomic_csv,file_hash

OLD_DIGEST="46f779b7ee97bc3d4c19e9237391bf91bd41e6e909f19e95597b115eff3484e9"
OLD_WORKFLOW_SHA="c15f610e86faccf2173bd02b033060f6b03e46f707f5bbf57c31501907ca0604"
FIXED_WORKFLOW_SHA="a2e0f3c0046906b54a4540702782bbefe83e1457df90d878c493b8d654057447"
WORKFLOW="src/stats/tempered_workflow.py"
REPAIR="src/utils/tempered_reference_repair.py"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _atomic_bytes(raw,path):
    temporary=path.with_suffix(path.suffix+".repair.tmp")
    with temporary.open("wb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary,path)


def rekey_envelope(raw,old_digest,new_digest):
    envelope=pickle.loads(raw)
    if set(envelope)!={"configuration_digest","value"} or envelope["configuration_digest"]!=old_digest:
        raise ValueError("Unexpected checkpoint envelope; repair refused")
    position=raw.find(old_digest.encode("ascii"))
    if len(old_digest)!=64 or len(new_digest)!=64 or not 0<=position<200:
        raise ValueError("Checkpoint digest is not in the expected fixed-length header")
    changed=raw[:position]+new_digest.encode("ascii")+raw[position+64:]
    decoded=pickle.loads(changed)
    if changed[position+64:]!=raw[position+64:] or decoded["configuration_digest"]!=new_digest:
        raise ValueError("Repair altered scientific payload bytes")
    # Pickle can memoize a string shared by the header and the value. Verify
    # the independently serialized value too, so such an alias is rejected.
    if pickle.dumps(envelope["value"],protocol=pickle.HIGHEST_PROTOCOL)!=pickle.dumps(decoded["value"],protocol=pickle.HIGHEST_PROTOCOL):
        raise ValueError("Repair altered scientific payload bytes")
    return changed


def repair(root):
    root=Path(root).resolve()
    if (root/"_COMPLETED.json").exists():
        raise ValueError("Completed experiments cannot be repaired by this migration")
    if any(p.is_file() for p in (root/"checkpoints").rglob("*")):
        raise ValueError("Model/worker checkpoints exist; this pre-fit repair is not applicable")
    new=configuration()
    if new["implementation_hashes"][WORKFLOW]!=FIXED_WORKFLOW_SHA:
        raise ValueError("This migration supports only the reviewed baseline compatibility patch")
    new_digest=configuration_digest(new)
    directory=root/"repairs"/(OLD_DIGEST[:12]+"_to_"+new_digest[:12])
    directory.mkdir(parents=True,exist_ok=True)
    originals=directory/"originals"
    originals.mkdir(exist_ok=True)

    def backup(path):
        path=Path(path)
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError("Repair path is outside its verified experiment root")
        target=originals/path.relative_to(root)
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
        return target

    config_path=root/"experiment_config.json"
    old=json.loads(backup(config_path).read_text())
    if configuration_digest(old)!=OLD_DIGEST or old["implementation_hashes"].get(WORKFLOW)!=OLD_WORKFLOW_SHA:
        raise ValueError("Unrecognized original 37G configuration")
    a,b=dict(old),dict(new)
    old_hashes,new_hashes=a.pop("implementation_hashes"),b.pop("implementation_hashes")
    changed={p for p in set(old_hashes)|set(new_hashes) if old_hashes.get(p)!=new_hashes.get(p)}
    if a!=b or changed!={WORKFLOW,REPAIR}:
        raise ValueError("Repair would change numerical settings or unreviewed source files")
    current=json.loads(config_path.read_text())
    if current not in (old,new):
        raise ValueError("Current configuration is neither the original nor repaired configuration")
    report_path=directory/"repair_audit.json"
    if report_path.exists() and json.loads(report_path.read_text()).get("completed"):
        return json.loads(report_path.read_text())
    artifacts=sorted((root/"artifacts").glob("*.pkl"))
    if any(not p.stem.startswith(("D0_","DEV_context_")) for p in artifacts):
        raise ValueError("A fitted or selected work unit exists; pre-fit migration refused")
    plan=[]
    # Validate every original before replacing any checkpoint envelope.
    for path in artifacts:
        original=backup(path)
        checksum=path.with_suffix(".sha256.json")
        original_checksum=backup(checksum)
        raw=original.read_bytes()
        if _sha(raw)!=json.loads(original_checksum.read_text())["SHA256"]:
            raise ValueError("Original artifact checksum mismatch")
        migrated=rekey_envelope(raw,OLD_DIGEST,new_digest)
        if file_hash(path) not in (_sha(raw),_sha(migrated)):
            raise ValueError("Artifact changed beyond its checkpoint digest")
        plan.append((path,checksum,migrated,_sha(raw),_sha(migrated)))
    configs=[config_path]+[root/name/"config.json" for name in STAGES.values()]
    for path in configs:
        if json.loads(backup(path).read_text())!=old or json.loads(path.read_text()) not in (old,new):
            raise ValueError("A stage configuration was modified")
    for name in ("progress_status.json","source_manifest.csv","implementation_validation.json","computational_guard.json"):
        if (root/name).exists():
            backup(root/name)
    audit={"completed":False,"reason":"Archived IND-DENSE has summary metrics but no integrated_GC_scores array",
        "old_configuration_digest":OLD_DIGEST,"new_configuration_digest":new_digest,"changed_implementation_paths":sorted(changed),
        "numerical_configuration_unchanged":True,"scientific_payload_bytes_unchanged":True,
        "artifacts":[{"path":str(p.relative_to(root)),"old_SHA256":old_sha,"new_SHA256":new_sha} for p,_,_,old_sha,new_sha in plan],
        "backup_directory":str(originals)}
    atomic_json(audit,report_path)
    for path,checksum,raw,_,_ in plan:
        _atomic_bytes(raw,path)
        atomic_json({"SHA256":_sha(raw)},checksum)
    for path in configs:
        atomic_json(new,path)
    manifest=root/"source_manifest.csv"
    if manifest.exists():
        import pandas as pd
        rows=pd.read_csv(manifest).to_dict("records")
        for row in rows:
            if row["path"] in new_hashes:
                row["SHA256"]=new_hashes[row["path"]]
            elif Path(row["path"]).name=="test_tempered_hybrid_gp.py":
                row["SHA256"]=file_hash(row["path"])
        if not any(row["path"]==REPAIR for row in rows):
            rows.append({"path":REPAIR,"SHA256":new_hashes[REPAIR],"role":"numerical implementation"})
        atomic_csv(rows,manifest)
    atomic_json({"execution_status":"READY_TO_RESUME_AFTER_BASELINE_COMPATIBILITY_FIX","previous_reason":"'integrated_GC_scores'",
        "retained_artifacts":len(plan),"repair_audit":str(report_path)},root/"progress_status.json")
    audit["completed"]=True
    atomic_json(audit,report_path)
    return audit


if __name__=="__main__":
    from experiments.experiment_37g_kernel_tempered_hybrid_gp import exclusive_run
    with exclusive_run(ROOT/"_RUNNING.lock"):
        result=repair(ROOT)
    print(f"37G baseline compatibility repair complete; {len(result['artifacts'])} scientific work units preserved.")

"""37F gate routing: audit, freeze, development, then untouched confirmation."""
from pathlib import Path
from src.stats.multiscore_support import initialize,load_selector,atomic_json
from src.stats.multiscore_audit import run_audit
from src.stats.multiscore_phase2 import Study
from src.stats.multiscore_reporting import write_specification,verify_history,finalize


def run(root,progress,validate_only=False,audit_only=False):
    root=Path(root)
    cfg,digest=initialize(root)
    write_specification(root)
    study=Study(root,cfg,digest,progress)
    if validate_only:
        for n in cfg["development_networks"]:
            for rep in range(3):
                progress.set(f"Preflight saved IND {n} r{rep+1}",0)
                load_selector(n,rep)
        verify_history(root)
        atomic_json({"execution_status":"PREFLIGHT_PASSED","new_fits":0,"confirmation_accessed":False},root/"progress_status.json")
        return "PREFLIGHT_PASSED"
    audit=run_audit(root,cfg,digest,progress)
    study.audit,study.selected,study.done=audit,audit["selected"],audit["work_units"]
    study.gates["P1"]=audit["gate"]
    if not audit["gate"]["passed"]:
        status="MULTISCORE_SURE_SCREEN_NOT_FOUND"
        finalize(study,status)
        return status
    study.bind_rule(audit)
    if audit_only:
        verify_history(root)
        atomic_json({"execution_status":"SCREEN_FROZEN_PHASE_2_NOT_RUN","selected_rule_SHA256":study.rule_SHA256,
            "new_fits":0,"confirmation_accessed":False},root/"progress_status.json")
        return "SCREEN_FROZEN_PHASE_2_NOT_RUN"
    status=study.stage("DEV")
    if status is None:
        status=study.stage("CONF")
        if status is None:
            status=("MULTISCORE_HYBRID_VALIDATED_READY_FOR_37G" if all(study.gates[p]["efficiency_passed"] for p in ("DEV","CONF"))
                    else "MULTISCORE_HYBRID_VALID_BUT_COMPUTATIONALLY_INEFFICIENT")
    finalize(study,status)
    return status

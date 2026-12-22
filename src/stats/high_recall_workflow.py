"""37E staged execution; confirmation opens only after development science passes."""
from pathlib import Path
from src.stats.high_recall_support import initialize, load_selector, atomic_json, STAGES
from src.stats.high_recall_audit import run_audit
from src.stats.high_recall_phase2 import Study
from src.stats.high_recall_reporting import write_specification, finalize, verify_history


def run(root, progress, validate_only=False, audit_only=False):
    root = Path(root)
    config, digest = initialize(root)
    write_specification(root)
    study = Study(root, config, digest, progress)
    if validate_only:
        for network in config["development_networks"]:
            for rep in range(3):
                progress.set(f"Preflight saved IND {network} r{rep+1}", 0)
                load_selector(network, rep)
        verify_history(root)
        atomic_json({"execution_status": "PREFLIGHT_PASSED", "new_fits": 0, "confirmation_accessed": False}, root/"progress_status.json")
        return "PREFLIGHT_PASSED"
    audit = run_audit(root, config, digest, progress)
    study.audit, study.selected, study.done = audit, audit["selected"], audit["work_units"]
    study.gates["P1"] = audit["gate"]
    if not audit["gate"]["passed"]:
        status = "HIGH_RECALL_SCREEN_NOT_FOUND"
        finalize(study, status)
        return status
    study.bind_rule(audit)
    if audit_only:
        verify_history(root)
        atomic_json({"execution_status": "SCREEN_FROZEN_PHASE_2_NOT_RUN", "selected_rule_SHA256": study.rule_SHA256,
            "new_fits": 0, "confirmation_accessed": False}, root/"progress_status.json")
        return "SCREEN_FROZEN_PHASE_2_NOT_RUN"
    status = study.stage("DEV")
    if status is None:
        status = study.stage("CONF")
        if status is None:
            status = ("HIGH_RECALL_HYBRID_VALIDATED_READY_FOR_37F" if all(study.gates[p]["efficiency_passed"] for p in ("DEV", "CONF"))
                      else "HIGH_RECALL_HYBRID_VALID_BUT_COMPUTATIONALLY_INEFFICIENT")
    finalize(study, status)
    return status

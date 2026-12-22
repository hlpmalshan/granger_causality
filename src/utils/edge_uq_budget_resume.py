"""Audited, restartable upgrade of the unfinished 36A 300-iteration run.

This is a narrow migration, not permission to ignore numerical/source hashes.
Only the initial validation and unconverged first base fit may be imported.
"""
from pathlib import Path
import json
import os
import shutil

from src.utils.edge_uq_experiment_support import (
    atomic_json, atomic_pickle, configuration_digest, load_pickle)

LEGACY_EXPERIMENT_HASH = "e57055f5a35559db61c12f3564c5d73c43b933b30ac8b28047effe1c09758d72"
NEW_SOURCES = {"src/ssm/vb_ard_bq_continuation.py", "src/utils/edge_uq_budget_resume.py"}


def _validate_extension(old, new):
    for key in ("VB_MAX_ITER", "BOOTSTRAP_RESCUE_MAX_ITER"):
        if old.get(key) != 300 or new.get(key) != 600:
            raise ValueError("The supported budget extension is exactly 300 to 600 iterations")
    allowed = {"VB_MAX_ITER", "BOOTSTRAP_RESCUE_MAX_ITER", "source_hashes",
               "workers", "bootstrap_workers", "lrvb_workers", "results_directory"}
    changed = [k for k in set(old) | set(new) if k not in allowed and old.get(k) != new.get(k)]
    if changed:
        raise ValueError(f"Budget extension cannot change numerical settings: {changed}")
    before = {k.replace("\\", "/"): v for k, v in old["source_hashes"].items()}
    after = {k.replace("\\", "/"): v for k, v in new["source_hashes"].items()}
    script = [k for k in before if k.endswith("/experiment_36a_scalable_edge_uq.py")]
    if len(script) != 1 or before[script[0]] != LEGACY_EXPERIMENT_HASH:
        raise ValueError("Unrecognized legacy experiment source; budget extension refused")
    if set(after) != set(before) | NEW_SOURCES:
        raise ValueError("Unexpected source additions/removals during budget extension")
    if any(after[k] != v for k, v in before.items() if k != script[0]):
        raise ValueError("Estimator, score, inference or support source changed; cannot import this fit")
    if new.get("smoke_test") or new.get("execution_stage") != "production":
        raise ValueError("Legacy budget extension is restricted to the unfinished production run")


def prepare_budget_extension(config):
    """Archive originals and rebind only compatible initial checkpoints, atomically.

    Rerunning after interruption can finish any partially converted checkpoints.
    Previously converged networks/bootstrap results are deliberately not reused
    under a different stopping budget.
    """
    output = Path(config["results_directory"])
    config_path = output / "experiment_config.json"
    if not config_path.exists():
        return False
    current = json.loads(config_path.read_text(encoding="utf8"))
    new_digest = configuration_digest(config)
    if configuration_digest(current) == new_digest:
        return False
    if (output / "_COMPLETED.json").exists():
        raise ValueError("Cannot migrate a completed experiment")
    archive = output / "budget_extension_300_to_600"
    old_config_path = archive / "experiment_config.json"
    old = (json.loads(old_config_path.read_text(encoding="utf8"))
           if old_config_path.exists() else current)
    _validate_extension(old, config)
    old_digest = configuration_digest(old)
    if configuration_digest(current) not in (old_digest, new_digest):
        raise ValueError("Current configuration does not match this budget extension")
    first = config["development_network_ids"][0]
    paths = {Path("checkpoints/validation.pkl"), Path(f"checkpoints/network_{first}/base.pkl")}
    existing = {p.relative_to(output) for p in (output / "checkpoints").rglob("*") if p.is_file()}
    if not existing <= paths or not (output / f"checkpoints/network_{first}/base.pkl").exists():
        raise ValueError("Only the saved initial base fit and validation may be migrated")
    if any(p.is_file() for p in (output / "artifacts").rglob("*")):
        raise ValueError("Inference/bootstrap artifacts already exist; cannot migrate stopping budgets")
    # Validate all inputs before writing the archive or converting any file.
    for relative in sorted(existing):
        saved = load_pickle(output / relative)
        if saved["configuration_digest"] not in (old_digest, new_digest):
            raise ValueError(f"Incompatible checkpoint: {relative}")
        if relative.name == "base.pkl":
            model = saved["value"]["model"]
            if model.converged_ or model.n_iter_ != 300:
                raise ValueError("Expected the unconverged first fit at iteration 300")
            del model
        del saved
    archive.mkdir(exist_ok=True)
    if not old_config_path.exists():
        atomic_json(old, old_config_path)
    manifest = {"old_configuration_digest": old_digest, "new_configuration_digest": new_digest,
        "old_iteration_budget": 300, "new_iteration_budget": 600,
        "fit_tolerance_unchanged": config["fit_tolerance"],
        "reason": "User authorized additional iterations; first production fit was still converging at 300",
        "imported_checkpoints": [str(p) for p in sorted(existing)],
        "original_checkpoints_preserved": True, "status": "preparing"}
    journal = archive / "budget_extension.json"
    if journal.exists():
        recorded = json.loads(journal.read_text(encoding="utf8"))
        if recorded["new_configuration_digest"] != new_digest:
            raise ValueError("Pending budget extension targets different code/settings")
    atomic_json(manifest, journal)
    for relative in sorted(existing):
        path = output / relative
        saved = load_pickle(path)
        backup = archive / relative
        if not backup.exists():
            if saved["configuration_digest"] != old_digest:
                raise ValueError(f"Converted checkpoint has no original backup: {relative}")
            backup.parent.mkdir(parents=True, exist_ok=True)
            temporary = backup.with_suffix(backup.suffix + ".tmp")
            shutil.copy2(path, temporary)
            os.replace(temporary, backup)
        if saved["configuration_digest"] == old_digest:
            saved["configuration_digest"] = new_digest
            atomic_pickle(saved, path)
        del saved
    atomic_json(config, config_path)
    atomic_json({**manifest, "status": "ready_to_continue_from_iteration_300"}, journal)
    return True

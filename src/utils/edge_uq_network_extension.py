"""Audited continuation of only the unfinished 36A confirmation network 360111.

The original plan/configuration and all 600-iteration checkpoints are immutable.
The authorized per-network configuration has its own digest and namespace.
"""
import copy
import hashlib
import json
from pathlib import Path

from src.utils.edge_uq_experiment_support import (
    atomic_json, checkpoint_load, checkpoint_save, configuration_digest, initialize_directory)

LEGACY_WORKFLOW_HASH = "fef554eb6da8dcdd8a04ed4f08cacb13b12f38fab90d2fc1f13ee224527b9150"
MANIFEST = "network_iteration_budget_extensions.json"
WORKFLOW = Path("src/stats/edge_uq_staged_workflow.py")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_authorization(root):
    root = Path(root)
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf8"))
    if (manifest["network_id"] != 360111 or manifest["split"] != "confirmation"
            or manifest["previous_max_iter"] != 600 or manifest["total_max_iter"] != 900):
        raise ValueError("Only the authorized network 360111 extension from 600 to 900 is supported")
    if manifest["previous_workflow_sha256"] != LEGACY_WORKFLOW_HASH:
        raise ValueError("Unrecognized original workflow; cannot extend this checkpoint")
    for name, expected in manifest["extension_source_hashes"].items():
        if _sha(name) != expected:
            raise ValueError(f"Network-extension source changed: {name}")
    for name, field in (("experiment_config.json", "original_config_sha256"),
                        ("revised_experiment_plan.json", "original_plan_sha256")):
        if _sha(root / name) != manifest[field]:
            raise ValueError(f"Original {name} changed since network extension was authorized")
    return manifest


def validate_workflow_extension(root, original_plan, current_plan):
    """Allow only this recorded orchestration addition; retain the old plan ID.

    All numerical source hashes, thresholds, seeds and other plan fields must
    match exactly. The addendum binds the current adapter code separately.
    """
    manifest = _read_authorization(root)
    if manifest["original_plan_digest"] != configuration_digest(original_plan):
        raise ValueError("Network extension belongs to a different frozen plan")
    keys = [k for k in original_plan["source_hashes"] if Path(k).name == WORKFLOW.name]
    if len(keys) != 1 or original_plan["source_hashes"][keys[0]] != LEGACY_WORKFLOW_HASH:
        raise ValueError("Unsupported frozen workflow for network extension")
    expected_current = manifest["extension_source_hashes"][str(WORKFLOW)]
    if current_plan["source_hashes"].get(keys[0]) != expected_current:
        raise ValueError("Current workflow does not match the recorded extension")
    restored = copy.deepcopy(current_plan)
    restored["source_hashes"][keys[0]] = LEGACY_WORKFLOW_HASH
    if configuration_digest(restored) != configuration_digest(original_plan):
        raise ValueError("Network extension cannot alter the screening plan or other scientific settings")


def network_extension_location(root, original, network, split, plan_digest):
    root = Path(root)
    if not (root / MANIFEST).exists() or network != 360111:
        return None
    manifest = _read_authorization(root)
    if split != "confirmation" or plan_digest != manifest["original_plan_digest"]:
        raise ValueError("Network-extension split or frozen plan mismatch")
    if configuration_digest(original) != manifest["original_configuration_digest"]:
        raise ValueError("Network-extension configuration mismatch")
    cfg = copy.deepcopy(original)
    cfg["results_directory"] = str(root / "revised_work/network_extensions/network_360111")
    cfg["HAC_bandwidths"] = [10]
    cfg["revised_plan_digest"] = plan_digest
    cfg["VB_MAX_ITER"] = 900
    cfg["network_iteration_budget_addendum_digest"] = configuration_digest(manifest)
    return Path(cfg["results_directory"]) / "artifacts/network_360111.pkl", configuration_digest(cfg), cfg


def prepare_network_360111_extension(root):
    """Prepare, without fitting, the authorized copy of the saved 600th iterate."""
    root = Path(root)
    original = json.loads((root / "experiment_config.json").read_text(encoding="utf8"))
    plan = json.loads((root / "revised_experiment_plan.json").read_text(encoding="utf8"))
    plan_digest = configuration_digest(plan)
    recorded_workflow = [v for k, v in plan["source_hashes"].items() if Path(k).name == WORKFLOW.name]
    if recorded_workflow != [LEGACY_WORKFLOW_HASH]:
        raise ValueError("Unsupported frozen workflow; network extension refused")
    if (root / "_REVISED_COMPLETED.json").exists():
        raise ValueError("Cannot extend a completed screening run")
    source_cfg = copy.deepcopy(original)
    source_cfg["results_directory"] = str(root / "revised_work/confirmation")
    source_cfg["HAC_bandwidths"] = [10]
    source_cfg["revised_plan_digest"] = plan_digest
    source = root / "revised_work/confirmation/checkpoints/network_360111/base.pkl"
    saved = checkpoint_load(source, configuration_digest(source_cfg))
    if saved is None or saved["model"].n_iter_ != 600 or saved["model"].converged_:
        raise ValueError("Expected the preserved unconverged network 360111 checkpoint at iteration 600")
    if original["VB_MAX_ITER"] != 600:
        raise ValueError("Original global iteration budget must remain 600")
    if original["development_network_ids"] != list(range(360100, 360106)) or original["confirmation_network_ids"] != list(range(360106, 360112)):
        raise ValueError("Original network IDs must remain unchanged")
    for name, expected in original["source_hashes"].items():
        if Path(name).name != "experiment_36a_scalable_edge_uq.py" and _sha(name) != expected:
            raise ValueError(f"Original numerical source changed: {name}")
    manifest_path = root / MANIFEST
    if not manifest_path.exists():
        manifest = {"network_id": 360111, "split": "confirmation", "previous_max_iter": 600,
            "total_max_iter": 900, "starting_iteration": 601, "checkpoint_every_iterations": 50,
            "fit_tolerance_unchanged": original["fit_tolerance"],
            "other_network_iteration_budgets_unchanged": True, "bootstrap_iteration_budget_unchanged": True,
            "reason": "User explicitly authorized continuation of only network 360111",
            "original_configuration_digest": configuration_digest(original),
            "original_plan_digest": plan_digest,
            "original_config_sha256": _sha(root / "experiment_config.json"),
            "original_plan_sha256": _sha(root / "revised_experiment_plan.json"),
            "original_checkpoint": str(source.relative_to(root)),
            "original_checkpoint_sha256": _sha(source),
            "previous_workflow_sha256": LEGACY_WORKFLOW_HASH,
            "extension_source_hashes": {str(WORKFLOW): _sha(WORKFLOW),
                                        str(Path(__file__)): _sha(__file__)}}
        atomic_json(manifest, manifest_path)
    manifest = _read_authorization(root)
    if _sha(source) != manifest["original_checkpoint_sha256"]:
        raise ValueError("Original iteration-600 checkpoint changed")
    _, digest, cfg = network_extension_location(root, original, 360111, "confirmation", plan_digest)
    output, actual_digest = initialize_directory(cfg)
    assert digest == actual_digest
    target = output / "checkpoints/network_360111/base.pkl"
    if not target.exists():
        checkpoint_save(saved, target, digest)
        current = saved
    else:
        current = checkpoint_load(target, digest)  # Never reset already continued work.
    return {"network_id": 360111, "saved_iterations": current["model"].n_iter_,
            "next_iteration": current["model"].n_iter_+1, "total_iteration_cap": 900,
            "results_directory": str(output), "original_checkpoint_preserved": True,
            "original_configuration_unchanged": True}

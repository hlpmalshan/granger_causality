"""Audited 36D precision continuation; original run is an immutable source."""
import copy
import json
from pathlib import Path
from src.ssm.meg_leadfield_assets import file_hash
from src.utils.edge_uq_experiment_support import (configuration_digest,checkpoint_load,
    checkpoint_save,atomic_json)
from src.utils.experiment_live_progress import Progress

LEGACY_CHANGED_SOURCES = {
    "experiments/experiment_36d_observed_information_repair.py":"826171d4ae75ce2c8598db36feaf350f05b4c596f4e1a2dc5fefae259ea509ee",
    "src/stats/observed_information_fd.py":"efee5497e41946ea62fb84d5dc926caeaea99bacfb06f07926834a98dc5720f4",
    "src/stats/observed_information_reporting.py":"d412e03f2d18faad8774e3ca482854d9da6cd8186ba6679b3eb15bef477c1af4",
    "src/stats/observed_information_workflow.py":"cff1575c32fa8743336d4597270ba77ff93316e63b5ebccf18349544b5d174e7",
    "tests/test_observed_information_repair.py":"121aade8c1bfc54eb042a82cf4c1d6d16b5121a407829092265a36d5961eefa2"}


def validate_precision_configuration(old,new):
    allowed = {"results_directory","source_hashes","workers"}
    changed = [k for k in set(old)|set(new) if k not in allowed
               and json.dumps(old.get(k),sort_keys=True) != json.dumps(new.get(k),sort_keys=True)]
    if changed:
        raise ValueError(f"Precision continuation cannot change scientific settings: {changed}")
    for path,expected in old["source_hashes"].items():
        canonical = str(path).replace("\\","/")
        if canonical in LEGACY_CHANGED_SOURCES:
            if expected != LEGACY_CHANGED_SOURCES[canonical]:
                raise ValueError(f"Unrecognized historical 36D source: {path}")
        elif new["source_hashes"].get(path) != expected or file_hash(path) != expected:
            raise ValueError(f"Unchanged numerical source/input changed: {path}")
    if not set(old["source_hashes"]) <= set(new["source_hashes"]):
        raise ValueError("Precision continuation removed a source binding")


def compatible_paths(source):
    source = Path(source)
    result = []
    for path in sorted((source/"checkpoints/PRIMARY").rglob("*.pkl")):
        if path.name == "old_information.pkl" or (path.name.startswith("eps_") and "_column_" in path.name):
            result.append(path)
        elif path.name == "row_result.pkl":
            result.append(path)
    return result


def precision_configuration(new,source):
    source = Path(source)
    old = json.loads((source/"experiment_config.json").read_text())
    if (source/"_COMPLETED.json").exists():
        raise ValueError("Cannot modify or extend a completed 36D run")
    marker = json.loads((source/"_STOPPED.json").read_text())
    if marker.get("status") != "stopped_development_numerical_validation":
        raise ValueError("Precision continuation requires the documented curvature-validation stop")
    validate_precision_configuration(old,new)
    paths = compatible_paths(source)
    lineage = {"source_directory":str(source),"source_digest":configuration_digest(old),
        "source_config_sha256":file_hash(source/"experiment_config.json"),
        "source_stop_sha256":file_hash(source/"_STOPPED.json"),
        "imports":[{"path":str(p.relative_to(source)),"sha256":file_hash(p)} for p in paths],
        "invariant":"reuse raw score derivatives and Louis; recompute failed scalar checks and derived rows only"}
    result = copy.deepcopy(new)
    result.update(results_directory=str(source/"precision_continuation"),likelihood_arithmetic="stable_innovations",
        precision_lineage=lineage)
    return result


def import_compatible_work(root,digest,config):
    root = Path(root)
    lineage = config["precision_lineage"]
    source = Path(lineage["source_directory"])
    if file_hash(source/"experiment_config.json") != lineage["source_config_sha256"]:
        raise ValueError("Historical 36D configuration changed")
    if file_hash(source/"_STOPPED.json") != lineage["source_stop_sha256"]:
        raise ValueError("Historical stop record changed")
    counts = {"HFD_directions":0,"Louis_networks":0,"inherited_row_audits":0}
    with Progress("36D: reuse saved HFD work",len(lineage["imports"])) as progress:
        for record in lineage["imports"]:
            relative = Path(record["path"])
            path = source/relative
            if path.resolve().is_relative_to(source.resolve()) is False or relative.parts[:2] != ("checkpoints","PRIMARY"):
                raise ValueError("Checkpoint import escapes the declared source")
            if file_hash(path) != record["sha256"]:
                raise ValueError(f"Historical checkpoint changed: {path}")
            destination = root/relative
            if relative.name == "row_result.pkl":
                destination = destination.with_name("inherited_validation.pkl")
                category = "inherited_row_audits"
            elif relative.name == "old_information.pkl":
                category = "Louis_networks"
            elif relative.name.startswith("eps_") and "_column_" in relative.name:
                category = "HFD_directions"
            else:
                raise ValueError(f"Unapproved checkpoint import: {relative}")
            value = checkpoint_load(path,lineage["source_digest"])
            if relative.name == "row_result.pkl":
                value = {k:value[k] for k in ("curvature","gradient")}
            existing = checkpoint_load(destination,digest)
            if existing is None:
                checkpoint_save(value,destination,digest)
            counts[category] += 1
            progress.update()
    atomic_json({**counts,"source_directory":str(source),"source_digest":lineage["source_digest"],
        "configuration_digest":digest,"source_checkpoints_modified":False},root/"checkpoint_import_summary.json")

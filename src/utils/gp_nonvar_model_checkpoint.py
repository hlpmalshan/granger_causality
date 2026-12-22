"""Atomic logical checkpoints for large deterministic GP-MOMENT models."""
import json
from pathlib import Path
import uuid
from src.utils.gp_nonvar_io import checkpoint_load, checkpoint_save, atomic_json
from src.stats.gp_nonvar_support import file_hash


def load_model(path, digest):
    path = Path(path)
    pointer = path.with_suffix(path.suffix+".model.json")
    if not pointer.exists():
        return checkpoint_load(path, digest)
    record = json.loads(pointer.read_text())
    if record["configuration_digest"] != digest:
        raise ValueError("Model checkpoint configuration mismatch")
    source = path.parent/record["state_file"]
    if source.resolve().parent != path.parent.resolve() or file_hash(source) != record["state_SHA256"]:
        raise ValueError("Model checkpoint integrity failed")
    return checkpoint_load(source, digest)


def save_model(model, path, digest):
    path = Path(path)
    pointer = path.with_suffix(path.suffix+".model.json")
    previous = json.loads(pointer.read_text()) if pointer.exists() else {}
    if previous and previous["configuration_digest"] != digest:
        raise ValueError("Model checkpoint configuration mismatch")
    prefix = path.stem+".iteration_"
    destination = path.parent/f"{prefix}{len(model.history_):04d}_{uuid.uuid4().hex[:12]}.pkl"
    checkpoint_save(model, destination, digest)
    record = {"configuration_digest": digest, "state_file": destination.name, "state_SHA256": file_hash(destination),
        "iteration": len(model.history_), "wall_seconds": model.fit_wall_seconds_, "CPU_seconds": model.fit_CPU_seconds_,
        "previous_state_file": previous.get("state_file")}
    atomic_json(record, pointer)
    # Updating the logical checkpoint retires only unreferenced serialization
    # versions. Its committed current state and one previous state remain live.
    keep = {destination.name, previous.get("state_file")}
    unretired = []
    for obsolete in path.parent.glob(prefix+"*.pkl"):
        if obsolete.name in keep:
            continue
        if obsolete.resolve().parent != path.parent.resolve():
            raise ValueError("Refusing checkpoint-version retirement outside its directory")
        try:
            obsolete.unlink()
        except PermissionError:
            unretired.append(obsolete.name)
    if unretired:
        atomic_json({**record, "unretired_obsolete_versions": unretired}, pointer)

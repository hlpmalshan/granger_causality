"""37B atomic writes; retry Windows sharing locks without reserializing chains."""
import json
import os
from pathlib import Path
import pickle
import time
import hashlib
import uuid
import numpy as np
import pandas as pd
from src.utils.edge_uq_experiment_support import _json_default, checkpoint_load as _legacy_load


HISTORY_FIELDS = {"draws": "d", "alpha_draws": "a", "energies": "e", "steps": "s", "diverging": "v", "theta": "t"}


def _hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def _commit(temporary, destination):
    for attempt, delay in enumerate((0., .1, .2, .4, .8, 1.6, 3., 5., 8., 10.)):
        if delay:
            time.sleep(delay)
        try:
            os.replace(temporary, destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 9:
                raise
            print(f"37B atomic checkpoint commit: Windows sharing lock; retry {attempt+1}/9", flush=True)


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("w", encoding="utf8") as handle:
        json.dump(value, handle, indent=2, default=_json_default, allow_nan=True)
        handle.flush()
        os.fsync(handle.fileno())
    _commit(temporary, path)


def atomic_csv(rows, path, columns=None):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if frame.empty and not len(frame.columns):
        frame = pd.DataFrame(columns=columns or ["execution_status", "reason"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    frame.to_csv(temporary, index=False)
    _commit(temporary, path)


def checkpoint_save(value, path, digest):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, dict) and "completed_transitions" in value and isinstance(value.get("draws"), np.ndarray):
        return _save_chunked(value, path, digest)
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as handle:
        pickle.dump({"configuration_digest": digest, "value": value}, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    _commit(temporary, path)


def _save_chunked(value, path, digest):
    """Publish a logical checkpoint only after all immutable files are durable."""
    pointer = path.with_suffix(path.suffix+".index.json")
    directory = path.parent/(path.stem+"_chunks")
    directory.mkdir(exist_ok=True)
    previous = json.loads(pointer.read_text()) if pointer.exists() else None
    if previous is not None and previous["configuration_digest"] != digest:
        raise ValueError(f"Checkpoint digest mismatch: {pointer}")
    history = {} if previous is None else previous["history"]
    token = uuid.uuid4().hex[:12]
    bare = {key: item for key, item in value.items() if key not in HISTORY_FIELDS}
    for field, code in HISTORY_FIELDS.items():
        if field not in value:
            continue
        array = value[field]
        record = history.get(field, {"length": 0, "shape": list(array.shape), "dtype": array.dtype.str, "chunks": []})
        start, stop = record["length"], array.shape[1]
        if stop < start:
            raise ValueError("Refusing to rewind completed posterior samples")
        if stop > start:
            name = f"{code}_{start:07d}_{stop:07d}_{token}.npy"
            destination = directory/name
            # Unpublished unique files need no rename; the manifest is the commit.
            with destination.open("xb") as handle:
                np.save(handle, array[:, start:stop], allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            record["chunks"].append({"file": name, "start": start, "stop": stop, "SHA256": _hash(destination)})
        record.update(length=stop, shape=list(array.shape))
        history[field] = record
    state_name = f"state_{value['completed_transitions']:07d}_{token}.pkl"
    state_path = directory/state_name
    with state_path.open("xb") as handle:
        pickle.dump({"configuration_digest": digest, "value": bare}, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    manifest = {"checkpoint_format": "gp_nonvar_chunks_v1", "configuration_digest": digest,
                "completed_transitions": value["completed_transitions"], "state_file": state_name,
                "state_SHA256": _hash(state_path), "history": history}
    atomic_json(manifest, pointer)


def checkpoint_load(path, digest):
    path = Path(path)
    pointer = path.with_suffix(path.suffix+".index.json")
    if not pointer.exists():
        return _legacy_load(path, digest)
    manifest = json.loads(pointer.read_text())
    if manifest["configuration_digest"] != digest:
        raise ValueError(f"Checkpoint digest mismatch: {pointer}")
    directory = path.parent/(path.stem+"_chunks")
    state_path = directory/manifest["state_file"]
    if not state_path.resolve().is_relative_to(directory.resolve()) or _hash(state_path) != manifest["state_SHA256"]:
        raise ValueError("Checkpoint state integrity check failed")
    value = _legacy_load(state_path, digest)
    for field, record in manifest["history"].items():
        array = np.empty(record["shape"], dtype=np.dtype(record["dtype"]))
        for chunk in record["chunks"]:
            source = directory/chunk["file"]
            if not source.resolve().is_relative_to(directory.resolve()) or _hash(source) != chunk["SHA256"]:
                raise ValueError("Checkpoint sample-chunk integrity check failed")
            # Memory mapping also bounds memory when migrating a large legacy base.
            mapped = np.load(source, mmap_mode="r", allow_pickle=False)
            array[:, chunk["start"]:chunk["stop"]] = mapped
            del mapped
        value[field] = array
    return value


def recover_complete_temporary(path, digest):
    """Only recover a fully readable, configuration-matching pending commit."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    if not temporary.exists():
        return False
    try:
        pending = _legacy_load(temporary, digest)
    except (EOFError, pickle.UnpicklingError):
        return False
    current = checkpoint_load(path, digest)
    if pending is not None and (current is None or pending.get("completed_transitions", -1) >= current.get("completed_transitions", -1)):
        checkpoint_save(pending, path, digest)
        return True
    return False

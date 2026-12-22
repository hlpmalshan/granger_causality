"""Atomic research checkpoints and resource measurements for Experiment 36A."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import stat
import time

import numpy as np
import pandas as pd


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def atomic_json(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("w", encoding="utf8") as handle:
        json.dump(value, handle, indent=2, default=_json_default, allow_nan=True)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_pickle(value, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_pickle(path):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def atomic_csv(rows, path, columns=None):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if frame.empty and not len(frame.columns):
        frame = pd.DataFrame(columns=columns or ["status", "reason"])
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def configuration_digest(config):
    # Execution layout can change on resume; numerical settings cannot.
    ignored = {"workers", "bootstrap_workers", "lrvb_workers", "results_directory"}
    protected = {k: v for k, v in config.items() if k not in ignored}
    serialized = json.dumps(protected, sort_keys=True, default=_json_default)
    return hashlib.sha256(serialized.encode()).hexdigest()


def initialize_directory(config):
    output = Path(config["results_directory"])
    output.mkdir(parents=True, exist_ok=True)
    path = output/"experiment_config.json"
    digest = configuration_digest(config)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf8"))
        if configuration_digest(old) != digest:
            changed = [k for k in set(old)|set(config)
                       if k not in {"workers", "bootstrap_workers", "lrvb_workers", "results_directory"}
                       and old.get(k) != config.get(k)]
            raise ValueError(f"Numerical checkpoint configuration mismatch: {changed}")
    else:
        # Validation/smoke runs live below the production root and must not
        # prevent subsequently initializing the untouched production study.
        for item in output.iterdir():
            child_config = item/"experiment_config.json"
            if item.is_dir() and child_config.exists():
                child = json.loads(child_config.read_text(encoding="utf8"))
                if child.get("smoke_test") or child.get("execution_stage") == "validation_only":
                    continue
            raise FileExistsError(f"Nonempty output directory without configuration: {output}")
    atomic_json(config, path)
    for name in ("checkpoints", "artifacts", "plots"):
        (output/name).mkdir(exist_ok=True)
    return output, digest


def checkpoint_load(path, digest):
    if not Path(path).exists():
        return None
    saved = load_pickle(path)
    if saved["configuration_digest"] != digest:
        raise ValueError(f"Checkpoint digest mismatch: {path}")
    return saved["value"]


def checkpoint_save(value, path, digest):
    atomic_pickle({"configuration_digest": digest, "value": value}, path)


def peak_ram_bytes():
    """OS process-lifetime peak, explicitly labeled rather than a fake per-stage peak."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")]
        counters = Counters(); counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        get_memory.restype = wintypes.BOOL
        if get_memory(kernel.GetCurrentProcess(),
                ctypes.byref(counters), counters.cb):
            return int(counters.PeakWorkingSetSize)
        return np.nan
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if os.sys.platform == "darwin" else 1024)


def remove_restart_checkpoints(output):
    """Delete only restart material after successful outputs; handle Windows RO folders."""
    output = Path(output).resolve()
    target = output/"checkpoints"
    if not (output/"_COMPLETED.json").is_file():
        raise ValueError("Cannot remove checkpoints before successful final outputs")
    if not target.exists():
        return
    if target.is_symlink() or target.resolve().parent != output or target.name != "checkpoints":
        raise ValueError("Refusing checkpoint cleanup outside the experiment directory")
    def remove_readonly(function, path, error):
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(target.resolve()):
            raise ValueError("Refusing cleanup outside verified checkpoint tree")
        attributes = getattr(os.stat(path), "st_file_attributes", 0)
        if not isinstance(error, PermissionError) or not attributes & stat.FILE_ATTRIBUTE_READONLY:
            raise error
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        function(path)
    shutil.rmtree(target, onexc=remove_readonly)


@contextmanager
def measured(operation, **metadata):
    row = {**metadata, "operation": operation, "peak_RAM_scope": "process_lifetime"}
    gpu = None
    if metadata.get("backend") == "cuda":
        import torch
        gpu = torch
        gpu.cuda.synchronize()
        gpu.cuda.reset_peak_memory_stats()
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        yield row
    finally:
        if gpu is not None:
            gpu.cuda.synchronize()
        row.update(wall_seconds=time.perf_counter()-wall,
                   cpu_seconds=time.process_time()-cpu, peak_RAM_bytes=peak_ram_bytes(),
                   peak_GPU_memory_bytes=gpu.cuda.max_memory_allocated() if gpu is not None else 0)

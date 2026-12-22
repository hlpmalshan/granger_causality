"""37B per-network resource caps for isolated, checkpointed inference jobs."""
from __future__ import annotations
import ctypes
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
from src.stats.gp_nonvar_support import ROOT, checkpoint_load, checkpoint_save, atomic_json


def process_usage(process):
    """Return the child lifetime peak working set and CPU seconds on Windows."""
    if os.name != "nt":
        return None, None
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)]+[
            (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    function = ctypes.windll.psapi.GetProcessMemoryInfo
    function.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    function.restype = wintypes.BOOL
    handle = wintypes.HANDLE(int(process._handle))
    peak = int(counters.PeakWorkingSetSize) if function(handle, ctypes.byref(counters), counters.cb) else None
    class FileTime(ctypes.Structure):
        _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]
    creation, exit_time, kernel, user = FileTime(), FileTime(), FileTime(), FileTime()
    times = ctypes.windll.kernel32.GetProcessTimes
    times.argtypes = [wintypes.HANDLE]+[ctypes.POINTER(FileTime)]*4
    times.restype = wintypes.BOOL
    cpu = None
    if times(handle, ctypes.byref(creation), ctypes.byref(exit_time), ctypes.byref(kernel), ctypes.byref(user)):
        cpu = ((kernel.high << 32)+kernel.low+(user.high << 32)+user.low)/1e7
    return peak, cpu


def checkpoint_clock(name, digest=None):
    """Read only the small committed state, without loading chain histories."""
    path = ROOT/"checkpoints"/(name+".pkl")
    model_pointer = path.with_suffix(path.suffix+".model.json")
    if model_pointer.exists():
        record = json.loads(model_pointer.read_text())
        if digest is not None and record["configuration_digest"] != digest:
            raise ValueError("Model resource-clock configuration mismatch")
        return record["wall_seconds"], record["CPU_seconds"]
    pointer = path.with_suffix(".pkl.index.json")
    if not pointer.exists():
        return 0., 0.
    manifest = json.loads(pointer.read_text())
    if digest is not None and manifest["configuration_digest"] != digest:
        raise ValueError("Sampler resource-clock configuration mismatch")
    directory = path.parent/(path.stem+"_chunks")
    location = directory/manifest["state_file"]
    if not location.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Checkpoint clock escaped its experiment directory")
    from src.stats.gp_nonvar_support import file_hash
    if file_hash(location) != manifest["state_SHA256"]:
        raise ValueError("Checkpoint clock state integrity failed")
    with location.open("rb") as handle:
        envelope = pickle.load(handle)
    if envelope["configuration_digest"] != manifest["configuration_digest"]:
        raise ValueError("Checkpoint clock configuration mismatch")
    state = envelope["value"]
    return state.get("wall_seconds", 0.), state.get("CPU_seconds", 0.)


def completed_resource_verdict(saved, digest, path, wall_limit, RAM_limit, observed_wall=0., observed_peak=0):
    decision = json.loads(path.read_text()) if path.exists() else {}
    if decision and decision["configuration_digest"] != digest:
        raise ValueError("Resource-decision configuration mismatch")
    wall = max(observed_wall, saved["wall_seconds"], saved["value"].get("wall_seconds", 0.), decision.get("wall_seconds", 0.))
    peak = max(observed_peak, saved["process_lifetime_peak_RAM_bytes"], decision.get("peak_RAM_bytes", 0))
    reason = decision.get("resource_reason") or saved["value"].get("resource_reason")
    if reason is None:
        reason = "wall_time_cap" if wall > wall_limit else "peak_RAM_cap" if peak > RAM_limit else None
    decision.update(configuration_digest=digest, wall_seconds=wall, peak_RAM_bytes=peak,
        resource_reason=reason, resource_status=("RESOURCE_EXHAUSTED" if reason == "platform_memory_exhausted" else
                                              "RESOURCE_CAP_REACHED" if reason else "WITHIN_CAPS"),
        wall_limit_seconds=wall_limit, RAM_limit_bytes=RAM_limit)
    atomic_json(decision, path)
    return {**saved, "value": {**saved["value"], "passed": False, **decision}} if reason else saved


def run_capped_job(name, digest, job, wall_limit, RAM_limit, module="src.stats.gp_nonvar_worker"):
    artifact = ROOT/"artifacts"/(name+".pkl")
    directory = ROOT/"stage_3_realistic_meg_scaling"/"logs"
    directory.mkdir(exist_ok=True)
    decision_path = directory/(name+"_resource.json")
    clock_path = directory/(name+"_clock.json")
    saved = checkpoint_load(artifact, digest)
    if saved is not None:
        return completed_resource_verdict(saved, digest, decision_path, wall_limit, RAM_limit)
    location = ROOT/"checkpoints"/(name+"_job.json")
    atomic_json({**job, "name": name, "digest": digest}, location)
    log = directory/(name+".log")
    # Standard latent runners use this canonical checkpoint name.
    checkpoint_name = job.get("clock_checkpoint_name", f"{job.get('stage', '1')}_{job['network']}_{job['prior']}_{job['method']}")
    prior_wall, prior_cpu = checkpoint_clock(checkpoint_name, digest)
    if clock_path.exists():
        clock = json.loads(clock_path.read_text())
        if clock["configuration_digest"] != digest:
            raise ValueError("Resource-clock configuration mismatch")
        prior_wall = max(prior_wall, clock["wall_seconds"])
        prior_cpu = max(prior_cpu, clock.get("CPU_seconds") or 0.)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    started, peak, cpu, reason = time.perf_counter(), 0, None, None
    with log.open("a", encoding="utf8") as output:
        process = subprocess.Popen([sys.executable, "-u", "-m", module, str(location)],
            stdout=output, stderr=subprocess.STDOUT, creationflags=flags)
        announced, published_clock = 0, prior_wall-10
        while process.poll() is None:
            sample_peak, sample_cpu = process_usage(process)
            peak = max(peak, sample_peak or 0)
            cpu = sample_cpu if sample_cpu is not None else cpu
            elapsed = prior_wall+time.perf_counter()-started
            if elapsed-published_clock >= 10:
                atomic_json({"configuration_digest": digest, "wall_seconds": elapsed,
                    "CPU_seconds": None if cpu is None else prior_cpu+cpu}, clock_path)
                published_clock = elapsed
            if elapsed > wall_limit:
                reason = "wall_time_cap"
            elif peak > RAM_limit:
                reason = "peak_RAM_cap"
            if reason:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
                break
            if int(elapsed//60) > announced:
                announced = int(elapsed//60)
                print(f"37B {name} elapsed={elapsed/3600:.3f} h peak_RAM={peak/2**30:.3f} GiB", flush=True)
            time.sleep(2)
        return_code = process.wait()
        sample_peak, sample_cpu = process_usage(process)
        peak = max(peak, sample_peak or 0)
        cpu = sample_cpu if sample_cpu is not None else cpu
    elapsed = prior_wall+time.perf_counter()-started
    atomic_json({"configuration_digest": digest, "wall_seconds": elapsed,
                "CPU_seconds": None if cpu is None else prior_cpu+cpu}, clock_path)
    if reason is None and elapsed > wall_limit:
        reason = "wall_time_cap"
    if reason is None and peak > RAM_limit:
        reason = "peak_RAM_cap"
    if reason is None and return_code != 0:
        detail = log.read_text(encoding="utf8", errors="replace")[-12000:]
        if any(word in detail.lower() for word in ("memoryerror", "out of memory", "bad_alloc", "resource_exhausted")):
            reason = "platform_memory_exhausted"
        else:
            raise RuntimeError(f"37B isolated job failed; checkpoint retained: {name}\n{detail[-4000:]}")
    if reason:
        decision = {"configuration_digest": digest, "resource_reason": reason,
            "resource_status": "RESOURCE_EXHAUSTED" if reason == "platform_memory_exhausted" else "RESOURCE_CAP_REACHED",
            "wall_seconds": elapsed, "peak_RAM_bytes": peak, "wall_limit_seconds": wall_limit,
            "RAM_limit_bytes": RAM_limit, "log": str(log)}
        atomic_json(decision, decision_path)
        # A result that finished just beyond a cap stays immutable; promotion
        # uses this explicit resource decision rather than rewriting raw draws.
        completed = checkpoint_load(artifact, digest)
        if completed is not None:
            return {**completed, "value": {**completed["value"], "passed": False, **decision}}
        value = {"passed": False, "resource_status": "RESOURCE_CAP_REACHED" if reason != "platform_memory_exhausted" else "RESOURCE_EXHAUSTED",
            "resource_reason": reason, "wall_seconds": elapsed, "CPU_seconds": None if cpu is None else prior_cpu+cpu,
            "diagnostics": {"convergence_passed": False, "posterior_stability_qualified": False,
                            "execution_status": "RESOURCE_CAP_REACHED"}, "log": str(log)}
        saved = {"value": value, "wall_seconds": elapsed, "CPU_seconds": value["CPU_seconds"],
                 "process_lifetime_peak_RAM_bytes": peak}
        checkpoint_save(saved, artifact, digest)
        return saved
    saved = checkpoint_load(artifact, digest)
    if saved is None:
        raise RuntimeError(f"Successful job did not publish its immutable artifact: {name}")
    return completed_resource_verdict(saved, digest, decision_path, wall_limit, RAM_limit, elapsed, peak)

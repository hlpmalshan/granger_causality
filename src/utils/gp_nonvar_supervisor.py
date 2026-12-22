"""Finish 37B after disjoint bootstrap jobs, without overlapping cached units.

The public experiment remains the sole final dispatcher and report writer.
This supervisor only coordinates existing jobs and resumes that dispatcher.
"""
from src.utils.gp_nonvar_environment import configure
configure()
import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import pandas as pd
from src.stats.gp_nonvar_support import ROOT, numerical_configuration, atomic_json


def process_identity(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return {"alive": True, "creation_ticks": None}
        except ProcessLookupError:
            return {"alive": False, "creation_ticks": None}
    from ctypes import wintypes
    class FileTime(ctypes.Structure):
        _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return {"alive": None if kernel.GetLastError() == 5 else False, "creation_ticks": None}
    try:
        creation, exit_time, ktime, utime = FileTime(), FileTime(), FileTime(), FileTime()
        times = kernel.GetProcessTimes
        times.argtypes = [wintypes.HANDLE]+[ctypes.POINTER(FileTime)]*4
        times.restype = wintypes.BOOL
        exit_code = wintypes.DWORD()
        code = kernel.GetExitCodeProcess
        code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        code.restype = wintypes.BOOL
        if not times(handle, ctypes.byref(creation), ctypes.byref(exit_time), ctypes.byref(ktime), ctypes.byref(utime)) or not code(handle, ctypes.byref(exit_code)):
            return {"alive": None, "creation_ticks": None}
        return {"alive": exit_code.value == 259, "creation_ticks": (creation.high << 32)+creation.low}
    finally:
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle(handle)


def _rows_complete(path, columns, expected):
    if not path.exists():
        return False
    frame = pd.read_csv(path)
    return all(c in frame for c in columns) and set(map(tuple, frame[list(columns)].itertuples(index=False, name=None))) == expected


def bootstrap_ready(config):
    artifacts = ROOT/"artifacts"
    stage0 = ROOT/"stage_0_oracle_validation"
    stage1 = ROOT/"stage_1_reduced_latent_comparison"
    A = all((artifacts/f"0A_{n}_{p}_{method}.pkl").exists() for n in config["oracle_networks"]
            for p in ("IND", "GP-FIXED") for method in ("NUTS", "ESS"))
    B_gate = stage0/"nuts_oracle_gate.json"
    B = B_gate.exists()
    N = False
    if B:
        gate = json.loads(B_gate.read_text())
        N = not gate["qualified_0B"] or _rows_complete(stage1/"precomputed_NUTS_fidelity.csv", ("anchor", "prior"),
            {(n, p) for n in config["reduced_anchors"] for p in ("IND", "GP-FIXED", "GP-THETA")})
    L = _rows_complete(stage1/"precomputed_laplace_theta_fidelity.csv", ("anchor",), {(n,) for n in config["reduced_anchors"]})
    return bool(A and B and N and L)


def status(state, **fields):
    atomic_json({"execution_status": state, "updated_UTC": datetime.now(timezone.utc).isoformat(), **fields},
                ROOT/"orchestration_status.json")


@contextmanager
def supervisor_lock(path):
    """One dispatcher owner; operating-system locks release after a crash."""
    handle = Path(path).open("a+b")
    if handle.seek(0, 2) == 0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError("A 37B supervisor is already running; its work is preserved")
    try:
        yield
    finally:
        handle.seek(0)
        if os.name == "nt":
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-pid", type=int, action="append", default=[])
    args = parser.parse_args()
    if (ROOT/"_COMPLETED.json").exists():
        print(json.loads((ROOT/"_COMPLETED.json").read_text())["primary_status"], flush=True)
        return
    with supervisor_lock(ROOT/"_SUPERVISOR.lock"):
        try:
            supervise(args)
        except Exception as error:
            if not (ROOT/"_COMPLETED.json").exists():
                status("FAILED_WITH_CHECKPOINTS_RETAINED", error_type=type(error).__name__, detail=str(error))
            raise


def supervise(args):
    config = numerical_configuration()
    if json.loads((ROOT/"experiment_config.json").read_text()) != config:
        raise ValueError("37B supervisor configuration mismatch")
    registry = ROOT/"bootstrap_coordination.json"
    if args.bootstrap_pid:
        original = {pid: process_identity(pid) for pid in args.bootstrap_pid}
    elif registry.exists():
        original = {int(pid): value for pid, value in json.loads(registry.read_text())["bootstrap_processes"].items()}
    else:
        original = {}
    atomic_json({"bootstrap_processes": original, "reason": "wait for disjoint precomputation to finish before public dispatcher"},
                ROOT/"bootstrap_coordination.json")
    while not bootstrap_ready(config):
        current = {pid: process_identity(pid) for pid in original}
        alive = []
        for pid, value in current.items():
            old = original[pid]
            same = old["creation_ticks"] is None or value["creation_ticks"] == old["creation_ticks"]
            alive.append(value["alive"] if same else False)
        if not original or all(value is False for value in alive):
            break  # The dispatcher safely resumes any incomplete work units.
        counts = {"oracle_A_completed_units": len(list((ROOT/"artifacts").glob("0A_*.pkl"))),
            "oracle_B_NUTS_completed_units": len(list((ROOT/"artifacts").glob("0B_*_NUTS.pkl"))),
            "reduced_NUTS_completed_units": len(list((ROOT/"artifacts").glob("1_*_NUTS.pkl"))),
            "integrated_Laplace_completed_cases": len(list((ROOT/"artifacts").glob("1_*_GP-THETA_LAPLACE.pkl")))}
        status("WAITING_FOR_DISJOINT_PRECOMPUTATION", process_states=current, **counts)
        print(f"37B bootstrap progress: {counts}", flush=True)
        time.sleep(30)
    log = ROOT/"gated_execution.log"
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    while True:
        status("RUNNING_PUBLIC_GATED_DISPATCHER", log=str(log))
        with log.open("a", encoding="utf8") as handle:
            process = subprocess.Popen([sys.executable, "-u", "-m", "experiments.experiment_37b_nonvariational_gp_latent_varx"],
                                       stdout=handle, stderr=subprocess.STDOUT, creationflags=flags)
            status("RUNNING_PUBLIC_GATED_DISPATCHER", log=str(log), dispatcher_pid=process.pid,
                   dispatcher_identity=process_identity(process.pid))
            return_code = process.wait()
        if return_code:
            detail = log.read_text(encoding="utf8", errors="replace")[-6000:]
            status("FAILED_WITH_CHECKPOINTS_RETAINED", return_code=return_code, log=str(log), detail=detail)
            raise RuntimeError(f"37B dispatcher failed; valid checkpoints preserved. See {log}")
        marker = ROOT/"_COMPLETED.json"
        if marker.exists():
            completion = json.loads(marker.read_text())
            status("COMPLETED_SCIENTIFIC_STOP", primary_status=completion["primary_status"],
                   all_requested_stages_executed=completion["all_requested_stages_executed"])
            print(completion["primary_status"], flush=True)
            return
        progress = json.loads((ROOT/"progress_status.json").read_text())
        if progress.get("execution_status") != "WAITING_FOR_SCREENING_ANCHOR_CLARIFICATION":
            status("INCOMPLETE_WITH_CHECKPOINTS_RETAINED", progress=progress)
            raise RuntimeError("37B dispatcher returned without a scientific stop or explicit pending-input state")
        status("WAITING_FOR_SCREENING_ANCHOR_CLARIFICATION", completed_substages=["3A", "3B"])
        while not screening_choice_ready(ROOT/"screen_anchor_selection.json"):
            time.sleep(30)


def screening_choice_ready(path):
    try:
        return json.loads(Path(path).read_text()).get("anchor") in ("initial_IND", "converged_IND")
    except (FileNotFoundError, json.JSONDecodeError):
        return False


if __name__ == "__main__":
    main()

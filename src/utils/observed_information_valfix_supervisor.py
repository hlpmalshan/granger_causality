"""Only production mutation: exclusive creation of its existing STOP file.

Completion means the digest-bound full primary artifact written by
primary_network AFTER all rows, evaluate_bundle and frozen-array checks.
No row count or progress CSV is used as the completion trigger.
"""
import ctypes
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone

from src.ssm.meg_leadfield_assets import file_hash
from src.utils.edge_uq_experiment_support import atomic_json, checkpoint_load, configuration_digest

PARENT = Path("results/experiment_36d_observed_information_repair")
OUTPUT = PARENT/"diagnostics/valfix_360100"
PROTECTED_SOURCES = (
    "experiments/experiment_36d_observed_information_repair.py",
    "src/stats/observed_information_fd.py", "src/stats/observed_information_workflow.py",
    "src/stats/observed_information_reporting.py", "src/stats/edge_orthogonal_uq.py",
    "src/ssm/kalman_varx_p.py", "src/stats/likelihood_curvature_diagnostic.py",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def fingerprint(paths):
    return {str(Path(p)): file_hash(p) for p in sorted(set(map(str, paths)))}


def verify_fingerprints(saved):
    return {p: Path(p).is_file() and file_hash(p) == expected for p, expected in saved.items()}


def primary_artifact(root):
    return Path(root)/"artifacts/primary_360100.pkl"


def completed_primary(root, config):
    pack = checkpoint_load(primary_artifact(root), configuration_digest(config))
    if pack is None:
        return None
    if (pack["meta"]["true_network_id"] != 360100 or not pack["frozen_arrays_unchanged"]
            or sorted(r["target"] for r in pack["rows"]) != list(range(config["M_x"]))
            or not all(k in pack for k in ("evaluations", "metrics", "center", "point"))):
        raise ValueError("Malformed full-network primary artifact; manual review required")
    return pack


def request_stop_if_complete(root, config):
    if completed_primary(root, config) is None:
        return None
    detected = now()
    stop = Path(root)/"STOP"
    try:
        # Never rewrite a control file already placed by the user.
        with stop.open("x", encoding="utf8") as handle:
            handle.write("36D-VALFIX: primary_360100 complete; human decision required before resume.\n")
    except FileExistsError:
        pass
    return {"completion_detected_at": detected, "STOP_requested_at": now(),
            "STOP_path": str(stop), "preserved_primary_artifact": str(primary_artifact(root))}


def stop_signature(root):
    path = Path(root)/"_STOPPED.json"
    return (path.stat().st_mtime_ns, path.read_bytes()) if path.is_file() else None


def fresh_stop_ack(root, previous, process_exited):
    path = Path(root)/"_STOPPED.json"
    if not process_exited or not path.is_file():
        return False
    if previous is not None and stop_signature(root) == previous:
        return False
    return json.loads(path.read_text(encoding="utf8")).get("status") == "interrupted"


class WindowsProcess:
    """Pin one process identity without kill/suspend/debug rights or PID reuse."""
    def __init__(self, pid):
        if os.name != "nt":
            raise RuntimeError("This supervisor requires Windows process handles")
        from ctypes import wintypes
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        self.kernel.OpenProcess.restype = wintypes.HANDLE
        self.kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        self.kernel.WaitForSingleObject.restype = wintypes.DWORD
        self.kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.handle = self.kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "Cannot identify the live production PID")
        if self.exited():
            self.close()
            raise RuntimeError("Production PID already exited; no monitor started")

    def exited(self):
        value = self.kernel.WaitForSingleObject(self.handle, 0)
        if value not in (0, 258):
            raise OSError(ctypes.get_last_error(), "Cannot inspect process exit")
        return value == 0

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def checkpoint_inventory(root, network=360101):
    base = Path(root)/f"checkpoints/PRIMARY/network_{network}"
    # Atomic final filenames only; ignore transient .tmp files.
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in base.rglob("*.pkl")}


def protected_inputs(root, config):
    source = next(s for s in config["sources"] if s["true_network_id"] == 360100)
    paths = [Path(p) for p in PROTECTED_SOURCES]
    paths += [Path(p) for p in config["source_hashes"] if Path(p).suffix == ".py"]
    paths += [Path(root)/"experiment_config.json", PARENT/"experiment_config.json",
              Path(source["base_path"]), Path(source["uq_path"]), Path(source["artifact"]),
              Path(source["summary_path"]), Path(config["source_36c"])/"C_synthetic_meg.npy",
              Path(config["source_36c"])/"R0.npy"]
    paths += list((Path(root)/"checkpoints/PRIMARY/network_360100").rglob("*.pkl"))
    paths += list((PARENT/"diagnostics/likelihood_curvature_360100").glob("*.json"))
    return paths


def resume_command(root):
    root = Path(root)
    flags = " --resume-precision" if root.name == "precision_continuation" else ""
    cwd = str(Path.cwd()).replace("'", "''")
    stop = str(root/"STOP").replace("'", "''")
    return (f"Set-Location -LiteralPath '{cwd}'; Remove-Item -LiteralPath '{stop}' -ErrorAction Stop; "
            f"if ($?) {{ python -m experiments.experiment_36d_observed_information_repair{flags} --workers 2 }}")


def supervise(root, pid, poll_seconds=1., output=OUTPUT, process_factory=WindowsProcess,
              sleep=time.sleep, validate=None):
    # Lazy scientific imports keep the supervisor idle until the production exit.
    from experiments.diagnose_36d_likelihood_curvature import isolated_priority
    from src.stats.observed_information_valfix import assert_frozen_rules, run_valfix, failure_report
    root, output = Path(root), Path(output)
    if root.resolve() not in (PARENT.resolve(), (PARENT/"precision_continuation").resolve()):
        raise ValueError("Expected the original or precision-continuation 36D root")
    config = json.loads((root/"experiment_config.json").read_text(encoding="utf8"))
    assert_frozen_rules(config)
    if (output/"_COMPLETED.json").exists():
        print(json.loads((output/"valfix_decision.json").read_text())["recommendation"], flush=True)
        return
    priority = isolated_priority()
    output.mkdir(parents=True, exist_ok=True)
    lock = output/"supervisor.lock"
    with lock.open("x", encoding="utf8") as handle:
        handle.write(f"supervisor_pid={os.getpid()} production_pid={pid}\n")
    process = None
    try:
        process = process_factory(pid)
        manifest = output/"monitor_manifest.json"
        if manifest.exists():
            state = json.loads(manifest.read_text(encoding="utf8"))
            if state["production_root"] != str(root) or state["production_pid"] != pid:
                raise ValueError("Existing monitor manifest belongs to a different process/root")
            if not all(verify_fingerprints(state["protected_inputs"]).values()):
                raise ValueError("Previously protected inputs changed")
        else:
            state = {"production_root": str(root), "production_pid": pid, "started_at": now(),
                     "priority": priority, "protected_inputs": fingerprint(protected_inputs(root, config)),
                     "initial_360101_inventory": checkpoint_inventory(root),
                     "resume_command_do_not_execute": resume_command(root)}
            atomic_json(state, manifest)
        prior_stop = stop_signature(root)
        print(f"36D supervisor: waiting for atomic primary_360100 artifact; {priority}. "
              "No automatic resume.", flush=True)
        while "STOP_requested_at" not in state:
            event = request_stop_if_complete(root, config)
            if event:
                state.update(event)
                state["360101_inventory_at_detection"] = checkpoint_inventory(root)
                atomic_json(state, manifest)
                print("360100 complete. STOP requested; waiting for acknowledgment and production exit.", flush=True)
                break
            if process.exited():
                raise RuntimeError("Production exited before the full 360100 artifact was saved")
            sleep(poll_seconds)
        while True:
            exited = process.exited()
            if fresh_stop_ack(root, prior_stop, exited):
                break
            if exited:
                raise RuntimeError("Production exited without a fresh graceful-stop acknowledgment")
            sleep(poll_seconds)
        state["production_state"] = "PAUSED_AFTER_360100"
        state["stop_acknowledged_at"] = now()
        inventory = checkpoint_inventory(root)
        state["360101_inventory_after_stop"] = inventory
        initial = state["initial_360101_inventory"]
        state["new_360101_work_before_stop"] = sorted(p for p,t in inventory.items() if initial.get(p) != t)
        # Protect all production outputs now that the producer has exited.
        production = [p for p in root.rglob("*") if p.is_file()
                      and "diagnostics" not in p.relative_to(root).parts and p.name != "STOP"]
        state["paused_production_hashes"] = fingerprint(production)
        atomic_json(state, manifest)
        (validate or run_valfix)(root, config, output, state)
    except Exception as error:
        failure_report(output, str(error), resume_command(root))
        raise
    finally:
        if process is not None:
            process.close()
        lock.unlink()  # only our diagnostics lock, never STOP or production checkpoints

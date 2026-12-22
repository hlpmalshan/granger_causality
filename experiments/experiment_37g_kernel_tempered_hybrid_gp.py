"""37G: fixed-support kernel tempering, triage, development and confirmation."""
from src.utils.tempered_environment import configure
configure()
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import sys
from src.utils.tempered_progress import TemperedProgress


@contextmanager
def exclusive_run(path):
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
        raise RuntimeError("37G is already running; its progress and checkpoints are preserved")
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
    parser.add_argument("--validate-only", action="store_true", help="Verify configuration and historical lineage without launching fits")
    parser.add_argument("--diagnostic-only", action="store_true", help="Run Phase 0 using historical fits without launching new kernels")
    args = parser.parse_args()
    root = Path("results/experiment_37g_kernel_tempered_hybrid_gp")
    marker = root/"_COMPLETED.json"
    if marker.exists():
        print("37G completed: "+json.loads(marker.read_text())["primary_status"])
        return
    root.mkdir(parents=True, exist_ok=True)
    (root/"logs").mkdir(exist_ok=True)
    terminal = sys.stderr
    try:
        with exclusive_run(root/"_RUNNING.lock"), (root/"logs"/"execution.log").open("a", encoding="utf8") as log:
            with redirect_stdout(log), redirect_stderr(log), TemperedProgress(stream=terminal) as progress:
                from src.stats.tempered_workflow import run
                status = run(root, progress, validate_only=args.validate_only, diagnostic_only=args.diagnostic_only)
        print(f"37G: {status}. Details: {root/'logs'}")
    except KeyboardInterrupt:
        from src.utils.gp_nonvar_io import atomic_json
        atomic_json({"execution_status": "INTERRUPTED_WITH_CHECKPOINTS_RETAINED"}, root/"progress_status.json")
        print("37G interrupted; committed checkpoints retained. Run the same command to resume.")
        raise SystemExit(130)
    except Exception as error:
        from src.utils.gp_nonvar_io import atomic_json
        atomic_json({"execution_status": "INCOMPLETE_WITH_CHECKPOINTS_RETAINED", "reason": str(error).splitlines()[0]}, root/"progress_status.json")
        import traceback
        with (root/"logs"/"execution.log").open("a", encoding="utf8") as log:
            traceback.print_exc(file=log)
        print(f"37G stopped: {str(error).splitlines()[0]}. Checkpoints retained; see {root/'logs'/'execution.log'}.", file=terminal)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

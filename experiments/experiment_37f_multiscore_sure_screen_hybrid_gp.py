"""37F: zero-refit high-recall screen audit, then frozen-screen refits and confirmation."""
from src.utils.multiscore_environment import configure
configure()
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import sys
from src.utils.multiscore_progress import MultiscoreProgress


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
        raise RuntimeError("37F is already running; its progress and checkpoints are preserved")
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
    parser.add_argument("--audit-only", action="store_true", help="Run and freeze the zero-refit Phase-1 screen audit, without Phase-2 fitting")
    args = parser.parse_args()
    root = Path("results/experiment_37f_multiscore_sure_screen_hybrid_gp")
    marker = root/"_COMPLETED.json"
    if marker.exists():
        print("37F completed: "+json.loads(marker.read_text())["primary_status"])
        return
    root.mkdir(parents=True, exist_ok=True)
    (root/"logs").mkdir(exist_ok=True)
    terminal = sys.stderr
    try:
        with exclusive_run(root/"_RUNNING.lock"), (root/"logs"/"execution.log").open("a", encoding="utf8") as log:
            with redirect_stdout(log), redirect_stderr(log), MultiscoreProgress(stream=terminal) as progress:
                from src.stats.multiscore_workflow import run
                status = run(root, progress, validate_only=args.validate_only, audit_only=args.audit_only)
        print(f"37F: {status}. Details: {root/'logs'}")
    except KeyboardInterrupt:
        from src.utils.gp_nonvar_io import atomic_json
        atomic_json({"execution_status": "INTERRUPTED_WITH_CHECKPOINTS_RETAINED"}, root/"progress_status.json")
        print("37F interrupted; committed checkpoints retained. Run the same command to resume.")
        raise SystemExit(130)
    except Exception as error:
        from src.utils.gp_nonvar_io import atomic_json
        atomic_json({"execution_status": "INCOMPLETE_WITH_CHECKPOINTS_RETAINED", "reason": str(error).splitlines()[0]}, root/"progress_status.json")
        import traceback
        with (root/"logs"/"execution.log").open("a", encoding="utf8") as log:
            traceback.print_exc(file=log)
        print(f"37F stopped: {str(error).splitlines()[0]}. Checkpoints retained; see {root/'logs'/'execution.log'}.", file=terminal)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

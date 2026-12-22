"""37C: paired point estimation under realistic MEG geometry and scale."""
from src.utils.gp_moment_environment import configure
configure()
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import sys
from src.utils.gp_moment_progress import SingleLineProgress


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
        raise RuntimeError("37C is already running; its progress and checkpoints are preserved")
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
    args = parser.parse_args()
    root = Path("results/experiment_37c_gp_moment_realistic_meg_scale")
    marker = root/"_COMPLETED.json"
    if marker.exists():
        print("37C completed: "+json.loads(marker.read_text())["primary_status"])
        return
    root.mkdir(parents=True, exist_ok=True)
    (root/"logs").mkdir(exist_ok=True)
    terminal = sys.stderr
    try:
        with exclusive_run(root/"_RUNNING.lock"), (root/"logs"/"execution.log").open("a", encoding="utf8") as log:
            with redirect_stdout(log), redirect_stderr(log), SingleLineProgress(stream=terminal) as progress:
                from src.stats.gp_moment_meg_workflow import run
                status = run(root, progress, args.validate_only)
        print(f"37C: {status}. Details: {root/'logs'}")
    except KeyboardInterrupt:
        print("37C interrupted; committed checkpoints retained. Run the same command to resume.")
        raise SystemExit(130)
    except Exception as error:
        import traceback
        with (root/"logs"/"execution.log").open("a", encoding="utf8") as log:
            traceback.print_exc(file=log)
        print(f"37C stopped: {error}. Checkpoints retained; see {root/'logs'/'execution.log'}.", file=terminal)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

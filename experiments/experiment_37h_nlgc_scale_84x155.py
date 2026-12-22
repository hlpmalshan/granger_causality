"""37H: frozen 37G method at 84 sources / 155 sensors, with resource profiling."""
from src.utils.scale84_environment import configure
configure()
import argparse
from contextlib import contextmanager,redirect_stdout,redirect_stderr
import json
import os
from pathlib import Path
import sys
import traceback
import uuid


@contextmanager
def exclusive_run(path):
    handle=Path(path).open("a+b")
    if handle.seek(0,2)==0:
        handle.write(b"0")
        handle.flush()
    handle.seek(0)
    try:
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError("37H is already running; its checkpoints are preserved")
    try:
        yield
    finally:
        handle.seek(0)
        if os.name=="nt":
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:
            fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
        handle.close()


def execute(root,progress,validate_only=False):
    from src.stats.scale84_support import initialize,atomic_json,configuration,inventory
    from src.stats.scale84_benchmark import load_benchmark
    from src.stats.scale84_jobs import WorkUnitFailure
    from src.stats.scale84_workflow import Study
    from src.stats.scale84_reporting import finish
    from src.utils.pipeline_resource_monitor import PipelineResourceMonitor
    cfg,digest=initialize(root)
    benchmark=load_benchmark(root)
    if validate_only:
        progress.set("configuration and historical lineage verified")
        return "READY_TO_EXECUTE"
    atomic_json({"primary_status":"RUNNING","configuration_digest":digest,"all_requested_scale_fits_completed":False},root/"progress_status.json")
    session=root/"resources"/("coordinator_"+uuid.uuid4().hex[:12])
    monitor=PipelineResourceMonitor(session,experiment=cfg["experiment"],sampling_interval=cfg["monitor"]["sampling_interval"],
        heartbeat_seconds=cfg["monitor"]["heartbeat_seconds"],heartbeat=progress.heartbeat,
        status_path=root/"monitor_live.json",follow_status=True)
    atomic_json(json.loads((session/"resource_monitor_config.json").read_text()),root/"resource_monitor_config.json")
    study=Study(root,cfg,digest,monitor,progress,benchmark)
    unexpected=None
    try:
        with monitor.stage("RUN"):
            study.status=study.run()
    except WorkUnitFailure as error:
        study.status,study.reason=error.status,str(error)
    except BaseException as error:
        study.status="SCALE_84X155_INCOMPLETE"
        study.reason=f"{type(error).__name__}: {error}"
        unexpected=error
        traceback.print_exc()
    finally:
        monitor.finalize()
    finish(study)
    if configuration()!=cfg:
        raise ValueError("37H source/configuration changed during execution")
    before=json.loads((root/"historical_inventory.json").read_text())
    after=inventory(root)
    unchanged=before==after
    atomic_json({"passed":unchanged,"source_files":len(before["source_SHA256"]),
        "historical_result_files":len(before["result_size_mtime_ns"])},root/"historical_noninterference.json")
    if not unchanged:
        raise ValueError("Historical noninterference check failed; no completion marker written")
    complete=study.status!="SCALE_84X155_INCOMPLETE"
    result={"primary_status":study.status,"reason":study.reason,"historical_noninterference_passed":unchanged,
        "all_requested_scale_fits_completed":len(study.records["fits"])==27,
        "completed_method_fits":len(study.records["fits"]),"required_method_fits":27,
        "predeclared_stop":complete and len(study.records["fits"])<27,"configuration_digest":digest,
        "gates":study.gates,"checkpoints_retained":study.status in ("SCALE_84X155_INCOMPLETE","SCALE_84X155_COMPUTE_LIMITED","SCALE_84X155_NUMERICAL_FAILURE")}
    atomic_json(result,root/"progress_status.json")
    if complete:
        # Every report and lineage check has succeeded before terminal publication.
        atomic_json(result,root/"_COMPLETED.json")
        if not result["checkpoints_retained"]:
            from src.utils.edge_uq_experiment_support import remove_restart_checkpoints
            remove_restart_checkpoints(root)
    progress.set(study.status,study.done)
    if unexpected is not None:
        raise unexpected
    return study.status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only",action="store_true",help="Verify source/configuration and 37G inputs without generating 37H geometry or fits")
    args=parser.parse_args()
    root=Path("results/experiment_37h_nlgc_scale_84x155")
    terminal=sys.stderr
    root.mkdir(parents=True,exist_ok=True)
    (root/"logs").mkdir(exist_ok=True)
    try:
        with exclusive_run(root/"_RUNNING.lock"):
            if (root/"_COMPLETED.json").exists():
                from src.stats.scale84_support import initialize
                initialize(root)
                print("37H: "+json.loads((root/"_COMPLETED.json").read_text())["primary_status"])
                return
            from src.utils.scale84_progress import Scale84Progress
            with (root/"logs/execution.log").open("a",encoding="utf8") as log:
                with redirect_stdout(log),redirect_stderr(log),Scale84Progress(root,stream=terminal) as progress:
                    status=execute(root,progress,args.validate_only)
        print(f"37H: {status}. Report: {root/'execution_report.md'}")
    except BaseException as error:
        from src.utils.gp_nonvar_io import atomic_json
        atomic_json({"primary_status":"SCALE_84X155_INCOMPLETE","reason":str(error).splitlines()[0],
            "checkpoints_retained":True},root/"progress_status.json")
        with (root/"logs/execution.log").open("a",encoding="utf8") as log:
            traceback.print_exc(file=log)
        print(f"37H incomplete: {str(error).splitlines()[0]}. Saved work retained; see {root/'logs/execution.log'}",file=terminal)
        raise SystemExit(130 if isinstance(error,KeyboardInterrupt) else 1)


if __name__=="__main__":
    main()

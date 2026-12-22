"""38A paired GP-A robustness audit with point B and diagonal Q estimation."""
from src.utils.bq38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
from pathlib import Path
import sys
import time
import traceback
import uuid


def execute(root,progress,through='all',validate_only=False):
    from src.stats.bq38_support import initialize,configuration,atomic_json,verify_noninterference,IntegrityFailure
    from src.stats.bq38_workflow import Study,RegressionFailure
    from src.stats.bq38_jobs import ProductionFailure
    from src.stats.bq38_reporting import finish
    from src.utils.bq38_monitor import NuisanceMonitor,aggregate_resources
    start=time.perf_counter()
    signal=root/'checkpoints/GRACEFUL_STOP.json'
    if signal.exists():
        # Starting the same frozen command is explicit authorization to resume.
        signal.unlink()
    cfg,digest=initialize(root)
    monitor=NuisanceMonitor(root/'resources'/('coordinator_'+uuid.uuid4().hex[:12]),experiment=cfg['experiment'],
        sampling_interval=1.,heartbeat_seconds=30.,heartbeat=progress.heartbeat,
        status_path=root/'monitor_live.json',follow_status=True)
    study=Study(root,cfg,digest,monitor,progress)
    interrupted=None
    try:
        with monitor.stage('RUN'):
            if validate_only:
                study.preflight()
                study.status='38A_INPUTS_VERIFIED'
            else:
                study.status=study.run(through)
    except RegressionFailure as error:
        study.status,study.reason='38A_REGRESSION_FAILURE',str(error)
        atomic_json(dict(passed=False,reason=str(error)),root/'stage_0_regression/regression_gate.json')
    except ProductionFailure as error:
        if error.kind=='interrupted':
            study.status='38A_INCOMPLETE'
            interrupted=KeyboardInterrupt(str(error))
        else:
            study.status='ESTIMATED_BQ_NUMERICAL_FAILURE'
        study.reason=str(error)
        study.pilot.update(continue_to_full_ablation=False,failure_category=error.kind,reason=str(error))
    except IntegrityFailure as error:
        study.status,study.reason='38A_INPUT_INTEGRITY_FAILURE',str(error)
        interrupted=error
    except BaseException as error:
        study.status,study.reason='38A_INCOMPLETE',f'{type(error).__name__}: {error}'
        interrupted=error
        traceback.print_exc()
    finally:
        monitor.finalize()
    if validate_only and interrupted is None:
        study.save()
        aggregate_resources(root,[])
        verify_noninterference(root)
        atomic_json(dict(passed=True,configuration_digest=digest,new_fits_started=0),root/'preflight_validation.json')
        progress.set(study.status,0)
        return study.status
    resources=aggregate_resources(root,list(study.costs.values()))
    reporting=NuisanceMonitor(root/'resources'/('reporting_'+uuid.uuid4().hex[:12]),experiment=cfg['experiment'],
        sampling_interval=1.,heartbeat_seconds=30.,heartbeat=progress.heartbeat)
    try:
        with reporting.stage('RUN'):
            with reporting.stage('FINAL_AGGREGATION'):
                finish(study,resources)
    finally:
        reporting.finalize()
    # Resource totals must include reporting. Refresh only hashes of files that
    # aggregation replaces; no repeated bootstrap or plotting work is needed.
    aggregate_resources(root,list(study.costs.values()))
    integrity=json.loads((root/'output_integrity.json').read_text())
    from src.stats.bq38_support import file_hash
    for row in integrity['files']:
        row['SHA256']=file_hash(row['path'])
    atomic_json(integrity,root/'output_integrity.json')
    if configuration()!=cfg:
        raise IntegrityFailure('38A source/configuration changed during execution')
    verify_noninterference(root)
    atomic_json(dict(passed=True),root/'historical_noninterference.json')
    result=dict(primary_status=study.status,reason=study.reason,configuration_digest=digest,
        completed_new_fits=len(study.completed),primary_results=len(study.evaluations),required_primary_results=108,
        all_requested_primary_results_completed=len(study.evaluations)==108,
        initialization_diagnostic_rows=len(study.initialization),historical_noninterference_passed=True,
        elapsed_seconds_this_session=time.perf_counter()-start,checkpoints_retained=True,through_stage=through)
    atomic_json(result,root/'terminal_status.json')
    staged=study.status in ('38A_REGRESSION_PASSED_READY_FOR_PILOT','38A_PILOT_PASSED_READY_FOR_FULL_ABLATION')
    if interrupted is None and not staged:
        atomic_json(result,root/'_COMPLETED.json')
        if len(study.evaluations)==108 and len(study.initialization)==6 and all(r.get('complete',False) for r in study.initialization):
            from src.utils.edge_uq_experiment_support import remove_restart_checkpoints
            remove_restart_checkpoints(root)
            result['checkpoints_retained']=False
            atomic_json(result,root/'terminal_status.json')
            atomic_json(result,root/'_COMPLETED.json')
    progress.set(study.status,len(study.completed))
    if interrupted is not None:
        interrupted.bq38_outputs_written=True
        raise interrupted
    return study.status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=('regression','pilot','all'),default='all')
    parser.add_argument('--validate-only',action='store_true',help='Verify all immutable inputs without fitting')
    parser.add_argument('--request-stop',action='store_true',help='Request an atomic checkpoint and stop at the next complete iteration')
    args=parser.parse_args()
    from src.stats.bq38_support import ROOT,configuration,atomic_json,IntegrityFailure
    from src.stats.oracle_boundary_support import exclusive_run
    from src.utils.bq38_progress import NuisanceProgress
    root=ROOT
    root.mkdir(parents=True,exist_ok=True)
    (root/'logs').mkdir(exist_ok=True)
    terminal=sys.stderr
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),root/'checkpoints/GRACEFUL_STOP.json')
        print('38A stop requested; the active fit will checkpoint at the next complete iteration.')
        return
    try:
        with exclusive_run(root/'_RUNNING.lock'),(root/'logs/execution.log').open('a',encoding='utf8') as log:
            with redirect_stdout(log),redirect_stderr(log):
                if (root/'_COMPLETED.json').exists():
                    if configuration()!=json.loads((root/'experiment_config.json').read_text()):
                        raise IntegrityFailure('Completed 38A configuration mismatch')
                    status=json.loads((root/'_COMPLETED.json').read_text())['primary_status']
                else:
                    with NuisanceProgress(root,stream=terminal) as progress:
                        status=execute(root,progress,args.through_stage,args.validate_only)
        print(f'38A: {status}. Outputs: {root}')
    except BaseException as error:
        if not getattr(error,'bq38_outputs_written',False):
            atomic_json(dict(primary_status='38A_INCOMPLETE',reason=str(error),checkpoints_retained=True),root/'progress_status.json')
        with (root/'logs/execution.log').open('a',encoding='utf8') as log:
            traceback.print_exc(file=log)
        print(f'38A stopped: {str(error).splitlines()[0]}. Checkpoints retained; see {root/"logs/execution.log"}',file=terminal)
        raise SystemExit(130 if isinstance(error,KeyboardInterrupt) else 1)


if __name__=='__main__':
    main()

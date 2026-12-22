"""37I: exact true-model oracle recovery, source-count boundary and controls."""
from src.utils.oracle_boundary_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
from pathlib import Path
import sys
import time
import traceback
import uuid


def execute(root,progress,validate_only=False):
    from src.stats.oracle_boundary_support import initialize,configuration,inventory,atomic_json,exclusive_run
    from src.stats.oracle_boundary_workflow import Study,ReproductionFailure
    from src.stats.oracle_boundary_jobs import ComputeLimit
    from src.stats.oracle_boundary_reporting import finish
    from src.utils.oracle_boundary_monitor import OracleResourceMonitor as PipelineResourceMonitor
    started=time.perf_counter()
    cfg,digest=initialize(root)
    if validate_only:
        return 'READY_TO_EXECUTE_ORACLE_ONLY'
    monitor=PipelineResourceMonitor(root/'resources'/('coordinator_'+uuid.uuid4().hex[:12]),experiment=cfg['experiment'],
        sampling_interval=1.,heartbeat_seconds=30.,heartbeat=progress.heartbeat,status_path=root/'monitor_live.json',follow_status=True)
    atomic_json(json.loads((monitor.output_dir/'resource_monitor_config.json').read_text()),root/'resource_monitor_config.json')
    study=Study(root,cfg,digest,monitor,progress)
    unexpected=None
    try:
        with monitor.stage('RUN'):
            study.status=study.run()
    except ComputeLimit as error:
        study.status='ORACLE_BOUNDARY_DIAGNOSTIC_COMPUTE_LIMITED'
        study.reason=str(error)
    except ReproductionFailure as error:
        study.status='37I_HISTORICAL_GEOMETRY_REPRODUCTION_FAILURE'
        study.reason=str(error)
    except BaseException as error:
        study.status='ORACLE_BOUNDARY_DIAGNOSTIC_INCOMPLETE'
        study.reason=f'{type(error).__name__}: {error}'
        unexpected=error
        traceback.print_exc()
    finally:
        monitor.finalize()
    study.elapsed_before_reporting=time.perf_counter()-started
    finish(study)
    if configuration()!=cfg:
        raise ValueError('37I source/configuration changed during execution')
    unchanged=json.loads((root/'historical_inventory.json').read_text())==inventory(root)
    atomic_json({'passed':unchanged},root/'historical_noninterference.json')
    if not unchanged:
        raise ValueError('Historical noninterference failed; no completion marker written')
    result={'primary_status':study.status,'reason':study.reason,'configuration_digest':digest,
        'completed_phases':study.phase,'completed_unique_oracle_passes':len(study.evaluations),
        'all_requested_phases_completed':study.phase==6,'production_estimator_fits':0,
        'historical_noninterference_passed':True,'elapsed_seconds_including_startup_reporting_integrity':time.perf_counter()-started,
        'gates':study.gates,'checkpoints_retained':study.status in ('ORACLE_BOUNDARY_DIAGNOSTIC_COMPUTE_LIMITED','ORACLE_BOUNDARY_DIAGNOSTIC_INCOMPLETE')}
    atomic_json(result,root/'progress_status.json')
    if unexpected is None:
        atomic_json(result,root/'_COMPLETED.json')
        if not result['checkpoints_retained']:
            from src.utils.edge_uq_experiment_support import remove_restart_checkpoints
            remove_restart_checkpoints(root)
    progress.set(study.status,study.phase)
    if unexpected is not None:
        raise unexpected
    return study.status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only',action='store_true',help='Check frozen configuration/lineage without running scientific units')
    args=parser.parse_args()
    from src.stats.oracle_boundary_support import ROOT,exclusive_run,initialize,atomic_json
    from src.utils.oracle_boundary_progress import OracleProgress
    root=ROOT
    root.mkdir(parents=True,exist_ok=True)
    (root/'logs').mkdir(exist_ok=True)
    terminal=sys.stderr
    try:
        with exclusive_run(root/'_RUNNING.lock'),(root/'logs/execution.log').open('a',encoding='utf8') as log:
            with redirect_stdout(log),redirect_stderr(log):
                if (root/'_COMPLETED.json').exists():
                    initialize(root)
                    status=json.loads((root/'_COMPLETED.json').read_text())['primary_status']
                else:
                    with OracleProgress(root,stream=terminal) as progress:
                        status=execute(root,progress,args.validate_only)
        print(f'37I: {status}. Report: {root/"execution_report.md"}')
    except BaseException as error:
        atomic_json({'primary_status':'ORACLE_BOUNDARY_DIAGNOSTIC_INCOMPLETE','reason':str(error),'checkpoints_retained':True},root/'progress_status.json')
        with (root/'logs/execution.log').open('a',encoding='utf8') as log:
            traceback.print_exc(file=log)
        print(f'37I incomplete: {str(error).splitlines()[0]}. Checkpoints retained; see {root/"logs/execution.log"}',file=terminal)
        raise SystemExit(130 if isinstance(error,KeyboardInterrupt) else 1)


if __name__=='__main__':
    main()

"""37K: storage-equivalent implementation of the frozen 37J production study."""
from src.utils.compact84_environment import configure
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
    from src.stats.compact84_support import initialize,configuration,inventory,atomic_json,IntegrityFailure
    from src.stats.compact84_workflow import Study
    from src.stats.compact84_jobs import ProductionFailure
    from src.stats.compact84_reporting import finish,refresh_and_integrity
    from src.utils.compact84_monitor import ProductionMonitor
    from src.utils.pipeline_resource_monitor import aggregate_resource_sessions
    started=time.perf_counter()
    cfg,digest=initialize(root)
    if not validate_only:
        from src.stats.compact84_equivalence import require_equivalence
        require_equivalence(root,cfg)
    monitor=ProductionMonitor(root/'resources'/('coordinator_'+uuid.uuid4().hex[:12]),experiment=cfg['experiment'],
        sampling_interval=1.,heartbeat_seconds=30.,heartbeat=progress.heartbeat,status_path=root/'monitor_live.json',follow_status=True)
    atomic_json(json.loads((monitor.output_dir/'resource_monitor_config.json').read_text()),root/'resource_monitor_config.json')
    study=Study(root,cfg,digest,monitor,progress)
    unexpected=None
    try:
        with monitor.stage('RUN'):
            if validate_only:
                study.preflight()
                study.status='READY_TO_RUN_37K'
            else:
                study.status=study.run()
    except IntegrityFailure as error:
        study.status,study.reason='37K_INPUT_INTEGRITY_FAILURE',str(error)
    except ProductionFailure as error:
        if error.kind=='interrupted':
            study.status='37K_INCOMPLETE'
            unexpected=KeyboardInterrupt(str(error))
        else:
            study.status='SCALE_84X155_PRODUCTION_COMPUTE_LIMITED' if error.kind=='compute' else 'SCALE_84X155_PRODUCTION_NUMERICAL_FAILURE'
        study.reason=str(error)
    except BaseException as error:
        study.status,study.reason='37K_INCOMPLETE',f'{type(error).__name__}: {error}'
        unexpected=error
        traceback.print_exc()
    finally:
        monitor.finalize()
    if validate_only and study.status=='READY_TO_RUN_37K':
        study.save()
        aggregate_resource_sessions(root)
        unchanged=json.loads((root/'historical_inventory.json').read_text())==inventory(root)
        if not unchanged:
            raise IntegrityFailure('Historical noninterference check failed during preflight')
        atomic_json({'passed':True,'mode':'preflight only','production_fits_started':0,'configuration_digest':digest},root/'preflight_validation.json')
        progress.set('READY_TO_RUN_37K; no production fits started',0)
        return study.status
    resources=aggregate_resource_sessions(root)
    # A second sequential sampler measures final reporting, after workers and
    # the main sampler have stopped. Never run two process-tree samplers together.
    reporting=ProductionMonitor(root/'resources'/('reporting_'+uuid.uuid4().hex[:12]),experiment=cfg['experiment'],
        sampling_interval=1.,heartbeat_seconds=30.,heartbeat=progress.heartbeat)
    try:
        with reporting.stage('RUN'):
            with reporting.stage('FINAL_AGGREGATION'):
                finish(study,resources)
    finally:
        reporting.finalize()
    resources=aggregate_resource_sessions(root)
    # Update the terminal progress metadata before its integrity hash is taken.
    study.save()
    refresh_and_integrity(study,resources)
    if configuration()!=cfg:
        raise IntegrityFailure('37K source/configuration changed during execution')
    unchanged=json.loads((root/'historical_inventory.json').read_text())==inventory(root)
    atomic_json({'passed':unchanged},root/'historical_noninterference.json')
    if not unchanged:
        raise IntegrityFailure('Historical noninterference failed; no completion marker written')
    result={'primary_status':study.status,'reason':study.reason,'configuration_digest':digest,
        'completed_fits':len(study.records['fits']),'completed_evaluations':len(study.records['evaluations']),'required_fits':27,
        'all_requested_fits_completed':len(study.records['fits'])==27 and len(study.records['evaluations'])==27,
        'historical_noninterference_passed':True,'elapsed_seconds_this_session':time.perf_counter()-started,
        'pilot_decision':study.pilot,'checkpoints_retained':study.status in ('37K_INCOMPLETE','SCALE_84X155_PRODUCTION_COMPUTE_LIMITED','SCALE_84X155_PRODUCTION_NUMERICAL_FAILURE')}
    # Keep progress_status.json unchanged after its hash is recorded above.
    atomic_json(result,root/'terminal_status.json')
    if unexpected is None:
        atomic_json(result,root/'_COMPLETED.json')
        if not result['checkpoints_retained']:
            from src.utils.edge_uq_experiment_support import remove_restart_checkpoints
            remove_restart_checkpoints(root)
    progress.set(study.status,study.done)
    if unexpected is not None:
        unexpected.prod84_outputs_written=True
        raise unexpected
    return study.status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only',action='store_true',help='Load/hash all nine historical datasets and oracle references; start no production fits')
    parser.add_argument('--check-equivalence',action='store_true',help='Compare with frozen 37J and benchmark two full-size updates; start no production fits')
    args=parser.parse_args()
    from src.stats.compact84_support import ROOT,configuration,lineage,atomic_json,IntegrityFailure
    from src.stats.oracle_boundary_support import exclusive_run
    from src.utils.compact84_progress import ProductionProgress
    root=ROOT
    root.mkdir(parents=True,exist_ok=True)
    (root/'logs').mkdir(exist_ok=True)
    terminal=sys.stderr
    try:
        with exclusive_run(root/'_RUNNING.lock'),(root/'logs/execution.log').open('a',encoding='utf8') as log:
            with redirect_stdout(log),redirect_stderr(log):
                if (root/'_COMPLETED.json').exists():
                    if configuration()!=json.loads((root/'experiment_config.json').read_text()):
                        raise IntegrityFailure('Completed 37K source/configuration no longer matches')
                    lineage()
                    status=json.loads((root/'_COMPLETED.json').read_text())['primary_status']
                else:
                    with ProductionProgress(root,stream=terminal) as progress:
                        if args.check_equivalence:
                            from src.stats.compact84_support import initialize
                            from src.stats.compact84_equivalence import run
                            cfg,digest=initialize(root)
                            run(root,cfg,digest,progress)
                            status='EQUIVALENCE_PASSED'
                        else:
                            status=execute(root,progress,args.validate_only)
        print(f'37K: {status}. Outputs: {root}')
    except BaseException as error:
        status='37K_INPUT_INTEGRITY_FAILURE' if isinstance(error,IntegrityFailure) else '37K_INCOMPLETE'
        if not getattr(error,'prod84_outputs_written',False):
            atomic_json({'primary_status':status,'reason':str(error),'checkpoints_retained':True},root/'progress_status.json')
            atomic_json({'passed':False,'reason':str(error),'completed_marker_written':False},root/'output_integrity.json')
        with (root/'logs/execution.log').open('a',encoding='utf8') as log:
            traceback.print_exc(file=log)
        print(f'37K stopped: {str(error).splitlines()[0]}. Saved work retained; see {root/"logs/execution.log"}',file=terminal)
        raise SystemExit(130 if isinstance(error,KeyboardInterrupt) else 1)


if __name__=='__main__':
    main()

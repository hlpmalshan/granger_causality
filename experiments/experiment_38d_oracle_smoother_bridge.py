"""38D: true/learned fixed posteriors, frozen-moment refits and state-error curves."""
from src.utils.brdg38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import sys
import traceback
import psutil
from src.utils.brdg38_environment import ROOT,CACHE
from src.stats.brdg38_support import inventory,configuration,initialize,verify_history
from src.stats.brdg38_validation import validate
from src.stats.brdg38_execution import Executor
from src.stats.brdg38_workflow import Study,prepare_manifest
from src.stats.brdg38_reporting import save_results
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.bq38_progress import NuisanceProgress
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(NuisanceProgress):
    def __init__(self,stream):
        super().__init__(ROOT,stream); self.total=198; self.task='38D inventory and bridge gates'

    def render(self):
        import shutil
        import time
        from src.utils.research_progress import duration
        with self.lock:
            columns=max(60,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            filled=int(14*min(1,self.done/198))
            prefix=f'38D [{"#"*filled}{"-"*(14-filled)}] {self.done}/198 '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)))
            self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,
        help='0 inventory; 1 unit/native preflight; 2 full endpoint bridge')
    parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38D graceful stop requested; complete work and the last completed inner iteration will be preserved.'); return
    terminal=sys.stderr
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(terminal) as progress:
            inventory(ROOT); cfg=configuration(ROOT); digest=configuration_digest(cfg)
            if (ROOT/'experiment_config.json').exists() and json.loads((ROOT/'experiment_config.json').read_text())!=cfg:
                raise ValueError('38D source/numerical configuration changed; saved work preserved')
            if (ROOT/'_COMPLETED.json').exists():
                verify_history(ROOT); print('38D already completed; outputs preserved.',file=terminal); return
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            executor=None; error=None; reason=None; status='INVENTORY_COMPLETE'
            try:
                if args.through_stage>=1:
                    validate(ROOT,cfg,digest,progress)
                    current,current_digest=initialize(ROOT)
                    if current!=cfg or current_digest!=digest:
                        raise ValueError('38D source/settings changed during preflight')
                    prepare_manifest(ROOT,cfg,digest); status='READY_TO_RUN'
                if args.through_stage>=2:
                    memory=psutil.virtual_memory()
                    workers=min(args.workers,2 if memory.available>=1536*1024**2 else 1)
                    atomic_json(dict(workers=workers,requested=args.workers,inner_threads=1,
                        available_RAM_bytes=memory.available,serial_below_available_GiB=1.5),ROOT/'selected_worker_count.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,cfg['solver'],workers,progress)
                    save_results(ROOT,cfg,digest,'RUNNING')
                    Study(ROOT,cfg,digest,executor,progress).run()
                    status='COMPLETED'
                if configuration(ROOT)!=cfg:
                    raise ValueError('Frozen 38D implementation changed during execution')
                verify_history(ROOT)
            except BaseException as failure:
                error=failure; reason=f'{type(failure).__name__}: {failure}'; status=getattr(failure,'category','VALIDATION_OR_EXECUTION_FAILURE')
                if executor is not None:
                    executor.request_stop(reason,status)
                traceback.print_exc()
            finally:
                if executor is not None:
                    executor.close()
                configure(); progress.set('saving bridge summaries and scientific figures')
                try:
                    diagnosis=save_results(ROOT,cfg,digest,status,reason,plots=True)
                    result=dict(execution_status=status,reason=reason,configuration_digest=digest,overall_diagnosis=diagnosis)
                    atomic_json(result,ROOT/'terminal_status.json')
                    if error is None and status=='COMPLETED':
                        counts=json.loads((ROOT/'progress_status.json').read_text())
                        if (counts['completed_single_E_steps'],counts['completed_new_refits'],counts['response_rows'])!=(36,162,180):
                            raise AssertionError('Full completion requires 36 posteriors, 162 refits and 180 response rows')
                        atomic_json(result,ROOT/'_COMPLETED.json')
                except BaseException as reporting_error:
                    if error is None:
                        error=reporting_error; reason=str(reporting_error)
                    atomic_json(dict(execution_status='REPORTING_FAILURE',reason=reason),ROOT/'terminal_status.json')
                    traceback.print_exc()
            if error is not None:
                print('38D stopped: '+reason,file=terminal); raise SystemExit(1)
    print(f'38D: {status}. Results: {ROOT}')
    if status=='COMPLETED':
        import pandas as pd
        fields=['rho_u','branch','state_MSE','A_self_RMSE','B_RMSE','H_u_NRMSE','GC_AUPRC','GC_NRMSE','gap_fraction_A_self','gap_fraction_GC_AUPRC']
        print(pd.read_csv(ROOT/'principal_branch_summary.csv')[fields].to_string(index=False))
        print('Rho sensitivity: '+str(ROOT/'rho_slope_ratio_summary.csv'))
        print('Mechanism diagnosis: '+diagnosis)


if __name__=='__main__':
    main()

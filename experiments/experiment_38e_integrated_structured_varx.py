"""38E: frozen offdiagonal GP-A + q20 TRF-B + provisional Q_FIX_010."""
from src.utils.intg38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
import psutil
from src.utils.intg38_environment import ROOT,CACHE
from src.stats.intg38_support import inventory,configuration,initialize,verify_history
from src.stats.intg38_validation import validate
from src.stats.intg38_execution import Executor
from src.stats.intg38_workflow import prepare,run
from src.stats.intg38_reporting import save_results
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=18,stream=stream); self.task='38E historical integrity and preflight'

    def render(self):
        with self.lock:
            columns=max(60,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            filled=int(14*min(1,self.done/18))
            prefix=f'38E [{"#"*filled}{"-"*(14-filled)}] {self.done}/18 GP fits '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)))
            self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,
        help='0 inventory; 1 validated preflight and historical references; 2 full 18-case experiment')
    parser.add_argument('--workers',type=int,choices=(1,2),default=1,
        help='one conservative worker by default; two remain subject to RAM and hard-paging safeguards')
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args(); ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38E graceful stop requested. Completed fits and complete-iteration checkpoints will be preserved.'); return
    terminal=sys.stderr
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(terminal) as progress:
            inventory(ROOT); cfg=configuration(ROOT); digest=configuration_digest(cfg)
            path=ROOT/'experiment_config.json'
            if path.exists() and json.loads(path.read_text())!=cfg:
                raise ValueError('38E source/numerical configuration changed; saved work preserved')
            if (ROOT/'_COMPLETED.json').exists():
                verify_history(ROOT); print('38E already completed; outputs preserved.',file=terminal); return
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            executor=None; error=None; reason=None; status='INVENTORY_COMPLETE'
            try:
                if args.through_stage>=1:
                    validate(ROOT,cfg,digest,progress)
                    actual,actual_digest=initialize(ROOT)
                    if actual!=cfg or actual_digest!=digest:
                        raise ValueError('38E source/settings changed during preflight')
                    prepare(ROOT,cfg,digest,progress); status='READY_TO_RUN'
                if args.through_stage>=2:
                    memory=psutil.virtual_memory()
                    workers=min(args.workers,2 if memory.available>=1536*1024**2 else 1)
                    atomic_json(dict(workers=workers,requested=args.workers,inner_threads=1,
                        available_RAM_bytes=memory.available,serial_below_available_GiB=1.5),ROOT/'selected_worker_count.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,cfg['solver'],workers,progress)
                    save_results(ROOT,cfg,digest,'RUNNING')
                    run(ROOT,cfg,digest,executor,progress,after_each=lambda:save_results(ROOT,cfg,digest,'RUNNING'))
                    status='COMPLETED'
                if configuration(ROOT)!=cfg:
                    raise ValueError('Frozen 38E implementation changed during execution')
                verify_history(ROOT)
            except BaseException as failure:
                error=failure; reason=f'{type(failure).__name__}: {failure}'
                status=getattr(failure,'category','VALIDATION_OR_EXECUTION_FAILURE')
                if executor is not None:
                    executor.request_stop(reason,status)
                traceback.print_exc()
            finally:
                if executor is not None:
                    executor.close()
                configure(); progress.set('saving integrated-estimator summaries')
                try:
                    diagnosis=save_results(ROOT,cfg,digest,status,reason,plots=True)
                    result=dict(execution_status=status,reason=reason,configuration_digest=digest,overall_diagnosis=diagnosis)
                    atomic_json(result,ROOT/'terminal_status.json')
                    if error is None and status=='COMPLETED':
                        counts=json.loads((ROOT/'progress_status.json').read_text())
                        if counts['completed_GP_fits']!=18:
                            raise AssertionError('Completion requires all 18 integrated GP fits')
                        atomic_json(result,ROOT/'_COMPLETED.json')
                except BaseException as reporting_error:
                    if error is None:
                        error=reporting_error; reason=str(reporting_error)
                    atomic_json(dict(execution_status='REPORTING_FAILURE',reason=reason),ROOT/'terminal_status.json')
                    traceback.print_exc()
            if error is not None:
                print('38E stopped: '+reason,file=terminal); raise SystemExit(1)
    print(f'38E: {status}. Results: {ROOT}')
    if status=='COMPLETED':
        import pandas as pd
        fields=['rho_u','method','A_active_RMSE','A_self_RMSE','B_RMSE','H_u_NRMSE','Q_RMSE','state_MSE',
            'GC_AUPRC','GC_NRMSE','A_coverage_95_active','A_coverage_95_self','A_coverage_95_zero',
            'z_error_SD_active','A_interval_width_active_mean']
        print(pd.read_csv(ROOT/'rho_group_summary.csv')[fields].to_string(index=False))
        print(pd.read_csv(ROOT/'gap_closure_summary.csv').query("aggregation == 'ratio of rho group means; unclipped'").to_string(index=False))
        print('TECHNICAL VALIDITY and OVERALL 38E DIAGNOSIS: '+diagnosis)


if __name__=='__main__':
    main()

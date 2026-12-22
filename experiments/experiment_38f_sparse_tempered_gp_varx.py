"""38F continuation: frozen screen/tempered GP/staged TRF-Q, with LGC deferred."""
from src.utils.spgp38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
import psutil
from src.utils.spgp38_environment import ROOT,CACHE
from src.stats.spgp38_support import inventory,configuration,initialize,verify_history
from src.stats.spgp38_validation import validate
from src.stats.spgp38_workflow import Study,select_kernel
from src.stats.spgp38_resume import import_completed
from src.stats.spgp38_execution import Executor
from src.stats.spgp38_reporting import save_results
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=132,stream=stream); self.task='38F no-LGC revision: reuse and native preflight'

    def render(self):
        with self.lock:
            columns=max(60,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            filled=int(14*min(1,self.done/self.total))
            prefix=f'38F [{"#"*filled}{"-"*(14-filled)}] {self.done}/{self.total} units '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)))
            self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,help='0 inventory; 1 preflight only; 2 full gated development/confirmation')
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args(); ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38F graceful stop requested; complete iterations, support and completed work will be preserved.'); return
    terminal=sys.stderr
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(terminal) as progress:
            inventory(ROOT); cfg=configuration(ROOT); digest=configuration_digest(cfg)
            p=ROOT/'experiment_config.json'
            if p.exists() and json.loads(p.read_text())!=cfg:
                raise ValueError('38F source/numerical configuration changed; prior work preserved')
            if (ROOT/'_COMPLETED.json').exists() or (ROOT/'_GATE_CLOSED.json').exists():
                verify_history(ROOT); print('38F already finished its prescribed workflow; outputs preserved.',file=terminal); return
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            executor=None; error=None; reason=None; status='INVENTORY_COMPLETE'
            try:
                if args.through_stage>=1:
                    progress.set('validating and reusing prior fits; no estimator refitting')
                    reuse=import_completed(ROOT,cfg,digest)
                    progress.done=reuse['reused_fits']
                    validate(ROOT,cfg,digest,progress)
                    actual,actual_digest=initialize(ROOT)
                    if actual!=cfg or actual_digest!=digest:
                        raise ValueError('38F implementation changed during preflight')
                    Study(ROOT,cfg,digest,None,progress).data('DEV')
                    selection=select_kernel(ROOT,cfg,digest)
                    status='READY_TO_RUN' if selection['selected'] else 'TRIAGE_NO_SURVIVOR'
                if args.through_stage>=2:
                    memory=psutil.virtual_memory(); workers=min(args.workers,2 if memory.available>=1536*1024**2 else 1)
                    atomic_json(dict(workers=workers,requested=args.workers,inner_threads=1,available_RAM_bytes=memory.available),ROOT/'selected_worker_count.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,cfg['solver'],workers,progress)
                    save_results(ROOT,cfg,digest,'RUNNING')
                    status=Study(ROOT,cfg,digest,executor,progress,report=lambda:save_results(ROOT,cfg,digest,'RUNNING')).run()
                if configuration(ROOT)!=cfg:
                    raise ValueError('Frozen 38F implementation changed during execution')
                verify_history(ROOT)
            except BaseException as failure:
                error=failure; reason=f'{type(failure).__name__}: {failure}'; status=getattr(failure,'category','VALIDATION_OR_EXECUTION_FAILURE')
                if executor is not None:
                    executor.request_stop(reason,status)
                traceback.print_exc()
            finally:
                if executor is not None:
                    executor.close()
                configure(); progress.set('saving sparse tempered GP summaries and figures')
                try:
                    diagnosis=save_results(ROOT,cfg,digest,status,reason,plots=True)
                    result=dict(execution_status=status,reason=reason,configuration_digest=digest,overall_diagnosis=diagnosis)
                    atomic_json(result,ROOT/'terminal_status.json')
                    if error is None and status=='COMPLETED':
                        count=json.loads((ROOT/'progress_status.json').read_text())
                        if count['committed_fits']!=132 or count['frozen_comparison_rows']!=108 or not count['complete']:
                            raise AssertionError('38F completion requires 132 fits/readouts and 108 frozen comparison rows; LGC is skipped')
                        atomic_json(result,ROOT/'_COMPLETED.json')
                    elif error is None and status=='TRIAGE_NO_SURVIVOR':
                        atomic_json(dict(result,confirmation_opened=False),ROOT/'_GATE_CLOSED.json')
                except BaseException as reporting_error:
                    if error is None:
                        error=reporting_error; reason=str(reporting_error)
                    atomic_json(dict(execution_status='REPORTING_FAILURE',reason=reason),ROOT/'terminal_status.json'); traceback.print_exc()
            if error is not None:
                print('38F stopped: '+reason,file=terminal); raise SystemExit(1)
    print(f'38F: {status}. Results: {ROOT}')
    if status=='COMPLETED':
        import pandas as pd
        columns=['scope','rho_u','method','A_active_RMSE','A_zero_RMSE','A_self_RMSE','B_RMSE','GC_NRMSE','GC_AUPRC',
            'FP_GC_ENERGY_MEAN','FP_GC_ENERGY_Q95','FP_GC_MASS_FRACTION','LGC_AUPRC','LGC_AUROC','LGC_null_q95']
        print('EXPERIMENT 38F COMPLETE')
        print('SELECTED ETA: '+str(json.loads((ROOT/'selected_kernel.json').read_text())['eta']))
        print(pd.read_csv(ROOT/'principal_comparison_summary.csv')[columns].to_string(index=False))
        details=json.loads((ROOT/'decision_details.json').read_text())
        print('SUPPORT RECALL, STAGE RELEASE DIAGNOSIS, NATIVE COVERAGE STATUS: '+json.dumps(details['conditions']))
        print('STAGE RELEASE DIAGNOSIS: '+json.dumps(details['stage_release_diagnoses']))
        print('OVERALL 38F DIAGNOSIS: '+diagnosis+'; SCALE READY: '+str(details['scale_ready']))


if __name__=='__main__':
    main()

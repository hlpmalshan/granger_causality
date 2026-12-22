"""38G: canonical observed-score/HFD rank fusion at frozen 38F cardinality."""
from src.utils.hfdg38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
import psutil
from src.utils.hfdg38_environment import ROOT,CACHE
from src.stats.hfdg38_support import inventory,configuration,initialize,verify_history,cases
from src.stats.hfdg38_validation import validate
from src.stats.hfdg38_execution import Executor
from src.stats.hfdg38_workflow import Study
from src.stats.hfdg38_reporting import save_results
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=2280,stream=stream)
        self.task='38G inventory and canonical-score qualification'; self.mode='VALIDATE'; self.executor=None

    def phase(self,mode,total):
        with self.lock:
            self.mode=mode; self.total=total; self.done=0

    def render(self):
        extra=0
        if self.mode=='HFD' and self.executor is not None:
            with self.executor.lock:
                active=list(self.executor.active)
            for name in active:
                try:
                    value=json.loads((self.executor.cache/'logs'/(name+'_progress.json')).read_text())
                    extra+=int(value.get('completed_edges',0))
                except (OSError,ValueError):
                    pass
        with self.lock:
            columns=max(65,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            done=min(self.total,self.done+extra); filled=int(14*min(1,done/max(self.total,1)))
            label='edges' if self.mode=='HFD' else 'fits' if self.mode=='FIT' else 'checks'
            prefix=f'38G [{"#"*filled}{"-"*(14-filled)}] {done}/{self.total} {label} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)))
            self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,help='0 inventory; 1 numerical preflight; 2 full gated study')
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--request-stop',action='store_true')
    parser.add_argument('--posthoc-lgc',action='store_true',help='optional isolated secondary LGC only; never reruns or gates the main study')
    parser.add_argument('--skip-posthoc-lgc',action='store_true',help='defer the automatic secondary phase; main science is unchanged')
    args=parser.parse_args(); ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38G graceful stop requested; complete HFD columns/edges and estimator iterations will be preserved.'); return
    terminal=sys.stderr
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(terminal) as progress:
            inventory(ROOT); cfg=configuration(ROOT); digest=configuration_digest(cfg)
            p=ROOT/'experiment_config.json'
            if p.exists() and json.loads(p.read_text())!=cfg:
                raise ValueError('38G source/numerical configuration changed; existing checkpoints preserved')
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            if args.posthoc_lgc:
                if not p.exists():
                    raise ValueError('Run main preflight/study before optional post-hoc LGC')
                from src.stats.hfdg38_lgc import run
                executor=Executor(ROOT,CACHE,cfg,digest,cfg['solver'],1,progress)
                try:
                    run(ROOT,cfg,digest,executor,progress)
                finally:
                    executor.close()
                main_status=json.loads((ROOT/'terminal_status.json').read_text())
                save_results(ROOT,cfg,digest,main_status['execution_status'],main_status.get('reason'))
                print('38G optional LGC saved; main status/gates unchanged.',file=terminal); return
            if (ROOT/'_COMPLETED.json').exists() or (ROOT/'_GATE_CLOSED.json').exists():
                verify_history(ROOT); print('38G already completed its prescribed workflow; outputs preserved.',file=terminal); return
            executor=None; error=None; reason=None; status='INVENTORY_COMPLETE'
            try:
                if args.through_stage>=1:
                    validate(ROOT,cfg,digest,progress)
                    actual,actual_digest=initialize(ROOT)
                    if actual!=cfg or actual_digest!=digest:
                        raise ValueError('38G implementation changed during preflight')
                    Study(ROOT,cfg,digest,None,progress).prepare(cases('DEV',True)); status='READY_TO_RUN'
                if args.through_stage>=2:
                    memory=psutil.virtual_memory()
                    # Full-moment score perturbations have larger live buffers
                    # than point-estimator iterations. Keep two workers opt-in.
                    workers=min(args.workers,2 if memory.available>=3*1024**3 else 1)
                    atomic_json(dict(workers=workers,requested=args.workers,inner_threads=1,available_RAM_bytes=memory.available,
                        two_worker_minimum_available_GiB=3.),ROOT/'selected_worker_count.json')
                    atomic_json(dict(execution_status='RUNNING',configuration_digest=digest),ROOT/'terminal_status.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,cfg['solver'],workers,progress); progress.executor=executor
                    save_results(ROOT,cfg,digest,'RUNNING')
                    status=Study(ROOT,cfg,digest,executor,progress,lambda:save_results(ROOT,cfg,digest,'RUNNING')).run()
                if configuration(ROOT)!=cfg:
                    raise ValueError('Frozen 38G implementation changed during execution')
                verify_history(ROOT)
            except BaseException as failure:
                error=failure; reason=f'{type(failure).__name__}: {failure}'; status=getattr(failure,'category','VALIDATION_OR_EXECUTION_FAILURE')
                if executor is not None:
                    executor.request_stop(reason,status)
                traceback.print_exc()
            finally:
                if executor is not None:
                    executor.close()
                progress.executor=None; configure(); progress.set('saving support evidence, paired summaries and figures')
                try:
                    diagnosis=save_results(ROOT,cfg,digest,status,reason,plots=True)
                    result=dict(execution_status=status,reason=reason,configuration_digest=digest,overall_diagnosis=diagnosis)
                    atomic_json(result,ROOT/'terminal_status.json')
                    if error is None and status=='COMPLETED':
                        counts=json.loads((ROOT/'progress_status.json').read_text())
                        if counts['completed_new_fits']!=36 or counts['completed_HFD_cases']!=36 or not counts['complete']:
                            raise AssertionError('38G completion requires all 36 HFD cases and 36 new frozen-support fits')
                        atomic_json(result,ROOT/'_COMPLETED.json')
                    elif error is None and status not in ('READY_TO_RUN','INVENTORY_COMPLETE'):
                        atomic_json(result,ROOT/'_GATE_CLOSED.json')
                except BaseException as reporting_error:
                    if error is None:
                        error=reporting_error; reason=str(reporting_error)
                    atomic_json(dict(execution_status='REPORTING_FAILURE',reason=reason),ROOT/'terminal_status.json'); traceback.print_exc()
            if error is not None:
                print('38G stopped: '+reason,file=terminal); raise SystemExit(1)
            if status=='COMPLETED' and not args.skip_posthoc_lgc:
                # Main outputs and completion marker are committed first. A
                # separate supervisor contains every secondary LGC failure.
                from src.stats.hfdg38_lgc import run
                progress.phase('LGC',108); progress.set('main experiment complete; isolated secondary LGC')
                secondary=Executor(ROOT,CACHE,cfg,digest,cfg['solver'],1,progress)
                try:
                    run(ROOT,cfg,digest,secondary,progress)
                except BaseException as secondary_error:
                    atomic_json(dict(used_in_gates=False,main_gates_unchanged=True,reason=str(secondary_error)),ROOT/'posthoc_lgc_status.json')
                    traceback.print_exc()
                finally:
                    secondary.close()
                try:
                    save_results(ROOT,cfg,digest,status)
                except Exception:
                    # Numerical main evidence was already saved successfully.
                    traceback.print_exc()
    print(f'38G: {status}. Results: {ROOT}')
    if status=='COMPLETED':
        import pandas as pd
        print('EXPERIMENT 38G COMPLETE')
        print('HFD IMPLEMENTATION VALID: '+str(json.loads((ROOT/'implementation_validation.json').read_text())['passed']))
        print('HFD VALID EDGE FRACTION: '+str(pd.read_csv(ROOT/'edge_hfd_scores.csv').HFD_valid.mean()))
        print('THREE-SCORE PHASE-1 GATE: '+str(json.loads((ROOT/'phase_1_incremental_gate.json').read_text())['passed']))
        columns=['scope','rho_u','method','A_active_RMSE','A_zero_RMSE','B_RMSE','state_MSE','GC_NRMSE','GC_AUPRC',
            'FP_GC_ENERGY_MEAN','FP_GC_ENERGY_Q95','FP_GC_MASS_FRACTION']
        print(pd.read_csv(ROOT/'principal_comparison_summary.csv')[columns].to_string(index=False))
        print('DEVELOPMENT SUPPORT: '+(ROOT/'development_support_gate.json').read_text())
        print('CONFIRMATION SUPPORT: '+(ROOT/'confirmation_support_gate.json').read_text())
        print('LGC STATUS: SECONDARY_DIAGNOSTIC_ONLY; see posthoc_lgc_status.json / lgc_availability.csv')
        print('OVERALL 38G DIAGNOSIS: '+diagnosis+'; SCALE READY: '+str(diagnosis=='THREE_SCORE_HFD_SUPPORT_VALIDATED'))


if __name__=='__main__':
    main()

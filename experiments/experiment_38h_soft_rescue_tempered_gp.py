"""38H: fixed curvature-normalized independent rescue, frozen eta=.25 core GP."""
from src.utils.srh38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
import psutil
from src.utils.srh38_environment import ROOT,CACHE
from src.stats.srh38_support import inventory,configuration,initialize,verify_history,cases
from src.stats.srh38_validation import validate
from src.stats.srh38_execution import Executor
from src.stats.srh38_workflow import Study
from src.stats.srh38_reporting import save_results
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=68,stream=stream)
        self.task='38H historical lineage and mixed-prior qualification'; self.phase_name='PREFLIGHT'; self.executor=None

    def phase(self,label,total):
        with self.lock:
            self.phase_name=label; self.total=total; self.done=0

    def render(self):
        with self.lock:
            columns=max(65,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            filled=int(14*min(1,self.done/max(1,self.total)))
            prefix=f'38H [{"#"*filled}{"-"*(14-filled)}] {self.phase_name} {self.done}/{self.total} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)))
            self.stream.flush(); self.width=len(line)


def secondary_lgc(cfg,digest,progress,main_status):
    from src.stats.srh38_lgc import run
    progress.phase('SECONDARY LGC',108); progress.set('main outputs committed; isolated post-hoc LGC')
    executor=Executor(ROOT,CACHE,cfg,digest,cfg['solver'],1,progress)
    try:
        run(ROOT,cfg,digest,executor,progress)
    except BaseException as error:
        atomic_json(dict(reason=str(error),main_gates_unchanged=True,used_for_selection=False),ROOT/'posthoc_lgc_status.json')
        traceback.print_exc()
    finally:
        executor.close()
    try:
        save_results(ROOT,cfg,digest,main_status['execution_status'],main_status.get('reason'))
    except Exception:
        traceback.print_exc()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,help='0 inventory; 1 short qualification; 2 full gated study')
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--request-stop',action='store_true')
    parser.add_argument('--posthoc-lgc',action='store_true',help='resume secondary LGC only; never change main gates')
    parser.add_argument('--skip-posthoc-lgc',action='store_true')
    args=parser.parse_args(); ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38H graceful stop requested; complete estimator iterations are preserved.'); return
    terminal=sys.stderr
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(terminal) as progress:
            inventory(ROOT); cfg=configuration(ROOT); digest=configuration_digest(cfg)
            p=ROOT/'experiment_config.json'
            if p.exists() and json.loads(p.read_text())!=cfg:
                raise ValueError('38H numerical/source configuration changed; checkpoints preserved')
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            if args.posthoc_lgc:
                if not p.exists() or not (ROOT/'terminal_status.json').exists():
                    raise ValueError('Run 38H qualification/main pipeline before secondary LGC')
                secondary_lgc(cfg,digest,progress,json.loads((ROOT/'terminal_status.json').read_text()))
                print('38H secondary LGC saved; main status/gates unchanged.',file=terminal); return
            if (ROOT/'_COMPLETED.json').exists() or (ROOT/'_GATE_CLOSED.json').exists():
                verify_history(ROOT); print('38H already completed its prescribed workflow; outputs preserved.',file=terminal); return
            executor=None; error=None; reason=None; status='INVENTORY_COMPLETE'; decision=None
            try:
                if args.through_stage>=1:
                    validate(ROOT,cfg,digest,progress)
                    actual,actual_digest=initialize(ROOT)
                    if actual!=cfg or actual_digest!=digest:
                        raise ValueError('38H implementation changed during qualification')
                    Study(ROOT,cfg,digest,None,progress).prepare(cases('DEV',True)); status='READY_TO_RUN'
                if args.through_stage>=2:
                    memory=psutil.virtual_memory(); workers=min(args.workers,2 if memory.available>=3*1024**3 else 1)
                    atomic_json(dict(workers=workers,requested=args.workers,inner_threads=1,available_RAM_bytes=memory.available,
                        two_worker_minimum_available_GiB=3.),ROOT/'selected_worker_count.json')
                    atomic_json(dict(execution_status='RUNNING',configuration_digest=digest),ROOT/'terminal_status.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,cfg['solver'],workers,progress); progress.executor=executor
                    save_results(ROOT,cfg,digest,'RUNNING')
                    status=Study(ROOT,cfg,digest,executor,progress,lambda:save_results(ROOT,cfg,digest,'RUNNING')).run()
                if configuration(ROOT)!=cfg:
                    raise ValueError('Frozen 38H implementation changed during execution')
                verify_history(ROOT)
            except BaseException as failure:
                error=failure; reason=f'{type(failure).__name__}: {failure}'; status=getattr(failure,'category','VALIDATION_OR_EXECUTION_FAILURE')
                if executor is not None:
                    executor.request_stop(reason,status)
                traceback.print_exc()
            finally:
                if executor is not None:
                    executor.close()
                progress.executor=None; configure(); progress.set('saving missed-edge, leakage and compensation evidence')
                try:
                    decision=save_results(ROOT,cfg,digest,status,reason,plots=True)
                    result=dict(execution_status=status,reason=reason,configuration_digest=digest,overall_diagnosis=decision['overall_diagnosis'])
                    atomic_json(result,ROOT/'terminal_status.json')
                    if error is None and status=='COMPLETED':
                        counts=json.loads((ROOT/'progress_status.json').read_text())
                        if not counts['complete'] or counts['completed_new_fits']!=68:
                            raise AssertionError('38H completion requires 36 triage +12 additional DEV +18 CONF +2 initialization fits')
                        atomic_json(result,ROOT/'_COMPLETED.json')
                    elif error is None and status not in ('READY_TO_RUN','INVENTORY_COMPLETE'):
                        atomic_json(result,ROOT/'_GATE_CLOSED.json')
                except BaseException as reporting_error:
                    if error is None:
                        error=reporting_error; reason=str(reporting_error)
                    atomic_json(dict(execution_status='REPORTING_FAILURE',reason=reason),ROOT/'terminal_status.json'); traceback.print_exc()
            if error is not None:
                print('38H stopped: '+reason,file=terminal); raise SystemExit(1)
            if status=='COMPLETED' and not args.skip_posthoc_lgc:
                secondary_lgc(cfg,digest,progress,result)
    print(f'38H: {status}. Results: {ROOT}')
    if status=='COMPLETED':
        import pandas as pd
        print('EXPERIMENT 38H COMPLETE')
        print('SELECTED KAPPA: '+str(decision['selected_kappa']))
        print('TRIAGE STATUS: PASSED')
        columns=['scope','rho_u','method','MISSED_ACTIVE_LAG_VECTOR_RMSE','MISSED_ACTIVE_RMSE_REDUCTION',
            'MISSED_ACTIVE_IMPROVED_FRACTION','RESCUE_NULL_A_RMSE','RESCUE_NULL_GC_AONLY_Q95',
            'A_active_RMSE','A_zero_RMSE','B_RMSE','Q_RMSE','state_MSE','GC_NRMSE','GC_AUPRC',
            'FP_GC_ENERGY_MEAN','FP_GC_ENERGY_Q95','FP_GC_MASS_FRACTION','OLD_FP95_TOTAL_ENERGY_CHANGE']
        f=pd.read_csv(ROOT/'principal_comparison_summary.csv')
        from src.stats.srh38_support import HARD
        from src.ssm.srh38_priors import method
        print(f[f.method.isin([HARD,method(decision['selected_kappa'])])][columns].to_string(index=False))
        print('INITIALIZATION SENSITIVITY: '+str(decision.get('initialization_sensitive',False)))
        print('COMPENSATION REALLOCATION SUPPORTED: '+str(decision['compensation_supported']))
        print('OVERALL 38H DIAGNOSIS: '+decision['overall_diagnosis'])
        print('SCALE READY: '+str(decision['scale_ready']))


if __name__=='__main__':
    main()

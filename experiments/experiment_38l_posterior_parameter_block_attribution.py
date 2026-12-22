"""38L: one-E-step A/B/Q attribution and conditional posterior response maps."""
from src.utils.pblk38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
import psutil
from src.stats.pblk38_support import *
from src.stats.pblk38_execution import Executor
from src.stats.pblk38_validation import validate
from src.stats.pblk38_workflow import run
from src.stats.pblk38_reporting import save_results
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=144,stream=stream)
        self.task='38L historical inventory and implementation qualification'; self.phase_name='PREFLIGHT'; self.executor=None
    def phase(self,label,total):
        with self.lock:
            self.phase_name=label; self.total=total; self.done=0
    def render(self):
        with self.lock:
            columns=max(20,shutil.get_terminal_size(fallback=(155,24)).columns)-1; done=min(self.total,self.done)
            filled=int(14*min(1,done/max(1,self.total)))
            prefix=f'38L [{"#"*filled}{"-"*(14-filled)}] {self.phase_name} {done}/{self.total} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line))); self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,help='0 inventory;1 qualification only;2 full Phase A and gated Phase B')
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--include-null-controls',action='store_true',help='optional extra synthetic controls; fix before initial configuration')
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args(); ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38L stop requested; completed E-steps, paths and response units remain resumable.'); return
    status='INVENTORY_COMPLETE'; reason=None; error=None; executor=None; digest=None; cfg=None
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(sys.__stderr__) as progress:
            try:
                inventory(ROOT); cfg=configuration(args.include_null_controls); digest=initialize(cfg)
                (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
                if (ROOT/'_COMPLETED.json').exists():
                    verify_history(); print('38L already completed; saved outputs preserved.',file=sys.__stderr__); return
                if args.through_stage>=1:
                    validate(ROOT,cfg,digest,progress); status='READY_TO_RUN'
                if args.through_stage>=2:
                    memory=psutil.virtual_memory(); workers=min(args.workers,2 if memory.available>=3*1024**3 else 1)
                    atomic_json(dict(workers=workers,requested=args.workers,inner_threads=1,available_RAM_bytes=memory.available),ROOT/'selected_worker_count.json')
                    atomic_json(dict(execution_status='RUNNING',configuration_digest=digest),ROOT/'terminal_status.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,'FROZEN_POSTERIOR_ONLY',workers,progress); progress.executor=executor
                    status=run(ROOT,cfg,digest,executor,progress)
                if configuration(args.include_null_controls)!=cfg:
                    raise ImplementationFailure('38L frozen implementation changed during execution')
                verify_history()
            except BaseException as failure:
                error=failure; reason=f'{type(failure).__name__}: {failure}'; status=getattr(failure,'category','38L_IMPLEMENTATION_FAILURE')
                if executor is not None:
                    executor.request_stop(reason,status)
                traceback.print_exc()
            finally:
                if executor is not None:
                    executor.close()
                progress.executor=None; configure(); progress.set('saving attribution, calibration and response reports')
                if cfg is not None and digest is not None:
                    try:
                        decision=save_results(ROOT,cfg,digest,status,reason,plots=True)
                        result=dict(execution_status=status,reason=reason,configuration_digest=digest,primary_diagnosis=decision['primary_diagnosis'])
                        atomic_json(result,ROOT/'terminal_status.json')
                        if error is None and status=='COMPLETED':
                            if not decision['complete']:
                                raise ImplementationFailure('38L requires all144 posterior/readout configurations and every opened response unit')
                            atomic_json(result,ROOT/'_COMPLETED.json')
                    except BaseException as reporting_error:
                        error=reporting_error; reason=str(reporting_error)
                        atomic_json(dict(execution_status='REPORTING_FAILURE',reason=reason),ROOT/'terminal_status.json'); traceback.print_exc()
            if error is not None:
                print('38L stopped: '+str(reason),file=sys.__stderr__); raise SystemExit(1)
    print(f'38L: {status}. Results: {ROOT}')
    if status=='COMPLETED':
        console_summary(decision)


def console_summary(decision):
    print('EXPERIMENT 38L COMPLETE')
    print('REPLAY VALIDATION\n'+(ROOT/'posterior_replay_gate.json').read_text())
    for file,label in [('degradation_fraction_summary.csv','TOTAL TRUE -> IND DEGRADATION; ONE-BLOCK CORRUPTION AND RESCUE'),
        ('shapley_attribution.csv','SHAPLEY ATTRIBUTION'),('factorial_effects.csv','FACTORIAL INTERACTIONS')]:
        import pandas as pd
        table=pd.read_csv(ROOT/file); print(label); print(table[table.aggregation_level=='POOLED'].to_string(index=False))
    print('POSTERIOR MOMENT DECOMPOSITION: '+decision['secondary_moment_diagnosis'])
    import pandas as pd
    likelihood=pd.read_csv(ROOT/'observed_likelihood_summary.csv')
    print('LIKELIHOOD\n'+likelihood.groupby('regime').observed_loglik.mean().to_string())
    print('PRIMARY CAUSE: '+decision['primary_diagnosis'])
    print('PHASE_B_OPENED: '+str(decision['PHASE_B_OPENED']))
    print('PHASE B RESPONSE: '+json.dumps(decision['phaseB']))
    for field in ('FULL_DANTZIG_EM_RECOMMENDED','LYU_INFERENCE_EXTENSION_WORTH_DERIVING','NEW_SPARSE_OPTIMIZER_SEARCH','SCALE_READY','NEXT_EXPERIMENT'):
        print(field+': '+str(decision[field]))


if __name__=='__main__':
    main()

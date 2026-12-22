"""38O: exact ordinary L3 EM continuation of one missed edge, four frozen trajectories."""
from src.utils.long38_environment import configure,ROOT,CACHE
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import shutil
import sys
import time
import traceback
from src.stats.long38_support import snapshot,configuration,initialize,import_checkpoints,verify_parents,atomic_json
from src.stats.long38_validation import validate
from src.stats.long38_execution import Executor
from src.stats.long38_workflow import run
from src.stats.long38_reporting import save,console
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=1,stream=stream);self.phase_name='PREFLIGHT';self.task='validate exact iteration300 lineage';self.executor=None
    def phase(self,label,total):
        with self.lock:self.phase_name=label;self.total=total;self.done=0
    def render(self):
        with self.lock:
            columns=max(20,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            filled=int(14*min(1,self.done/max(1,self.total)));prefix=f'38O [{"#"*filled}{"-"*(14-filled)}] {self.phase_name} {self.done}/{self.total} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)));self.stream.flush();self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=(0,1,2),type=int,default=2,help='0 checkpoint validation; 1 preflight only; 2 all four continuations')
    parser.add_argument('--workers',choices=(1,),type=int,default=1)
    parser.add_argument('--request-stop',action='store_true');args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='User requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38O graceful stop requested; last complete iterate and optimizer state will be saved.');return
    cfg=digest=executor=decision=None;validated=False;error=None;status='PREFLIGHT'
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(sys.__stderr__) as progress:
            try:
                snapshot(ROOT);cfg=configuration(ROOT);digest=initialize(cfg,ROOT)
                if (ROOT/'_COMPLETED.json').exists():
                    verify_parents(ROOT);print('38O already completed; saved results preserved.',file=sys.__stderr__);return
                (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
                progress.set('validating all four saved iteration300 states and observed likelihoods')
                import_checkpoints(ROOT,cfg,digest);validated=True;status='CHECKPOINTS_VALIDATED'
                if args.through_stage>=1:
                    validate(ROOT,cfg,digest,progress);status='READY_TO_RUN'
                if args.through_stage>=2:
                    executor=Executor(ROOT,CACHE,cfg,digest,'ORDINARY_L3_EM',1,progress);progress.executor=executor
                    atomic_json(dict(execution_status='RUNNING',configuration_digest=digest,workers=1),ROOT/'terminal_status.json')
                    status=run(ROOT,cfg,digest,executor,progress)
                if configuration(ROOT)!=cfg:raise ValueError('38O frozen configuration changed during execution')
                verify_parents(ROOT)
            except BaseException as failure:
                error=failure;status='GRACEFUL_STOPPED' if (ROOT/'GRACEFUL_STOP.json').exists() else getattr(failure,'category','38O_IMPLEMENTATION_FAILURE')
                if executor is not None:executor.request_stop(str(failure),status)
                traceback.print_exc()
            finally:
                if executor is not None:executor.close()
                progress.executor=None;configure();progress.set('saving strict-only profiles, checkpoint summaries and plots')
                if validated:
                    try:decision=save(ROOT,cfg,digest,status,str(error) if error else None,plots=True);verify_parents(ROOT)
                    except BaseException as reporting_error:error=reporting_error;status='REPORTING_FAILURE';traceback.print_exc()
                result=dict(execution_status=status,reason=str(error) if error else None,configuration_digest=digest)
                atomic_json(result,ROOT/'terminal_status.json')
                if error is None and status=='COMPLETED':atomic_json(result,ROOT/'_COMPLETED.json')
            if error is not None:
                print('38O stopped: '+str(error),file=sys.__stderr__);raise SystemExit(1)
    if decision:console(ROOT,decision)
    print('Results: '+str(ROOT))


if __name__=='__main__':main()

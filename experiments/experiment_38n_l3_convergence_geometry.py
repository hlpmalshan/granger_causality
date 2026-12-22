"""38N: offline saved-state audit and selective L3 convergence-geometry diagnostic."""
from src.utils.ridge38_environment import configure,ROOT,CACHE
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
from src.stats.ridge38_support import snapshot,configuration,initialize,verify_parent,atomic_json
from src.stats.ridge38_audit import run as audit
from src.stats.ridge38_execution import Executor
from src.stats.ridge38_validation import validate
from src.stats.ridge38_workflow import run
from src.stats.ridge38_reporting import save,console
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=1,stream=stream)
        self.phase_name='PREFLIGHT';self.task='read-only 38M lineage audit';self.executor=None
    def phase(self,label,total):
        with self.lock:self.phase_name=label;self.total=total;self.done=0
    def render(self):
        with self.lock:
            width=max(20,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            filled=int(14*min(1,self.done/max(1,self.total)))
            prefix=f'38N [{"#"*filled}{"-"*(14-filled)}] {self.phase_name} {self.done}/{self.total} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,width-len(prefix)-len(suffix))]+suffix)[:width]
            self.stream.write('\r'+line+' '*max(0,min(self.width,width)-len(line)))
            self.stream.flush();self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=(0,1,2),type=int,default=2,
                        help='0 offline Stage A only; 1 validation only after Stage A; 2 gated continuation and probes')
    parser.add_argument('--workers',choices=(1,),type=int,default=1,help='One resource-supervised worker on this PC')
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args();ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='User requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38N graceful stop requested; last accepted iteration remains resumable.');return
    cfg=digest=executor=None;stageA_done=False;error=None;decision=None;status='PREFLIGHT'
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(sys.__stderr__) as progress:
            try:
                snapshot(ROOT);cfg=configuration(ROOT);digest=initialize(cfg,ROOT)
                if (ROOT/'_COMPLETED.json').exists():
                    verify_parent(ROOT);print('38N already complete; saved results preserved.',file=sys.__stderr__);return
                (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
                progress.set('Stage A: saved histories only; no optimization or likelihood evaluation')
                classifications,gate=audit(ROOT,cfg,digest);stageA_done=True;status='STAGE_A_COMPLETE'
                if args.through_stage>=1:
                    validate(ROOT,cfg,digest,progress);status='READY_TO_RUN'
                if args.through_stage>=2:
                    atomic_json(dict(execution_status='RUNNING',configuration_digest=digest,workers=1),ROOT/'terminal_status.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,'L3_CONVERGENCE_GEOMETRY',1,progress);progress.executor=executor
                    status=run(ROOT,cfg,digest,classifications,executor,progress)
                if configuration(ROOT)!=cfg:
                    raise ValueError('38N frozen configuration changed during execution')
                verify_parent(ROOT)
            except BaseException as failure:
                error=failure;status='GRACEFUL_STOPPED' if (ROOT/'GRACEFUL_STOP.json').exists() else getattr(failure,'category','38N_IMPLEMENTATION_FAILURE')
                if executor is not None:executor.request_stop(str(failure),status)
                traceback.print_exc()
            finally:
                if executor is not None:executor.close()
                progress.executor=None;configure();progress.set('saving 38N histories, diagnostics and plots')
                if stageA_done:
                    try:
                        decision=save(ROOT,cfg,digest,status,str(error) if error else None,plots=True)
                        verify_parent(ROOT)
                    except BaseException as reporting_error:
                        error=reporting_error;status='REPORTING_FAILURE';traceback.print_exc()
                record=dict(execution_status=status,reason=str(error) if error else None,configuration_digest=digest)
                atomic_json(record,ROOT/'terminal_status.json')
                if error is None and status=='COMPLETED':
                    atomic_json(record,ROOT/'_COMPLETED.json')
            if error is not None:
                print('38N stopped: '+str(error),file=sys.__stderr__);raise SystemExit(1)
    if decision:console(ROOT,decision)
    print('Results: '+str(ROOT))


if __name__=='__main__':main()

"""38P: single-edge stationary references, current-map tangent and local information."""
from src.utils.geom38_environment import configure,ROOT,CACHE
configure()
import argparse
import shutil
import sys
import time
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=1,stream=stream);self.phase_name='PREFLIGHT';self.task='validate exact iteration1600 states'
    def phase(self,label,total):
        with self.lock:self.phase_name=label;self.total=total;self.done=0
    def render(self):
        with self.lock:
            columns=max(20,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            filled=int(14*min(1,self.done/max(1,self.total)))
            prefix=f'38P [{"#"*filled}{"-"*(14-filled)}] {self.phase_name} {self.done}/{self.total} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)));self.stream.flush();self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=(0,1,2),type=int,default=2,help='0 historical validation; 1 preflight smoke only; 2 scientific run')
    parser.add_argument('--workers',choices=(1,),type=int,default=1)
    parser.add_argument('--request-stop',action='store_true');args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        # Fast cooperative request; no heavy scientific import is needed.
        import json
        temporary=ROOT/'GRACEFUL_STOP.pending';temporary.write_text(json.dumps(dict(reason='User requested graceful stop')),encoding='utf8');temporary.replace(ROOT/'GRACEFUL_STOP.json')
        print('38P graceful stop requested. Completed numerical work and the accepted Anderson state remain resumable.');return
    from contextlib import redirect_stdout,redirect_stderr
    import traceback
    from src.stats.geom38_support import snapshot,configuration,initialize,import_states,verify_parents,atomic_json
    from src.stats.geom38_validation import validate
    from src.stats.geom38_execution import Executor
    from src.stats.geom38_workflow import run
    from src.stats.geom38_reporting import save,console
    from src.stats.oracle_boundary_support import exclusive_run
    configure();cfg=digest=executor=decision=None;validated=False;error=None;status='PREFLIGHT'
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(sys.__stderr__) as progress:
            try:
                snapshot(ROOT);cfg=configuration(ROOT);digest=initialize(ROOT,cfg)
                if (ROOT/'_COMPLETED.json').exists():
                    verify_parents(ROOT);print('38P already complete; saved results preserved.',file=sys.__stderr__);return
                (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
                import_states(ROOT,cfg,digest);validated=True;status='HISTORICAL_STATES_VALIDATED'
                if args.through_stage>=1:validate(ROOT,cfg,digest,progress);status='READY_TO_RUN'
                if args.through_stage>=2:
                    atomic_json(dict(execution_status='RUNNING',configuration_digest=digest),ROOT/'terminal_status.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,'38P_GEOMETRY',1,progress)
                    status=run(ROOT,cfg,digest,executor,progress)
                if configuration(ROOT)!=cfg:raise ValueError('Frozen 38P configuration changed during execution')
                verify_parents(ROOT)
            except BaseException as failure:
                error=failure;status='GRACEFUL_STOPPED' if (ROOT/'GRACEFUL_STOP.json').exists() else getattr(failure,'category','38P_IMPLEMENTATION_FAILURE')
                if executor:executor.request_stop(str(failure),status)
                traceback.print_exc()
            finally:
                if executor:executor.close()
                configure();progress.set('saving gated diagnostics and plots')
                if validated:
                    try:decision=save(ROOT,cfg,digest,status,str(error) if error else None);verify_parents(ROOT)
                    except BaseException as reporting_error:error=reporting_error;status='REPORTING_FAILURE';traceback.print_exc()
                terminal=dict(execution_status=status,reason=str(error) if error else None,configuration_digest=digest)
                atomic_json(terminal,ROOT/'terminal_status.json')
                if error is None and status=='COMPLETED':atomic_json(terminal,ROOT/'_COMPLETED.json')
            if error:
                print('38P stopped: '+str(error),file=sys.__stderr__);raise SystemExit(1)
    if decision:console(ROOT,decision)
    if status=='READY_TO_RUN':print('38P PREFLIGHT READY')
    print('Results: '+str(ROOT))


if __name__=='__main__':main()

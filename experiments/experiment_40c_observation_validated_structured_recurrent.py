"""40C observation-validated structured recurrent estimation."""
from src.utils.ov40_environment import configure,ROOT,CACHE
configure()
import argparse
import json
import shutil
import sys
import time
from src.utils.scale84_progress import Scale84Progress
from src.utils.research_progress import duration


class Progress(Scale84Progress):
    def __init__(self,stream):
        super().__init__(ROOT,total=1,stream=stream)
        self.phase_name='PREFLIGHT';self.task='read-only historical-state validation'
    def phase(self,label,total):
        with self.lock:self.phase_name=label;self.total=total;self.done=0
    def render(self):
        with self.lock:
            width=max(20,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            filled=int(14*min(1,self.done/max(1,self.total)))
            prefix=f'40C [{"#"*filled}{"-"*(14-filled)}] {self.phase_name} {self.done}/{self.total} '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,width-len(prefix)-len(suffix))]+suffix)[:width]
            self.stream.write('\r'+line+' '*max(0,min(self.width,width)-len(line)))
            self.stream.flush();self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=(0,1,2),default=2,help='0 import states, 1 preflight only, 2 production')
    parser.add_argument('--workers',type=int,choices=(1,),default=1)
    parser.add_argument('--request-stop',action='store_true');args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        temp=ROOT/'GRACEFUL_STOP.pending'
        temp.write_text(json.dumps(dict(reason='User requested graceful stop')),encoding='utf8');temp.replace(ROOT/'GRACEFUL_STOP.json')
        print('40C graceful stop requested. Repeat the original run command to resume.');return
    from contextlib import redirect_stdout,redirect_stderr
    import traceback
    from src.stats.ov40_support import snapshot,configuration,initialize,import_states,verify_parents,atomic_json
    from src.stats.ov40_validation import validate
    from src.stats.ov40_execution import Executor
    from src.stats.ov40_workflow import run
    from src.stats.ov40_reporting import save,console
    from src.stats.oracle_boundary_support import exclusive_run
    cfg=digest=executor=result=None;error=None;validated=False;already=False;status='PREFLIGHT'
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs'/'execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),Progress(sys.__stderr__) as progress:
            try:
                configure();snapshot(ROOT);cfg=configuration(ROOT)
                if (ROOT/'_COMPLETED.json').exists():
                    if json.loads((ROOT/'experiment_config.json').read_text())!=cfg:raise ValueError('Completed 40C configuration/source changed')
                    verify_parents(ROOT);already=True
                    print('40C already complete; completed fits and outputs preserved.',file=sys.__stderr__);return
                digest=initialize(ROOT,cfg)
                (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
                import_states(ROOT,cfg,digest);validated=True;status='STATES_VALIDATED'
                if args.through_stage>=1:validate(ROOT,cfg,digest,progress);status='READY_TO_RUN'
                rescue_path=ROOT/'inner_solver_rescue_validation.json'
                if args.through_stage>=1 and rescue_path.exists():
                    rescue=json.loads(rescue_path.read_text())
                    failed=rescue['failed_case'];reference=rescue['completed_reference']
                    progress.set('inner solver rescue validated',1)
                    print('\n40C INNER SOLVER RESCUE PREFLIGHT READY',file=sys.__stderr__)
                    print(f"Failed case max iterations {failed['max_iterations']}, final PG {failed['hardest_pg_residual']:.6g}, "
                          f"objective decrease {failed['hardest_objective_decrease']:.6g}. "
                          f"Completed reference coefficient distance {reference['relative_coefficient_distance']:.6g}, "
                          f"objective difference {reference['relative_objective_difference']:.6g}.",file=sys.__stderr__)
                if args.through_stage>=2:
                    atomic_json(dict(execution_status='RUNNING',configuration_digest=digest),ROOT/'terminal_status.json')
                    executor=Executor(ROOT,CACHE,cfg,digest,'CONVERGED_PROXIMAL',1,progress)
                    status=run(ROOT,cfg,digest,executor,progress)
                if configuration(ROOT)!=cfg:raise ValueError('40C source/configuration changed during execution')
            except BaseException as failure:
                error=failure;status='GRACEFUL_STOPPED' if (ROOT/'GRACEFUL_STOP.json').exists() else getattr(failure,'category','40C_IMPLEMENTATION_FAILURE')
                if executor:executor.request_stop(str(failure),status)
                traceback.print_exc()
            finally:
                if executor:executor.close()
                if not already:
                    configure();progress.set('saving tables/plots and verifying historical output isolation')
                    if validated:
                        try:result=save(ROOT,cfg,digest,status,str(error) if error else None);verify_parents(ROOT)
                        except BaseException as failure:error=failure;status='REPORTING_FAILURE';traceback.print_exc()
                    if status in ('REFERENCE_CHECKPOINT_VALIDATION_FAILURE','MODEL_CONFIGURATION_MISMATCH'):
                        failure=dict(primary_diagnosis=status,execution_status=status,reason=str(error))
                        atomic_json(failure,ROOT/'decision_details.json')
                        from src.utils.qshrink38_io import atomic_csv
                        atomic_csv([failure],ROOT/'decision_summary.csv')
                    terminal=dict(execution_status=status,reason=str(error) if error else None,configuration_digest=digest)
                    atomic_json(terminal,ROOT/'terminal_status.json')
                    if error is None and status in ('COMPLETED',):
                        atomic_json(terminal,ROOT/'_COMPLETED.json')
            if error:print('40C stopped: '+str(error),file=sys.__stderr__);raise SystemExit(1)
    if result:console(ROOT,result)
    if status=='READY_TO_RUN':print('40C OBSERVATION-VALIDATED STRUCTURED RECURRENT PREFLIGHT READY')
    print('Results: '+str(ROOT))


if __name__=='__main__':main()

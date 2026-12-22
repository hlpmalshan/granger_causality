"""38A-R exact execution restart; immutable parents and remote durable results."""
from src.utils.restart38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
from src.utils.restart38_environment import ROOT,CACHE
from src.stats.restart38_support import initialize,inventory,verify_parents,configuration
from src.stats.restart38_validation import validate,benchmark as solver_benchmark
from src.stats.restart38_parallel import benchmark as parallel_benchmark
from src.stats.restart38_execution import Executor
from src.stats.restart38_production import Production
from src.stats.restart38_reporting import finish
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.gp_nonvar_io import atomic_json
from src.stats.oracle_boundary_support import exclusive_run
from src.stats.bq38_jobs import ProductionFailure
from src.utils.bq38_progress import NuisanceProgress
configure()


class RestartProgress(NuisanceProgress):
    def __init__(self,stream):
        super().__init__(CACHE,stream)
        self.total=114
        self.task='38A-R frozen-input inventory'

    def render(self):
        from src.utils.research_progress import duration
        with self.lock:
            columns=max(50,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            prefix=f'38A-R [{"#"*int(14*min(1,self.done/114))}{"-"*(14-int(14*min(1,self.done/114)))}] {self.done}/114 fits '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)))
            self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=range(6),default=5)
    parser.add_argument('--validate-only',action='store_true',help='Inventory immutable parent fits; no numerical fitting')
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.request_stop:
        atomic_json({'reason':'user requested graceful stop'},ROOT/'GRACEFUL_STOP.json')
        print('38A-R graceful stop requested; active fits will save their last complete iteration.')
        return
    (ROOT/'logs').mkdir(exist_ok=True)
    terminal=sys.stderr
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs/execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log),RestartProgress(terminal) as progress:
            cfg,digest,cache=initialize()
            if (ROOT/'_COMPLETED.json').exists():
                print('38A-R already completed; outputs preserved.',file=terminal)
                return
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            study=None; executor=None; selected='DENSE_HISTORICAL'; workers=1
            science='NOT_ASSESSED'; execution=None; reason=None; error=None
            try:
                rows,hard=inventory(ROOT)
                progress.set(f'parent inventory verified: {sum(r["disposition"]=="REUSE_VALID_FIT" for r in rows)} fits reusable',0)
                if not args.validate_only and args.through_stage>=1:
                    gates=validate(ROOT,digest,progress)
                if not args.validate_only and args.through_stage>=2:
                    choice=solver_benchmark(ROOT,digest,gates,progress)
                    selected=choice['solver']
                if not args.validate_only and args.through_stage>=3:
                    parallel=parallel_benchmark(ROOT,digest,cfg,choice,progress)
                    if parallel['status']=='38A_R_COMPUTE_LIMITED':
                        raise ProductionFailure('compute',parallel['safety'])
                    workers=parallel['workers']
                if not args.validate_only and args.through_stage>=4:
                    execution='38A_R_COMPUTE_LIMITED'
                    executor=Executor(ROOT,cache,cfg,digest,selected,workers,progress)
                    monitor=OptimizationMonitor(cache/'coordinator',enabled=False)
                    study=Production(ROOT,cfg,digest,monitor,progress,executor)
                    science=study.run()
                    execution='38A_R_COMPLETED_WITH_HISTORICAL_KALMAN_RTS' if selected=='DENSE_HISTORICAL' else '38A_R_COMPLETED_WITH_STRUCTURED_KALMAN_RTS'
            except BaseException as failure:
                error=failure
                execution='38A_R_COMPUTE_LIMITED'
                reason=f'{type(failure).__name__}: {failure}'
                science='ESTIMATED_BQ_NUMERICAL_FAILURE' if isinstance(failure,ProductionFailure) and failure.kind=='numerical' else 'NOT_ASSESSED'
                if study:
                    study.status,study.reason=science,reason
                traceback.print_exc()
            finally:
                if executor:
                    executor.close()
                if study:
                    study.prefetch_pool.shutdown(wait=True)
                result=finish(ROOT,cfg,digest,science,execution,study,executor,selected,workers,reason)
            if configuration()!=cfg:
                raise ValueError('38A-R source/configuration changed during execution')
            progress.set('verifying read-only parent records'+(' after resource stop' if error else ''))
            verify_parents(ROOT)
            atomic_json({'passed':True},ROOT/'historical_noninterference.json')
            if error is None and study and len(study.evaluations)==108:
                atomic_json(result,ROOT/'_COMPLETED.json')
            progress.set(science if study else '38A-R requested setup stage finished')
            if error:
                print('38A-R stopped: '+reason,file=terminal)
                raise SystemExit(130 if isinstance(error,KeyboardInterrupt) else 1)
    print(f'38A-R: {science}; {execution}. Outputs: {ROOT}' if execution else
        f'38A-R setup complete; production has not been started. Outputs: {ROOT}')


if __name__=='__main__':
    main()

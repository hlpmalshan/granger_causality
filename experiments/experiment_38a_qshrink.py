"""38A-QSHRINK: frozen latent model, adaptive diagonal-Q stabilization only."""
from src.utils.qshrink38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import shutil
import sys
import time
import traceback
import psutil
from src.utils.qshrink38_environment import ROOT,CACHE
from src.stats.qshrink38_support import initialize,configuration,verify_parents,STAGES
from src.stats.qshrink38_validation import validate
from src.stats.qshrink38_execution import Executor,WorkFailure
from src.stats.qshrink38_workflow import Study
from src.stats.qshrink38_reporting import finish
from src.utils.qshrink38_io import atomic_json
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.bq38_progress import NuisanceProgress
configure()


class ShrinkageProgress(NuisanceProgress):
    def __init__(self,stream):
        super().__init__(CACHE,stream); self.total=9; self.task='38A-QSHRINK immutable input inventory'

    def render(self):
        from src.utils.research_progress import duration
        with self.lock:
            columns=max(60,shutil.get_terminal_size(fallback=(155,24)).columns)-1
            filled=int(14*min(1,self.done/9)); prefix=f'38A-QSHRINK [{"#"*filled}{"-"*(14-filled)}] stage {self.done}/9 '
            suffix=' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line))); self.stream.flush(); self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=range(10),default=9)
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'),ROOT/'GRACEFUL_STOP.json')
        print('38A-QSHRINK stop requested; active work will save its last complete iteration.')
        return
    terminal=sys.stderr
    with exclusive_run(ROOT/'_RUNNING.lock'),(ROOT/'logs/execution.log').open('a',encoding='utf8') as output:
        with redirect_stdout(output),redirect_stderr(output),ShrinkageProgress(terminal) as progress:
            cfg,digest,cache=initialize()
            if (ROOT/'_COMPLETED.json').exists():
                print('38A-QSHRINK already completed; saved outputs preserved.',file=terminal); return
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            memory=psutil.virtual_memory()
            workers=2 if memory.available>=1536*1024**2 else 1
            atomic_json(dict(workers=workers,maximum=2,available_RAM_bytes=memory.available,
                reason='two existing validated workers, reduced to one when initial available RAM is below 1.5 GiB'),ROOT/'selected_worker_count.json')
            executor=Executor(ROOT,cache,cfg,digest,'BLOCK_FILTER_STRUCTURED_RTS',workers,progress)
            study=Study(ROOT,cfg,digest,cache,executor,progress)
            error=None; category='SETUP_COMPLETE' if args.through_stage<9 else 'COMPLETED'; reason=None
            try:
                if args.through_stage>=1:
                    study.stage=1; progress.set(STAGES[1],1); validate(ROOT,digest,progress)
                if args.through_stage>=2:
                    study.run(args.through_stage)
                if configuration()!=cfg:
                    raise ValueError('38A-QSHRINK source/configuration changed during execution')
                progress.set('verifying that all three parent experiments remain read-only')
                verify_parents(ROOT); atomic_json(dict(passed=True),ROOT/'historical_noninterference.json')
            except BaseException as failure:
                error=failure; reason=f'{type(failure).__name__}: {failure}'
                category=failure.category if isinstance(failure,WorkFailure) else 'CONTROL_FILE_IO_FAILURE' if isinstance(failure,OSError) else 'WORKER_FAILURE'
                executor.request_stop(reason,category); traceback.print_exc()
            finally:
                executor.close()
                progress.set('writing scientific, execution and scale-evidence reports')
                try:
                    result=finish(study,category,reason)
                except BaseException as reporting_error:
                    secondary=f'{type(reporting_error).__name__}: {reporting_error}'
                    if error is None:
                        error=reporting_error; reason=secondary
                        category='CONTROL_FILE_IO_FAILURE' if isinstance(reporting_error,OSError) else 'WORKER_FAILURE'
                    result=dict(scientific_status='NOT_ASSESSED',execution_status=category,reason=reason,
                        secondary_reporting_error=secondary,completed_stage=study.stage,configuration_digest=digest)
                    print('QSHRINK_REPORT_FAILURE='+json.dumps(result),file=terminal)
                    try:
                        atomic_json(result,ROOT/'terminal_status.json')
                    except OSError:
                        pass  # The terminal retains the original failure if storage is unavailable.
            if error is None and args.through_stage==9:
                atomic_json(result,ROOT/'_COMPLETED.json')
            progress.set(result['scientific_status'] if args.through_stage==9 else 'requested setup/study stages finished')
            if error is not None:
                print('38A-QSHRINK stopped: '+reason,file=terminal); raise SystemExit(1)
    print(f'38A-QSHRINK: {result["scientific_status"]}; {category}. Outputs: {ROOT}')


if __name__=='__main__':
    main()

"""38A-OPT: bounded, resumable optimization pilot with remote durable results."""
from src.utils.opt38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import sys
import traceback
import shutil
import time
from src.utils.opt38_environment import RESULTS_ROOT,CACHE_ROOT
from src.stats.opt38_support import initialize,configuration,noninterference
from src.stats.opt38_workflow import Pilot
from src.stats.opt38_reporting import finish
from src.stats.opt38_jobs import ControlledStop
from src.utils.gp_nonvar_io import atomic_json
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.bq38_progress import NuisanceProgress


class PilotProgress(NuisanceProgress):
    def __init__(self,root,stream):
        super().__init__(root,stream)
        self.total=13

    def render(self):
        from src.utils.research_progress import duration
        with self.lock:
            columns=max(50,shutil.get_terminal_size(fallback=(150,24)).columns)-1
            filled=int(14*min(1,self.done/max(self.total,1)))
            prefix=f'38A-OPT [{"#"*filled}{"-"*(14-filled)}] {self.done}/{self.total} jobs '
            suffix=self.resources+' | '+duration(time.monotonic()-self.started)
            line=(prefix+self.task[:max(0,columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0,min(self.width,columns)-len(line)))
            self.stream.flush()
            self.width=len(line)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',type=int,choices=range(7),default=6)
    parser.add_argument('--validate-only',action='store_true',help='Verify the exact failed checkpoint and frozen inputs; no fitting')
    parser.add_argument('--request-stop',action='store_true')
    args=parser.parse_args()
    root=RESULTS_ROOT
    root.mkdir(parents=True,exist_ok=True)
    if args.request_stop:
        atomic_json({'reason':'user requested graceful stop'},root/'GRACEFUL_STOP.json')
        print('38A-OPT stop requested; the last complete iteration will be checkpointed.')
        return
    terminal=sys.stderr
    (root/'logs').mkdir(exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'),(root/'logs/execution.log').open('a',encoding='utf8') as log:
        with redirect_stdout(log),redirect_stderr(log):
            if (root/'_COMPLETED.json').exists():
                config=configuration()
                if json.loads((root/'experiment_config.json').read_text())!=config:
                    raise ValueError('Completed 38A-OPT source/configuration mismatch')
                status=json.loads((root/'_COMPLETED.json').read_text())['primary_status']
                print(f'38A-OPT already completed: {status}',file=terminal)
                return
            signal=root/'GRACEFUL_STOP.json'
            signal.unlink(missing_ok=True)
            config,digest,cache=initialize(root,CACHE_ROOT)
            with PilotProgress(cache,terminal) as progress:
                pilot=Pilot(root,cache,config,digest,progress)
                error=None
                try:
                    pilot.run(args.through_stage,args.validate_only)
                    if configuration()!=config:
                        raise ValueError('38A-OPT sources changed during the run')
                    noninterference(root)
                except BaseException as failure:
                    pilot.reason=f'{type(failure).__name__}: {failure}'
                    pilot.status='38A_OPT_INCOMPLETE' if isinstance(failure,(ControlledStop,KeyboardInterrupt)) else '38A_OPT_VALIDATION_FAILURE'
                    traceback.print_exc()
                    error=failure
                finally:
                    finish(pilot)
                if configuration()!=config:
                    raise ValueError('38A-OPT sources changed during the run')
                noninterference(root)
                result=dict(primary_status=pilot.status,reason=pilot.reason,configuration_digest=digest,
                    completed_jobs=list(pilot.jobs),historical_38A_unchanged=True,full_38A_ablation_started=False)
                atomic_json(result,root/'terminal_status.json')
                if args.through_stage==6 and not args.validate_only and error is None:
                    atomic_json(result,root/'_COMPLETED.json')
                progress.set(pilot.status,len(pilot.jobs))
            if error is not None:
                print(f'38A-OPT stopped: {pilot.reason}. Saved work retained at {root}',file=terminal)
                raise SystemExit(130 if isinstance(error,KeyboardInterrupt) else 1)
    print(f'38A-OPT: {pilot.status}. Outputs: {root}')


if __name__=='__main__':
    main()

"""38B q20/TRF-B: joint A/Theta means, identifiability and mandatory Q revalidation."""
from src.utils.trfb38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
import sys
import traceback
import psutil
from src.utils.trfb38_environment import ROOT, CACHE
from src.stats.trfb38_support import initialize, configuration
from src.stats.trfb38_inventory import verify_history
from src.stats.trfb38_validation import validate
from src.stats.trfb38_historical import historical_reference
from src.stats.trfb38_data import historical
from src.stats.trfb38_execution import Executor, WorkFailure
from src.stats.trfb38_workflow import Study
from src.stats.trfb38_reporting import report
from src.utils.qshrink38_io import atomic_json, unit
from src.utils.bq38_progress import NuisanceProgress
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(NuisanceProgress):
    def __init__(self, stream):
        super().__init__(ROOT, stream); self.total = 5; self.task = '38B inventory'

    def render(self):
        import shutil
        import time
        from src.utils.research_progress import duration
        with self.lock:
            columns = max(60, shutil.get_terminal_size(fallback=(155, 24)).columns)-1
            filled = int(14*min(1, self.done/5))
            prefix = f'38B [{"#"*filled}{"-"*(14-filled)}] stage {self.done}/5 '
            suffix = ' | '+duration(time.monotonic()-self.started)
            line = (prefix+self.task[:max(0, columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0, min(self.width, columns)-len(line)))
            self.stream.flush(); self.width = len(line)


def smoke(executor, root, digest, records):
    record = next(r for r in records if (r['network'], r['replicate']) == (370107, 2))
    data_name = 'PREFLIGHT_data_'+digest[:12]
    unit(root, digest, data_name, lambda:historical(record))
    results = []
    for q in ('Q_RAW', 'Q_FIX_010'):
        name = f'PREFLIGHT_{digest[:12]}_{q}_fit'
        spec = dict(kind='fit', data_name=data_name, method='IND-DENSE', q_method=q, oracle=False,
            preflight_step_limit=2, meta=dict(stage='PREFLIGHT', network=370107, replicate=2,
                dataset_id='370107-r2', method='IND-DENSE', q_method=q, cell='BEST_QEST', oracle=False))
        value, cost = executor.run(name, spec)
        if value['row']['n_iter'] != 2 or not value['row']['numerically_valid']:
            raise ValueError('Full-size two-iteration TRF worker regression failed')
        results.append(dict(q_method=q, n_iter=value['row']['n_iter'], wall_seconds=cost['wall_seconds'], passed=True))
    atomic_json(dict(passed=True, cases=results, scientific_convergence_claim=False),
                root/'stage_1_unit_tests'/'full_size_worker_smoke.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage', type=int, choices=range(6), default=5)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--request-stop', action='store_true')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'), ROOT/'GRACEFUL_STOP.json')
        print('38B graceful stop requested; complete-iteration checkpoints will be preserved.')
        return
    terminal = sys.stderr
    with exclusive_run(ROOT/'_RUNNING.lock'), (ROOT/'logs'/'execution.log').open('a', encoding='utf8') as log:
        with redirect_stdout(log), redirect_stderr(log), Progress(terminal) as progress:
            config, digest, records = initialize(ROOT)
            if (ROOT/'_COMPLETED.json').exists():
                print('38B already completed; outputs preserved.', file=terminal)
                return
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            memory = psutil.virtual_memory()
            workers = min(args.workers, 2 if memory.available >= 1536*1024**2 else 1)
            atomic_json(dict(workers=workers, requested=args.workers, available_RAM_bytes=memory.available,
                rule='maximum two; start serial below 1.5 GiB available RAM; native paging/RAM supervisor remains active'),
                ROOT/'selected_worker_count.json')
            executor = Executor(ROOT, CACHE, config, digest, config['solver'], workers, progress)
            study = Study(ROOT, config, digest, records, executor, progress)
            error = None; status = 'SETUP_COMPLETE'; reason = None
            try:
                if args.through_stage >= 1:
                    progress.set('unit, posterior-moment and historical regression gates', 1)
                    validate(ROOT)
                    smoke(executor, ROOT, digest, records)
                if args.through_stage >= 2:
                    progress.set('read-only historical q2 reference and two q20 hard-case fits', 2)
                    name = study.data('HARD', 370107, 2)
                    historical_reference(ROOT, digest, config, unit(ROOT, digest, name)['data'])
                    hard = study.hard_case()
                    report(ROOT, config, digest, 'RUNNING', plots=False)
                if args.through_stage >= 3:
                    progress.set('matched q20 truth, fully observed oracle and 18 latent fits', 3)
                    oracle, matched_results = study.matched()
                    report(ROOT, config, digest, 'RUNNING', plots=False)
                if args.through_stage >= 4:
                    progress.set('paired RAW-Q versus fixed 0.10 revalidation', 4)
                    report(ROOT, config, digest, 'RUNNING', plots=False)
                if args.through_stage >= 5:
                    progress.set('optional refits only when every core dense fit converges', 5)
                    study.optional(hard+matched_results)
                    status = 'COMPLETED'
                if configuration(ROOT) != config:
                    raise ValueError('38B implementation changed during execution')
                verify_history(ROOT)
            except BaseException as failure:
                error = failure; reason = f'{type(failure).__name__}: {failure}'
                status = getattr(failure, 'category', 'WORKER_FAILURE')
                executor.request_stop(reason, status); traceback.print_exc()
            finally:
                executor.close()
                progress.set('saving complete/partial scientific reports and plots')
                try:
                    result = report(ROOT, config, digest, status, reason)
                    atomic_json(result, ROOT/'terminal_status.json')
                except BaseException as reporting_error:
                    if error is None:
                        error = reporting_error; reason = str(reporting_error); status = 'REPORTING_FAILURE'
                    atomic_json(dict(execution_status=status, reason=reason, reporting_error=str(reporting_error)), ROOT/'terminal_status.json')
                    traceback.print_exc()
                if error is None and args.through_stage == 5:
                    atomic_json(dict(configuration_digest=digest, execution_status=status), ROOT/'_COMPLETED.json')
            if error is not None:
                print('38B stopped: '+reason, file=terminal)
                raise SystemExit(1)
    print(f'38B: {status}. Results: {ROOT}')


if __name__ == '__main__':
    main()

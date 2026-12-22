"""38C: paired stimulus persistence sweep using the frozen 38B q20 estimator."""
from src.utils.rhoc38_environment import configure
configure()
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
import sys
import traceback
import psutil
from src.utils.rhoc38_environment import ROOT, CACHE
from src.stats.rhoc38_support import inventory, configuration, initialize, verify_history
from src.stats.rhoc38_validation import validate
from src.stats.rhoc38_execution import Executor
from src.stats.rhoc38_workflow import Study
from src.stats.rhoc38_reporting import save_results
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.bq38_progress import NuisanceProgress
from src.stats.oracle_boundary_support import exclusive_run
configure()


class Progress(NuisanceProgress):
    def __init__(self, stream):
        super().__init__(ROOT, stream); self.total = 72; self.task = '38C inventory and cheap gates'

    def render(self):
        import shutil
        import time
        from src.utils.research_progress import duration
        with self.lock:
            columns = max(60, shutil.get_terminal_size(fallback=(155, 24)).columns)-1
            filled = int(14*min(1, self.done/72))
            prefix = f'38C [{"#"*filled}{"-"*(14-filled)}] {self.done}/72 '
            suffix = ' | '+duration(time.monotonic()-self.started)
            line = (prefix+self.task[:max(0, columns-len(prefix)-len(suffix))]+suffix)[:columns]
            self.stream.write('\r'+line+' '*max(0, min(self.width, columns)-len(line)))
            self.stream.flush(); self.width = len(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage', type=int, choices=(0, 1, 2, 3), default=3,
                        help='0 inventory; 1 cheap tests/smokes; 2 all oracle; 3 all oracle+latent')
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--request-stop', action='store_true')
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True); (ROOT/'logs').mkdir(exist_ok=True)
    if args.request_stop:
        atomic_json(dict(reason='user requested graceful stop'), ROOT/'GRACEFUL_STOP.json')
        print('38C graceful stop requested; the last complete iteration will be preserved.')
        return
    terminal = sys.stderr
    with exclusive_run(ROOT/'_RUNNING.lock'), (ROOT/'logs'/'execution.log').open('a', encoding='utf8') as log:
        with redirect_stdout(log), redirect_stderr(log), Progress(terminal) as progress:
            inventory(ROOT); cfg = configuration(ROOT); digest = configuration_digest(cfg)
            if (ROOT/'experiment_config.json').exists() and json.loads((ROOT/'experiment_config.json').read_text()) != cfg:
                raise ValueError('38C numerical/source configuration changed; existing work preserved')
            if (ROOT/'_COMPLETED.json').exists():
                verify_history(ROOT); print('38C already completed; outputs preserved.', file=terminal); return
            (ROOT/'GRACEFUL_STOP.json').unlink(missing_ok=True)
            executor = None; error = None; status = 'INVENTORY_COMPLETE'; reason = None
            try:
                if args.through_stage >= 1:
                    validate(ROOT, cfg, digest, progress)
                    actual, actual_digest = initialize(ROOT)
                    if actual != cfg or actual_digest != digest:
                        raise ValueError('Source/numerical settings changed during validation')
                    status = 'READY_TO_RUN'
                if args.through_stage >= 2:
                    memory = psutil.virtual_memory()
                    workers = min(args.workers, 2 if memory.available >= 1536*1024**2 else 1)
                    atomic_json(dict(workers=workers, requested=args.workers, available_RAM_bytes=memory.available,
                        inner_threads=1, maximum=2, serial_below_available_GiB=1.5), ROOT/'selected_worker_count.json')
                    executor = Executor(ROOT, CACHE, cfg, digest, cfg['solver'], workers, progress)
                    study = Study(ROOT, cfg, digest, executor, progress)
                    save_results(ROOT, cfg, digest, 'RUNNING')
                    progress.set('36 oracle records; exact high-rho reference reuse labelled')
                    study.batch('ORACLE')
                    status = 'ORACLE_STAGE_COMPLETE'
                if args.through_stage >= 3:
                    progress.set('36 paired latent records, Q_FIX_010 only')
                    study.batch('LATENT')
                    status = 'COMPLETED'
                if configuration(ROOT) != cfg:
                    raise ValueError('38C source/numerical settings changed during execution')
                verify_history(ROOT)
            except BaseException as failure:
                error = failure; reason = f'{type(failure).__name__}: {failure}'
                status = getattr(failure, 'category', 'VALIDATION_OR_EXECUTION_FAILURE')
                if executor is not None:
                    executor.request_stop(reason, status)
                traceback.print_exc()
            finally:
                if executor is not None:
                    executor.close()
                configure()
                progress.set('writing partial/final summaries and plots')
                try:
                    decision = save_results(ROOT, cfg, digest, status, reason, plots=True)
                    record = dict(execution_status=status, reason=reason, configuration_digest=digest,
                                  scientific_diagnosis=decision['OVERALL_IDENTIFIABILITY_DIAGNOSIS'])
                    atomic_json(record, ROOT/'terminal_status.json')
                    if error is None and status == 'COMPLETED':
                        count = len(list((ROOT/'artifacts').glob('C_*_eval.pkl')))
                        if count != 72:
                            raise AssertionError('Full completion requires 72 committed evaluated fits')
                        atomic_json(record, ROOT/'_COMPLETED.json')
                except BaseException as report_error:
                    if error is None:
                        error = report_error; reason = str(report_error)
                    atomic_json(dict(execution_status='REPORTING_FAILURE', reason=reason), ROOT/'terminal_status.json')
                    traceback.print_exc()
            if error is not None:
                print('38C stopped: '+reason, file=terminal); raise SystemExit(1)
    print(f'38C: {status}. Results: {ROOT}')
    if status == 'COMPLETED':
        import pandas as pd
        fields = ['rho_u','branch','n_total','n_converged','canonical_corr_true_median','canonical_corr_posterior_median',
                  'A_self_RMSE','B_RMSE','GC_AUPRC','state_MSE']
        print(pd.read_csv(ROOT/'rho_group_summary.csv')[fields].to_string(index=False))
        print('Endpoint contrasts: '+str(ROOT/'paired_contrast_summary.csv'))
        print('Identifiability diagnosis: '+decision['OVERALL_IDENTIFIABILITY_DIAGNOSIS'])


if __name__ == '__main__':
    main()

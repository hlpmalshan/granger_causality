"""Run the 41I cross-regularization and information matrix."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from multiprocessing import Manager
from pathlib import Path
from queue import Empty
import sys
from time import monotonic
from traceback import format_exc

import pandas as pd
import psutil

from experiments.experiment_41h.__main__ import cohorts
from experiments.experiment_41i import report
from src.stats import regularization41i as study
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT = Path('results/experiment_41i_cross_regularization_information')
STAGES = ('validation', 'smoke', 'single', 'matrix', 'controls', 'report')
PRE_READ_RETRY_DIGEST = 'fb2bf08432b9c7499809e56675283a2cf4e0768e527c28b31a7a3fb3285df0a2'
READ_RETRY_STUDY_HASH = '2f0ef1b0d26472d52b057baecaf1859b21262ed45ccff77cb2c2c17aa08627b4'


def configuration(root):
    sources = (study.g.A.ROOT, study.h.SOURCE, study.ARCHIVE, study.g.SOURCE, study.g.previous.VROOT)
    if any(root == folder.resolve() or folder.resolve() in root.parents for folder in sources):
        raise ValueError('Choose a results directory outside the historical archives.')
    parent, old, archived_h, old_f, old_e = [
        json.loads((folder/'experiment_config.json').read_text(encoding='utf8')) for folder in sources
    ]
    digest_a, digest_g, digest_h, digest_f, digest_e = map(
        study.g.A.configuration_digest, (parent, old, archived_h, old_f, old_e))
    ready_h = json.loads((study.ARCHIVE/'terminal_status.json').read_text())
    ready_g = json.loads((study.h.SOURCE/'controls'/'_COMPLETED.json').read_text())
    if (old['parent_a'], old['parent_f'], old['parent_e'], archived_h['parent_g']) != (
            digest_a, digest_f, digest_e, digest_g):
        raise ValueError('The 41G/41H lineage differs from the frozen experiment.')
    if (ready_h['status'], ready_h['stage'], ready_h['digest'], ready_g['digest']) != (
            'COMPLETED', 'factorial-k6', digest_h, digest_g):
        raise ValueError('The 41G and 41H archives must both be complete.')
    for version in (old, archived_h, old_f):
        if (version['self_prior_precision'], version['cross_prior_precision'], version['n_frequencies']) != (1., 100., 128):
            raise ValueError('The archived prior parameterization or GC grid differs.')
    if (archived_h['budget'], archived_h['block']) != (1500, 10):
        raise ValueError('Unexpected 41H sweep budget or checkpoint cadence.')
    for file, digest in archived_h['code'].items():
        if study.g.A.file_hash(Path(file)) != digest:
            raise ValueError(f'The archived 41H implementation has changed: {file}')
    files = ('src/stats/regularization41i.py', 'experiments/experiment_41i/__main__.py',
             'experiments/experiment_41i/report.py')
    config = dict(parent_g=digest_g, parent_h=digest_h, parent_f=digest_f, parent_e=digest_e,
                  n_frequencies=128, self_prior_precision=1., cross_prior_precision=100.,
                  cross_precisions=study.PRECISIONS, trial_counts=study.SIZES, budget=1500, block=10,
                  checkpoint_sweeps=sorted(study.h.CHECKPOINTS),
                  code={file: study.g.A.file_hash(Path(file)) for file in files})
    # Normalize tuples to their on-disk representation for resume comparisons.
    return json.loads(json.dumps(config)), cohorts(parent)


def tasks(items, sizes):
    return [(item, nuisance, K, cross, False) for item in items
            for nuisance in ('true', 'estimated') for K in sizes for cross in study.PRECISIONS]


def validate(root, config, items, workers):
    pilot = [item for item in items if item['seed'] == 370121]
    # Exercise all nine design rows with balanced nuisance and persistence,
    # plus each archived prior under the other nuisance/persistence pairing.
    jobs = []
    for i, K in enumerate(study.SIZES):
        for j, cross in enumerate(study.PRECISIONS):
            nuisance = 'estimated' if (i+j) % 2 else 'true'
            jobs.append((pilot[(i+j) % 2], nuisance, K, cross, False))
            if cross not in study.NEW[K]:
                other = 'true' if nuisance == 'estimated' else 'estimated'
                jobs.append((pilot[1-(i+j) % 2], other, K, cross, False))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(study.audit, config, item, nuisance, K, cross)
                   for item, nuisance, K, cross, _ in jobs]
        rows = []
        for i, future in enumerate(futures, 1):
            rows.extend(future.result())
            print(f'\r41I validation {i}/{len(futures)}', end='', flush=True, file=sys.stderr)
        print(file=sys.stderr)
    atomic_csv(rows, root/'numerical_validation.csv')


def run(root, digest, config, stage, jobs, workers):
    kind = 'controls' if stage == 'controls' else 'fits'
    pending = iter(jobs)
    active, running, rows = {}, {}, []
    workers = min(workers, len(jobs))
    start = monotonic()
    path = root/stage/'run_manifest.csv'
    with Manager() as manager, ProcessPoolExecutor(max_workers=workers) as pool:
        queue = manager.Queue()

        def submit():
            task = next(pending, None)
            if task is not None:
                running[pool.submit(study.execute, root, digest, config, task, kind, queue)] = task

        for _ in range(workers):
            submit()
        try:
            while running:
                while True:
                    try:
                        pid, name, progress = queue.get_nowait()
                    except Empty:
                        break
                    if name is None:
                        active.pop(pid, None)
                    else:
                        active[pid] = f'{name} {progress}'
                msg = (f'41I {stage} {len(rows)}/{len(jobs)} | active workers {len(active)}/{workers} '
                       f'| {monotonic()-start:.0f}s | '+', '.join(active.values()))
                print('\r'+msg[:155].ljust(155), end='', flush=True, file=sys.stderr)
                done, _ = wait(running, timeout=2., return_when=FIRST_COMPLETED)
                for future in done:
                    item, nuisance, K, cross, _ = running.pop(future)
                    try:
                        row = future.result()
                    except Exception as exc:
                        row = dict(item, nuisance=nuisance, K=K, cross_precision=cross,
                                   status='FAILED', error=repr(exc))
                    rows.append(row)
                    atomic_csv(rows, path)
                    submit()
        finally:
            print(f'\r41I {stage} {len(rows)}/{len(jobs)} | active workers 0/{workers}'.ljust(155), file=sys.stderr)
    failures = sum(row['status'] == 'FAILED' for row in rows)
    if failures:
        raise RuntimeError(f'{stage} has {failures} failed work units. See {path}.')
    if stage == 'smoke':
        atomic_csv(pd.DataFrame(rows), root/stage/'runtime_convergence.csv')


def results(root, digest, jobs, suffix):
    for item, nuisance, K, cross, _ in jobs:
        yield study.required(root, digest, study.key(item, nuisance, K, cross)+suffix)


def resume_config(root, current, resume):
    manifest = root/'experiment_config.json'
    if not manifest.exists():
        atomic_json(current, manifest)
        return current

    frozen = json.loads(manifest.read_text())
    if resume and frozen == current:
        return frozen

    # The recovery patch only retries reads or verifies a replay of a missing read.
    # Keep the one affected production run on its original artifact digest.
    revision = dict(artifact_digest=PRE_READ_RETRY_DIGEST, current_code=current['code'],
                    change='Retry denied 41H checkpoint reads and verify replay gaps against archived trajectories')
    revision_path = root/'archive_read_retry_revision.json'
    if (resume and study.g.A.configuration_digest(frozen) == PRE_READ_RETRY_DIGEST
            and dict(current, code=frozen['code']) == frozen
            and current['code']['src/stats/regularization41i.py'] == READ_RETRY_STUDY_HASH
            and current['code']['experiments/experiment_41i/report.py'] ==
            frozen['code']['experiments/experiment_41i/report.py']):
        if not revision_path.exists():
            atomic_json(revision, revision_path)
            return frozen
        if json.loads(revision_path.read_text()) == revision:
            return frozen

    raise ValueError('Resume requires --resume and the original frozen 41I configuration.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage', choices=STAGES, default='report')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--results-dir', type=Path, default=ROOT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive.')
    config, items = configuration(args.results_dir.resolve())
    root = study.g.A.native(args.results_dir.resolve())
    root.mkdir(parents=True, exist_ok=True)
    workers = min(args.workers, psutil.cpu_count(logical=False) or 1,
                  max(1, int((psutil.virtual_memory().available/2**30-1.5)//1.)))
    single, matrix = tasks(items, (1,)), tasks(items, (3, 6))
    controls = [task for task in single+matrix if task[3] == 100]
    assert (len(single), len(matrix), len(controls)) == (36, 72, 36)
    smoke = [(items[0], 'true', 1, 300, True), (items[1], 'estimated', 3, 600, True)]
    jobs = dict(smoke=smoke, single=single, matrix=matrix, controls=controls)
    phases = STAGES[:STAGES.index(args.through_stage)+1]
    if args.through_stage != 'smoke':
        phases = tuple(stage for stage in phases if stage != 'smoke')
    with exclusive_run(root/'_RUNNING.lock'):
        try:
            config = resume_config(root, config, args.resume)
        except ValueError as error:
            parser.error(str(error))
        digest = study.g.A.configuration_digest(config)
        try:
            for stage in phases:
                marker = root/stage/'_COMPLETED.json'
                if marker.exists():
                    if json.loads(marker.read_text())['digest'] != digest:
                        raise ValueError(f'Stage digest mismatch for {stage}')
                    continue
                atomic_json(dict(status='RUNNING', stage=stage, digest=digest, workers=workers),
                            root/'terminal_status.json')
                start = monotonic()
                if stage == 'validation':
                    validate(root, config, items, workers)
                elif stage == 'report':
                    report.write(root, results(root, digest, single+matrix, '_DONE'),
                                 results(root, digest, controls, '_CTRL'))
                else:
                    run(root, digest, config, stage, jobs[stage], workers)
                    if stage == 'single':
                        report.single(root/stage, results(root, digest, single, '_DONE'))
                atomic_json(dict(digest=digest, wall_seconds=monotonic()-start), marker)
            atomic_json(dict(status='COMPLETED', stage=args.through_stage, digest=digest),
                        root/'terminal_status.json')
        except BaseException as exc:
            atomic_json(dict(status='FAILED', stage=stage, digest=digest, error=repr(exc), traceback=format_exc()),
                        root/'terminal_status.json')
            raise


if __name__ == '__main__':
    main()

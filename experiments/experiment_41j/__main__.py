"""Run the gated 41J selective structural regularization experiment."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
from multiprocessing import Manager
from pathlib import Path
from queue import Empty
import sys
from time import monotonic
from traceback import format_exc

from src.stats import selective41j as s
from src.stats import structured40h_data as h40
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit
from experiments.experiment_41j import reporting as report

import numpy as np
import pandas as pd
import psutil

ROOT = Path('results/experiment_41j_selective_structural_regularization')
STAGES = ('validation', 'smoke', 'pilot', 'oracle', 'relevance', 'practical', 'diagnostics', 'confirmation', 'report')
NUISANCE = ('estimated', 'true')
PRIMARY = ((0, 450), (550, 1000))
ALTERNATE = ((0, 400), (600, 1000))
SEEDS = (370191, 370192, 370193)


def configuration(root):
    archives = (s.SOURCE, s.h.SOURCE, s.i41.ARCHIVE, s.g.SOURCE, s.g.previous.VROOT, s.g.A.ROOT, h40.ROOT)
    if any(root == p.resolve() or p.resolve() in root.parents for p in archives):
        raise ValueError('41J results must be outside the historical archives.')
    historical = []
    def source(path):
        historical.append(path)
        return json.loads(path.read_text(encoding='utf8'))

    previous = source(s.SOURCE/'experiment_config.json')
    digest_i = s.g.A.configuration_digest(previous)
    status = source(s.SOURCE/'terminal_status.json')
    if (status['status'], status['stage'], status['digest']) != ('COMPLETED', 'report', digest_i):
        raise ValueError('A completed 41I report and saved fits are required.')
    if (previous['n_frequencies'], previous['budget'], previous['block']) != (128, 1500, 10):
        raise ValueError('41I numerical conventions differ from 41J.')
    parent_a = source(s.g.A.ROOT/'experiment_config.json')
    initializer = source(h40.ROOT/'experiment_config.json')
    digest40 = s.g.A.configuration_digest(initializer)
    if source(h40.ROOT/'_COMPLETED.json')['configuration_digest'] != digest40:
        raise ValueError('40H archive configuration differs from its completion marker.')
    items = [i for phase in ('pilot', 'confirmation') for i in s.g.A.jobs(parent_a, phase) if i['kind'] == 'archived']
    assert {(i['seed'], i['rho']) for i in items} == {(seed, rho) for seed in (370121, 370122, 370123)
                                                        for rho in (0., .95)}
    for item in items:
        historical.extend((s.h.SOURCE/'artifacts'/(s.g.label(item)+'_DATA.sha256.json'),
                           h40.ROOT/'artifacts'/(s.g.A.archive_name(item, 10)+'.sha256.json')))
        for nuisance in NUISANCE:
            for cross in s.UNIFORMS:
                historical.append(s.SOURCE/'artifacts'/(s.i41.key(item, nuisance, 1, cross)+'_DONE.sha256.json'))
    historical.extend(s.SOURCE/name for name in ('methodology.md', 'scientific_report.md', 'terminal_recovery.csv',
                                                   'checkpoint_recovery.csv', 'information_geometry_by_run.csv'))
    history_hashes = {str(p):s.g.A.file_hash(p) for p in historical}
    files = ('src/stats/selective41j.py', 'experiments/experiment_41j/__main__.py', 'experiments/experiment_41j/__init__.py',
             'experiments/experiment_41j/reporting.py', 'src/stats/regularization41i.py',
             'src/stats/regularization41h.py', 'src/stats/trials41g.py', 'src/ssm/variational41.py',
             'src/ssm/structured40h_update.py', 'src/ssm/pm40_initialization.py', 'src/stats/fwl40_data.py')
    config = dict(parent_i=digest_i, parent_g=previous['parent_g'], parent_40h=digest40,
                  parent_f=previous['parent_f'], parent_e=previous['parent_e'],
                  n_frequencies=128, block=10, budget=1500, self_prior_precision=1., cross_prior_precision=100.,
                  initializer={key:initializer[key] for key in ('numerical', 'burn_in', 'stimulus_variance')},
                  checkpoint_sweeps=sorted(s.h.CHECKPOINTS), primary_blocks=PRIMARY, alternate_blocks=ALTERNATE,
                  confirmation_seeds=SEEDS, trial_seed=410913, ranges=((100, 600), (300, 600)),
                  code={name:s.g.A.file_hash(Path(name)) for name in files},
                  historical_hashes=history_hashes)
    return json.loads(json.dumps(config)), items


def task(item, nuisance, spec, budget=1500):
    return dict(item=item, nuisance=nuisance, method=spec['method'], spec=spec, budget=budget, kind='fit')


def block_tasks(item, nuisance, budget=1500, alternate=True):
    for label, split in (('PRIMARY', PRIMARY), ('ALTERNATE', ALTERNATE)):
        if label == 'ALTERNATE' and (item['seed'] != 370121 or not alternate):
            continue
        for i, bounds in enumerate(split, 1):
            yield dict(item=item, nuisance=nuisance, method=f'BLOCK-{label}-{i}',
                       range=bounds, budget=budget, kind='block', split=label)


def manifest_row(job):
    return dict(job['item'], nuisance=job['nuisance'], method=job['method'], kind=job['kind'],
                budget=job['budget'], precision_sha256=job.get('spec', {}).get('precision_sha256'),
                block_bounds=job.get('range'))


def dispatch(root, digest, config, stage, tasks, workers):
    directory = root/stage
    manifest = [manifest_row(job) for job in tasks]
    manifest = json.loads(json.dumps(manifest))
    frozen = directory/'task_manifest.json'
    if frozen.exists() and json.loads(frozen.read_text()) != manifest:
        raise ValueError(f'Frozen task manifest differs for {stage}')
    if not frozen.exists():
        atomic_json(manifest, frozen)
    if not tasks:
        return
    running, active, results = {}, {}, []
    pending = iter(tasks)
    workers = min(workers, len(tasks))
    began = monotonic()
    with Manager() as manager, ProcessPoolExecutor(max_workers=workers) as pool:
        queue = manager.Queue()
        def submit():
            job = next(pending, None)
            if job is not None:
                running[pool.submit(s.execute, root, digest, config, job, queue)] = job
        for _ in range(workers):
            submit()
        try:
            while running:
                while True:
                    try:
                        pid, name, work = queue.get_nowait()
                    except Empty:
                        break
                    if name is None:
                        active.pop(pid, None)
                    else:
                        active[pid] = f'{name} {work}'
                msg = (f'41J {stage} {len(results)}/{len(tasks)} | active workers {len(active)}/{workers}'
                       f' | {monotonic()-began:.0f}s | '+', '.join(active.values()))
                print('\r'+msg[:155].ljust(155), end='', file=sys.stderr, flush=True)
                completed, _ = wait(running, timeout=2, return_when=FIRST_COMPLETED)
                for future in completed:
                    job = running.pop(future)
                    try:
                        row = future.result()
                    except Exception as error:
                        row = dict(manifest_row(job), status='FAILED', error=repr(error), traceback=format_exc())
                    results.append(row)
                    atomic_csv(results, directory/'run_manifest.csv')
                    submit()
        finally:
            print(f'\r41J {stage} {len(results)}/{len(tasks)} | active workers 0/{workers}'.ljust(155), file=sys.stderr)
    failures = sum(row['status'] == 'FAILED' for row in results)
    if failures:
        raise RuntimeError(f'{stage} has {failures} failed work units. See {directory/"run_manifest.csv"}.')


def result(root, digest, job):
    return s.i41.required(root, digest, s.task_name(job)+'_DONE')


def validate(root, config, items, workers):
    jobs = [(items[i % 2], NUISANCE[i % 2], cross, 10 if cross == 300 else 2)
            for i, cross in enumerate(s.UNIFORMS)]
    rows = s.indexing_audit(config, items[0])
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = [pool.submit(s.numerical_audit, config, *job) for job in jobs]
        for i, future in enumerate(futures, 1):
            rows.extend(future.result())
            print(f'\r41J validation {i}/{len(jobs)}', end='', flush=True, file=sys.stderr)
        print(file=sys.stderr)
    atomic_csv(rows, root/'numerical_validation.csv')
    datasets = []
    for item in items:
        data = s.h.bundle(config, item)
        start = s.i41.required(h40.ROOT, config['parent_40h'], s.g.A.archive_name(item, 10))['param']
        for field in ('A', 'Q', 'Theta'):
            np.testing.assert_array_equal(data['param'][field], start[field])
        for trial in (data['trials'][0], data['trials'][6]):
            for key in ('x', 'u', 'y', 'input_prehistory'):
                np.testing.assert_equal(s.array_hash(trial['data'][key]), trial['manifest'][key+'_sha256'])
            datasets.append(dict(item, **{k:v for k,v in trial['manifest'].items() if k not in item}))
    atomic_csv(datasets, root/'dataset_manifest.csv')


def oracle_tasks(config, items):
    return [task(item, nuisance, spec) for item in items
            for spec in s.oracle_specs(s.h.bundle(config, item), item) for nuisance in NUISANCE]


def build_scores(root, digest, config, item, nuisance, jobs):
    began = monotonic()
    data = s.load_data(root, digest, config, item)
    refs = s.uniform_refs(config, item, nuisance)
    path = {cross:value['arrays']['a'] for cross, value in refs.items()}
    primary, other, block_rows = [], [], []
    for job in jobs:
        saved = result(root, digest, job)
        runtime = saved['runtime'][0]
        block_rows.append(dict(runtime, split=job['split']))
        if runtime['termination'] == 'CONVERGED':
            (primary if job['split'] == 'PRIMARY' else other).append(saved['a'])
    start = np.hstack(data['param']['A'])
    scores = s.relevance(start, path, primary if len(primary) == 2 else None)
    out = s.score_audit(item, nuisance, data, scores, refs[100])
    if len(other) == 2:
        alternate, _ = s.relevance(start, path, other)
        alternative = {key: value for key, value in alternate.items() if key.startswith('REPRO')}
        alt = s.score_audit(item, nuisance, data, ({**alternative, 'MAG':scores[0]['MAG']}, {}), refs[100])
        off = ~np.eye(len(start), dtype=bool)
        for row in alt['summary']:
            name, gamma = row['score'], row['gamma']
            if name in alternative:
                agreement = (s.spearmanr(alternate[name][gamma][off], scores[0][name][gamma][off]).statistic
                             if name in scores[0] else np.nan)
                out['summary'].append(dict(row, split='ALTERNATE', primary_split_rank_agreement=agreement))
    out.update(scores=scores[0], blocks=block_rows, seconds=monotonic()-began)
    return out


def data_for_confirmation(root, digest, config, archived_items, item):
    from src.stats.fwl40_data import generated
    truth_old = s.h.bundle(config, archived_items[0])['truth']
    model, audit = generated(item['seed'], truth_old)
    Ahash = s.array_hash(model['A'])
    if Ahash in {s.array_hash(s.h.bundle(config, old)['truth']['A']) for old in archived_items}:
        raise ValueError('Prospective A hash overlaps the historical cohort.')
    model['x'] = np.empty((1000, 20))
    trials = []
    for index in (1, 7):
        trial = s.g.sim_trial(model, config['initializer'], item, index, config['trial_seed'])
        data = trial['data']
        observed = s.g.A.observed_inputs(data)
        trial.update(observed=observed, phi=s.g.A.features(observed))
        trial['manifest'].update(item, A_sha256=Ahash, y_sha256=s.array_hash(data['y']))
        trials.append(trial)
    observed = trials[0]['observed']
    start = s.sweep10(observed, config, lambda event: None)
    truth = dict(model, **{key: trials[0]['data'][key] for key in ('x', 'y', 'u', 'input_prehistory')})
    return dict(trials=[trials[0], *([None]*5), trials[1]], truth=truth, param=start,
                true_gc=s.g.A.spectra(truth, config), generation=audit)


def independent(root, digest, config, items, decision, workers):
    candidates = decision['confirmation_methods']
    if not candidates:
        return
    eligible = config['confirmation_seeds']
    freeze = root/'confirmation'/'selection_freeze.json'
    registered = dict(methods=candidates, seeds=eligible, gamma=4, digest=digest)
    if not freeze.exists():
        import re
        pattern = re.compile(r'(?<!\d)370\d{3}(?!\d)')
        used = {seed for seeds in h40.legacy.network_inventory().values() for seed in seeds}
        for folder in (Path('results'), Path('G:/Learning Materials/results')):
            for path in folder.glob('experiment_*/artifacts/*'):
                if not path.parent.parent.name.startswith('experiment_41j_'):
                    used.update(int(n) for n in pattern.findall(path.name))
        if used.intersection(eligible):
            raise ValueError('A registered confirmation seed appears in the historical inventory.')
        atomic_json(registered, freeze)
    elif json.loads(freeze.read_text()) != registered:
        raise ValueError('Confirmation selection changed.')
    confirmations = [dict(seed=seed, rho=rho, kind='new', stage='confirmation') for seed in eligible for rho in (0., .95)]
    uniform, blocks, summaries = [], [], []
    for item in confirmations:
        data = unit(root, digest, s.g.label(item)+'_DATA', lambda: data_for_confirmation(root, digest, config, items, item))
        summaries.extend(t['manifest'] for t in (data['trials'][0], data['trials'][6]))
        uniform.extend(task(item, 'estimated', s.specification(f'UNIFORM-{cross}', s.uniform(20, cross), 'uniform'))
                       for cross in s.UNIFORMS)
        if any(name.startswith('REPRO') for name in candidates):
            blocks.extend(block_tasks(item, 'estimated', alternate=False))
    hashes = {r['seed']:r['A_sha256'] for r in summaries}
    assert len(set(hashes.values())) == len(eligible)
    atomic_csv(summaries, root/'confirmation'/'dataset_manifest.csv')
    dispatch(root, digest, config, 'confirmation/uniform', uniform, workers)
    dispatch(root, digest, config, 'confirmation/blocks', blocks, workers)
    selected = []
    for item in confirmations:
        data = s.load_data(root, digest, config, item)
        pathset = [result(root, digest, j) for j in uniform if j['item'] == item]
        fits = [result(root, digest, j) for j in blocks if j['item'] == item]
        path = {cross: fit['arrays']['a'] for cross, fit in zip(s.UNIFORMS, pathset)} if all(
            f['recovery'][0]['termination'] == 'CONVERGED' for f in pathset) else None
        block = [fit['a'] for fit in fits] if len(fits) == 2 and all(
            f['runtime'][0]['termination'] == 'CONVERGED' for f in fits) else None
        scores, _ = s.relevance(np.hstack(data['param']['A']), path, block)
        specs = list(s.practical_specs(scores, item, 'estimated'))
        for name in candidates:
            selected.extend(task(item, 'estimated', spec) for spec in specs
                            if spec['method'] in (name, 'MEAN-MATCHED-'+name))
    dispatch(root, digest, config, 'confirmation/selective', selected, workers)
    atomic_csv([row for job in uniform+selected for row in result(root, digest, job)['recovery']],
               root/'confirmation'/'terminal_recovery.csv')
    atomic_json(dict(expected=6*(3+2*len(candidates)), counted=len(uniform+selected)), root/'confirmation'/'coverage.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage', choices=STAGES, default='report')
    parser.add_argument('--results-dir', default=ROOT, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--defer-confirmation', action='store_true', help='Record independent confirmation as pending.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive.')
    config, items = configuration(args.results_dir.resolve())
    digest = s.g.A.configuration_digest(config)
    root = s.g.A.native(args.results_dir.resolve())
    root.mkdir(parents=True, exist_ok=True)
    available = psutil.virtual_memory().available/2**30
    workers = min(args.workers, psutil.cpu_count(logical=False) or 1, max(1, int((available-1.5)//1.)))
    phases = STAGES[:STAGES.index(args.through_stage)+1]
    if args.through_stage != 'smoke':
        phases = tuple(name for name in phases if name != 'smoke')
    pilot = [item for item in items if item['seed'] == 370121]
    manifest = root/'experiment_config.json'
    with exclusive_run(root/'_RUNNING.lock'):
        if manifest.exists():
            if not args.resume or json.loads(manifest.read_text()) != config:
                parser.error('Resume requires --resume and the same frozen 41J configuration.')
        else:
            atomic_json(config, manifest)
        atomic_json(config['code'], root/'implementation_manifest.json')
        atomic_json(config['historical_hashes'], root/'historical_input_hashes.json')
        atomic_json(dict(max_workers=workers, requested=args.workers, available_GiB=available, BLAS_threads=1,
                         memory_reserve_GiB=1.5, planning_GiB_per_worker=1.,
                         oracle_new_fits=120, primary_block_fits=24, alternate_block_fits=8),
                    root/'resource_plan.json')
        try:
            for stage in phases:
                marker = root/stage/'_COMPLETED.json'
                if marker.exists():
                    if json.loads(marker.read_text())['digest'] != digest:
                        raise ValueError(f'Stage digest mismatch for {stage}')
                    if not (stage in ('confirmation', 'report') and json.loads(marker.read_text()).get('deferred')
                            and not args.defer_confirmation):
                        continue
                atomic_json(dict(status='RUNNING', stage=stage, digest=digest, workers=workers),
                            root/'terminal_status.json')
                began = monotonic()
                if stage == 'validation':
                    validate(root, config, items, workers)
                elif stage == 'smoke':
                    spec = next(s.oracle_specs(s.h.bundle(config, pilot[0]), pilot[0]))
                    dispatch(root, digest, config, 'smoke',
                             [task(pilot[0], 'estimated', dict(spec, method='SMOKE-ORACLE'), budget=2)], workers)
                elif stage in ('pilot', 'oracle'):
                    dispatch(root, digest, config, stage, oracle_tasks(config, pilot if stage == 'pilot' else items), workers)
                elif stage == 'relevance':
                    jobs = [j for item in items for nuisance in NUISANCE for j in block_tasks(item, nuisance)]
                    dispatch(root, digest, config, 'relevance', jobs, workers)
                    for item in items:
                        for nuisance in NUISANCE:
                            matching = [j for j in jobs if (j['item'], j['nuisance']) == (item, nuisance)]
                            unit(root, digest, s.tag(item, nuisance)+'_SCORES',
                                 lambda:build_scores(root, digest, config, item, nuisance, matching))
                    report.write_scores(root, score_results(root, digest, items))
                    report.gate(root, recovery_cases(root, digest, config, items, include_practical=False))
                elif stage == 'practical':
                    gate = json.loads((root/'intermediate_decision.json').read_text())
                    if gate['open_practical']:
                        dispatch(root, digest, config, stage, practical_tasks(root, digest, items), workers)
                elif stage == 'diagnostics':
                    cases = recovery_cases(root, digest, config, items)
                    for item in items:
                        for nuisance in NUISANCE:
                            matched = [c for c in cases if (c['recovery'][0]['seed'], c['recovery'][0]['rho'],
                                                           c['recovery'][0]['nuisance']) == (item['seed'], item['rho'], nuisance)]
                            unit(root, digest, s.tag(item, nuisance)+'_ANALYTIC',
                                 lambda:s.analytic(config, item, nuisance, s.h.bundle(config, item), matched))
                    report.choose(root, cases)
                elif stage == 'confirmation':
                    if not args.defer_confirmation:
                        independent(root, digest, config, items, json.loads((root/'decision_details.json').read_text()), workers)
                elif stage == 'report':
                    cases = recovery_cases(root, digest, config, items)
                    controls = [s.i41.required(root, digest, s.tag(item, nuisance)+'_ANALYTIC')
                                for item in items for nuisance in NUISANCE]
                    report.write(root, cases, controls, args.defer_confirmation)
                    after = {name:s.g.A.file_hash(Path(name)) for name in config['historical_hashes']}
                    atomic_json(dict(unchanged=after == config['historical_hashes'], checked=len(after)),
                                root/'historical_noninterference.json')
                    if after != config['historical_hashes']:
                        raise ValueError('A historical input changed during 41J.')
                atomic_json(dict(digest=digest, seconds=monotonic()-began,
                                 deferred=args.defer_confirmation and stage in ('confirmation', 'report')), marker)
            atomic_json(dict(status='COMPLETED', stage=args.through_stage, digest=digest), root/'terminal_status.json')
        except BaseException as error:
            atomic_json(dict(status='FAILED', stage=stage, error=repr(error), traceback=format_exc(), digest=digest),
                        root/'terminal_status.json')
            raise


def score_results(root, digest, items):
    return [(item, nuisance, s.i41.required(root, digest, s.tag(item, nuisance)+'_SCORES'))
            for item in items for nuisance in NUISANCE]


def practical_tasks(root, digest, items):
    return [task(item, nuisance, spec) for item, nuisance, case in score_results(root, digest, items)
            for spec in s.practical_specs(case['scores'], item, nuisance)]


def recovery_cases(root, digest, config, items, include_practical=True):
    jobs = oracle_tasks(config, items)
    if include_practical and json.loads((root/'intermediate_decision.json').read_text())['open_practical']:
        jobs.extend(practical_tasks(root, digest, items))
    archives = [case for item in items for nuisance in NUISANCE for case in s.archived_uniform(config, item, nuisance)]
    return archives+[result(root, digest, job) for job in jobs]


if __name__ == '__main__':
    main()

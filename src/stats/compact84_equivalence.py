"""37K predeclared equivalence gate, isolated full-size benchmark and audit."""
from src.utils.compact84_environment import configure
configure()
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
import numpy as np
import psutil
from src.ssm.compact84_model import make_model as compact_model
from src.ssm.scale84_model import make_model as original_model
from src.ssm.tempered_screen import frozen_screen_scores, make_support
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.stats.scale84_smoke import tiny_data
from src.stats.prod84_metrics import production_spectra
from src.stats.compact84_support import (configuration, historical_data, file_hash,
    atomic_json, atomic_csv, SCREEN_SHA, IntegrityFailure, inventory, filesystem_path)
from src.utils.compact84_monitor import ProductionMonitor, fresh_tree_rss
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_io import checkpoint_save, checkpoint_load
from src.utils.gp_nonvar_model_checkpoint import save_model, load_model

METHODS = ('IND-DENSE', 'IND-HARD-REFIT', 'G2_TDC_025')
HISTORY = ('ELBO', 'A_relative_change', 'alpha_relative_change', 'observed_log_likelihood',
           'observed_log_likelihood_relative_change', 'spectral_radius_before_projection')


def fixture(name):
    if name == 'small':
        return tiny_data()
    if name != 'medium':
        raise ValueError(name)
    rng = np.random.default_rng(3810020)
    m, ny = 20, 30
    A = np.zeros((5, m, m))
    A[0], A[1] = .3*np.eye(m), -.05*np.eye(m)
    for target in range(m):
        A[:, target, (target+1) % m] = [.1, .06, .04, .03, .02]
    B = rng.normal(0, .05, (3, m, 1))
    C = rng.normal(size=(ny, m))
    Q, R = .5*np.eye(m), .6*np.eye(ny)
    sim = generate_ssm_varx_p_data(A, B, rng.normal(size=(140, 1)), Q, R, C=C,
                                  burn_in=20, random_seed=3810021)
    mask = np.linalg.norm(A, axis=0)>0
    np.fill_diagonal(mask, False)
    return dict(A=A, B=B, C=C, Q=Q, R=R, mask=mask, **{k: sim[k] for k in ('x', 'y', 'u')})


def scientific_hash(model):
    digest = hashlib.sha256()
    for value in (model.A_mean_matrices_, model.alpha_mean_, model.smoothed_state_mean_,
                  model.filtered_state_mean_, *model.A_row_covariances_):
        digest.update(np.ascontiguousarray(value, dtype=float).data)
    digest.update(np.asarray([model.history_[-1][k] for k in HISTORY], dtype=float).data)
    return digest.hexdigest()


def fit_snapshot(data, cfg, method, monitor, implementation, support=None, callback=None, model=None):
    factory = original_model if implementation == 'original' else compact_model
    if model is None:
        model = factory(data, method, cfg, monitor, support)
    else:
        model.attach_monitor(monitor,{'IND-DENSE':'IND_DENSE','IND-HARD-REFIT':'IND_HARD_REFIT',
                                     'G2_TDC_025':'G2_TDC_025_REFIT'}[method])
    # Hold just the current smoother result. This permits inspection of final
    # original moments without an additional smoother after its fit clears its
    # cache. Release the previous reference before any new allocation.
    latest = []
    original_smooth = model.smooth
    def remember(*args):
        latest.clear()
        result = original_smooth(*args)
        latest.append(result)
        return result
    model.smooth = remember
    updates = list(getattr(model,'equivalence_update_hashes_',[]))
    def checkpoint(value):
        if value.n_iter_:
            updates.append(scientific_hash(value))
        value.equivalence_update_hashes_ = updates.copy()
        if callback:
            # A validation-only local wrapper is not part of model state.
            # Serialize the original class method and restore the wrapper.
            wrapper = value.__dict__.pop('smooth')
            try:
                callback(value)
            finally:
                value.smooth = wrapper
    started = time.perf_counter()
    model.fit_latent(data['y'], data['u'], checkpoint)
    fit_wall = time.perf_counter()-started
    if not latest:
        # A restart can load the final safe iteration just before its output
        # snapshot was committed. Reconstruct moments, not completed updates.
        latest.append(original_smooth(data['y'],data['u'],model.A_mean_matrices_))
    stats = model._compute_posterior_sufficient_statistics(latest[-1], data['u'])
    result = dict(A=np.asarray(model.A_mean_matrices_), alpha=model.alpha_mean_,
        A_covariances=model.A_row_covariances_, mean=model.smoothed_state_mean_,
        filtered=model.filtered_state_mean_, statistics=stats, updates=updates,
        history=np.asarray([[r[k] for k in HISTORY] for r in model.history_]),
        converged=model.converged_, iterations=model.n_iter_)
    if method == 'IND-DENSE':
        scores = frozen_screen_scores(model.alpha_mean_, stats['S_zz'], stats['S_zx'])
        result['screen'] = scores
        from src.stats.scale84_support import frozen_inputs
        rule = json.loads(frozen_inputs()[1].read_text())
        selection = make_support(model.alpha_mean_, result['A'], scores, rule, SCREEN_SHA)
        result['support'] = selection
    else:
        # Fixed-support refits do not screen again; excluded alpha entries are
        # intentionally NaN in the historical estimator.
        if np.any(result['A'][:,~support['retained']] != 0):
            raise AssertionError('Excluded refit coefficients changed from zero')
        result['support'] = support
    latest.clear()
    model._smooth_cache_result = None
    # The original descriptor carries its large covariance histories. Clear it
    # before spectral evaluation and serialization to avoid measuring two jobs.
    model.smooth = original_smooth
    del model, original_smooth
    result['GC'] = production_spectra(result['A'], data['Q'], np.linspace(0, np.pi, cfg['n_frequencies']))
    return result, dict(fit_wall_seconds=fit_wall)


def compare(a, b, label, rows, cfg):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(f'{label}: different fields')
        for key in a:
            compare(a[key], b[key], label+'/'+key, rows, cfg)
        return
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            raise AssertionError(f'{label}: different lengths')
        for k, (left, right) in enumerate(zip(a, b)):
            compare(left, right, label+'/'+str(k), rows, cfg)
        return
    if isinstance(a, np.ndarray):
        right = np.asarray(b)
        exact = bool(np.array_equal(a, right, equal_nan=True))
        numeric = a.dtype.kind in 'fci'
        close = bool(np.allclose(a, right, rtol=cfg['equivalence']['rtol'],
                                atol=cfg['equivalence']['atol'], equal_nan=True)) if numeric else exact
        finite = np.isfinite(a) & np.isfinite(right) if numeric else np.zeros(a.shape, bool)
        error = float(np.max(np.abs(a[finite]-right[finite]), initial=0)) if numeric else 0.
        rows.append(dict(quantity=label, shape=str(a.shape), bitwise_equal=exact,
                         within_tolerance=close, maximum_absolute_error=error))
        if not exact:  # storage-only variant must satisfy the stronger gate.
            raise AssertionError(f'{label}: storage equivalence is not bitwise (max error {error})')
    else:
        if a != b:
            raise AssertionError(f'{label}: {a!r} differs from {b!r}')


def worker(path):
    spec = json.loads(Path(path).read_text())
    cfg, digest = spec['config'], spec['digest']
    if cfg != configuration() or digest != configuration_digest(cfg):
        raise IntegrityFailure('Equivalence worker configuration mismatch')
    data = historical_data(cfg, 380100, 0)['data']
    cfg = {**cfg, 'maximum_iterations': cfg['equivalence']['full84_iterations']}
    monitor = ProductionMonitor(filesystem_path(Path(spec['directory'])/('monitor_'+spec['implementation'])), sample=False)
    model_path=filesystem_path(Path(spec['directory'])/(spec['implementation']+'_state.pkl'))
    model=load_model(model_path,digest)
    try:
        def update(model):
            save_model(model,model_path,digest)
            atomic_json({'iteration':model.n_iter_}, Path(spec['directory'])/(spec['implementation']+'_progress.json'))
        result, cost = fit_snapshot(data, cfg, 'IND-DENSE', monitor, spec['implementation'], callback=update,model=model)
        checkpoint_save(result, spec['output'], digest)
        atomic_json(cost, Path(spec['output']).with_suffix('.cost.json'))
    finally:
        monitor.finalize()


def full_worker(directory, cfg, digest, implementation, progress):
    output = directory/(implementation+'.pkl')
    if output.exists():
        # Validate digest before reusing a completed safe work unit.
        checkpoint_load(output, digest)
        if not output.with_suffix('.benchmark.json').exists():
            raise IntegrityFailure('Completed benchmark lacks committed resource accounting: '+str(output))
        if file_hash(output)!=json.loads(output.with_suffix('.sha256.json').read_text())['SHA256']:
            raise IntegrityFailure('Benchmark output integrity failed: '+str(output))
        return output, json.loads(output.with_suffix('.benchmark.json').read_text())
    spec = dict(config=cfg, digest=digest, implementation=implementation,
                directory=str(directory), output=str(output))
    path = directory/(implementation+'_job.json')
    atomic_json(spec, path)
    started, peak = time.perf_counter(), 0
    parent = psutil.Process()
    with (directory/(implementation+'.log')).open('a', encoding='utf8') as log:
        child = subprocess.Popen([sys.executable, '-u', '-m', 'src.stats.compact84_equivalence', str(path)],
            stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        try:
            while child.poll() is None:
                peak = max(peak, fresh_tree_rss(parent))
                elapsed = time.perf_counter()-started
                if peak > cfg['limits']['RAM_bytes'] or elapsed > cfg['limits']['wall_seconds']:
                    raise RuntimeError('Equivalence benchmark reached the unchanged hard RSS/wall cap')
                if shutil.disk_usage(directory).free<cfg['limits']['disk_reserve_bytes']:
                    raise RuntimeError('Equivalence benchmark reached the unchanged checkpoint disk reserve')
                live = directory/(implementation+'_progress.json')
                value = json.loads(live.read_text()) if live.exists() else {}
                progress.set(f'Equivalence: full84 {implementation} i{value.get("iteration",0)}/2; peak {peak/2**30:.2f} GiB')
                time.sleep(.5)
        except BaseException:
            child.terminate()
            child.wait(timeout=15)
            raise
    if child.returncode:
        raise RuntimeError((directory/(implementation+'.log')).read_text()[-3000:])
    cost = dict(implementation=implementation, wall_seconds=time.perf_counter()-started,
                peak_process_tree_RSS_bytes=peak,
                **json.loads(output.with_suffix('.cost.json').read_text()))
    atomic_json(cost, output.with_suffix('.benchmark.json'))
    atomic_json({'SHA256':file_hash(output)}, output.with_suffix('.sha256.json'))
    return output, cost


def require_equivalence(root, cfg):
    path = Path(root)/'equivalence_gate.json'
    if not path.exists():
        raise IntegrityFailure('Run --check-equivalence before starting production')
    gate = json.loads(path.read_text())
    if not gate.get('passed') or gate['configuration_digest'] != configuration_digest(cfg):
        raise IntegrityFailure('No passing equivalence gate for the current implementation')
    for path, expected in gate['evidence_SHA256'].items():
        if file_hash(path) != expected:
            raise IntegrityFailure('Equivalence evidence changed: '+path)
    return gate


def run(root, cfg, digest, progress):
    directory = Path(root)/'equivalence'/digest[:16]
    directory.mkdir(parents=True, exist_ok=True)
    before = inventory(root)
    # Run the numerical/cache/restart/safety tests in the same frozen environment.
    progress.set('Equivalence: numerical, checkpoint and safety tests')
    with (directory/'tests.log').open('w', encoding='utf8') as log:
        test = subprocess.run([sys.executable,'-m','unittest','tests.test_compact84_equivalence','-v'],
                              stdout=log, stderr=subprocess.STDOUT)
    if test.returncode:
        raise AssertionError('Equivalence tests failed; see '+str(directory/'tests.log'))
    rows, cases = [], []
    monitor = ProductionMonitor(directory/'disabled', enabled=False)
    for name in ('small', 'medium'):
        data = fixture(name)
        support = None
        for method in METHODS:
            progress.set(f'Equivalence: converged {name} {method}')
            left, _ = fit_snapshot(data, cfg, method, monitor, 'original', support)
            right, _ = fit_snapshot(data, cfg, method, monitor, 'compact', support)
            compare(left, right, name+'/'+method, rows, cfg)
            if not left['converged'] or not right['converged']:
                raise AssertionError(f'{name}/{method} did not converge under the frozen tolerances')
            cases.append(dict(case=name, method=method, iterations=left['iterations'], converged=True, bitwise_equal=True))
            if method == 'IND-DENSE':
                support = left['support']
            del left, right
    # Run serial subprocesses so the two full-size working sets never overlap.
    paths, benchmarks = [], []
    for implementation in ('compact','original'):
        path, cost = full_worker(directory, cfg, digest, implementation, progress)
        paths.append(path)
        benchmarks.append(cost)
    left, right = (checkpoint_load(path, digest) for path in paths)
    compare(left, right, 'full84_two_updates', rows, cfg)
    cases.append(dict(case='full84_two_updates', method='IND-DENSE', iterations=left['iterations'],
                      converged=left['converged'], bitwise_equal=True))
    atomic_csv(rows, directory/'comparisons.csv')
    atomic_csv(cases, directory/'cases.csv')
    atomic_csv(benchmarks, directory/'benchmarks.csv')
    unchanged = inventory(root) == before
    if not unchanged:
        raise IntegrityFailure('Equivalence run modified historical inputs or outputs')
    evidence = [directory/name for name in ('tests.log','comparisons.csv','cases.csv','benchmarks.csv')]
    evidence += paths
    gate = dict(passed=True, configuration_digest=digest, variant=cfg['computational_variant'],
        bitwise_equal=True, cases=cases, benchmarks=benchmarks,
        full84_converged_equivalence_demonstrated=False,
        historical_noninterference_passed=True, scope=cfg['equivalence']['scope'],
        evidence_SHA256={str(p):file_hash(p) for p in evidence})
    atomic_json(gate, Path(root)/'equivalence_gate.json')
    progress.set('EQUIVALENCE_PASSED; production not started')
    return gate


if __name__ == '__main__':
    worker(sys.argv[1])

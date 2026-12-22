"""Cross-precision experiment over the frozen 41G/41H Full-VB model."""
import os
from time import perf_counter, sleep
from traceback import format_exc

import numpy as np
from scipy.stats import norm

from src.stats import regularization41h as h
from src.utils.qshrink38_io import unit

g, vb = h.g, h.vb
ARCHIVE = g.A.native('results/experiment_41h_information_normalized_regularization')
PRECISIONS = (100, 300, 600)
SIZES = (1, 3, 6)
METRICS = ('GC_AUPRC', 'A_AUPRC', 'RelErr_A', 'GC_NRMSE', 'active_A_RMSE',
           'inactive_A_RMSE', 'self_RMSE', 'heldout_loglik_per_T')
NEW = {1: (300, 600), 3: (600,), 6: (300,)}


def key(item, nuisance, K, cross):
    return f'{g.label(item)}_{nuisance}_K{K}_C{cross}'


def required(root, digest, name):
    saved = unit(root, digest, name)
    if saved is None:
        raise FileNotFoundError(f'Missing verified artifact {name} in {root}')
    return saved


def read_archived_checkpoint(root, digest, name):
    """Retry denied reads while a Drive-backed checkpoint becomes available."""
    delays = (1, 2, 4, None)
    for delay in delays:
        try:
            return unit(root, digest, name)
        except PermissionError as error:
            if delay is None:
                error.add_note(f'Checkpoint read denied after {len(delays)} attempts: {root / "artifacts" / (name + ".pkl")}')
                raise
            sleep(delay)


class Fit(h.Fit):
    def __init__(self, config, data, K, nuisance, cross):
        super().__init__(config, data, K, nuisance, 'P1-FIXED')
        self.cross = cross
        self.method = f'CROSS-{cross}'
        mask = np.tile(np.eye(len(self.q), dtype=bool), (1, self.p))
        self.prior = np.where(mask, 1., float(cross))

    def recovery(self, a):
        result = super().recovery(a)
        a = vb.unpack(a, self.p)
        truth = self.data['truth']
        off = ~np.eye(len(self.q), dtype=bool)
        active = off & truth['mask']
        fit, target = a[:, active], truth['A'][:, active]
        result.update(g_active=np.sum(fit * target) / np.sum(target**2),
                      r_active=np.linalg.norm(fit) / np.linalg.norm(target))
        return result


def archive(config, item, model):
    K, cross, nuisance = model.K, model.cross, model.nuisance
    if K == 1:
        name = h.tag(item, nuisance, K, 'P1-FIXED')
        result = required(h.SOURCE, config['parent_g'], name + '_DONE')
        endpoint = next(r for r in result['recovery'] if r['method'] == 'FULL-VB')
        previous = g.archived(config, item, nuisance)
        arrays = result['arrays']['FULL-VB']
        np.testing.assert_array_equal(previous['a'], arrays['a'])
        np.testing.assert_array_equal(previous['cov'], arrays['cov'])
        np.testing.assert_equal(previous['termination'], endpoint['termination'])
        return endpoint, previous['rows'], arrays, result['runtime'][0], '41G/41F'
    mode = 'P1-FIXED' if cross == 100 else 'P4-CROSS'
    name = h.tag(item, nuisance, K, mode)
    result = required(ARCHIVE, config['parent_h'], name + '_DONE')
    endpoint = result['recovery'][0]
    np.testing.assert_equal(endpoint['self_precision'], 1.)
    np.testing.assert_equal(endpoint['cross_precision'], cross)
    np.testing.assert_array_equal(result['terminal_state']['a'], result['arrays']['a'])
    np.testing.assert_array_equal(result['terminal_state']['cov'], result['arrays']['cov'])
    return endpoint, result['trajectory'], result['arrays'], result['runtime'][0], '41H'


def archived_anchor(config, item, model, i):
    if model.K == 1:
        if i <= 10:
            study = g.previous
            prefix = f'{g.A.key(item)}_s10_FULL-VB_{model.nuisance}'
            state = required(study.VROOT, config['parent_e'], f'{prefix}_i{i:03d}')
            return dict(a=state['a'], cov=state['cov'], posts=[state['post']],
                        elbo=state['row']['ELBO_after_A'], ll=state['row']['observed_likelihood'], streak=0)
        prefix = f'vb_{g.previous.name(item, model.nuisance)}_FULL-VB_archive'
        state = required(g.SOURCE, config['parent_f'], f'{prefix}_{i:04d}')
        return dict(state, posts=[state['post']], elbo=state['bound'])
    mode = 'P1-FIXED' if model.cross == 100 else 'P4-CROSS'
    prefix = h.tag(item, model.nuisance, model.K, mode)
    state = read_archived_checkpoint(ARCHIVE, config['parent_h'], f'{prefix}_VB_{i:04d}')
    if state is None:
        state = required(h.SOURCE, config['parent_g'], f'{prefix}_VB_{i:04d}')
    return state


def check_recovery(current, old):
    for metric in (*METRICS, 'spectral_radius'):
        if metric in old and metric in current:
            np.testing.assert_allclose(current[metric], old[metric], atol=1e-8, rtol=2e-8, err_msg=metric)


def restore_trajectory(config, item, model, old, arrays):
    rows = [dict(row) for row in old]
    last = rows[-1]['iteration']
    np.testing.assert_array_equal([row['iteration'] for row in rows], np.arange(last+1))
    anchor, state = 0, model.initial()
    for i in sorted((h.CHECKPOINTS & set(range(last+1))) | {last}):
        if i == last:
            a = arrays['a']
        elif i:
            block = i if model.K == 1 and i <= 10 else i // 10 * 10
            replayed = False
            if block > anchor:
                try:
                    state = archived_anchor(config, item, model, block)
                    anchor = block
                except PermissionError:
                    if model.K == 1:
                        raise
                    # The last verified state is already available in memory.
                    # Replay only this gap and check it against the saved trajectory.
                    replayed = True
                    rows[i].update(archive_unreadable_anchor=block, archive_replayed_from=anchor)
            for step in range(anchor+1, i+1):
                state = model.step(state, step)
                if replayed:
                    np.testing.assert_allclose(
                        [state['elbo'], state['ll']],
                        [rows[step]['ELBO'], rows[step]['observed_likelihood']],
                        atol=1e-6, rtol=2e-8, err_msg=f'Archived replay at {step}')
            anchor, a = i, state['a']
            np.testing.assert_allclose(state['elbo'], rows[i]['ELBO'], atol=1e-6, rtol=2e-8,
                                       err_msg=f'Archived ELBO at {i}')
        else:
            a = state['a']
        fresh = model.recovery(a)
        check_recovery(fresh, rows[i])
        rows[i].update(fresh)
    for row in rows:
        row.setdefault('ELBO_per_T', row['ELBO'] / model.N)
        row.setdefault('likelihood_per_T', row['observed_likelihood'] / model.N)
        row.setdefault('convergence_streak', row.get('streak'))
    return rows


def compact_geometry(model, a, moments, meta, stage):
    """Keep target and coefficient-group summaries, with spectra in a separate table."""
    truth = np.hstack(model.data['truth']['A'])
    off = ~np.eye(len(a), dtype=bool)
    labels = np.tile(np.where(off, np.where(model.data['truth']['mask'], 'active', 'inactive'), 'self'),
                     (1, model.p))
    gram = moments['S_XX']
    N = moments['N_eff']
    normalized, _ = g.previous.prior_study.geom.normalized(gram/N, g.previous.greedy.TOL)
    coherence = np.max(np.abs(normalized - np.diag(np.diag(normalized))))
    eig, vectors = np.linalg.eigh(gram)
    weak = len(eig) // 4
    positive = eig[eig > 0]
    mass = positive / positive.sum()
    rank = np.exp(-mass @ np.log(mass))
    rows, directions = [], []
    for j, (q, prior) in enumerate(zip(model.q, model.prior)):
        H = gram/q
        spectrum = eig/q
        penalized = np.linalg.eigvalsh(H + np.diag(prior))
        scale = 1 / np.sqrt(prior)
        whitened = np.linalg.eigvalsh(H * scale[:, None] * scale)
        contribution = prior @ (vectors**2)
        share = contribution / (spectrum + contribution)
        error = a[j] - truth[j]
        projected = (vectors.T @ error)**2
        base = dict(meta, geometry_stage=stage, target=j, transitions=N)
        rows.append(dict(base, group='all', mutual_coherence=coherence,
                         effective_rank=rank, min_H=spectrum[0], max_H=spectrum[-1],
                         min_H_per_transition=spectrum[0]/N, max_H_per_transition=spectrum[-1]/N,
                         condition_H=spectrum[-1]/spectrum[0] if spectrum[0] > 0 else np.inf,
                         min_P=penalized[0], max_P=penalized[-1], condition_P=penalized[-1]/penalized[0],
                         min_whitened=whitened[0], max_whitened=whitened[-1],
                         mean_weak_prior_share=share[:weak].mean(),
                         weak_error_fraction=projected[:weak].sum()/max(projected.sum(), 1e-30)))
        for group in ('active', 'inactive', 'self'):
            sel = labels[j] == group
            if sel.any():
                weight = (vectors[sel, :]**2).sum(axis=0)
                err = np.where(sel, error, 0.)
                rows.append(dict(base, group=group, coefficient_count=int(sel.sum()),
                                 mean_weak_prior_share=np.average(share[:weak], weights=weight[:weak]),
                                 weak_error_fraction=np.linalg.norm(vectors[:, :weak].T @ err)**2
                                 / max(err @ err, 1e-30)))
        directions.append(np.column_stack((spectrum, spectrum/N, penalized, whitened, share, projected)))
    return rows, np.stack(directions)


def meta_for(model, item, source, iteration, status):
    trial = model.data['trials'][0]['manifest']['y_sha256']
    return dict(item, nuisance=model.nuisance, K=model.K, method=model.method,
                inference='Full VB', initialization='40H-sweep10', dataset=f'{g.label(item)}:{trial[:12]}',
                self_precision=1., cross_precision=model.cross, effective_precision=model.cross/model.K,
                iteration=iteration, termination=status, source=source, reused=source != '41I')


def evaluate(item, model, a, cov, rows, converged, source):
    averaged = g.state_list(model.trials, model.b, a, model.q, cov, True)
    last = rows[-1]['iteration']
    checkpoints = h.CHECKPOINTS | {last}
    scoring_fields = set(rows[-1]) & set(rows[0])
    scoring_fields -= {'iteration', 'ELBO', 'observed_likelihood', 'ELBO_per_T', 'likelihood_per_T',
                       'state_NRMSE', 'trial_1_NRMSE', 'spectral_radius', 'method', 'initialization',
                       'seed', 'rho', 'nuisance', 'kind'}
    rows = [row if row['iteration'] in checkpoints else
            {name: value for name, value in row.items() if name not in scoring_fields} for row in rows]
    output = h.terminal(model, item, a, cov, averaged, rows, converged)
    meta = meta_for(model, item, source, last, 'CONVERGED' if converged else 'BUDGET_LIMIT')
    output['uncertainty'] = list(calibration(model, a, cov, meta))
    geometry, directions = compact_geometry(model, a, g.pools(averaged), meta, 'terminal')
    output['geometry'] = geometry
    output['directions'] = {'terminal': directions}
    output['moments'] = g.joint(averaged)
    output['window_moments'] = g.pools(averaged, 'window')
    output['checkpoint'] = [dict(row, **{k: v for k, v in meta.items() if k != 'iteration'})
                            for row in output['trajectory'] if row['iteration'] in h.CHECKPOINTS or row['iteration'] == last]
    eligible = [row for row in rows if 'self_RMSE' in row and
                (row['iteration'] in h.CHECKPOINTS or row['iteration'] == last)]
    best = min(eligible, key=lambda row: row['self_RMSE'])
    output['recovery'][0].update(best_self_RMSE=best['self_RMSE'], best_self_RMSE_sweep=best['iteration'],
                                 degradation_self_RMSE=output['recovery'][0]['self_RMSE']-best['self_RMSE'])
    for value in output.values():
        if isinstance(value, list):
            for row in value:
                row.update({k: v for k, v in meta.items() if k != 'iteration'})
    return output


def fit(root, digest, config, task, heartbeat):
    item, nuisance, K, cross, smoke = task
    started = perf_counter()
    model = Fit(config, h.bundle(config, item), K, nuisance, cross)
    name = key(item, nuisance, K, cross)
    archived_time = np.nan
    if not smoke and cross not in NEW[K]:
        heartbeat('verifying archived fit')
        endpoint, history, arrays, runtime, source = archive(config, item, model)
        if endpoint['termination'] != 'CONVERGED':
            raise ValueError(f'{name} lacks a converged archived baseline')
        rows = restore_trajectory(config, item, model, history, arrays)
        a, cov, converged = arrays['a'], arrays['cov'], True
        archived_time = runtime.get('wall_seconds', np.nan)
    else:
        suffix = '_smoke' if smoke else ''
        state = unit(root, digest, name + '_VB_0000' + suffix, model.initial)
        rows = state['rows'].copy()
        budget = 2 if smoke else config['budget']
        for first in range(1, budget+1, config['block']):
            stop = min(first + config['block'] - 1, budget)

            def advance():
                current = state
                block_rows = []
                for i in range(first, stop+1):
                    heartbeat(f'sweep {i}/{budget}')
                    current = model.step(current, i, i in h.CHECKPOINTS or i == budget)
                    block_rows.extend(current['rows'])
                    if current['converged']:
                        break
                return dict(current, rows=block_rows)

            state = unit(root, digest, f'{name}_VB_{stop:04d}{suffix}', advance)
            rows.extend(state['rows'])
            if state['converged']:
                break
        a, cov, converged, source = state['a'], state['cov'], state['converged'], '41I'
    heartbeat('terminal evaluation')
    result = evaluate(item, model, a, cov, rows, converged, source)
    np.linalg.cholesky(cov)
    if source != '41I':
        check_recovery(result['recovery'][0], endpoint)
    result['runtime'][0].update(wall_seconds_current_invocation=perf_counter()-started,
                                archived_wall_seconds=archived_time,
                                newly_computed_sweeps=0 if source != '41I' else rows[-1]['iteration'])
    return result


def controls(root, digest, config, task, heartbeat):
    item, nuisance, K, _, _ = task
    data = h.bundle(config, item)
    baseline = Fit(config, data, K, nuisance, 100)
    start = baseline.initial()
    baseline_result = required(root, digest, key(item, nuisance, K, 100) + '_DONE')
    contexts = {'initial': g.joint(start['posts']), 'terminal_CROSS100': baseline_result['moments']}
    known_archive = required(h.SOURCE, config['parent_g'], h.tag(item, nuisance, K, 'P1-FIXED') + '_DONE')
    out = {name: [] for name in ('known', 'fixed', 'uncertainty', 'geometry', 'references')}
    out['directions'] = {}
    out['posteriors'] = {}
    for cross in PRECISIONS:
        heartbeat(f'CROSS-{cross} analytic controls')
        model = Fit(config, data, K, nuisance, cross)
        meta = meta_for(model, item, '41I', 0, 'ANALYTIC')
        a, cov, _, n = g.known(model.trials, model.b, model.q, model.prior, model.p, len(model.q))
        assert n == sum(len(t['phi'])-model.p for t in model.trials)
        if cross == 100:
            old = known_archive['arrays']['ORACLE-STATE']
            np.testing.assert_allclose(a, old['a'], rtol=2e-8, atol=1e-8)
            np.testing.assert_allclose(cov, old['cov'], rtol=2e-8, atol=1e-8)
            a, cov = old['a'], old['cov']
            meta = dict(meta, source='41G', reused=True)
        oracle = dict(meta, inference='Known state', transitions=n, transition_window='t >= p',
                      latent_likelihood_transitions=contexts['initial']['stats']['N_eff'])
        known_metrics = model.recovery(a)
        if cross == 100:
            check_recovery(known_metrics, next(r for r in known_archive['recovery'] if r['method'] == 'ORACLE-STATE'))
        out['known'].append(dict(oracle, **known_metrics))
        out['uncertainty'].extend(calibration(model, a, cov, oracle))
        out['posteriors'][('known', cross)] = (a, cov)
        fit_key = key(item, nuisance, K, cross)
        corresponding = required(root, digest, fit_key + '_DONE')
        window = corresponding['window_moments']
        np.testing.assert_equal(window['N_eff'], n)
        mean_w, cov_w, _ = vb.update({'stats': window}, model.b, model.q, model.prior)
        out['posteriors'][('latent_common_window', cross)] = (mean_w, cov_w)
        endpoint = corresponding['recovery'][0]
        out['known'].append(dict(oracle, source='41I', reused=False,
                                 inference='Latent common-window update', iteration=endpoint['iteration'],
                                 termination=endpoint['termination'], **model.recovery(mean_w)))
        for context, post in contexts.items():
            a, cov, _ = vb.update(post, model.b, model.q, model.prior)
            np.linalg.cholesky(cov)
            fixed = dict(meta, source='41I', reused=False, inference='Fixed posterior', context=context,
                         iteration=0 if context == 'initial' else baseline_result['recovery'][0]['iteration'])
            variance = np.diagonal(cov, axis1=1, axis2=2)
            out['fixed'].append(dict(fixed, **model.recovery(a), posterior_trace=variance.sum(),
                                    mean_marginal_variance=variance.mean()))
            out['uncertainty'].extend(calibration(model, a, cov, fixed))
            rows, directions = compact_geometry(model, a, post['stats'], fixed, context)
            out['geometry'].extend(rows)
            out['directions'][(context, cross)] = directions
            out['posteriors'][(context, cross)] = (a, cov)
    reference = meta_for(baseline, item, '41G', 0, 'ARCHIVED')
    out['references'].append(dict(reference, inference='40H initialization', **baseline.recovery(start['a'])))
    return out


def calibration(model, a, cov, meta):
    truth = model.data['truth']
    off = ~np.eye(len(a), dtype=bool)
    active = off & truth['mask']
    sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    error = a - np.hstack(truth['A'])
    for group, mask in (('active', active), ('inactive', off & ~active), ('self', ~off)):
        sel = np.tile(mask, (1, model.p))
        e, s = error[sel], sd[sel]
        for nominal in (.50, .80, .90, .95):
            width = norm.ppf((1+nominal)/2)*s
            yield dict(meta, group=group, nominal=nominal, coverage=np.mean(abs(e) <= width),
                       coefficient_count=len(e), mean_squared_error=np.mean(e**2), mean_variance=np.mean(s**2),
                       trace=np.sum(s**2), mean_SD=s.mean(), mean_width=2*width.mean(),
                       standardized_bias=np.mean(e/s), standardized_RMSE=np.sqrt(np.mean((e/s)**2)),
                       SSE_over_posterior_variance=np.sum(e**2)/np.sum(s**2))


def execute(root, digest, config, task, kind, queue):
    item, nuisance, K, cross, smoke = task
    name = key(item, nuisance, K, cross)
    artifact = name + ('_CTRL' if kind == 'controls' else '_smoke' if smoke else '_DONE')
    pid = os.getpid()

    def heartbeat(progress):
        queue.put((pid, name, progress))

    heartbeat('starting')
    try:
        g.A.verify_threads()
        calculate = controls if kind == 'controls' else fit
        cached = unit(root, digest, artifact)
        result = cached if cached is not None else unit(
            root, digest, artifact, lambda: calculate(root, digest, config, task, heartbeat))
        row = result['runtime'][0] if kind == 'fits' else result['references'][0]
        return dict(row, status='COMPLETED', resumed=cached is not None, artifact=artifact)
    except Exception as exc:
        return dict(item, nuisance=nuisance, K=K, cross_precision=cross, status='FAILED',
                    artifact=artifact, error=repr(exc), traceback=format_exc())
    finally:
        queue.put((pid, None, None))


def audit(config, item, nuisance, K, cross):
    g.A.verify_threads()
    data = h.bundle(config, item)
    model = Fit(config, data, K, nuisance, cross)
    base = Fit(config, data, K, nuisance, 100)
    rows = []

    def check(name, actual, expected, atol=1e-8, rtol=2e-8):
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=name)
        rows.append(dict(meta_for(model, item, '41I', 1, 'AUDIT'), check=name, status='PASS',
                         max_error=np.max(np.abs(np.asarray(actual) - np.asarray(expected))),
                         atol=atol, rtol=rtol))

    mask = np.tile(np.eye(len(model.q), dtype=bool), (1, model.p))
    check('exact self and cross labels', model.prior, np.where(mask, 1., cross), atol=0, rtol=0)
    assert len({trial['manifest']['y_sha256'] for trial in data['trials']}) == 7
    assert all(t['manifest']['role'] == 'training' for t in model.trials)
    assert model.heldout[0]['manifest']['role'] == 'heldout'
    if nuisance == 'estimated':
        np.testing.assert_array_equal(model.b, data['param']['Theta'].reshape(len(model.q), -1))
        np.testing.assert_array_equal(model.q, np.diag(data['param']['Q']))
    initial, original = model.initial(), base.initial()
    for name in ('a', 'cov'):
        check('common initialization ' + name, initial[name], original[name], atol=0, rtol=0)
    aggregate = g.joint(initial['posts'])
    grams = [post['stats']['S_XX'] for post in initial['posts']]
    check('pooled independent trial Gram', aggregate['stats']['S_XX'], np.add.reduce(grams))
    check('separate transition counts', aggregate['stats']['N_eff'], model.K * 999)
    mean, cov, _ = vb.update(aggregate, model.b, model.q, model.prior)
    stat = aggregate['stats']
    rhs = stat['S_Xx'].T - model.b @ stat['S_XU'].T
    matrices = np.stack([stat['S_XX']/q + np.diag(prior)
                         for q, prior in zip(model.q, model.prior)])
    check('Gaussian mean with one prior', mean, np.linalg.solve(matrices, (rhs/model.q[:, None])[..., None])[..., 0])
    check('Gaussian covariance with one prior', cov,
          np.linalg.solve(matrices, np.broadcast_to(np.eye(mean.shape[1]), matrices.shape)))
    np.linalg.cholesky(cov)
    second = mean**2 + np.diagonal(cov, axis1=1, axis2=2)
    check('ELBO prior contribution',
          vb.elbo(aggregate, mean, cov, model.b, model.q, model.prior)
          - vb.elbo(aggregate, mean, cov, model.b, model.q, base.prior),
          .5*(np.log(model.prior/base.prior).sum() - np.sum((model.prior-base.prior)*second)))
    filtered = model.step(initial, 1, True)
    if cross not in NEW[K]:
        endpoint, old, arrays, _, _ = archive(config, item, model)
        for name in ('ELBO', 'observed_likelihood', 'mean_change', 'covariance_change'):
            check('archived first-sweep ' + name, filtered['rows'][0][name], old[1][name])
        if K == 1:
            saved = archived_anchor(config, item, model, 1)
            for name in ('a', 'cov'):
                check('archived first-sweep ' + name, filtered[name], saved[name])
        else:
            mode = 'P1-FIXED' if cross == 100 else 'P4-CROSS'
            inherited = h.Fit(config, data, K, nuisance, mode)
            saved = inherited.step(inherited.initial(), 1)
            for name in ('a', 'cov'):
                check('same 41H first-sweep ' + name, filtered[name], saved[name], atol=0, rtol=0)
        check_recovery(model.recovery(arrays['a']), endpoint)
        check('archived GC frequency count', len(arrays['GC']), config['n_frequencies'], atol=0, rtol=0)
    else:
        check('pure cross change in coefficient step', filtered['a'],
              vb.update(g.joint(filtered['posts']), model.b, model.q, model.prior)[0])
    return rows

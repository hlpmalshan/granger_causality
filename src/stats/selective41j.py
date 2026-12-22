"""Frozen edge-wise Gaussian precisions and training-only relevance scores."""
from itertools import combinations
import os
from time import perf_counter
from traceback import format_exc

import numpy as np
from scipy.stats import rankdata, spearmanr

from src.stats import regularization41i as i41
from src.ssm.hybrid_gp_refit import array_hash
from src.ssm.pm40_initialization import initializations, for_stage
from src.ssm.pm40_moments import smooth
from src.ssm.structured40h_update import update
from src.utils.qshrink38_io import unit

h, g, vb = i41.h, i41.g, i41.vb
SOURCE = g.A.native('results/experiment_41i_cross_regularization_information')
UNIFORMS = (100, 300, 600)
LOWS = (100, 300)
SCORES = ('MAG', 'PATH', 'REPRO')
FIELDS = (*i41.METRICS, 'true_GC_RMSE', 'inactive_GC_energy', 'g_active', 'r_active',
          'state_NRMSE', 'degradation_GC_AUPRC', 'signed_active_bias')
TOL = 1e-12


def tag(item, nuisance):
    return f'{g.label(item)}_{nuisance}'


def groups(a):
    return vb.unpack(a, a.shape[1]//len(a)).transpose(1, 2, 0)


def uniform(m, cross):
    result = np.full((m, m), float(cross))
    np.fill_diagonal(result, 1.)
    return result


def edge_precision(score, low):
    values = np.asarray(score)
    if np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError('Expected finite relevance scores in [0, 1]')
    out = 600. - (600.-low)*values
    np.fill_diagonal(out, 1.)
    return out


def specification(method, array, family, reference=None, shuffle_seed=None):
    return dict(method=method, map=array, family=family, reference=reference, shuffle_seed=shuffle_seed,
                precision_sha256=array_hash(array))


def controls_for(spec, seed_words, shuffles):
    array = spec['map']
    off = ~np.eye(len(array), dtype=bool)
    name = spec['method']
    yield specification('MEAN-MATCHED-'+name, uniform(len(array), array[off].mean()), 'mean', name)
    for index in range(shuffles):
        seed = int(np.random.SeedSequence([*seed_words, index]).generate_state(1)[0])
        rng = np.random.default_rng(seed)
        shuffled = array.copy()
        for target, cols in enumerate(off):
            shuffled[target, cols] = rng.permutation(array[target, cols])
        np.testing.assert_array_equal(np.sort(shuffled, axis=1), np.sort(array, axis=1))
        yield specification(f'SHUFFLED-{name}-{index+1}', shuffled, 'shuffle', name, seed)


def oracle_specs(data, item):
    mask = data['truth']['mask'].astype(float)
    for low in LOWS:
        spec = specification(f'ORACLE-{low}-600', edge_precision(mask, low), 'oracle')
        yield spec
        yield from controls_for(spec, [410910, item['seed'], round(item['rho']*100), low], 3)


def practical_specs(scores, item, nuisance):
    for ordinal, name in enumerate(SCORES):
        if name not in scores:
            continue
        for low in LOWS if nuisance == 'estimated' else (100,):
            score = scores[name][4]
            spec = specification(f'{name}-{low}-600', edge_precision(score, low), 'practical')
            yield spec
            yield from controls_for(spec, [410911, item['seed'], round(item['rho']*100), ordinal, low],
                                    3 if item['seed'] == 370121 else 1)


class Fit(i41.Fit):
    def __init__(self, config, data, nuisance, spec, *, block=False):
        super().__init__(config, data, 1, nuisance, 100)
        self.spec, self.block = spec, block
        self.method = spec['method']
        edge = spec['map']
        off = ~np.eye(len(self.q), dtype=bool)
        if (edge.shape != off.shape or not np.all(np.isfinite(edge)) or
                not np.all(edge[~off] == 1.) or np.any((edge[off] < 100) | (edge[off] > 600))):
            raise ValueError('Invalid directed edge precision map')
        self.prior = np.tile(edge, (1, self.p))
        self.prior.flags.writeable = False
        self.cross = np.mean(edge[off])

    def recovery(self, a):
        if self.block:
            return {}
        return super().recovery(a)

    def metadata(self, item):
        return dict(item, nuisance=self.nuisance, K=1, method=self.method, family=self.spec['family'],
                    reference=self.spec['reference'], precision_sha256=self.spec['precision_sha256'],
                    shuffle_seed=self.spec['shuffle_seed'], mean_cross_precision=self.cross,
                    self_precision=1.)


def path_fit(root, digest, model, name, budget, heartbeat, cadence):
    def start():
        return model.initial()

    state = unit(root, digest, name+'_VB_0000', start)
    rows = list(state['rows'])
    for first in range(1, budget+1, cadence):
        stop = min(first+cadence-1, budget)

        def advance():
            current, history = state, []
            for sweep in range(first, stop+1):
                heartbeat(f'sweep {sweep}/{budget}')
                current = model.step(current, sweep, sweep in h.CHECKPOINTS or sweep == budget)
                history.extend(current['rows'])
                if current['converged']:
                    break
            return dict(current, rows=history)

        state = unit(root, digest, f'{name}_VB_{stop:04d}', advance)
        rows.extend(state['rows'])
        if state['converged']:
            break
    return state, rows


def trial_inputs(trial, start, stop):
    original = trial['observed']
    history = np.vstack((original['input_prehistory'], original['u']))
    length = len(original['input_prehistory'])
    return dict(y=original['y'][start:stop].copy(), u=original['u'][start:stop].copy(),
                C=original['C'], R=original['R'], input_prehistory=history[start:start+length].copy())


def sweep10(observed, config, heartbeat):
    starts, _ = initializations(5, observed['C'].shape[1], observed['u'].shape[1])
    param = for_stage(starts, 'II', 0)
    post = smooth(observed, param, g.A.resource_guard)
    for sweep in range(1, 11):
        heartbeat(f'40H block-local initialization {sweep}/10')
        param, post, *_ = update(observed, param, post, (.25, .25), config['initializer'], g.A.resource_guard)
    return param


def fit_block(root, digest, config, task, data, name, heartbeat):
    item, nuisance = task['item'], task['nuisance']
    start, stop = task['range']
    base = data['trials'][0]
    observed = trial_inputs(base, start, stop)
    def initialize():
        began = perf_counter()
        param = sweep10(observed, config, heartbeat)
        return dict(param=param, seconds=perf_counter()-began)
    initialized = unit(root, digest, name+'_START', initialize)
    param = initialized['param']
    phi = g.A.features(observed)
    np.testing.assert_array_equal(phi, base['phi'][start:stop])
    block = dict(base, observed=observed, phi=phi, data={'x': base['data']['x'][start:stop]})
    data = dict(data, trials=[block], param=param)
    cross = 300.*(stop-start-1)/(len(base['phi'])-1)
    spec = specification(task['method'], uniform(len(param['A'][0]), cross), 'block')
    model = Fit(config, data, nuisance, spec, block=True)
    started = perf_counter()
    state, rows = path_fit(root, digest, model, name, task['budget'], heartbeat, config['block'])
    status = 'CONVERGED' if state['converged'] else 'BUDGET_LIMIT'
    return dict(a=state['a'], cov=state['cov'], posts=state['posts'], trajectory=rows,
                runtime=[dict(model.metadata(item), block_start=start, block_stop=stop, transitions=stop-start-1,
                              cross_precision=cross, initial_observations_sha256=array_hash(observed['y']),
                              termination=status, iteration=rows[-1]['iteration'],
                              initialization_seconds=initialized['seconds'],
                              seconds=perf_counter()-started, newly_computed_sweeps=rows[-1]['iteration'])])


def uniform_refs(config, item, nuisance):
    results = {}
    for cross in UNIFORMS:
        name = i41.key(item, nuisance, 1, cross)+'_DONE'
        result = i41.required(SOURCE, config['parent_i'], name)
        baseline = result['recovery'][0]
        if (baseline['nuisance'], baseline['cross_precision'], baseline['termination']) != (nuisance, cross, 'CONVERGED'):
            raise ValueError(f'Invalid 41I uniform endpoint {name}')
        results[cross] = result
    return results


def finish(model, item, state, rows, seconds):
    a, cov = state['a'], state['cov']
    np.linalg.cholesky(cov)
    out = i41.evaluate(item, model, a, cov, rows, state['converged'], '41J')
    for values in out.values():
        if isinstance(values, list):
            for row in values:
                row.update(model.metadata(item), reused=False)
    out.update(spec=model.spec, posterior=state['posts'])
    out['runtime'][0].update(seconds=seconds, newly_computed_sweeps=rows[-1]['iteration'])
    out['recovery'][0].update(
        Q_relative_error=g.previous.relative(np.diag(model.q), model.data['truth']['Q']),
        Theta_relative_error=g.previous.relative(model.b, model.data['truth']['Theta_true'].reshape(model.b.shape)))
    annotate_edges(out, model, item)
    out['state_variance'] = state['posts'][0]['var']
    out['state'][0].update(mean_marginal_state_variance=out['state_variance'].mean())
    return out


def annotate_edges(out, model, item):
    a, cov = out['arrays']['a'], out['arrays']['cov']
    truth = model.data['truth']
    off = ~np.eye(len(a), dtype=bool)
    active = truth['mask'] & off
    ranks = strength_quartiles(truth['A'], active)
    mean, actual = groups(a), truth['A'].transpose(1, 2, 0)
    gc, true_gc = out['arrays']['GC'], model.data['true_gc']
    sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    errors = a-np.hstack(truth['A'])
    z = groups(errors/sd)
    recovery = out['recovery'][0]
    precision = model.spec['map']
    weak = off & (precision < 600.)
    recovery.update(weak_precision_active_overlap=int((weak & active).sum()),
                    weak_precision_groups=int(weak.sum()),
                    active_edge_count=int(active.sum()),
                    median_active_precision=np.median(precision[active]),
                    median_inactive_precision=np.median(precision[off & ~active]))
    meta = dict(model.metadata(item), iteration=recovery['iteration'], termination=recovery['termination'])
    magnitude = np.linalg.norm(mean, axis=-1)
    ordering = np.argsort(-np.where(off, magnitude, -np.inf), kind='stable', axis=1)
    by_budget = {}
    for d in (1, 2, 3):
        keep = np.zeros_like(off)
        np.put_along_axis(keep, ordering[:, :d], True, axis=1)
        by_budget[d] = keep
        tp = int((keep & active).sum())
        recovery.update({f'per_target_{d}_TP':tp, f'per_target_{d}_FP':int(keep.sum())-tp,
                         f'per_target_{d}_FN':int(active.sum())-tp,
                         f'per_target_{d}_precision':tp/int(keep.sum()),
                         f'per_target_{d}_recall':tp/int(active.sum()),
                         f'per_target_{d}_F1':2*tp/(keep.sum()+active.sum()),
                         f'per_target_{d}_FDR':1-tp/int(keep.sum())})
    std = groups(sd)
    out['edge'] = [
        dict(meta, target=int(j), source=int(k), active=bool(active[j, k]), strength_quartile=ranks[j, k],
             precision=model.spec['map'][j, k], error_RMSE=np.linalg.norm(mean[j, k]-actual[j, k])/np.sqrt(model.p),
             coefficient_coverage95=np.mean(abs(z[j, k]) <= 1.959963984540054), mean_z=z[j, k].mean(),
             posterior_SD=std[j, k].mean(), estimate_magnitude=magnitude[j, k],
             GC_RMSE=np.sqrt(np.mean((gc[:, j, k]-true_gc[:, j, k])**2)) if gc is not None else np.nan,
             **{f'top_{d}_in_target':keep[j, k] for d, keep in by_budget.items()})
        for j, k in np.argwhere(off)]
    out['standardized_errors'] = z
    if gc is not None:
        for frequency, row in enumerate(out['spectral']):
            row.update(active_error_RMSE=np.sqrt(np.mean((gc[frequency][active]-true_gc[frequency][active])**2)),
                       inactive_energy=np.sum(gc[frequency][off & ~active]**2))


def strength_quartiles(A, mask):
    out = np.zeros(mask.shape, dtype=int)
    indexes = np.flatnonzero(mask)
    order = indexes[np.argsort(np.linalg.norm(A, axis=0).ravel()[indexes], kind='stable')]
    for q, ids in enumerate(np.array_split(order, 4), 1):
        out.ravel()[ids] = q
    return out


def rank_groups(vectors):
    magnitudes = np.linalg.norm(vectors, axis=-1)
    off = ~np.eye(len(vectors), dtype=bool)
    ranks = np.zeros_like(magnitudes)
    ranks[off] = (rankdata(magnitudes[off], method='average')-1)/(off.sum()-1)
    return magnitudes, ranks


def cosine(left, right):
    a, b = np.linalg.norm(left, axis=-1), np.linalg.norm(right, axis=-1)
    return np.clip(np.divide((left*right).sum(axis=-1), a*b, out=np.zeros_like(a),
                             where=(a > TOL) & (b > TOL)), 0., 1.)


def relevance(initial, path, blocks):
    """Inputs are coefficient arrays only, with no truth or held-out observations."""
    magnitude, rank = rank_groups(groups(initial))
    channels = {'initial_magnitude': magnitude, 'initial_rank': rank}
    formulas = {'MAG': (rank, np.ones_like(rank))}
    if path:
        vectors = [groups(path[cross]) for cross in UNIFORMS]
        magnitudes, ranks = map(np.stack, zip(*(rank_groups(x) for x in vectors)))
        for j, cross in enumerate(UNIFORMS):
            channels[f'path_mag_{cross}'], channels[f'path_rank_{cross}'] = magnitudes[j], ranks[j]
        direction = np.mean([cosine(a, b) for a, b in combinations(vectors, 2)], axis=0)
        minimum = ranks.min(axis=0)
        formulas['PATH'] = ((rank+minimum)/2, direction)
        channels.update(path_min_rank=minimum, path_avg_rank=ranks.mean(axis=0), path_rank_sd=ranks.std(axis=0),
                        path_direction=direction, attenuation_600_over_100=np.divide(
                            magnitudes[2], magnitudes[0], out=np.zeros_like(rank), where=magnitudes[0] > TOL))
    if blocks:
        a, b = map(groups, blocks)
        ma, ra = rank_groups(a)
        mb, rb = rank_groups(b)
        minimum, direction = np.minimum(ra, rb), cosine(a, b)
        formulas['REPRO'] = ((rank+minimum)/2, direction)
        formulas['REPRO-STANDALONE'] = (minimum, direction)
        channels.update(block_rank_1=ra, block_rank_2=rb, block_min_rank=minimum,
                        block_rank_diff=abs(ra-rb), block_magnitude_1=ma, block_magnitude_2=mb,
                        block_mag_agreement=np.minimum(ma, mb)/np.maximum(np.maximum(ma, mb), TOL),
                        block_direction=direction)
    return {name: {k: x**k*y for k in (2, 4, 8)} for name, (x, y) in formulas.items()}, channels


def load_data(root, digest, config, item):
    if item.get('kind') == 'new':
        return i41.required(root, digest, g.label(item)+'_DATA')
    return h.bundle(config, item)


def task_name(task):
    return tag(task['item'], task['nuisance'])+'_'+task['method']


def execute(root, digest, config, task, queue):
    name = task_name(task)
    pid = os.getpid()
    def heartbeat(progress):
        queue.put((pid, name, progress))

    heartbeat('starting')
    try:
        g.A.verify_threads()
        artifact = name+'_DONE'
        saved = unit(root, digest, artifact)
        cached = saved is not None
        if not cached:
            def calculate():
                data = load_data(root, digest, config, task['item'])
                if task['kind'] == 'block':
                    return fit_block(root, digest, config, task, data, name, heartbeat)
                spec = unit(root, digest, name+'_MAP', lambda:task['spec'])
                if spec['precision_sha256'] != task['spec']['precision_sha256']:
                    raise ValueError('Frozen precision map differs from the manifest')
                began = perf_counter()
                model = Fit(config, data, task['nuisance'], spec)
                state, rows = path_fit(root, digest, model, name, task['budget'], heartbeat, config['block'])
                heartbeat('terminal evaluation')
                return finish(model, task['item'], state, rows, perf_counter()-began)
            saved = unit(root, digest, artifact, calculate)
        import psutil
        memory = psutil.Process().memory_info()
        return dict(saved['runtime'][0], status='COMPLETED', cached=cached, artifact=artifact,
                    worker_peak_rss=getattr(memory, 'peak_wset', memory.rss))
    except Exception as exc:
        return dict(task['item'], nuisance=task['nuisance'], method=task['method'], status='FAILED',
                    artifact=name+'_DONE', error=repr(exc), traceback=format_exc())
    finally:
        queue.put((pid, None, None))


def numerical_audit(config, item, nuisance, cross, sweeps):
    g.A.verify_threads()
    data = h.bundle(config, item)
    spec = specification(f'UNIFORM-{cross}', uniform(20, cross), 'uniform')
    fit = Fit(config, data, nuisance, spec)
    original = i41.Fit(config, data, 1, nuisance, cross)
    archived = i41.required(SOURCE, config['parent_i'], i41.key(item, nuisance, 1, cross)+'_DONE')
    rows = []

    def check(name, found, reference, rtol=2e-8, atol=1e-8):
        np.testing.assert_allclose(found, reference, atol=atol, rtol=rtol, err_msg=name)
        rows.append(dict(item, nuisance=nuisance, cross_precision=cross, check=name, status='PASS',
                         max_difference=np.max(abs(np.asarray(found, dtype=float)-np.asarray(reference, dtype=float)))))

    check('uniform packed precision', fit.prior, original.prior, rtol=0, atol=0)
    a, b = fit.initial(), original.initial()
    for step in range(1, sweeps+1):
        a, b = fit.step(a, step, True), original.step(b, step, True)
        for field in ('a', 'cov', 'elbo', 'll', 'streak', 'converged'):
            check(f'{step} uniform {field}', a[field], b[field], rtol=0, atol=0)
        check(f'{step} state mean', a['posts'][0]['mean'], b['posts'][0]['mean'], rtol=0, atol=0)
        for field in g.MOMENTS:
            check(f'{step} {field}', a['posts'][0]['stats'][field], b['posts'][0]['stats'][field], rtol=0, atol=0)
        for field in ('ELBO', 'observed_likelihood', 'GC_AUPRC', 'GC_NRMSE', 'mean_change'):
            old = archived['trajectory'][step]
            if field in old:
                check(f'{step} archived {field}', a['rows'][0][field], old[field])
    _, curve = g.diagnostics(a['a'], fit.q, data, config)
    _, reference_curve = g.diagnostics(b['a'], fit.q, data, config)
    check('spectral GC array', curve, reference_curve, rtol=0, atol=0)
    i41.check_recovery(fit.recovery(archived['arrays']['a']), archived['recovery'][0])
    check('archived fixed-point coefficients', vb.update(archived['moments'], fit.b, fit.q, fit.prior)[0],
          archived['arrays']['a'], atol=2e-4, rtol=0)
    if cross == 300:
        stop = archived['recovery'][0]['iteration']
        anchor = ((stop-1)//config['block'])*config['block']
        name = i41.key(item, nuisance, 1, cross)
        state = i41.required(SOURCE, config['parent_i'], f'{name}_VB_{anchor:04d}')
        for step in range(anchor+1, stop+1):
            state = fit.step(state, step)
            row = archived['trajectory'][step]
            for name in ('ELBO', 'observed_likelihood', 'convergence_streak'):
                check(f'{step} archived convergence {name}', state['rows'][0][name], row[name])
        check('archived termination flag', state['converged'], True, rtol=0, atol=0)
        check('archived terminal mean', state['a'], archived['arrays']['a'])
        check('archived terminal covariance', state['cov'], archived['arrays']['cov'])
    return rows


def indexing_audit(config, item):
    data = h.bundle(config, item)
    edge = uniform(20, 600)
    edge[1, 3], edge[3, 1], edge[1, 2] = 100, 200, 300
    model = Fit(config, data, 'estimated', specification('INDEX', edge, 'test'))
    for i in range(20):
        for j in range(20):
            np.testing.assert_array_equal(model.prior[i, j::20], np.full(5, edge[i, j]))
    rng = np.random.default_rng(410912)
    z = rng.normal(size=(20, 5))
    gram = z.T@z
    rhs = rng.normal(size=(2, 5))
    q = np.array([.4, .9])
    prior = rng.uniform(1, 20, size=(2, 5))
    mean, cov, _ = vb.coefficient(gram, rhs, q, prior)
    for j in range(2):
        H = gram/q[j]+np.diag(prior[j])
        center = np.linalg.solve(H, rhs[j]/q[j])
        check = np.linalg.inv(H)
        np.testing.assert_allclose(mean[j], center, atol=1e-12)
        np.testing.assert_allclose(cov[j], check, atol=1e-12)
        point = center+rng.normal(size=5)
        objective = lambda x: .5*(np.linalg.norm(z@x)**2/q[j]+np.dot(prior[j], x*x))-rhs[j]@x/q[j]
        np.testing.assert_allclose(objective(point)-objective(center), .5*(point-center)@H@(point-center))
    return [dict(item, check='directed edge indexing and independent quadratic objective', status='PASS')]


def analytic(config, item, nuisance, data, cases):
    """Reuse frozen initial and uniform moments and post-hoc matched windows."""
    uniform_cases = {cross: next(c for c in cases if c['spec']['method'] == f'UNIFORM-{cross}') for cross in UNIFORMS}
    initial = Fit(config, data, nuisance, uniform_cases[100]['spec']).initial()
    contexts = {'initial': g.joint(initial['posts'])}
    contexts.update({f'UNIFORM-{cross}': result['moments'] for cross, result in uniform_cases.items()
                     if result['recovery'][0]['termination'] == 'CONVERGED'})
    out = {key: [] for key in ('fixed', 'known', 'geometry')}
    out['posteriors'], out['directions'] = {}, {}
    for case in cases:
        spec = case['spec']
        if spec['family'] not in ('uniform', 'oracle', 'practical'):
            continue
        model = Fit(config, data, nuisance, spec)
        end = case['recovery'][0]
        meta = dict(model.metadata(item), termination=end['termination'], iteration=end['iteration'])
        for label, moments in contexts.items():
            a, cov, _ = vb.update(moments, model.b, model.q, model.prior)
            np.linalg.cholesky(cov)
            result = model.recovery(a)
            out['fixed'].append(dict(meta, posterior=label, inference='Fixed posterior',
                                     **result, posterior_trace=np.trace(cov, axis1=1, axis2=2).sum()))
            geometry, directions = i41.compact_geometry(model, a, moments['stats'], meta, label)
            out['geometry'].extend(geometry)
            out['directions'][(model.method, label)] = directions
            out['posteriors'][(model.method, label)] = (a, cov)
        a, cov, _, count = g.known(model.trials, model.b, model.q, model.prior, model.p, len(model.q))
        np.testing.assert_equal(count, 995)
        window = case['window_moments']
        np.testing.assert_equal(window['N_eff'], count)
        a_window, cov_window, _ = vb.update({'stats': window}, model.b, model.q, model.prior)
        for label, mean, variance in (('Known state', a, cov), ('Latent common window', a_window, cov_window)):
            out['known'].append(dict(meta, inference=label, transitions=count, full_latent_transitions=999,
                                     **model.recovery(mean)))
            out['posteriors'][(model.method, label)] = (mean, variance)
    return out


def archived_uniform(config, item, nuisance):
    data = h.bundle(config, item)
    for cross, case in uniform_refs(config, item, nuisance).items():
        spec = specification(f'UNIFORM-{cross}', uniform(20, cross), 'uniform')
        model = Fit(config, data, nuisance, spec)
        for values in case.values():
            if isinstance(values, list):
                for row in values:
                    row.update(model.metadata(item), source='41I', reused=True)
        case['spec'] = spec
        case['runtime'][0].update(newly_computed_sweeps=0, seconds=0.)
        annotate_edges(case, model, item)
        yield case


def score_audit(item, nuisance, data, relevance_result, uniform_result):
    scores, channels = relevance_result
    off = ~np.eye(20, dtype=bool)
    truth = data['truth']
    mask = truth['mask'] & off
    active = mask[off]
    quartile = strength_quartiles(truth['A'], mask)
    grp = np.arange(100).reshape(5, 20).T
    gram = uniform_result['moments']['stats']['S_XX']
    geom = g.previous.prior_study.geom
    coherence, _ = geom.block_pairs(gram, grp, g.previous.greedy.TOL)
    q = g.nuisance(data, nuisance)[1]
    inv = np.linalg.solve(gram, np.eye(len(gram)))
    conditional = np.array([np.trace(np.linalg.inv(inv[np.ix_(idx, idx)]))/len(idx) for idx in grp])
    details, summaries, pairs, curves = [], [], [], []
    meta = dict(item, nuisance=nuisance)
    for name, sensitivity in scores.items():
        for gamma, score in sensitivity.items():
            for low in LOWS:
                precision = edge_precision(score, low)
                row = dict(meta, score=name, gamma=gamma, low=low)
                ap, auc = g.previous.greedy.ranking(active, score[off])
                strong = 600 - (600-low)*.2
                weak = 600 - (600-low)*.6
                hard = (quartile == 1)
                summary = dict(row, AUPRC=ap, AUROC=auc, active_precision_median=np.median(precision[mask]),
                               inactive_precision_median=np.median(precision[off & ~mask]),
                               delta_precision=np.median(precision[off & ~mask])-np.median(precision[mask]),
                               active_strong_fraction=np.mean(precision[mask] > strong),
                               inactive_weak_fraction=np.mean(precision[off & ~mask] < weak),
                               weak_active_strong_fraction=np.mean(precision[hard] > strong),
                               spearman_MAG=spearmanr(score[off], scores['MAG'][gamma][off]).statistic)
                ranking = np.argsort(-score[off], kind='stable')
                counts = np.cumsum(active[ranking])
                fp = np.cumsum(~active[ranking])
                values = score[off][ranking]
                ends = np.flatnonzero(np.r_[np.diff(values) != 0, True])
                allowed = ends[fp[ends] <= .05*(~active).sum()]
                if len(allowed):
                    j = allowed[-1]
                    summary.update(TPR_FPR05=counts[j]/active.sum(), precision_FPR05=counts[j]/(j+1))
                else:
                    summary.update(TPR_FPR05=0., precision_FPR05=np.nan)
                for count in (20, 40, 60):
                    summary.update({f'precision_at_{count}':counts[count-1]/count,
                                    f'recall_at_{count}':counts[count-1]/active.sum()})
                chosen = {}
                for d in (1, 2, 3):
                    index = np.argsort(-np.where(off, score, -np.inf), axis=1, kind='stable')[:, :d]
                    keep = np.zeros_like(off)
                    np.put_along_axis(keep, index, True, axis=1)
                    found = np.sum(keep & mask)
                    summary.update({f'per_target_precision_{d}': found/keep.sum(),
                                    f'per_target_recall_{d}': found/mask.sum(),
                                    f'weak_per_target_recall_{d}': (keep & hard).sum()/hard.sum()})
                    chosen[d] = keep
                summaries.append(summary)
                if gamma == 4 and low == 100:
                    curves.extend(dict(row, threshold=values[j], TPR=counts[j]/active.sum(),
                                       FPR=fp[j]/(~active).sum(), precision=counts[j]/(j+1)) for j in ends)
                for target, source in np.argwhere(off):
                    actives = np.flatnonzero(mask[target])
                    close = actives[actives != source]
                    if len(close):
                        match = close[np.argmax(coherence[source, close])]
                        c, margin = coherence[source, match], score[target, match]-score[target, source]
                    else:
                        c = margin = np.nan
                    entry = dict(row, target=int(target), source=int(source), relevance=score[target, source],
                                 precision=precision[target, source], active=bool(mask[target, source]),
                                 strength_quartile=int(quartile[target, source]), coherence_to_active=c,
                                 active_margin=margin, conditional_information=conditional[source]/q[target],
                                 true_magnitude=np.linalg.norm(truth['A'][:, target, source]),
                                 **{f'top_{d}_in_target': keep[target, source] for d, keep in chosen.items()},
                                 **{key:value[target, source] for key, value in channels.items()})
                    details.append(entry)
    for left, right in combinations(scores, 2):
        pairs.append(dict(meta, first_score=left, second_score=right,
                          spearman=spearmanr(scores[left][4][off], scores[right][4][off]).statistic))
    return dict(edges=details, summary=summaries, curves=curves, correlations=pairs)

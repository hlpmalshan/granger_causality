"""Post-hoc audit only: never fit, update parameters, or write original results."""
import argparse
import csv
import json
from pathlib import Path
import time

from src.utils.qshrink38_environment import configure
configure()

import numpy as np
from src.stats.latent_checkpoint_audit import parameter_changes, edge_stability, support_stability
from src.stats.gp_ard_diagnostics import coefficient_metrics
from src.stats.bq38_metrics import spectral_result
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.gp_moment_meg_support import file_hash, unit
from src.ssm.tempered_screen import frozen_screen_scores
from src.ssm.multiscore_screens import select_sources
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.qshrink38_io import atomic_csv, atomic_json
from src.utils.restart38_environment import verify_threads


def markdown_table(rows, columns):
    labels = [label for key, label, fmt in columns]
    lines = ['| '+' | '.join(labels)+' |', '| '+' | '.join('---' for _ in columns)+' |']
    for row in rows:
        lines.append('| '+' | '.join(format(row[key], fmt) for key, label, fmt in columns)+' |')
    return '\n'.join(lines)


def write_report(rows, sources, endpoint, output):
    recovery = markdown_table(rows, [(k, label, fmt) for k, label, fmt in (
        ('iteration', 'Iteration', 'd'), ('active_A_RMSE', 'Active A RMSE', '.8f'),
        ('B_RMSE', 'B RMSE', '.8f'), ('A_AUPRC', 'A AUPRC', '.6f'),
        ('GC_AUPRC', 'GC AUPRC', '.6f'), ('spectral_GC_NRMSE', 'Spectral GC NRMSE', '.6f'))])
    drift = markdown_table(rows, [(k, label, fmt) for k, label, fmt in (
        ('iteration', 'Iteration', 'd'), ('offdiag_A_relative_change', 'Offdiag A change', '.3%'),
        ('self_A_relative_change', 'Self A change', '.3%'),
        ('B_source_relative_change_median', 'Source B change: median', '.3%'),
        ('B_source_relative_change_max', 'Source B change: max', '.3%'),
        ('screen_Jaccard', 'Screen Jaccard', '.6f'), ('A_Spearman', 'A rank rho', '.6f'),
        ('GC_Spearman', 'GC rank rho', '.6f'), ('A_top_k_overlap', 'A top20 overlap', 'd'),
        ('GC_top_k_overlap', 'GC top20 overlap', 'd'))])
    source_table = markdown_table([s for s in sources if s['iteration'] == 1600], [
        ('source', 'Source (zero based)', 'd'), ('B_relative_change', 'Relative B change', '.3%'),
        ('B_change_L2', 'Absolute B change L2', '.7f'), ('B_RMSE', 'B RMSE', '.7f'),
        ('fraction_of_B_change_SSE', 'Fraction of B change SSE', '.3%')])
    first, last = rows[0], rows[-1]
    report = f'''# 370107-r2 post-hoc checkpoint convergence audit

Selected Q_FIX_010 (fixed lambda 0.10), C11/BEST_QEST, IND-DENSE, Mx=20/My=40.
This is the failed untouched-confirmation screening fit; no GP refit is represented here.
No fitting iterations were performed. Six read-only E-steps reconstructed the frozen MOMENT screening score.
No checkpoint, original output, frozen choice, or validation gate was changed.
All five final-checkpoint recovery/ranking metrics reproduce historical output exactly.

## Definitions

Changes use 100-iteration windows: 1100 to 1200, then each preceding listed checkpoint.
Relative change is ||new-old|| / max(||old||, 1e-12) for the indicated block.
Offdiag A excludes every self lag; self A includes all five diagonal lag coefficients per source.
Source-wise B uses the three input-lag coefficients for each latent source, B[:,i,:].
A AUPRC uses offdiagonal lag-vector norms. Spectral metrics use the original 128 frequencies,
checkpoint Q, production transfer GC, and the original mean active-edge curve NRMSE.
Screen support is a diagnostic reconstruction of the frozen ALPHA top8 union MOMENT top8,
with original source-index tie breaking; the actual IND-DENSE fit always includes all 380 offdiagonal edges.
Ranking rho is global offdiagonal Spearman; top20 is fixed independently of truth.

## Recovery

{recovery}

## Consecutive-checkpoint drift and stability

{drift}

## Interpretation

From 1200 to 1600, active A RMSE changes by {last['active_A_RMSE']/first['active_A_RMSE']-1:+.3%},
B RMSE changes by {last['B_RMSE']/first['B_RMSE']-1:+.3%}, and spectral GC NRMSE changes by
{last['spectral_GC_NRMSE']/first['spectral_GC_NRMSE']-1:+.3%}.
GC AUPRC changes by {last['GC_AUPRC']-first['GC_AUPRC']:+.6f} absolute.
Thus recovery does not uniformly improve with the extra iterations.
Self A accounts for {last['self_A_fraction_of_A_change_SSE']:.3%} of squared A movement over 1500 to 1600.
At 1600, saved single-iteration A change is {last['single_step_A_relative_change']:.8g}
and B change is {last['single_step_B_relative_change']:.8g}; both exceed the unchanged 1e-4 criterion.
Support/rank stability does not establish full parameter convergence.
Over the full 1200 to 1600 interval, screen Jaccard is {endpoint['screen_Jaccard']:.6f},
A rank rho is {endpoint['A_Spearman']:.6f}, and GC rank rho is {endpoint['GC_Spearman']:.6f}.
These observations do not override the experiment's scientific convergence failure.

## Source-wise B, 1500 to 1600

{source_table}

All 100 source-by-checkpoint records are in source_wise_B_changes.csv; all edge scores,
screen memberships and truth labels are in edge_scores_and_screen.csv.
audit_manifest.json records original input SHA256 hashes, identity/configuration validation,
no fitting, thread counts, and exact final-metric agreement.
'''
    (output/'audit_report.md').write_text(report, encoding='utf8')


def run(source, output):
    started = time.perf_counter()
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents:
        raise ValueError('Audit output must be separate from the completed experiment')
    threads = verify_threads()
    config = json.loads((source/'experiment_config.json').read_text())
    digest = configuration_digest(config)
    terminal = json.loads((source/'terminal_status.json').read_text())
    if digest != terminal['configuration_digest']:
        raise ValueError('Stored configuration digest mismatch')
    selected = json.loads((source/'frozen_Q_method.json').read_text())['selected_Q_method']
    if selected != 'Q_FIX_010':
        raise ValueError('This audit is predeclared for the failed Q_FIX_010 confirmation fit')
    prefix = 'S4_Q_FIX_010_370107r2_DENSE_fit'
    logical = source/'checkpoints'/(prefix+'.pkl')
    pointer = json.loads(logical.with_suffix('.pkl.model.json').read_text())
    final = load_model(logical, digest)
    paths = {}
    for iteration in (1100, 1200, 1300, 1400, 1500, 1600):
        candidates = sorted(logical.parent.glob(f'{prefix}.iteration_{iteration:04d}_*.pkl'))
        if iteration == pointer['iteration']:
            path = logical.parent/pointer['state_file']
        elif len(candidates) == 1:
            path = candidates[0]
        else:
            raise ValueError(f'Checkpoint {iteration}: expected one unambiguous historical state')
        paths[iteration] = path
    protected = list(paths.values()) + [source/p for p in (
        'experiment_config.json', 'terminal_status.json', 'frozen_Q_method.json',
        'frozen_screen_rule.json', 'untouched_confirmation.csv',
        'artifacts/data_370107_2.pkl', 'artifacts/data_370107_2.sha256.json',
        'artifacts/truth_gc_370107.pkl', 'artifacts/truth_gc_370107.sha256.json')]
    protected.append(logical.with_suffix('.pkl.model.json'))
    before = {str(p): file_hash(p) for p in protected}
    data = unit(source, digest, 'data_370107_2')['data']
    truth_spectra = unit(source, digest, 'truth_gc_370107')
    rule = json.loads((source/'frozen_screen_rule.json').read_text())
    m = len(data['Q'])
    off = ~np.eye(m, dtype=bool)
    omega = np.linspace(0, np.pi, config['n_frequencies'])
    rows, source_rows, edge_rows = [], [], []
    previous = anchor = None
    for iteration, path in paths.items():
        model = load_model(path, digest)
        if (model.n_iter_ != iteration or len(model.history_) != iteration or
                model.q_method_ != selected or model.cell_ != 'BEST_QEST'):
            raise ValueError('Unexpected checkpoint identity')
        # The final checkpoint contains the entire saved history: validate its prefix.
        if json.dumps(model.history_[-1], sort_keys=True) != json.dumps(final.history_[iteration-1], sort_keys=True):
            raise ValueError('Checkpoint history does not match final trajectory')
        A, B, Q = (np.asarray(v).copy() for v in (model.A_mean_matrices_, model.B_matrices, model.Q))
        alpha = model.alpha_mean_.copy()
        model.attach_monitor(None, 'POSTHOC_AUDIT')
        raw = model.smooth(data['y'], data['u'], model.A_mean_matrices_)
        stats = raw['sufficient_statistics']
        values = frozen_screen_scores(alpha, stats['S_zz'], stats['S_zx'])
        support = np.eye(m, dtype=bool)
        for target, sources in enumerate(select_sources(values['ranks'], rule)):
            support[target, sources] = True
        recovery = coefficient_metrics(model, data, {})[0]
        spectral, ranking, gc = spectral_result(A, Q, data, truth_spectra, omega, np.ones((m, m), bool), {})
        scores = dict(A=np.linalg.norm(A, axis=0), GC=gc, **values['scores'])
        row = dict(iteration=iteration, active_A_RMSE=recovery['active_RMSE'],
                   B_RMSE=float(np.sqrt(np.mean((B-np.asarray(data['B']))**2))),
                   A_AUPRC=point_ranking(data['mask'][off], scores['A'][off], {}, 'lag_vector_norm')['AUPRC'],
                   GC_AUPRC=ranking['AUPRC'], spectral_GC_NRMSE=spectral['active_spectral_gc_NRMSE'],
                   observed_log_likelihood=float(raw['log_likelihood']),
                   fitted_offdiag_support_edges=int(off.sum()), screen_edges=int(np.sum(support & off)))
        row.update({'single_step_'+key: model.history_[-1][key] for key in (
            'A_relative_change', 'alpha_relative_change', 'B_relative_change',
            'Q_relative_change', 'observed_log_likelihood_relative_change')})
        if previous is not None:
            changes, sources = parameter_changes(A, previous['A'], B, previous['B'], np.asarray(data['B']))
            row.update(reference_iteration=previous['iteration'], interval_iterations=iteration-previous['iteration'],
                       **changes, **support_stability(support, previous['support'], off))
            source_rows.extend(dict(iteration=iteration, reference_iteration=previous['iteration'], **s) for s in sources)
            for score in scores:
                row.update({score+'_'+k: v for k, v in edge_stability(scores[score], previous['scores'][score], off, m).items()})
            rows.append(row)
        for target, src in zip(*np.where(off)):
            edge_rows.append(dict(iteration=iteration, target=int(target), source=int(src),
                true_active=bool(data['mask'][target, src]), diagnostic_screen_retained=bool(support[target, src]),
                **{label+'_score': float(matrix[target, src]) for label, matrix in scores.items()}))
        if not (np.array_equal(A, model.A_mean_matrices_) and np.array_equal(B, model.B_matrices) and
                np.array_equal(Q, model.Q) and np.array_equal(alpha, model.alpha_mean_, equal_nan=True) and model.n_iter_ == iteration):
            raise AssertionError('Audit changed checkpoint parameters in memory')
        previous = dict(iteration=iteration, A=A, B=B, scores=scores, support=support)
        if iteration == 1200:
            anchor = previous
        print(f'\rCheckpoint audit [{iteration-1000:4d}/600] iteration {iteration}', end='', flush=True)
    print()
    saved = list(csv.DictReader((source/'untouched_confirmation.csv').open()))
    reference = next(r for r in saved if r['q_method'] == selected and r['network'] == '370107' and
                     r['replicate'] == '2' and r['method'] == 'IND-DENSE')
    agreement = {}
    for audit_key, original_key in (('active_A_RMSE', 'active_RMSE'), ('B_RMSE', 'B_RMSE'),
            ('A_AUPRC', 'A_AUPRC'), ('GC_AUPRC', 'GC_AUPRC'), ('spectral_GC_NRMSE', 'active_spectral_gc_NRMSE')):
        agreement[audit_key] = abs(rows[-1][audit_key]-float(reference[original_key]))
    if max(agreement.values()) > 1e-12:
        raise AssertionError(f'Final metrics do not reproduce historical output: {agreement}')
    after = {str(p): file_hash(p) for p in protected}
    if before != after:
        raise AssertionError('Original experiment input changed during audit')
    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(rows, output/'checkpoint_metrics.csv')
    atomic_csv(source_rows, output/'source_wise_B_changes.csv')
    atomic_csv(edge_rows, output/'edge_scores_and_screen.csv')
    endpoint = support_stability(previous['support'], anchor['support'], off)
    changes, _ = parameter_changes(previous['A'], anchor['A'], previous['B'], anchor['B'], np.asarray(data['B']))
    endpoint.update(changes)
    for score in previous['scores']:
        endpoint.update({score+'_'+key: value for key, value in
            edge_stability(previous['scores'][score], anchor['scores'][score], off, m).items()})
    atomic_json(endpoint, output/'endpoint_1200_to_1600.json')
    write_report(rows, source_rows, endpoint, output)
    atomic_json(dict(configuration_digest=digest, source=str(source), Q_method=selected,
        network=370107, replicate=2, cell='BEST_QEST', method='IND-DENSE',
        iterations=[r['iteration'] for r in rows], baseline_iteration=1100,
        change_definition='100-iteration Frobenius norm delta / preceding checkpoint block norm; floor 1e-12',
        B_source_definition='Latent source i: all three input-lag coefficients B[:,i,:]; source indices zero based',
        screen_definition='Diagnostic only: unchanged frozen ALPHA top8 union MOMENT top8 per target; no refit',
        ranking_definition='All offdiagonal directed edges; global Spearman; top20 fixed independently of truth; row-major tie break',
        spectral_definition='Historical production transfer spectral GC with checkpoint Q; original 128 frequencies; mean active-edge NRMSE',
        final_metric_absolute_discrepancies=agreement, original_files_unchanged=True, original_SHA256=before,
        fitting_iterations_performed=0, readonly_E_steps=len(paths), threads=threads,
        wall_seconds=time.perf_counter()-started), output/'audit_manifest.json')
    print(f'Audit complete: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(r'G:\Learning Materials\results\experiment_38a_qshrink'))
    parser.add_argument('--output', type=Path, default=Path(r'G:\Learning Materials\results\posthoc_38a_qshrink_370107r2_convergence_audit'))
    args = parser.parse_args()
    run(args.source, args.output)

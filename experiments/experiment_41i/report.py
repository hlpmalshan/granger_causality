"""Matched comparisons and figures for the fixed 41I design."""
from itertools import combinations
import os
import uuid

import numpy as np
import pandas as pd

from experiments.experiment_41e.__main__ import plot
from src.stats import regularization41i as study
from src.utils.qshrink38_io import atomic_csv

FIELDS = study.METRICS + ('state_NRMSE', 'trial_1_NRMSE', 'g_active', 'r_active',
                          'degradation_GC_AUPRC', 'degradation_A_AUPRC', 'degradation_RelErr_A',
                          'degradation_GC_NRMSE', 'inactive_cross_energy_fraction', 'iteration')
HIGH = {'GC_AUPRC', 'A_AUPRC', 'heldout_loglik_per_T'}
META = ['seed', 'rho', 'nuisance', 'K', 'method', 'inference', 'cross_precision', 'effective_precision',
        'self_precision', 'dataset', 'initialization', 'termination', 'reused', 'source', 'iteration']
FILES = dict(recovery='terminal_recovery', trajectory='optimization_trajectories',
             checkpoint='checkpoint_recovery', uncertainty='posterior_uncertainty',
             geometry='information_geometry_summary', state='trial_state_diagnostics',
             spectral='spectral_error', lag='lag_recovery', predictive='heldout_predictive_evaluation',
             runtime='runtime_convergence', known='known_state_regularization',
             fixed='fixed_posterior_diagnostics', references='oracle_and_archived_reference')


def paired(terminal, known, fixed, reference):
    pairs = []

    def contrast(label, name, a, b):
        for metric in FIELDS:
            before, after = a.get(metric, np.nan), b.get(metric, np.nan)
            if not (np.isfinite(before) and np.isfinite(after)):
                continue
            delta = after - before
            # Attenuation diagnostics are distances from the reference amplitude of one.
            if metric in ('g_active', 'r_active'):
                improvement = abs(before-1.) - abs(after-1.)
            else:
                improvement = delta if metric in HIGH else -delta
            data = {field: b[field] for field in META}
            pairs.append(dict(data, analysis=label, comparison=name, metric=metric,
                              K_from=a['K'], cross_from=a['cross_precision'],
                              inference_from=a['inference'], context=b.get('context', ''),
                              termination_from=a['termination'], iteration_from=a['iteration'],
                              valid_pair=all(x['termination'] in ('CONVERGED', 'ANALYTIC', 'ARCHIVED') for x in (a, b)),
                              before=before, after=after, absolute=delta,
                              percent=100*delta/abs(before) if before else np.nan, signed_improvement=improvement))

    for _, group in terminal.groupby(['seed', 'rho', 'nuisance', 'dataset']):
        entries = {(row['K'], row['cross_precision']): row for row in group.to_dict('records')}
        for K in study.SIZES:
            for left, right in combinations(study.PRECISIONS, 2):
                if (K, left) in entries and (K, right) in entries:
                    contrast('A fixed K', f'{right} vs {left}', entries[K, left], entries[K, right])
        for cross in study.PRECISIONS:
            for left, right in combinations(study.SIZES, 2):
                if (left, cross) in entries and (right, cross) in entries:
                    contrast('B fixed precision', f'K{right} vs K{left}', entries[left, cross], entries[right, cross])
        for left, right in combinations(zip(study.SIZES, study.PRECISIONS), 2):
            if left in entries and right in entries:
                contrast('C effective precision 100', f'K{right[0]} vs K{left[0]}', entries[left], entries[right])

    for _, group in known.groupby(['seed', 'rho', 'nuisance', 'K', 'dataset', 'inference']) if len(known) else []:
        entries = group.set_index('cross_precision', drop=False).to_dict('index')
        for left, right in combinations(study.PRECISIONS, 2):
            label = ('D known-state regularization' if entries[left]['inference'] == 'Known state'
                     else 'D latent common window')
            contrast(label, f'{right} vs {left}', entries[left], entries[right])
    for _, group in fixed.groupby(['seed', 'rho', 'nuisance', 'K', 'dataset', 'context']) if len(fixed) else []:
        entries = group.set_index('cross_precision', drop=False).to_dict('index')
        for left, right in combinations(study.PRECISIONS, 2):
            contrast('D fixed posterior', f'{right} vs {left}', entries[left], entries[right])
    ids = ['seed', 'rho', 'nuisance', 'K', 'dataset']
    oracle = known[known.inference == 'Known state'] if len(known) else known
    if len(known):
        keys = ids+['cross_precision']
        lookup = oracle.set_index(keys, drop=False).to_dict('index')
        for row in known[known.inference == 'Latent common-window update'].to_dict('records'):
            contrast('D reference gap', 'Known state to latent common-window update',
                     lookup[tuple(row[field] for field in keys)], row)
    for comparison, frame, controls in (
            ('Known state to Full VB', oracle, ids+['cross_precision']),
            ('Initial estimate to Full VB', reference, ids)):
        if frame.empty:
            continue
        lookup = frame.set_index(controls, drop=False).to_dict('index')
        for row in terminal.to_dict('records'):
            match = lookup.get(tuple(row[field] for field in controls))
            if match is not None:
                contrast('D reference gap', comparison, match, row)
    return pd.DataFrame(pairs)


def summary(pairs):
    group = ['analysis', 'comparison', 'inference', 'context', 'K', 'cross_precision', 'nuisance', 'rho',
             'metric', 'valid_pair']
    return pairs.groupby(group, dropna=False).agg(
        networks=('seed', 'nunique'), median_change=('absolute', 'median'),
        median_percent=('percent', 'median'), minimum_change=('absolute', 'min'),
        maximum_change=('absolute', 'max'), improved=('signed_improvement', lambda v: int((v > 0).sum())),
        degraded=('signed_improvement', lambda v: int((v < 0).sum()))).reset_index()


def single(root, cases):
    cases = list(cases)
    terminal = pd.DataFrame([row for case in cases for row in case['recovery']])
    reference = pd.DataFrame([dict(case['checkpoint'][0], inference='40H initialization', termination='ARCHIVED')
                              for case in cases if case['recovery'][0]['cross_precision'] == 100])
    contrasts = paired(terminal, pd.DataFrame(), pd.DataFrame(), reference)
    atomic_csv(terminal, root/'terminal_recovery.csv')
    atomic_csv(reference, root/'oracle_and_archived_reference.csv')
    atomic_csv(contrasts, root/'paired_recovery_comparison.csv')
    atomic_csv(summary(contrasts), root/'regularization_information_summary.csv')


def text_file(path, lines):
    temp = path.with_name(f'{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        temp.write_text('\n'.join(lines)+'\n', encoding='utf8')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def heatmaps(root, terminal):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for nuisance, rows in terminal.groupby('nuisance'):
        fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout='constrained')
        for ax, metric in zip(axes.flat, study.METRICS):
            table = rows.pivot_table(index='K', columns='cross_precision', values=metric, aggfunc='median')
            values = table.reindex(index=study.SIZES, columns=study.PRECISIONS).to_numpy()
            image = ax.imshow(np.ma.masked_invalid(values), cmap='viridis', aspect='auto')
            for (i, j), value in np.ndenumerate(values):
                if np.isfinite(value):
                    ink = 'white' if image.norm(value) < .6 else 'black'
                    ax.text(j, i, f'{value:.4g}', ha='center', va='center', color=ink)
            ax.set(xticks=range(3), xticklabels=study.PRECISIONS, yticks=range(3), yticklabels=study.SIZES,
                   title=metric.replace('_', ' '), xlabel='Cross precision', ylabel='Training trials')
        fig.savefig(root/'figures'/f'precision_information_{nuisance}.png', dpi=160, facecolor='white')
        plt.close(fig)


def representative(root, cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for nuisance in ('true', 'estimated'):
        selected = [case for case in cases if (lambda r: r['seed'] == 370121 and r['rho'] == .95
                    and r['nuisance'] == nuisance and r['K'] == 1)(case['recovery'][0])]
        if not selected:
            continue
        truth = selected[0]['arrays']
        methods = ['Truth'] + [case['recovery'][0]['method'] for case in selected]
        estimates = [truth['truth_A']] + [study.vb.unpack(c['arrays']['a'], len(truth['truth_A'])) for c in selected]
        spectral = [truth['truth_GC']] + [c['arrays']['GC'] for c in selected]
        matrices = [list(map(lambda A: np.linalg.norm(A, axis=0), estimates)),
                    [np.trapezoid(s, axis=0) if s is not None else None for s in spectral]]
        fig, axes = plt.subplots(2, len(methods), figsize=(12, 6), layout='constrained', squeeze=False)
        for label, values, group in zip(('AR lag norm', 'Integrated GC'), matrices, axes):
            maximum = max(np.max(x) for x in values if x is not None)
            for ax, name, value in zip(group, methods, values):
                if value is not None:
                    image = ax.imshow(value, vmin=0, vmax=maximum, cmap='viridis')
                ax.set(title=name, xlabel='Source', ylabel=f'{label} target')
            fig.colorbar(image, ax=group, shrink=.7)
        fig.savefig(root/'figures'/f'representative_network_{nuisance}.png', dpi=160, facecolor='white')
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
        mask = truth['mask']
        off = ~np.eye(len(mask), dtype=bool)
        f = np.linspace(0, .5, len(spectral[0]))
        for ax, label, select in zip(axes, ('Active', 'Inactive'), (mask, off & ~mask)):
            i, j = np.argwhere(select)[0]
            for name, curve in zip(methods, spectral):
                if curve is not None:
                    ax.plot(f, curve[:, i, j], label=name)
            ax.set(xlabel='Cycles per sample', ylabel='Spectral GC', title=f'{label} edge {j} → {i}')
            ax.legend()
        fig.savefig(root/'figures'/f'representative_spectra_{nuisance}.png', dpi=160, facecolor='white')
        plt.close(fig)


def tradeoffs(terminal):
    rows = []
    for _, group in terminal.groupby(['seed', 'rho', 'nuisance', 'K']):
        eligible = group[group.termination == 'CONVERGED'].dropna(subset=list(study.METRICS))
        for row in group.to_dict('records'):
            label = {field: row[field] for field in META}
            available = row['termination'] == 'CONVERGED' and all(np.isfinite(row[m]) for m in study.METRICS)
            dominators = []
            if available:
                for other in eligible.to_dict('records'):
                    benefit = [(other[m]-row[m]) * (1 if m in HIGH else -1) for m in study.METRICS]
                    if min(benefit) >= 0 and max(benefit) > 0:
                        dominators.append(str(other['cross_precision']))
            rows.append(dict(label, evaluable=available, eligible_configurations=len(eligible),
                             pareto=None if not available else not dominators, dominated_by=','.join(dominators)))
    return pd.DataFrame(rows)


def conclusions(root, frames, pairs, aggregates):
    terminal = frames['recovery']
    total = len(terminal)
    converged = int((terminal.termination == 'CONVERGED').sum())
    lines = ['# Experiment 41I scientific report', '',
             f'{converged} of {total} Full VB endpoints converged under the frozen stopping rule.',
             'The paired tables separate budget-limited endpoints. Each nuisance and persistence stratum contains three networks.',
             'All changes below are paired medians in original metric units. AUPRC and held-out likelihood favor larger values. Errors favor smaller values.', '']
    valid = aggregates[aggregates.valid_pair]
    sample = pairs[(pairs.K == 1) & pairs.valid_pair &
                   (((pairs.analysis == 'A fixed K') & (pairs.cross_from == 100)) |
                    (pairs.comparison == 'Initial estimate to Full VB'))]
    outcomes = sample.pivot(
        index=['seed', 'rho', 'nuisance', 'cross_precision', 'comparison'],
        columns='metric', values='signed_improvement')
    main = list(study.METRICS)
    lines.extend(['## Matched single-trial outcomes', '',
                  '| Comparison | Nuisance | Cross precision | Joint ranking and A error gains | All eight metrics improved |',
                  '|---|---|---:|---:|---:|'])
    for (name, nuisance, cross), rows in outcomes.groupby(level=['comparison', 'nuisance', 'cross_precision']):
        evaluable = rows.reindex(columns=main).dropna()
        jointly = (evaluable[['GC_AUPRC', 'A_AUPRC', 'RelErr_A']] > 0).all(axis=1).sum()
        every = (evaluable > 0).all(axis=1).sum()
        lines.append(f'| {name} | {nuisance} | {cross} | {jointly}/{len(evaluable)} | {every}/{len(evaluable)} |')
    lines.append('')
    sections = (
        ('Single-trial feasibility', valid[(valid.K == 1) & valid.analysis.isin(['A fixed K', 'D reference gap'])]
         .query("analysis == 'A fixed K' or comparison == 'Initial estimate to Full VB'"), study.METRICS),
        ('Information accumulation and nominal scaling', valid[valid.analysis.str.startswith(('B ', 'C '))],
         ('GC_AUPRC', 'A_AUPRC', 'RelErr_A', 'GC_NRMSE', 'heldout_loglik_per_T')),
        ('Active attenuation and spectral magnitude', valid[valid.analysis == 'A fixed K'],
         ('active_A_RMSE', 'inactive_A_RMSE', 'g_active', 'r_active', 'GC_NRMSE')),
        ('Known-state and fixed-posterior controls', valid[valid.analysis.isin(
            ['A fixed K', 'D fixed posterior', 'D known-state regularization',
             'D latent common window', 'D reference gap'])],
         ('GC_AUPRC', 'RelErr_A', 'active_A_RMSE', 'inactive_A_RMSE')),
        ('Peak-to-terminal objective mismatch', valid[(valid.analysis == 'A fixed K') & (valid.K == 1)],
         ('degradation_GC_AUPRC', 'degradation_A_AUPRC', 'degradation_RelErr_A', 'degradation_GC_NRMSE')),
        ('Practical estimated-nuisance inference', valid[(valid.analysis == 'A fixed K') & (valid.nuisance == 'estimated')],
         ('heldout_loglik_per_T', 'GC_AUPRC', 'RelErr_A', 'trial_1_NRMSE', 'iteration')))
    for heading, frame, metrics in sections:
        lines.extend([f'## {heading}', ''])
        selected = frame[frame.metric.isin(metrics)]
        if selected.empty:
            lines.extend(['No qualified matched results for this comparison.', ''])
            continue
        columns = ['analysis', 'comparison', 'context', 'K', 'cross_precision', 'nuisance', 'rho']
        lines.extend(['| Analysis | Contrast | Fixed posterior | K | Cross precision | Nuisance | Persistence | '
                      + ' | '.join(metrics) + ' |',
                      '|'+ '---|'*(len(columns)+len(metrics))])
        for key, group in selected.groupby(columns, dropna=False):
            values = group.set_index('metric').median_change
            lines.append('| ' + ' | '.join([*(str(x) for x in key),
                                            *(f'{values[m]:+.4g}' if m in values else '—' for m in metrics)]) + ' |')
        lines.append('')
    lines.extend(['## Posterior reliability', '',
                  'These 95% coverages are medians over converged Full VB endpoints. Coefficient-level coverage is descriptive.',
                  '', '| K | Cross precision | Nuisance | Persistence | Self | Active | Inactive |',
                  '|---|---|---|---|---|---|---|'])
    posterior = frames['uncertainty'].query("inference == 'Full VB' and termination == 'CONVERGED' and nominal == .95")
    for key, rows in posterior.groupby(['K', 'cross_precision', 'nuisance', 'rho']):
        coverage = rows.groupby('group').coverage.median()
        lines.append('| ' + ' | '.join([*map(str, key), *(f'{coverage[g]:.3f}' for g in ('self', 'active', 'inactive'))]) + ' |')
    fresh = frames['runtime'].query('reused == False')
    lines.extend(['', '## Runtime and interpretation', '',
                  f'The new fits used {fresh.newly_computed_sweeps.sum():.0f} total sweeps. '
                  f'The median measured sweep took {fresh.average_sweep_seconds.median():.3g} seconds.',
                  'Absolute prior precision, K, and precision/K are linked by design. Fixed-posterior contrasts isolate a conditional update. '
                  'Differences from iterative effects are evidence about feedback and have no additive causal interpretation.',
                  'The held-out trial is used for evaluation. This experiment retains every registered precision for comparison.'])
    text_file(root/'scientific_report.md', lines)


def write(root, fit_results, control_results):
    fits, controls = list(fit_results), list(control_results)
    assert len(fits) == 108 and len(controls) == 36
    frames = {}
    for key, file in FILES.items():
        frame = pd.DataFrame([row for case in fits+controls for row in case.get(key, [])])
        frames[key] = frame
        atomic_csv(frame, root/f'{file}.csv')
    geometry = frames['geometry'].groupby(META+['geometry_stage', 'group'], dropna=False).agg(
        targets=('target', 'nunique'), min_H=('min_H', 'min'), max_H=('max_H', 'max'),
        min_H_per_transition=('min_H_per_transition', 'min'), max_H_per_transition=('max_H_per_transition', 'max'),
        median_condition_H=('condition_H', 'median'), min_P=('min_P', 'min'), max_P=('max_P', 'max'),
        median_condition_P=('condition_P', 'median'), min_whitened=('min_whitened', 'min'),
        max_whitened=('max_whitened', 'max'), median_rank=('effective_rank', 'median'),
        mutual_coherence=('mutual_coherence', 'max'), median_weak_prior_share=('mean_weak_prior_share', 'median'),
        median_weak_error_fraction=('weak_error_fraction', 'median')).reset_index()
    atomic_csv(geometry, root/'information_geometry_by_run.csv')
    atomic_csv(pd.concat([pd.read_csv(root/stage/'run_manifest.csv') for stage in ('single', 'matrix', 'controls')],
                         ignore_index=True), root/'run_manifest.csv')
    terminal = frames['recovery']
    paired_rows = paired(terminal, frames['known'], frames['fixed'], frames['references'])
    aggregates = summary(paired_rows)
    atomic_csv(paired_rows, root/'paired_recovery_comparison.csv')
    atomic_csv(aggregates, root/'regularization_information_summary.csv')
    atomic_csv(tradeoffs(terminal), root/'recovery_pareto_tradeoffs.csv')
    atomic_csv(terminal[META+['g_active', 'r_active', 'active_A_RMSE', 'active_group_error', 'signed_active_bias']],
               root/'active_attenuation.csv')
    (root/'figures').mkdir(exist_ok=True)
    qualified = terminal[terminal.termination == 'CONVERGED']
    heatmaps(root, qualified)
    for nuisance, rows in qualified.groupby('nuisance'):
        plot(root, f'cross_precision_response_{nuisance}', rows, 'K', list(study.METRICS), 'cross_precision')
        plot(root, f'active_attenuation_{nuisance}', rows, 'K', ['g_active', 'r_active'], 'cross_precision')
    checkpoints = frames['checkpoint'].query('K == 1')
    plot(root, 'single_trial_recovery', checkpoints, 'method', list(study.METRICS[:7]), 'iteration')
    plot(root, 'single_trial_residuals', frames['trajectory'].query('K == 1'), 'method',
         ['mean_change', 'covariance_change', 'state_change', 'moment_change', 'elbo_change_per_T',
          'likelihood_change_per_T'], 'iteration')
    plot(root, 'sweeps_and_degradation', qualified, 'method',
         ['iteration', 'degradation_GC_AUPRC', 'degradation_RelErr_A'], 'K')
    comparisons = pd.concat([qualified, frames['known'], frames['fixed']], ignore_index=True)
    comparisons = comparisons.assign(control=comparisons.context.fillna(comparisons.inference))
    plot(root, 'analytic_vs_full_VB', comparisons.query('K == 1'), 'control',
         ['GC_AUPRC', 'active_A_RMSE', 'inactive_A_RMSE'], 'cross_precision')
    plot(root, 'coverage', frames['uncertainty'].query("K == 1 and inference == 'Full VB' and termination == 'CONVERGED'"),
         ['method', 'group'], ['coverage', 'mean_SD', 'SSE_over_posterior_variance'], 'nominal')
    plot(root, 'coverage_vs_precision', frames['uncertainty'].query(
         "K == 1 and inference == 'Full VB' and termination == 'CONVERGED' and nominal == .95"),
         'group', ['coverage', 'mean_SD'], 'cross_precision')
    geometry = frames['geometry'].query("group == 'all'")
    plot(root, 'geometry_prior_share', geometry, 'geometry_stage',
         ['mean_weak_prior_share', 'condition_H', 'condition_P'], 'cross_precision')
    tradeoff_figures(root, qualified, frames['uncertainty'], fits)
    representative(root, fits)
    conclusions(root, frames, paired_rows, aggregates)
    text_file(root/'methodology.md', [
        '# Experiment 41I methodology', '',
        '41G supplies nested trial subsets, the held-out trial, 40H sweep-10 starts, and the single-trial and known-state baselines. '
        '41H supplies the converged multi-trial P1/P4 baselines and the Full VB state and coefficient updates.',
        'The self precision is always one. Cross precision is 100, 300, or 600. Independent-trial moments are summed before one '
        'Gaussian coefficient update. Nuisance parameters are fixed within each fit. Spectral metrics require a stable VAR.',
        'Known-state controls use t ≥ p, the archived 995-transition window per trial. This matches the Full VB window-moment '
        'diagnostics. A post-hoc Gaussian update using each terminal variational posterior on that same window is included. '
        'The Full VB coefficient likelihood uses 999 transitions per trial with latent initial lag states.',
        'Fixed-posterior controls use the common initial sufficient statistics and the final CROSS-100 variational smoother.',
        'For latent fits, same-platform archived diagnostics are verified at recorded checkpoints. The runtime table distinguishes '
        'archived costs from the current invocation and records the total numerical sweeps attributable to new fits.',
        'The archived direction arrays are indexed by target and eigenvalue rank. Their six columns are likelihood eigenvalue, '
        'likelihood eigenvalue per transition, regularized precision eigenvalue, prior-whitened eigenvalue, directional prior share, '
        'and squared projected coefficient error. The geometry CSVs provide target- and run-level summaries. '
        'Improved conditioning after adding the prior is distinct from improved structural identifiability.',
        'Representative network plots use seed 370121 at persistence 0.95 and K=1 in both nuisance conditions, '
        'with the lexicographically first true active and inactive off-diagonal edges.'])


def tradeoff_figures(root, terminal, uncertainty, fits):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    fields = (('inactive_A_RMSE', 'active_A_RMSE'), ('RelErr_A', 'GC_AUPRC'),
              ('heldout_loglik_per_T', 'GC_AUPRC'))
    for method, rows in terminal.groupby('method'):
        for ax, (x, y) in zip(axes, fields):
            ax.scatter(rows[x], rows[y], s=14, alpha=.7, label=method)
            ax.set(xlabel=x.replace('_', ' '), ylabel=y.replace('_', ' '))
    axes[0].legend()
    fig.savefig(root/'figures'/'recovery_tradeoffs.png', dpi=160, facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    data = uncertainty.query("inference == 'Full VB' and termination == 'CONVERGED' and K == 1 and nominal == .95")
    for ax, group in zip(axes, ('self', 'active', 'inactive')):
        subset = data[data.group == group]
        for name, rows in subset.groupby('method'):
            ax.scatter(rows.mean_variance, rows.mean_squared_error, alpha=.7, label=name)
        ax.set(xlabel='Mean marginal variance', ylabel='Mean squared error', title=group)
    axes[0].legend()
    fig.savefig(root/'figures'/'variance_vs_error.png', dpi=160, facecolor='white')
    plt.close(fig)
    buffers = []
    for case in fits:
        row = case['recovery'][0]
        if row['K'] == 1 and row['termination'] == 'CONVERGED':
            spectrum = np.median(case['directions']['terminal'][:, :, 3], axis=0)
            buffers.extend(dict(method=row['method'], direction=i, whitened_eigenvalue=x)
                           for i, x in enumerate(spectrum))
    if buffers:
        plot(root, 'prior_whitened_spectrum', pd.DataFrame(buffers), 'method', ['whitened_eigenvalue'], 'direction')

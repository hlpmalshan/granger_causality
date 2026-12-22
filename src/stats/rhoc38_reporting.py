"""Partial/final paired summaries, predeclared descriptive diagnosis and plots."""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit
from src.stats.rhoc38_support import verify_history

METRICS = ('canonical_corr_true_median', 'canonical_corr_posterior_median', 'condition_number_median',
    'condition_number_posterior_median', 'A_self_RMSE', 'A_active_RMSE', 'B_RMSE', 'H_u_NRMSE',
    'state_MSE', 'state_NRMSE', 'Q_RMSE', 'A_AUPRC', 'GC_NRMSE', 'GC_AUPRC')
GAPS = dict(oracle_latent_gap_A_self='A_self_RMSE', oracle_latent_gap_A_active='A_active_RMSE',
            oracle_latent_gap_B='B_RMSE', oracle_latent_gap_Hu='H_u_NRMSE', oracle_latent_gap_GC_AUPRC='GC_AUPRC')


def write(rows, path, reason='Required paired work not completed'):
    atomic_csv(rows if rows else [dict(status='NOT_RUN', reason=reason)], path)


def collect(root, digest):
    return [unit(root, digest, p.stem) for p in sorted((root/'artifacts').glob('C_*_eval.pkl'))]


def paired_tables(rows):
    lookup = {(r['network_seed'], r['replicate'], r['rho_u'], r['branch']):r for r in rows}
    gaps, contrasts = [], []
    for row in rows:
        n, rep, rho, branch = row['network_seed'], row['replicate'], row['rho_u'], row['branch']
        if branch == 'LATENT' and (n, rep, rho, 'ORACLE') in lookup:
            oracle = lookup[n, rep, rho, 'ORACLE']
            result = {k:row[k] for k in ('network_seed', 'replicate', 'data_seed', 'rho_u')}
            result.update(latent_converged=row['converged'], oracle_converged=oracle['converged'])
            for name, field in GAPS.items():
                result[name] = float(oracle[field]-row[field] if field == 'GC_AUPRC' else row[field]-oracle[field])
            gaps.append(result)
        reference = lookup.get((n, rep, .95, branch))
        if rho != .95 and reference:
            result = {k:row[k] for k in ('network_seed', 'replicate', 'data_seed', 'rho_u', 'branch')}
            result.update(reference_rho=.95, converged=row['converged'], reference_converged=reference['converged'])
            result.update({'delta_'+field:row[field]-reference[field] for field in METRICS})
            contrasts.append(result)
    return gaps, contrasts


def group_summary(rows):
    result = []
    if not rows:
        return result
    frame = pd.DataFrame(rows)
    for (rho, branch), group in frame.groupby(['rho_u', 'branch']):
        row = dict(rho_u=rho, branch=branch, n_total=len(group), n_planned=9,
            n_converged=int(group['converged'].sum()), n_network_clusters=group['network_seed'].nunique(),
            n_reused_38B=int(group.get('reused_from_38B', pd.Series(False, index=group.index)).fillna(False).sum()))
        for field in METRICS:
            values = group[field].dropna()
            # Median across dataset-wise source medians for design geometry;
            # arithmetic means for recovery, with both estimands saved.
            row[field] = float(values.median() if 'median' in field else values.mean()) if len(values) else np.nan
            row[field+'_mean'] = float(values.mean()) if len(values) else np.nan
            row[field+'_median'] = float(values.median()) if len(values) else np.nan
            row[field+'_SD'] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
        result.append(row)
    return result


def correlations(rows):
    result = []
    relationships = [('canonical_corr_true_median', field) for field in
        ('A_self_RMSE', 'B_RMSE', 'H_u_NRMSE', 'GC_NRMSE', 'GC_AUPRC')]
    relationships += [('condition_number_median', 'A_self_RMSE'), ('condition_number_median', 'GC_AUPRC')]
    for branch in ('ORACLE', 'LATENT'):
        for x, y in relationships + ([('canonical_corr_posterior_median', field) for field in
                ('A_self_RMSE', 'B_RMSE', 'H_u_NRMSE', 'GC_NRMSE', 'GC_AUPRC')] if branch == 'LATENT' else []):
            pairs = [(r[x], r[y]) for r in rows if r['branch'] == branch and np.isfinite(r[x]) and np.isfinite(r[y])]
            rho = np.nan
            if len(pairs) >= 3:
                a, b = np.asarray(pairs).T
                if np.ptp(a) > 0 and np.ptp(b) > 0:
                    rho = float(spearmanr(a, b).statistic)
            result.append(dict(branch=branch, x=x, y=y, Spearman=rho, n_records=len(pairs),
                inference='descriptive only; repeated observation replicates share trajectories; no independent-replicate p-value'))
    return result


def diagnosis(rows, config, technical):
    decision = dict(TECHNICAL_VALIDITY='PASS' if technical else 'NOT_ASSESSED', DESIGN_GEOMETRY_EFFECT='NOT_ASSESSED',
        ORACLE_RHO_EFFECT='NOT_ASSESSED', LATENT_RHO_EFFECT='NOT_ASSESSED', ORACLE_LATENT_GAP_AT_LOW_RHO='NOT_ASSESSED',
        OVERALL_IDENTIFIABILITY_DIAGNOSIS='INCONCLUSIVE', reason='Full paired endpoint results required')
    groups = {(rho, branch):[r for r in rows if r['rho_u'] == rho and r['branch'] == branch]
              for rho in (0., .95) for branch in ('ORACLE', 'LATENT')}
    if any(len(group) != 9 for group in groups.values()) or len(rows) != 72:
        return decision
    effect = config['decision_rules']['relative_effect']
    ap = config['decision_rules']['absolute_AUPRC_effect']
    low_o, high_o = groups[0., 'ORACLE'], groups[.95, 'ORACLE']
    low_l, high_l = groups[0., 'LATENT'], groups[.95, 'LATENT']
    avg = lambda group, key:float(np.mean([r[key] for r in group]))
    med = lambda group, key:float(np.median([r[key] for r in group]))
    consistent_geometry = all(avg([r for r in low_o if r['network_seed'] == n], 'canonical_corr_true_median') <
        avg([r for r in high_o if r['network_seed'] == n], 'canonical_corr_true_median') for n in config['primary_networks'])
    geometry = bool(med(low_o, 'canonical_corr_true_median') <= (1-effect)*med(high_o, 'canonical_corr_true_median') and
        med(low_o, 'condition_number_median') <= (1-effect)*med(high_o, 'condition_number_median') and consistent_geometry)
    def recovery_effect(low, high):
        errors = ('A_self_RMSE', 'B_RMSE', 'GC_NRMSE')
        consistent = lambda key, lower:all((avg([r for r in low if r['network_seed'] == n], key) <
            avg([r for r in high if r['network_seed'] == n], key)) if lower else
            (avg([r for r in low if r['network_seed'] == n], key) > avg([r for r in high if r['network_seed'] == n], key))
            for n in config['primary_networks'])
        improves = any(avg(low, key) <= (1-effect)*avg(high, key) and consistent(key, True) for key in errors)
        improves |= avg(low, 'GC_AUPRC') >= avg(high, 'GC_AUPRC')+ap and consistent('GC_AUPRC', False)
        preserves = all(avg(low, key) <= (1+effect)*avg(high, key) for key in errors) and avg(low, 'GC_AUPRC') >= avg(high, 'GC_AUPRC')-ap
        return bool(improves and preserves)
    oracle_effect, latent_effect = recovery_effect(low_o, high_o), recovery_effect(low_l, high_l)
    gap = bool(any(avg(low_l, key) > (1+effect)*avg(low_o, key) for key in ('A_self_RMSE', 'B_RMSE', 'H_u_NRMSE')) or
               avg(low_o, 'GC_AUPRC')-avg(low_l, 'GC_AUPRC') > ap)
    state_stable = abs(avg(low_l, 'state_MSE')/avg(high_l, 'state_MSE')-1) <= effect
    endpoints_converged = all(r['converged'] for group in groups.values() for r in group)
    outcome = 'INCONCLUSIVE'
    if technical and geometry and endpoints_converged:
        if gap and not latent_effect:
            outcome = 'LATENT_INFERENCE_DOMINANT'
        elif oracle_effect and latent_effect and gap:
            outcome = 'MIXED_STRUCTURAL_AND_LATENT'
        elif oracle_effect and latent_effect and not gap and state_stable:
            outcome = 'STRUCTURAL_CONFOUNDING_DOMINANT'
    decision.update(DESIGN_GEOMETRY_EFFECT='PRESENT' if geometry else 'NOT_ESTABLISHED',
        ORACLE_RHO_EFFECT='PRESENT' if oracle_effect else 'NOT_ESTABLISHED',
        LATENT_RHO_EFFECT='PRESENT' if latent_effect else 'NOT_ESTABLISHED',
        ORACLE_LATENT_GAP_AT_LOW_RHO='LARGE' if gap else 'WITHIN_DESCRIPTIVE_LIMITS',
        OVERALL_IDENTIFIABILITY_DIAGNOSIS=outcome, endpoint_fits_all_converged=endpoints_converged,
        latent_state_MSE_within_5pct=state_stable,
        reason='Predeclared paired endpoint patterns; nonconvergence and inadequate effects remain visible, not automatic experiment failure')
    return decision


def save_results(root, config, digest, status, reason=None, plots=False):
    results = collect(root, digest)
    rows = sorted([r['row'] for r in results], key=lambda r:(r['rho_u'], r['branch'], r['network_seed'], r['replicate']))
    geometry = [v for result in results for v in result['geometry']]
    checkpoints = [v for result in results for v in result['checkpoints']]
    gaps, contrasts = paired_tables(rows)
    groups = group_summary(rows)
    for name, value in dict(per_run_metrics=rows, convergence_summary=rows, identifiability_metrics=geometry,
            parameter_recovery_summary=groups, state_recovery_summary=groups, q_recovery_summary=groups,
            gc_recovery_summary=groups, oracle_latent_gap=gaps, paired_rho_contrasts=contrasts,
            rho_group_summary=groups, checkpoint_metrics=checkpoints, relationship_spearman=correlations(rows)).items():
        write(value, root/(name+'.csv'), reason or 'Required paired work not completed')
    write(group_summary([r for r in rows if r['converged']]), root/'rho_group_summary_converged.csv')
    summaries, cluster_rows = [], []
    if contrasts:
        frame = pd.DataFrame(contrasts)
        fields = [c for c in frame if c.startswith('delta_')]
        for (rho, branch), group in frame.groupby(['rho_u', 'branch']):
            record = dict(rho_u=rho, branch=branch, n_pairs=len(group), n_network_clusters=group['network_seed'].nunique())
            for field in fields:
                record.update({field+'_mean':float(group[field].mean()), field+'_median':float(group[field].median()),
                               field+'_SD':float(group[field].std(ddof=1))})
            summaries.append(record)
        cluster_rows = frame.groupby(['rho_u', 'branch', 'network_seed'])[fields].mean().reset_index().to_dict('records')
    write(summaries, root/'paired_contrast_summary.csv')
    write(cluster_rows, root/'paired_network_contrasts.csv')
    costs = []
    for path in sorted((root/'logs').glob('C_*_fit_cost.json')):
        costs.append(json.loads(path.read_text()))
    write(costs, root/'runtime_summary.csv')
    technical = (root/'unit_test_summary.json').exists() and json.loads((root/'unit_test_summary.json').read_text()).get('passed', False)
    decision = diagnosis(rows, config, technical)
    write([decision], root/'decision_summary.csv')
    atomic_json(dict(execution_status=status, reason=reason, configuration_digest=digest,
        completed_oracle=sum(r['branch'] == 'ORACLE' for r in rows), required_oracle=36,
        completed_latent=sum(r['branch'] == 'LATENT' for r in rows), required_latent=36,
        scientific_diagnosis=decision['OVERALL_IDENTIFIABILITY_DIAGNOSIS']), root/'progress_status.json')
    atomic_json(decision, root/'decision_summary.json')
    scientific_report(root, config, rows, groups, summaries, decision, status, reason)
    if plots:
        plot_results(root, rows, gaps)
    return decision


def scientific_report(root, config, rows, groups, contrasts, decision, status, reason):
    def formatted(values, fields):
        frame = pd.DataFrame(values)
        return frame[[f for f in fields if f in frame]].to_string(index=False, float_format=lambda x:f'{x:.6g}') if len(frame) else 'Not yet available'
    text = f'''# 38C stimulus-persistence identifiability diagnostic

Execution: {status}. Reason: {reason}. Diagnosis: {decision['OVERALL_IDENTIFIABILITY_DIAGNOSIS']}.

The only simulation factor is rho_u=0,0.5,0.8,0.95. Preserve 38B stationary input variance
{config['stimulus_target_variance']:.10g}, using innovation SD sqrt((1-rho_u^2)*variance).
No per-series rescaling. A/Theta/B/C/Q/R, base input innovations and process/observation streams are paired.
Input prehistory, burn-in, point-Theta joint solver, conditional A covariance/ARD, stability/recentering,
diagonal Q_FIX_010, spectral GC and 100-sample H_u are unchanged.
Likelihood tolerance stays at 38B's stricter 1e-6; A/alpha/reconstructed B/Q tolerance is 1e-4.
Theta movement is reported. Latent moments use 999 transitions; oracle conditions on p=5 (995).

Primary geometry uses centered variance-standardized TRUE states and POSTERIOR SMOOTHED MEANS over
the same t=5..999 rows. Covariance-inclusive 38B posterior geometry is explicitly secondary.
Condition numbers are design singular-value ratios; Gram conditions are saved separately.

Each network/rho shares its latent trajectory across the three observation replicates, as in 38B.
Nine-pair means/dispersion are descriptive; there are three network clusters. No independent-replicate
p-values or causal claims from the scatter correlations are made. Failed convergence remains included
and visible. Converged-only summaries are separate sensitivity records.
Matched TRF filtering changes drive power naturally with input spectrum; drive/state power diagnostics
are saved, and neither the stimulus nor B is rescaled to cancel that physical consequence.

## Group summary

```text
{formatted(groups, ['rho_u','branch','n_total','n_converged','canonical_corr_true_median','canonical_corr_posterior_median', 'condition_number_median','A_self_RMSE','A_active_RMSE','B_RMSE','H_u_NRMSE','state_MSE','Q_RMSE','A_AUPRC','GC_NRMSE','GC_AUPRC'])}
```

## Endpoint rho=0 versus rho=0.95 paired contrasts

```text
{formatted([r for r in contrasts if r['rho_u']==0.], ['rho_u','branch','n_pairs','delta_canonical_corr_true_median_mean','delta_A_self_RMSE_mean','delta_B_RMSE_mean','delta_GC_AUPRC_mean','delta_state_MSE_mean'])}
```

## Predeclared interpretation

{json.dumps(decision, indent=2)}

Rules were fixed before the sweep: use prior 5% relative / 0.02 absolute AUPRC descriptive limits,
require consistent network direction for effect declarations, and retain INCONCLUSIVE when evidence
or endpoint convergence does not establish one of the three specified mechanisms.
Canonical correlation need not vanish at white input: the state retains past exogenous drive.

## Reuse, integrity and limitations

At rho=0.95, generated data are required to match 38B bitwise. Identical completed Q_FIX_010 fits may
be reused with artifact hashes and zero incremental runtime; reused records are explicitly labelled.
All new outputs stay in this experiment; previous source/output files are hash checked and unchanged.
This is an Mx=20 synthetic diagnostic with a fixed basis and one primary input, not a final UQ/FDR study.
The empirical sample variance may differ across 1000-sample AR realizations even with equal stationary
variance. Sanity-band flags are reported without resampling, normalization, or automatic retries.
'''
    (root/'scientific_report.md').write_text(text, encoding='utf8')
    (root/'execution_report.md').write_text(f'# 38C execution\n\nStatus: {status}. Reason: {reason}.\n'
        f'Committed evaluated records: {len(rows)}/72. Atomic checkpoints every 10 iterations; maximum 1600.\n'
        'Same command resumes and skips committed fits/evaluations. All outputs remain under this experiment.\n', encoding='utf8')


def plot_results(root, rows, gaps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    targets = dict(canonical_corr_vs_rho='canonical_corr_true_median', condition_number_vs_rho='condition_number_median',
        A_self_RMSE_vs_rho='A_self_RMSE', A_active_RMSE_vs_rho='A_active_RMSE', B_RMSE_vs_rho='B_RMSE',
        Hu_NRMSE_vs_rho='H_u_NRMSE', state_MSE_vs_rho='state_MSE', GC_NRMSE_vs_rho='GC_NRMSE', GC_AUPRC_vs_rho='GC_AUPRC')
    if not rows:
        atomic_json(dict(status='NOT_RUN', reason='No evaluated main fits'), root/'plots'/'status.json')
        return
    frame = pd.DataFrame(rows)
    for name, field in targets.items():
        fig, ax = plt.subplots(figsize=(7, 4))
        for branch, group in frame.groupby('branch'):
            color = 'tab:blue' if branch == 'ORACLE' else 'tab:orange'
            for _, paired in group.groupby(['network_seed', 'replicate']):
                paired = paired.sort_values('rho_u'); ax.plot(paired['rho_u'], paired[field], color=color, alpha=.2)
            average = group.groupby('rho_u')[field].mean()
            ax.plot(average.index, average, 'o-', color=color, linewidth=2, label=branch)
        if field == 'canonical_corr_true_median':
            latent = frame[frame.branch == 'LATENT'].groupby('rho_u')['canonical_corr_posterior_median'].mean()
            if len(latent):
                ax.plot(latent.index, latent, 's--', label='POSTERIOR MEAN', color='tab:green')
        ax.set(xlabel='Stimulus AR coefficient rho_u', ylabel=field); ax.legend()
        if field == 'condition_number_median':
            ax.set_yscale('log')
        fig.tight_layout(); fig.savefig(root/'plots'/(name+'.png'), dpi=150); plt.close(fig)
    if gaps:
        gap_frame = pd.DataFrame(gaps)
        fig, axes = plt.subplots(1, len(GAPS), figsize=(16, 3.5))
        for ax, field in zip(axes, GAPS):
            for _, group in gap_frame.groupby(['network_seed', 'replicate']):
                group = group.sort_values('rho_u'); ax.plot(group['rho_u'], group[field], alpha=.5)
            ax.set(title=field.removeprefix('oracle_latent_gap_'), xlabel='rho_u'); ax.axhline(0, color='gray', linestyle=':')
        fig.tight_layout(); fig.savefig(root/'plots'/'oracle_latent_gap_vs_rho.png', dpi=150); plt.close(fig)
    scatter = [(x, y, 'canonical_vs_'+suffix) for x, y, suffix in (
        ('canonical_corr_true_median','A_self_RMSE','A_self_RMSE'), ('canonical_corr_true_median','B_RMSE','B_RMSE'),
        ('canonical_corr_true_median','H_u_NRMSE','Hu_NRMSE'), ('canonical_corr_true_median','GC_NRMSE','GC_NRMSE'),
        ('canonical_corr_true_median','GC_AUPRC','GC_AUPRC'))]
    scatter += [('condition_number_median','A_self_RMSE','condition_vs_A_self_RMSE'), ('condition_number_median','GC_AUPRC','condition_vs_GC_AUPRC')]
    for x, y, name in scatter:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, branch in zip(axes, ('ORACLE', 'LATENT')):
            group = frame[frame.branch == branch]
            points = ax.scatter(group[x], group[y], c=group['rho_u'], vmin=0, vmax=.95, cmap='viridis')
            ax.set(title=branch, xlabel=x, ylabel=y); fig.colorbar(points, ax=ax, label='rho_u')
        fig.tight_layout(); fig.savefig(root/'plots'/(name+'.png'), dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for branch, group in frame.groupby('branch'):
        counts = group.groupby('rho_u')['converged'].agg(['sum','count'])
        ax.plot(counts.index, counts['sum']/counts['count'], 'o-', label=branch)
    ax.set(xlabel='rho_u', ylabel='Converged fraction', ylim=(-.05, 1.05)); ax.legend()
    fig.tight_layout(); fig.savefig(root/'plots'/'convergence_vs_rho.png', dpi=150); plt.close(fig)

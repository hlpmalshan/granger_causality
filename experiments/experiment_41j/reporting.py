"""Stage gates and reproducible reports for 41J."""
import numpy as np
import pandas as pd

from experiments.experiment_41i.report import text_file
from experiments.experiment_41e.__main__ import plot
from src.stats import selective41j as s
from src.utils.qshrink38_io import atomic_csv, atomic_json

ID = ['seed', 'rho', 'nuisance']
HIGH = {'A_AUPRC', 'GC_AUPRC', 'heldout_loglik_per_T'}
GATE = dict(active_A_RMSE=-5., true_GC_RMSE=-5., inactive_A_RMSE=10., inactive_GC_energy=10.)
RECOVERY = ('active_A_RMSE', 'inactive_A_RMSE', 'RelErr_A', 'GC_AUPRC', 'true_GC_RMSE')


def frame(cases, key):
    return pd.DataFrame([row for case in cases for row in case.get(key, [])])


def pairs(table, *, analytic=False):
    ids = ID + (['posterior'] if analytic else [])
    rows = []
    for _, condition in table.groupby(ids):
        index = condition.set_index('method', drop=False).to_dict('index')
        for method, after in index.items():
            reference = after.get('reference')
            comparisons = ['UNIFORM-100', 'UNIFORM-300', 'UNIFORM-600']
            if after['family'] in ('oracle', 'practical'):
                comparisons += [name for name, candidate in index.items() if candidate.get('reference') == method]
            if isinstance(reference, str) and after['family'] not in ('mean', 'shuffle'):
                comparisons.append(reference)
            for control in comparisons:
                if control not in index or method == control:
                    continue
                before = index[control]
                for field in s.FIELDS:
                    a, b = before.get(field, np.nan), after.get(field, np.nan)
                    if not (np.isfinite(a) and np.isfinite(b)):
                        continue
                    delta = b-a
                    signed = (abs(a-1)-abs(b-1) if field in ('g_active', 'r_active') else
                              abs(a)-abs(b) if field == 'signed_active_bias' else delta if field in HIGH else -delta)
                    rows.append(dict({k:after[k] for k in ids}, method=method, family=after['family'],
                                     control=control, metric=field, before=a, after=b, absolute=delta,
                                     percent=100*delta/abs(a) if a else np.nan, signed_improvement=signed,
                                     valid_pair=after['termination']==before['termination']=='CONVERGED'))
    return pd.DataFrame(rows)


def aggregate(paired):
    group = ['nuisance', 'rho', 'method', 'family', 'control', 'metric', 'valid_pair']
    return paired.groupby(group).agg(
        networks=('seed', 'nunique'), mean_change=('absolute', 'mean'), median_change=('absolute', 'median'),
        median_percent=('percent', 'median'), q25=('absolute', lambda x:x.quantile(.25)),
        q75=('absolute', lambda x:x.quantile(.75)), min_change=('absolute', 'min'), max_change=('absolute', 'max'),
        improved=('signed_improvement', lambda x:int((x>0).sum())),
        worsened=('signed_improvement', lambda x:int((x<0).sum()))).reset_index()


def material(paired, methods, baseline='UNIFORM-600'):
    rows = []
    for method in methods:
        data = paired[(paired.method == method) & (paired.control == baseline)
                      & (paired.nuisance == 'estimated') & paired.valid_pair]
        needed = [*GATE, 'GC_AUPRC']
        changes = data[data.metric.isin(needed)].pivot(index=['seed', 'rho'], columns='metric', values='after')
        qualified = changes.reindex(columns=needed).dropna().index
        data = data.set_index(['seed', 'rho']).loc[qualified].reset_index()
        percentage = data.groupby('metric').percent.median()
        absolute = data.groupby('metric').absolute.median()
        joint = data[data.metric.isin(('active_A_RMSE', 'true_GC_RMSE'))].pivot(
            index=['seed', 'rho'], columns='metric', values='absolute').reindex(columns=['active_A_RMSE', 'true_GC_RMSE'])
        wins = int((joint < 0).all(axis=1).sum())
        passed = (len(qualified) == 6 and wins >= 4 and all(percentage.get(f, np.inf) <= limit
                  for f, limit in GATE.items()) and absolute.get('GC_AUPRC', -np.inf) >= -.02)
        partial = (len(qualified) == 6 and wins >= 4 and
                   min(percentage.get('active_A_RMSE', np.inf), percentage.get('true_GC_RMSE', np.inf)) <= -5.
                   and all(percentage.get(field, np.inf) <= 10. for field in ('inactive_A_RMSE', 'inactive_GC_energy'))
                   and absolute.get('GC_AUPRC', -np.inf) >= -.02)
        rows.append(dict(method=method, control=baseline, eligible_pairs=len(qualified), joint_active_wins=wins,
                         passes=bool(passed), partial=bool(partial),
                         delta_GC_AUPRC=absolute.get('GC_AUPRC', np.nan),
                         **{f+'_%':percentage.get(f, np.nan) for f in GATE}))
    return rows


def gate(root, cases):
    table = frame(cases, 'recovery')
    paired = pairs(table)
    methods = [f'ORACLE-{low}-600' for low in s.LOWS]
    oracle = material(paired, methods)
    label = ('ORACLE-SELECTIVITY-SUPPORTED' if any(r['passes'] for r in oracle)
             else 'ORACLE-SELECTIVITY-PARTIALLY-SUPPORTED' if any(r['partial'] for r in oracle)
             else 'ORACLE-SELECTIVITY-NOT-SUPPORTED')
    relevance = pd.read_csv(root/'edge_relevance_summary.csv')
    primary = relevance[(relevance.gamma == 4) & (relevance.low == 100) &
                        (relevance.nuisance == 'estimated') & (relevance.split == 'PRIMARY')]
    evidence = []
    for name in s.SCORES:
        rows = primary[primary.score == name]
        # Relevance is descriptive for the gate. The practical grid stays fixed.
        gains = rows.AUPRC - rows.edge_prevalence
        evidence.append(dict(score=name, available=len(rows), above_prevalence=int((gains > 0).sum()),
                             median_AP_gain=gains.median(), informative=bool(len(rows)==6 and
                                 (gains > 0).sum() >= 4 and gains.median() >= .02)))
    informative = any(row['informative'] for row in evidence)
    atomic_json(dict(oracle=label, relevance='NONORACLE-RELEVANCE-INFORMATIVE' if informative
                     else 'NONORACLE-RELEVANCE-INSUFFICIENT',
                     open_practical=any(row['passes'] or row['partial'] for row in oracle),
                     oracle_criteria=oracle, relevance_criteria=evidence), root/'intermediate_decision.json')
    atomic_csv(oracle+material(paired, methods, 'UNIFORM-300'), root/'oracle_selectivity_summary.csv')
    atomic_csv(table[table.family == 'shuffle'], root/'shuffled_control_results.csv')
    atomic_csv(table[table.family == 'mean'], root/'mean_matched_control_results.csv')


def write_scores(root, results):
    summary = []
    for _, _, record in results:
        summary.extend(dict(row, split=row.get('split', 'PRIMARY')) for row in record['summary'])
    report = pd.DataFrame(summary)
    edges = pd.DataFrame([row for _, _, case in results for row in case['edges']])
    observed = edges[edges.gamma.eq(4) & edges.low.eq(100) & edges.score.eq('MAG')]
    prevalence = observed.groupby(ID).active.mean().rename('edge_prevalence')
    report = report.join(prevalence, on=ID, validate='many_to_one')
    atomic_csv(report, root/'edge_relevance_summary.csv')
    atomic_csv(report.query("gamma == 4 and split == 'PRIMARY'"), root/'precision_assignment_summary.csv')
    atomic_csv(report, root/'relevance_score_sensitivity.csv')
    atomic_csv(edges, root/'edge_relevance_scores.csv')
    minimal = ID+['score','gamma','low','target','source','active','strength_quartile','precision','relevance']
    atomic_csv(edges[minimal], root/'precision_assignment_table.csv')
    atomic_csv(edges[minimal+['coherence_to_active','active_margin','conditional_information']],
               root/'coherence_precision_diagnostics.csv')
    blocks = [row for _, _, case in results for row in case['blocks']]
    atomic_csv(blocks, root/'block_reproducibility_diagnostics.csv')
    atomic_csv([dict(item, nuisance=nuisance, score_construction_seconds=case['seconds'])
                for item, nuisance, case in results], root/'relevance_construction_cost.csv')
    primary = report.query("gamma == 4 and low == 100 and split == 'PRIMARY'")
    baseline = primary[primary.score == 'MAG'].set_index(ID).AUPRC.rename('MAG_AUPRC')
    ablation = primary.join(baseline, on=ID, validate='many_to_one')
    atomic_csv(ablation.assign(delta_AP=ablation.AUPRC-ablation.MAG_AUPRC), root/'relevance_ablation_summary.csv')
    atomic_csv([row for _, _, case in results for row in case['curves']], root/'edge_relevance_curves.csv')
    atomic_csv([row for _, _, case in results for row in case['correlations']], root/'relevance_rank_correlations.csv')


def choose(root, cases):
    table = frame(cases, 'recovery')
    paired = pairs(table)
    methods = sorted(table.loc[table.family == 'practical', 'method'].unique())
    against600 = material(paired, methods)
    against300 = material(paired, methods, 'UNIFORM-300')
    # Confirmation requires the same method to qualify against both prespecified baselines.
    qualified = {row['method'] for row in against600 if row['passes']} & {
        row['method'] for row in against300 if row['passes']}
    ordered = [f'{score}-{low}-600' for low in s.LOWS for score in s.SCORES]
    chosen = [name for name in ordered if name in qualified][:2]
    atomic_json(dict(confirmation_methods=chosen, practical_criteria=against600+against300),
                root/'decision_details.json')


def frontier(table):
    objectives = [('active_A_RMSE', 'inactive_A_RMSE'), ('GC_AUPRC', 'true_GC_RMSE'),
                  ('GC_AUPRC', 'RelErr_A'), ('inactive_GC_energy', 'true_GC_RMSE'),
                  ('heldout_loglik_per_T', 'GC_AUPRC'), ('coverage95_active', 'signed_active_bias')]
    rows = []
    for _, group in table.groupby(ID):
        for left, right in objectives:
            available = group[group.termination.eq('CONVERGED')].dropna(subset=[left, right]).copy()
            if available.empty:
                continue
            values = available[[left, right]].to_numpy().copy()
            for col, metric in enumerate((left, right)):
                if metric == 'coverage95_active':
                    values[:, col] = abs(values[:, col]-.95)
                elif metric == 'signed_active_bias':
                    values[:, col] = abs(values[:, col])
                elif metric in HIGH:
                    values[:, col] *= -1
            for i, source in enumerate(available.to_dict('records')):
                dominated = np.any(np.all(values <= values[i], axis=1) & np.any(values < values[i], axis=1))
                rows.append(dict({k:source[k] for k in ID+['method','family']}, x=left, y=right,
                                 x_value=source[left], y_value=source[right], pareto=not bool(dominated)))
    return pd.DataFrame(rows)


def coverage_for(table, calibration):
    selected = calibration.query("group == 'active' and nominal == .95")
    return table.merge(selected[ID+['method', 'coverage']].rename(columns={'coverage':'coverage95_active'}),
                       on=ID+['method'], how='left', validate='one_to_one')


def write(root, cases, controls, deferred):
    exports = dict(recovery='terminal_recovery', checkpoint='checkpoint_recovery', trajectory='optimization_trajectories',
                   uncertainty='posterior_uncertainty', lag='lag_recovery', spectral='spectral_error',
                   geometry='information_geometry_summary', predictive='heldout_predictive_evaluation',
                   runtime='runtime_convergence', state='trial_state_diagnostics')
    frames = {key:frame(cases+controls, key) for key in exports}
    for key, name in exports.items():
        atomic_csv(frames[key], root/f'{name}.csv')
    table = frames['recovery']
    paired = pairs(table)
    aggregate_paired = aggregate(paired)
    fixed, known = frame(controls, 'fixed'), frame(controls, 'known')
    fixed_pairs = pairs(fixed, analytic=True)
    feedback = fixed_pairs.merge(paired, on=ID+['method', 'control', 'metric', 'family'],
                                 suffixes=('_conditional','_iterative'), validate='many_to_one')
    feedback = feedback.assign(delta_feedback=feedback.absolute_iterative-feedback.absolute_conditional)
    for name, values in (('paired_recovery_comparisons', paired), ('network_cluster_summary', aggregate_paired),
                         ('fixed_posterior_diagnostics', fixed), ('fixed_vs_iterative_comparison', feedback),
                         ('known_state_regularization', known),
                         ('recovery_pareto_tradeoffs', frontier(coverage_for(table, frames['uncertainty']))),
                         ('active_attenuation', table[ID+['method','g_active','r_active','active_A_RMSE','signed_active_bias']])):
        atomic_csv(values, root/f'{name}.csv')
    edge = frame(cases, 'edge')
    atomic_csv(edge, root/'selective_edge_recovery.csv')
    atomic_csv(edge.query('strength_quartile == 1'), root/'weak_active_edge_recovery.csv')
    manifests = [root/stage/'run_manifest.csv' for stage in ('oracle','relevance','practical',
                  'confirmation/uniform','confirmation/blocks','confirmation/selective')]
    tables = [pd.read_csv(path).assign(execution_stage=path.parent.name) for path in manifests if path.exists()]
    archived = frames['runtime'].query("source == '41I'").assign(status='REUSED', execution_stage='archive')
    atomic_csv(pd.concat([archived,*tables], ignore_index=True), root/'run_manifest.csv')
    gate(root, cases)
    final_decision(root, table, paired, feedback, deferred)
    plots(root, frames, edge, feedback, cases)
    text_file(root/'methodology.md', [
        '# Experiment 41J methodology', '',
        'All directed lag groups have finite Gaussian prior precision, with five coefficients per group and self precision one. '
        'The 41H Full VB state and row updates, covariance, ELBO, convergence, and stability handling are inherited.',
        'Training-derived scores use global average ranks and gamma four. Pairwise directional cosine contributions are zero '
        'when either vector norm is at most 1e-12. Precision-map values and hashes are saved before final fits.',
        'The primary temporal blocks use [0, 450) and [550, 1000). The pilot alternative uses [0, 400) and [600, 1000). '
        'Each starts from the 40H cold initial coefficients and updates nuisance parameters with the same ten scalar 0.25 sweeps '
        'using block-only observations. Exogenous prehistory is available. The gap reduces direct time overlap.',
        'Full VB uses 999 transitions per full trial. Known-state and latent common-window updates use 995. '
        'Oracle maps use support for assigning precisions. Practical maps use coefficient arrays derived from training data.',
        'Posterior coverage and standardized errors are native conditional diagnostics. They exclude uncertainty in estimated weights.',
        'Relevance has descriptive support when median AP exceeds edge prevalence by at least 0.02 and at least four of six '
        'estimated-nuisance cases exceed prevalence. Partial oracle support uses the same inactive and ranking safeguards, '
        'four joint active improvements, and a 5% median improvement on at least one active metric. Confirmation requires '
        'the full joint rule against 300 and 600. If more than two qualify, use the frozen order 100 range first, then '
        '300, and MAG, PATH, REPRO within each range.',
        'Eigenvectors can mix several coordinate groups. Better conditioning after regularization does not establish identifiability.',
        'Path and temporal scores overlap the training data. The held-out trial is used for evaluation.'])


def final_decision(root, table, paired, feedback, deferred):
    import json
    gate = json.loads((root/'intermediate_decision.json').read_text())
    out = json.loads((root/'decision_details.json').read_text())
    criteria = out['practical_criteria']
    confirm = root/'confirmation'/'terminal_recovery.csv'
    independent = []
    if confirm.exists():
        confirmation = pairs(pd.read_csv(confirm))
        independent = (material(confirmation, out['confirmation_methods'], 'UNIFORM-600')+
                       material(confirmation, out['confirmation_methods'], 'UNIFORM-300'))
        atomic_csv(confirmation, root/'confirmation'/'paired_recovery_comparisons.csv')
    diagnosis = []
    if out['confirmation_methods']:
        diagnosis.append('SELECTIVE-REGULARIZATION-SUPPORTED')
    elif gate['oracle'] == 'ORACLE-SELECTIVITY-SUPPORTED' and criteria:
        diagnosis.append('ORACLE-SELECTIVITY-ONLY')
    elif gate['oracle'] == 'ORACLE-SELECTIVITY-PARTIALLY-SUPPORTED' or any(x['partial'] for x in criteria):
        diagnosis.append('PARTIAL-PARETO-IMPROVEMENT')
    elif all(r['eligible_pairs'] == 6 for r in gate['oracle_criteria']):
        diagnosis.append('SELECTIVITY-NOT-SUPPORTED')
    if gate['oracle'] == 'ORACLE-SELECTIVITY-SUPPORTED' and gate['relevance'] == 'NONORACLE-RELEVANCE-INSUFFICIENT':
        diagnosis.append('RELEVANCE-ESTIMATION-BOTTLENECK')
    selected = feedback[(feedback.control == 'UNIFORM-600') & (feedback.family == 'practical') &
                        (feedback.nuisance == 'estimated') & feedback.valid_pair_iterative]
    for _, group in selected[selected.metric.isin(('active_A_RMSE','true_GC_RMSE'))].groupby(['method','posterior','metric']):
        if len(group) == 6 and group.percent_conditional.median() <= -5. and group.absolute_iterative.median() >= 0:
            diagnosis.append('RECURRENT-FEEDBACK-BOTTLENECK')
            break
    primary = paired[(paired.family == 'practical') & (paired.control == 'UNIFORM-600')
                     & (paired.nuisance == 'estimated') & paired.valid_pair]
    for _, group in primary.groupby('method'):
        rank = group[group.metric == 'GC_AUPRC']
        gain = group[group.metric == 'g_active']
        if len(rank) == len(gain) == 6 and rank.absolute.median() >= .02 and gain.after.median() < .9:
            diagnosis.append('MAGNITUDE-ATTENUATION-PERSISTS')
            break
    total = len(table)
    limit = int((table.termination != 'CONVERGED').sum())
    blocks = pd.read_csv(root/'block_reproducibility_diagnostics.csv')
    missing_repro = 'termination' in blocks and bool((blocks.termination != 'CONVERGED').any())
    if not diagnosis or limit or missing_repro or (out['confirmation_methods'] and not independent):
        diagnosis.append('INSUFFICIENT-EVIDENCE')
    out.update(gate=gate, diagnosis=diagnosis, confirmation_deferred=bool(deferred), independent_criteria=independent)
    atomic_json(out, root/'decision_details.json')
    atomic_csv([dict(diagnosis=value, converged=total-limit, budget_limited=limit) for value in diagnosis],
               root/'decision_summary.csv')
    lines = ['# Experiment 41J scientific results', '',
             ', '.join(diagnosis)+'.', '', f'{total-limit} of {total} historical-cohort estimates converged.',
             f'{gate["oracle"]} and {gate["relevance"]}.', '',
             '## Oracle feasibility and active–inactive trade-off', '',
             '| Method | Active A change (%) | Active GC change (%) | Inactive A change (%) | Inactive GC change (%) | GC-AUPRC change | Joint wins |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in gate['oracle_criteria']+criteria:
        lines.append('| '+f'{row["method"]} vs {row["control"]} | '+
                     ' | '.join(f'{row[f+"_%"]:+.3g}' for f in GATE)+
                     f' | {row["delta_GC_AUPRC"]:+.3g} | {row["joint_active_wins"]}/{row["eligible_pairs"]} |')
    lines += ['', '## Relevance reliability', '',
              '| Score | Available estimated-nuisance cases | Cases above prevalence | Median AP gain over prevalence |',
              '|---|---:|---:|---:|']
    for row in gate['relevance_criteria']:
        lines.append(f'| {row["score"]} | {row["available"]} | {row["above_prevalence"]} | {row["median_AP_gain"]:.4g} |')
    ablation = pd.read_csv(root/'relevance_ablation_summary.csv')
    lines += ['', '| Persistence | Nuisance | Score | Median AP gain over MAG | Median weak-edge top-3 recall | Median precision separation |',
              '|---:|---|---|---:|---:|---:|']
    for key, rows in ablation.groupby(['rho','nuisance','score']):
        lines.append('| '+' | '.join(map(str,key))+
                     f' | {rows.delta_AP.median():+.4f} | {rows.weak_per_target_recall_3.median():.3f} | {rows.delta_precision.median():.1f} |')
    lines += ['', '## Practical selectivity and recurrent feedback', '',
              'The following medians use matched converged estimated-nuisance cases. Each shuffled realization remains identifiable.',
              '', '| Method | Control | Metric | Median paired change |',
              '|---|---|---|---:|']
    readouts = paired[(paired.nuisance == 'estimated') & paired.valid_pair & paired.family.isin(('oracle','practical'))]
    for key, rows in readouts[readouts.metric.isin((*RECOVERY, 'g_active', 'state_NRMSE', 'degradation_GC_AUPRC'))].groupby(
            ['method','control','metric']):
        lines.append('| '+' | '.join(map(str,key))+f' | {rows.absolute.median():+.4g} |')
    lines += ['', 'Fixed-posterior effects and converged effects are recorded side by side in the feedback table. '
              'Their difference describes recurrent feedback without assigning an additive causal contribution.',
              'The uncertainty estimates condition on the fixed precision map.',
              '', '## Independent confirmation', '']
    if independent:
        for row in independent:
            status = 'passed' if row['passes'] else 'did not pass'
            lines.append(f'{row["method"]} {status} the joint comparison with {row["control"]} '
                         f'using {row["eligible_pairs"]} qualified pairs.')
    elif out['confirmation_methods']:
        lines.append('Independent confirmation is incomplete. Historical-cohort findings are provisional.')
    else:
        lines.append('The registered confirmation gate stayed closed.')
    runtime = pd.read_csv(root/'runtime_convergence.csv')
    score_cost = pd.read_csv(root/'relevance_construction_cost.csv').score_construction_seconds.sum()
    lines += ['', '## Computational cost', '',
              f'The historical-cohort Full VB branches required {runtime.newly_computed_sweeps.sum():.0f} new sweeps. '
              f'Training-derived score construction and evaluation took {score_cost:.1f} seconds across cases.',
              f'Temporal block inference contributed {blocks.get("newly_computed_sweeps", pd.Series(dtype=float)).sum():.0f} additional sweeps.']
    text_file(root/'scientific_report.md', lines)


def plots(root, frames, edge, feedback, cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    visual = frames['recovery'].query("nuisance == 'estimated' and termination == 'CONVERGED'")
    plot(root, 'oracle_and_controls', visual[visual.family != 'practical'], 'family', list(RECOVERY))
    plot(root, 'optimization', frames['checkpoint'].query("nuisance == 'estimated' and family in ['uniform','oracle','practical']"),
         'method', [*RECOVERY, 'A_AUPRC', 'GC_NRMSE','g_active','state_NRMSE','ELBO'], 'iteration')
    plot(root, 'fixed_vs_feedback', feedback.query("nuisance == 'estimated' and control == 'UNIFORM-600' and valid_pair_iterative"),
         'family', ['absolute_conditional','absolute_iterative','delta_feedback'])
    coverage = frames['uncertainty'].query("nuisance == 'estimated' and family in ['uniform','oracle','practical']")
    plot(root, 'posterior_coverage', coverage, ['family','group'], ['coverage','mean_SD','standardized_bias'], 'nominal')
    plot(root, 'spectra_error', frames['spectral'].query("nuisance == 'estimated'"), 'family',
         ['error','active_error_RMSE','inactive_energy'], 'frequency_index')
    plot(root, 'geometry', frames['geometry'].query("group == 'all'"), 'family',
         ['min_whitened','max_whitened','mean_weak_prior_share'])
    plot(root, 'runtime', frames['runtime'], 'family', ['average_sweep_seconds','newly_computed_sweeps','seconds'])
    sample = pd.read_csv(root/'edge_relevance_curves.csv')
    sample = sample[(sample.seed==370121)&(sample.rho==.95)&(sample.nuisance=='estimated')]
    plot(root, 'relevance_PR', sample, 'score', ['precision'], 'TPR')
    plot(root, 'relevance_ROC', sample, 'score', ['TPR'], 'FPR')
    scores = pd.read_csv(root/'edge_relevance_scores.csv').query("seed == 370121 and rho == .95 and nuisance == 'estimated' and gamma == 4 and low == 100")
    plot(root, 'precision_assignments', scores, ['score','active'], ['precision','relevance'])
    folder = root/'figures'
    folder.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    for family, rows in visual.groupby('family'):
        ax.scatter(rows.inactive_A_RMSE, rows.active_A_RMSE, label=family, s=14, alpha=.65)
    ax.set(xlabel='Inactive A RMSE', ylabel='Active A RMSE')
    if len(visual):
        ax.legend()
    fig.savefig(folder/'active_inactive_pareto.png', dpi=160, facecolor='white')
    plt.close(fig)
    representative = [case for case in cases if (lambda row:row['seed']==370121 and row['rho']==.95 and
                      row['nuisance']=='estimated' and row['method'] in
                      ('UNIFORM-100','UNIFORM-300','UNIFORM-600','ORACLE-100-600','MAG-100-600','PATH-100-600',
                       'REPRO-100-600'))(case['recovery'][0])]
    if not representative:
        return
    truth = representative[0]['arrays']
    mask = truth['mask'] & ~np.eye(len(truth['mask']), dtype=bool)
    off = ~np.eye(len(mask), dtype=bool)
    estimates = [(case['spec']['method'], case['arrays']) for case in representative]
    ranks = np.argsort(np.linalg.norm(truth['truth_A'], axis=0)[mask], kind='stable')
    active_edges = np.argwhere(mask)[ranks]
    spectrum = []
    for case in representative:
        values = np.median(case['directions']['terminal'][:, :, 3], axis=0)
        spectrum.extend(dict(direction=i, whitened_eigenvalue=value, method=case['spec']['method'])
                        for i, value in enumerate(values))
    plot(root, 'prior_whitened_spectra', pd.DataFrame(spectrum), 'method', ['whitened_eigenvalue'], 'direction')
    fig, axes = plt.subplots(1, 2, figsize=(10,4), layout='constrained')
    for case in representative:
        name = case['spec']['method']
        values = case['standardized_errors']
        for ax, sel, title in zip(axes, (mask, off & ~mask), ('Active cross', 'Inactive cross')):
            ax.hist(values[sel].ravel(), bins=np.linspace(-12,12,61), histtype='step', density=True, label=name)
            ax.set(title=title, xlabel='Standardized coefficient error', ylabel='Density')
    axes[-1].legend(fontsize=7)
    fig.savefig(folder/'standardized_errors.png', dpi=160, facecolor='white')
    plt.close(fig)
    magnitudes = scores.query("score == 'MAG'").pivot(index='target', columns='source', values='initial_magnitude').to_numpy()
    nonedges = np.argwhere(off & ~mask)
    strongest_false = nonedges[np.argmax(magnitudes[off & ~mask])]
    difficult = active_edges[np.argmin(magnitudes[tuple(active_edges.T)])]
    examples = (active_edges[-1], active_edges[0], difficult, strongest_false)
    for field, x, xlabel in (('A', np.arange(1, 6), 'Lag'), ('GC', np.linspace(0,.5,len(truth['truth_GC'])), 'Cycles per sample')):
        fig, axes = plt.subplots(1, 4, figsize=(15,4), layout='constrained')
        ref = truth['truth_A'] if field == 'A' else truth['truth_GC']
        for ax, (i, j), label in zip(axes, examples, ('Strong active','Weak active','Low initial rank','Strong initial inactive')):
            ax.plot(x, ref[:, i, j], color='black', label='Truth')
            for name, arrays in estimates:
                value = s.vb.unpack(arrays['a'], 5) if field == 'A' else arrays['GC']
                if value is not None:
                    ax.plot(x, value[:, i, j], label=name)
            ax.set(title=f'{label} {j} → {i}', xlabel=xlabel, ylabel=field)
        axes[-1].legend(fontsize=7)
        fig.savefig(folder/f'representative_{field}_curves.png', dpi=160, facecolor='white')
        plt.close(fig)
    maps = [('True adjacency', mask), ('Initial magnitude', magnitudes)]
    for name, rows in scores.groupby('score'):
        maps.append((name, rows.pivot(index='target', columns='source', values='relevance').to_numpy()))
    for case in representative:
        label = case['spec']['method']
        if case['spec']['family'] in ('oracle','practical'):
            maps.append((label+' precision', case['spec']['map']))
        if label in ('UNIFORM-600','ORACLE-100-600','MAG-100-600'):
            arrays = case['arrays']
            maps.append((label+' A norm', np.linalg.norm(s.vb.unpack(arrays['a'], 5), axis=0)))
            if arrays['GC'] is not None:
                maps.append((label+' integrated GC', np.trapezoid(arrays['GC'],axis=0)))
    fig, axes = plt.subplots((len(maps)+3)//4, 4, figsize=(13, 3.4*((len(maps)+3)//4)), layout='constrained')
    for ax, (label, value) in zip(np.ravel(axes), maps):
        ax.set(title=label, xlabel='Source', ylabel='Target')
        vmin, vmax = (1,600) if label.endswith('precision') else (0,1) if label in s.SCORES else (0,None)
        if label.endswith('A norm') or label.endswith('integrated GC'):
            unit = 'A norm' if label.endswith('A norm') else 'integrated GC'
            vmax = max(np.nanmax(data) for name, data in maps if name.endswith(unit))
        image = ax.imshow(value, vmin=vmin, vmax=vmax, cmap='viridis')
        fig.colorbar(image, ax=ax, shrink=.72)
    for ax in np.ravel(axes)[len(maps):]:
        ax.axis('off')
    fig.savefig(folder/'representative_maps.png', dpi=160, facecolor='white')
    plt.close(fig)

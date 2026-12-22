"""Matched summaries for Experiment 41V's archived targets."""
import pandas as pd


def runtime_comparison(attribution, recovery, historical, primary, keys):
    preparation = historical.loc[historical.method.eq('POSTERIOR-PREPARATION')].set_index(keys)
    correction = historical.loc[historical.method.eq(primary)].set_index(keys)
    baseline = preparation[['archive_loading_seconds', 'ordinary_moment_seconds',
                            'covariance_plan_seconds', 'covariance_contraction_seconds',
                            'mean_pass_seconds']].sum(axis=1)
    baseline += correction[['correction_seconds', 'GC_evaluation_seconds']].sum(axis=1)
    frame = attribution.copy()
    frame['method_seconds'] = frame[['covariance_plan', 'covariance_contraction', 'mean_pass',
                                     'correction', 'GC_seconds']].sum(axis=1)
    frame['seconds_with_archive'] = frame.method_seconds + frame.archive_seconds
    if 'seconds' in recovery:
        observed = recovery.loc[recovery.seconds.notna(), [*keys, 'method', 'seconds']].copy()
        observed['method_seconds'] = observed['seconds']
        frame = pd.concat([frame, observed], ignore_index=True)
    frame = frame.join(baseline.rename('reference_41U_seconds'), on=keys, validate='many_to_one')
    frame['incremental_seconds'] = frame.method_seconds - frame.reference_41U_seconds
    frame['relative_runtime'] = frame.method_seconds / frame.reference_41U_seconds
    return frame


def interpretation(tables, recovery, conditional, information, decision, keys):
    comparisons = ('POST-BASE', 'POST-TRUE-Q', 'POST-TRUE-Q-FIXED-PSEUDO', 'POST-TRUE-B',
                   'POST-PSEUDO-050', 'POST-PSEUDO-025', 'POST-RTS', 'POST-TRUE-MAG',
                   'POST-TRUE-CROSS', 'POST-TRUE-SELF', 'POST-TRUE-A', 'POST-TRUE-ALL')
    fields = ['normalized_error', 'norm_ratio', 'correction_error']
    scores = tables['scores'].groupby([*keys, 'method'])[fields].median().reset_index()
    fidelity = tables['fidelity'][[*keys, 'method', 'state_NRMSE', 'residualized_gram_error',
                                 'residualized_cross_error']]
    joined = scores.merge(fidelity, on=[*keys, 'method'], validate='one_to_one')
    baseline = joined.loc[joined.method.eq('POST-BASE')].set_index(keys)
    differences = joined.loc[joined.method.isin(comparisons)].set_index(keys)
    for col in fields + ['state_NRMSE', 'residualized_gram_error', 'residualized_cross_error']:
        differences[f'{col}_change'] = differences[col] - baseline[col].reindex(differences.index)
    deltas = differences.groupby(['rho', 'method'])[[col for col in differences if col.endswith('_change')]].median()
    observed = joined.loc[joined.method.isin(['POST-BASE', 'POST-TRUE-ALL'])]
    ratios = observed.groupby(['rho', 'method']).norm_ratio.median().unstack().round(4)
    r_used = tables['fidelity'].method.eq('POST-TRUE-R').any()
    lines = ['## Matched interpretation',
             'Median within-checkpoint changes from POST-BASE quantify the Q, pseudo-observation, B and recurrent-parameter effects. '
             'Negative error changes represent improvement. The TRUE-MAG intervention isolates recurrent magnitude feedback. '
             'The RTS and fractional pseudo-observation interventions isolate its effect on task-specific scores.',
             '```text\n'+deltas.round(4).to_string()+'\n```',
             'Median score norm ratios under the archived and oracle exact conditional models',
             '```text\n'+ratios.to_string()+'\n```']
    if not r_used:
        lines.append('All archived observation covariances matched the supplied simulator R. The TRUE-R control is an identity.')
    if len(information):
        info = information.copy()
        info['fraction_retained'] = info.observed_diagonal / info.complete_diagonal.where(info.complete_diagonal > 0)
        info['nonpositive'] = info.observed_diagonal.le(0)
        stat = info.groupby('rho').agg(median_fraction_retained=('fraction_retained', 'median'),
                                      nonpositive_fraction=('nonpositive', 'mean'))
        lines += ['The projected observed curvature relative to expected complete-data curvature quantifies missing information '
                  'along the protected rays. Only the representative row blocks include off-diagonal observed curvature.',
                  '```text\n'+stat.round(4).to_string()+'\n```']
    if len(recovery):
        cols = ['GC_NRMSE', 'GC_AUPRC', 'protected_amplitude_RMSE']
        valid = recovery.loc[recovery.status.eq('VALID')].set_index(keys)
        base = valid.loc[valid.method.eq('BASE'), cols]
        changes = valid[cols] - base.reindex(valid.index)
        changes['method'] = valid.method
        lines += ['Median matched recovery changes from Rank-EWMA-080',
                  '```text\n'+changes.groupby(['rho', 'method'])[cols].median().round(5).to_string()+'\n```']
    if conditional.empty:
        lines.append('Conditional variance of observed-information corrections remains unassessed in this run.')
    if decision['covariance']['eligible']:
        lines.append('Oracle covariance attribution cleared the pilot gate. A covariance update requires downstream '
                     'validation before it can motivate a learnable adaptation.')
    else:
        lines.append('The covariance gate did not identify a parameter for further adaptive estimation. '
                     'The covariance-smoothing pilot remains deferred.')
    if not any(item['passes'] for item in decision['practical']):
        lines.append('Retain Rank-EWMA-080. Evaluate whether the leading score or curvature effect repeats across '
                     'independent network realizations before introducing a learnable update.')
    return lines

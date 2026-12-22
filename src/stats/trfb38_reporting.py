"""Transparent partial/final 38B reports; failed convergence is never rescued."""
import json
import numpy as np
import pandas as pd
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit
from src.stats.trfb38_inventory import verify_history

TABLES = ('hard_case_summary', 'hard_case_checkpoint_metrics', 'matched_trf_recovery', 'oracle_trf_recovery',
    'A_recovery', 'B_recovery', 'Theta_recovery', 'latent_recovery', 'total_response_recovery',
    'network_recovery_summary', 'spectral_gc_summary', 'checkpoint_drift', 'source_wise_B_changes',
    'ab_identifiability_diagnostics', 'Q_revalidation_summary', 'convergence_summary', 'joint_solver_diagnostics')


def save_table(rows, path, reason):
    atomic_csv(rows if rows else [dict(status='NOT_RUN', reason=reason)], path)


def collect(root, digest):
    results = []
    for path in sorted((root/'artifacts').glob('*_fit.pkl')):
        value = unit(root, digest, path.stem)
        if value is not None and 'row' in value and value['meta']['stage'] != 'PREFLIGHT':
            results.append(value)
    return results


def within_recovery(a, b):
    error_keys = ('active_RMSE', 'active_spectral_gc_NRMSE')
    return all(a[k] <= 1.05*b[k] for k in error_keys) and all(a[k] >= b[k]-.02 for k in ('A_AUPRC', 'GC_AUPRC'))


def q_decision(primary):
    decision = dict(conclusion='MIXED / NO PERMANENT Q DECISION', permanent_Q_freeze=False,
        Q_FIX_010_role='working shrinkage comparator', reason='Complete evidence required')
    if len(primary) != 18:
        return decision
    groups = {(r['network'], r['replicate'], r['q_method']):r for r in primary}
    def dominates(candidate, other):
        pairs = [(groups[n, rep, candidate], groups[n, rep, other]) for n in (370106, 370107, 370108) for rep in range(3)]
        # Deliberately conservative: every dataset must converge, avoid collapse,
        # preserve recovery, and strictly reduce Q RMSE; no aggregate score.
        return all(a['converged'] and 'Q_COLLAPSE' not in a['failure_labels'] and within_recovery(a, b)
            and all(a[k] <= 1.05*b[k] for k in ('B_RMSE', 'H_u_NRMSE', 'smoothed_state_MSE'))
            and a['Q_RMSE'] < b['Q_RMSE'] for a, b in pairs)
    if dominates('Q_FIX_010', 'Q_RAW'):
        decision.update(conclusion='Q_FIX_010 SUPPORTED AS WORKING CHOICE', reason='Consistent paired Q improvement with convergence and preserved recovery on all nine datasets')
    elif dominates('Q_RAW', 'Q_FIX_010'):
        decision.update(conclusion='Q_RAW PREFERRED', reason='Consistent paired Q improvement with convergence and preserved recovery on all nine datasets')
    else:
        decision['reason'] = 'No consistent paired dominance across all networks/replicates under the preregistered tolerances'
    return decision


def report(root, config, digest, status, reason=None, plots=True):
    results = collect(root, digest)
    rows = [r['row'] for r in results]
    latent = [r for r in rows if not r['oracle']]
    hard = [r for r in latent if r['stage'] == 'HARD']
    matched = [r for r in latent if r['stage'] == 'MATCHED' and r['method'] == 'IND-DENSE']
    oracle = [r for r in rows if r['oracle']]
    why = reason or 'Stage not completed or optional stage not eligible'
    checkpoints, sources, geometry, solvers, source_recovery = [], [], [], [], []
    for result in results:
        meta = result['meta']
        checkpoints.extend({**meta, **r} for r in result['checkpoint_metrics'])
        sources.extend({**meta, **r} for r in result['source_B_changes'])
        geometry.extend({**meta, **r} for r in result['identifiability'])
        solvers.extend({**meta, **r} for r in result['joint_solver_diagnostics'])
        source_recovery.extend({**meta, **r} for r in result['source_recovery'])
    values = dict(hard_case_summary=hard,
        hard_case_checkpoint_metrics=[r for r in checkpoints if r['stage'] == 'HARD' and not r['oracle']],
        matched_trf_recovery=matched, oracle_trf_recovery=oracle,
        A_recovery=rows, B_recovery=source_recovery, Theta_recovery=rows,
        latent_recovery=latent, total_response_recovery=source_recovery, network_recovery_summary=rows,
        spectral_gc_summary=rows, checkpoint_drift=checkpoints, source_wise_B_changes=sources,
        ab_identifiability_diagnostics=geometry, Q_revalidation_summary=matched,
        convergence_summary=rows, joint_solver_diagnostics=solvers)
    for name in TABLES:
        save_table(values[name], root/(name+'.csv'), why)
    for name in ('hard_case_B_projection', 'matched_trf_truth_summary'):
        if not (root/(name+'.csv')).exists():
            save_table([], root/(name+'.csv'), why)
    q = q_decision(matched)
    atomic_json(q, root/'Q_revalidation_decision.json')
    baseline = unit(root, digest, 'HISTORICAL_q2_reference')
    comparisons = []
    if baseline:
        for row in hard:
            old = next(r for r in baseline['rows'] if r['iteration'] == 1600 and r['q_method'] == row['q_method'])
            comparisons.append(dict(q_method=row['q_method'], network=370107, replicate=2,
                converged=row['converged'], recovery_within_descriptive_tolerances=within_recovery(row, old),
                single_step_A_drift_ratio=row['A_relative_change']/old['A_relative_change'],
                single_step_B_drift_ratio=row['B_relative_change']/old['single_step_B_relative_change'],
                active_A_RMSE_ratio=row['active_RMSE']/old['active_RMSE'],
                spectral_GC_NRMSE_ratio=row['active_spectral_gc_NRMSE']/old['active_spectral_gc_NRMSE'],
                A_AUPRC_difference=row['A_AUPRC']-old['A_AUPRC'], GC_AUPRC_difference=row['GC_AUPRC']-old['GC_AUPRC']))
    save_table(comparisons, root/'stage_2_hard_case'/'historical_comparison.csv', why)
    tests = json.loads((root/'unit_test_summary.json').read_text()) if (root/'unit_test_summary.json').exists() else {}
    complete_primary = len(hard) == 2 and len(matched) == 18
    decision = dict(TRF_B_implementation_valid=True if tests.get('passed') else None,
        joint_A_Theta_solver_valid=True if tests.get('passed') else None,
        historical_hard_case_improved=all(c['converged'] and c['single_step_A_drift_ratio'] < 1 and
            c['single_step_B_drift_ratio'] < 1 and c['recovery_within_descriptive_tolerances'] for c in comparisons) if len(comparisons) == 2 else None,
        historical_hard_case_converged=all(r['converged'] for r in hard) if len(hard) == 2 else None,
        matched_q20_recovery_valid=False if len(matched) == 18 and not all(r['converged'] for r in matched) else None,
        matched_recovery_note='Recovery measures reported individually; no undeclared composite success cutoff',
        A_self_TRF_identifiability_improved=None,
        identifiability_note='Per-source geometry reported; no undeclared conditioning/canonical-correlation pass cutoff',
        spectral_GC_preserved=all(c['recovery_within_descriptive_tolerances'] for c in comparisons) if len(comparisons) == 2 else None,
        spectral_GC_comparison_scope='historical hard-case q2; matched/oracle recovery reported separately',
        Q_RAW_status=q['conclusion'], Q_FIX_010_status=q['conclusion'], permanent_Q_freeze=False,
        completed_primary_latent_fits=len(hard)+len(matched), required_primary_latent_fits=20,
        completed_oracle_fits=len(oracle), execution_status=status,
        recommended_next_step='Assess the full component/total-response and geometry evidence before another major experiment' if complete_primary else 'Resume the unfinished declared stages',
        reason=reason)
    atomic_json(decision, root/'decision_summary.json')
    def table(data, fields):
        if not data:
            return why
        frame = pd.DataFrame(data)
        fields = [f for f in fields if f in frame]
        return frame[fields].to_string(index=False, float_format=lambda x:f'{x:.6g}')
    main_fields = ['network', 'replicate', 'q_method', 'converged', 'n_iter', 'active_RMSE', 'self_A_RMSE',
        'B_RMSE', 'H_u_NRMSE', 'A_AUPRC', 'GC_AUPRC', 'active_spectral_gc_NRMSE', 'failure_labels']
    scientific = f'''# Experiment 38B — q20 TRF-B

## A. Objective
Test whether a fixed smooth q20 drive and joint A/Theta estimation reduce self-history/exogenous identifiability drift.

## B. Historical failure
370107-r2 Q_FIX_010 IND-DENSE failed convergence at 1600. Self A caused 98.45% of final-interval A movement;
source 5 dominated B movement despite stable rankings. Original q2 results remain immutable references.

## C. New model
x_t = sum(k=1..5) A_k x_(t-k) + sum(l=0..20) B_l u_(t-l) + w_t; y_t=C x_t+v_t.
B_l = sum(r=1..4) G_lr Theta_r. Direct B differs from total H_u(z) = (I-sum A_k z^-k)^-1 B(z).

## D. Basis
Gaussian centers [0,2,7,15], widths [1.25,2,4,6], unit L2 columns. No tuning or orthogonalization.
Matched data retain 20 observed pre-window input samples from the original burn-in; the historical stress data
retain their original input boundary convention. Seeds, basis hashes and source-wise energies are saved.

## E. Joint posterior-moment M-step
Complete RTS second moments form a 104-predictor joint system. Precision is S_zz/q_i + diag(P_A+1e-8 I,0).
Theta is point estimated. ARD uses the historical conditional A covariance, not joint marginal uncertainty.
Joint solve -> historical projection -> one conditional Theta recenter if needed -> ARD -> final-parameter S_w -> Q.
Q consumes only S_w,N_eff,Q_rule. Latent N_eff=999; oracle conditions on the first five states (N_eff=995).
Theta has no scientific ridge; failure-only machine ridges and every projection/recenter are recorded.

## F. Hard-case result
Historical q2 truth is outside the fixed TRF space; original padded and projected truth errors are both reported.

```text
{table(hard, main_fields)}
```

Comparison with the original q2 endpoints:

```text
{table(comparisons, list(comparisons[0]) if comparisons else [])}
```

## G. Identifiability
Centered, variance-standardized posterior and true-state local Grams are reported source by source,
with canonical correlation, extreme eigenvalues and smallest-eigenvector self/TRF loadings.
Historical q2 geometry is in stage_2_hard_case/historical_q2_identifiability.csv.
No unregistered geometric success cutoff is imposed; stable rankings do not establish parameter convergence.

## H. Matched q20 result
Nine matched datasets use the same A/C/R/Q and historical input/process/observation seed conventions.
True B is exactly in the four-function basis and preserves source-wise historical B energy.
All sources enter summaries, with best/median/worst sources and hard-case source 5 in plots.
Oracle fully observed fits are reported separately and never provide latent-fit initialization.

```text
{table(matched, main_fields)}
```

## I. Q revalidation
{q['conclusion']}. {q['reason']}.
Strict preference requires convergence, no collapse, lower Q RMSE on every paired dataset, and preserved
A/B/H_u/latent/spectral recovery under the stated 5% and 0.02 descriptive tolerances.
Q correlation is undefined when true diagonal Q is constant; it is never converted to zero or one.
Permanent Q freeze: false.

## J. Conclusions
Implementation and joint solver: {decision['TRF_B_implementation_valid']} / {decision['joint_A_Theta_solver_valid']}.
Hard-case improvement/convergence: {decision['historical_hard_case_improved']} / {decision['historical_hard_case_converged']}.
Matched recovery and remaining geometry must be judged from the individual measurements above.
Execution: {status}. Reason: {reason}.

## K. Remaining limitations
Fixed basis; single input in primary validation (multiple-input API tested); Mx=20; synthetic truth;
remaining A/B identifiability where observed; no final UQ/inference validation at this stage.
No favorable ranking or aggregate metric overrides failed convergence.
'''
    (root/'scientific_report.md').write_text(scientific, encoding='utf8')
    (root/'execution_report.md').write_text(f'''# 38B execution

Status: {status}. Reason: {reason}.
Primary latent fits complete: {len(hard)+len(matched)}/20. Oracle fits: {len(oracle)}/18.
All work is atomic/resumable; each committed work unit is skipped on resume.
Numerical configuration and input/source hashes are validated on resume. Checkpoints are retained.
Maximum iterations: 1600. Checkpoint interval: 10. BLAS threads per worker: 1.
Resource safety inherits the current memory-pressure-aware native paging/RAM supervisor.
''', encoding='utf8')
    atomic_json(dict(configuration_digest=digest, execution_status=status, reason=reason,
        completed_primary_latent_fits=len(hard)+len(matched), required_primary_latent_fits=20,
        completed_oracle_fits=len(oracle), required_oracle_fits=18), root/'progress_status.json')
    if plots:
        plot_results(root, results)
    verify_history(root)
    return decision


def plot_results(root, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.ssm.trfb38_basis import gaussian_basis
    from src.stats.gp_ard_diagnostics import production_spectra
    G = gaussian_basis()
    fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(np.arange(21), G)
    ax.set(xlabel='Physical input lag', ylabel='L2-normalized basis', title='Frozen q20 Gaussian basis')
    fig.tight_layout(); fig.savefig(root/'trf_basis.png', dpi=150); plt.close(fig)
    latent = [r for r in results if not r['oracle']]
    if not latent:
        atomic_json(dict(status='NOT_RUN', reason='No completed latent fit'), root/'plots'/'status.json')
        return
    trace_fields = dict(A_self_convergence='self_A_relative_change', A_offdiag_convergence='offdiag_A_relative_change',
        Theta_convergence='Theta_relative_change', B_convergence='B_relative_change', Q_convergence='Q_relative_change',
        observed_likelihood='observed_log_likelihood')
    for name, field in trace_fields.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, scope in zip(axes, ('HARD', 'MATCHED')):
            seen = set()
            for r in latent:
                if r['meta']['stage'] != scope:
                    continue
                q = r['meta']['q_method']; color = 'tab:blue' if q == 'Q_RAW' else 'tab:orange'
                ax.plot([h['iteration'] for h in r['history']], [h[field] for h in r['history']],
                    color=color, alpha=.9 if scope == 'HARD' else .35, label=q if q not in seen else None)
                seen.add(q)
            if field != 'observed_log_likelihood':
                ax.set_yscale('symlog', linthresh=1e-7); ax.axhline(1e-4, color='gray', linestyle=':')
            ax.set(title=scope, xlabel='Outer iteration', ylabel=field)
            if seen:
                ax.legend()
        fig.tight_layout(); fig.savefig(root/'plots'/(name+'.png'), dpi=150); plt.close(fig)
    for result in latent:
        meta = result['meta']; prefix = f'{meta["stage"]}_{meta["network"]}r{meta["replicate"]}_{meta["q_method"]}_{meta["method"]}'
        rows = result['source_recovery']; ordered = sorted(rows, key=lambda s:s['B_RMSE'])
        chosen = list(dict.fromkeys([5, ordered[0]['source'], ordered[len(ordered)//2]['source'], ordered[-1]['source']]))
        for key, truth_key, name in (('B', 'B_true', 'direct_B'), ('H_u', 'H_u_true', 'total_H_u')):
            fig, axes = plt.subplots(1, len(chosen), figsize=(4*len(chosen), 3.5), squeeze=False)
            for ax, source in zip(axes[0], chosen):
                ax.plot(result[truth_key][:, source, 0], label='Truth')
                ax.plot(result[key][:, source, 0], label='Estimate')
                if key == 'B' and meta['stage'] == 'HARD':
                    ax.plot(result['B_projected'][:, source, 0], ':', label='Basis projection')
                roles = [label for label, candidate in (('required', 5), ('best RMSE', ordered[0]['source']),
                    ('median RMSE', ordered[len(ordered)//2]['source']), ('worst RMSE', ordered[-1]['source'])) if candidate == source]
                ax.set(title=f'Source {source}: '+', '.join(roles), xlabel='Lag / time'); ax.legend(fontsize=7)
            fig.suptitle(prefix+' '+name); fig.tight_layout(); fig.savefig(root/'plots'/(prefix+'_'+name+'.png'), dpi=130); plt.close(fig)
        final_geo = [r for r in result['identifiability'] if r['iteration'] == result['row']['n_iter']]
        if final_geo:
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
            axes[0].bar([r['source'] for r in final_geo], [r['canonical_correlation'] for r in final_geo])
            axes[0].set(title='Self/TRF canonical correlation', xlabel='Source', ylim=(0, 1))
            axes[1].bar([r['source'] for r in final_geo], [r['condition_number'] for r in final_geo])
            axes[1].set(title='Centered local Gram condition', xlabel='Source', yscale='log')
            fig.tight_layout(); fig.savefig(root/'plots'/(prefix+'_identifiability.png'), dpi=130); plt.close(fig)
        final_sources = [r for r in result['source_B_changes'] if r['iteration'] == result['row']['n_iter']]
        if final_sources:
            fig, ax = plt.subplots(figsize=(7, 3.5)); ax.bar([r['source'] for r in final_sources], [r['B_relative_change'] for r in final_sources])
            ax.set(title=prefix+' final B drift', xlabel='Source', ylabel='Single-iteration relative B change')
            fig.tight_layout(); fig.savefig(root/'plots'/(prefix+'_source_B_drift.png'), dpi=130); plt.close(fig)
        data = unit(root, json.loads((root/'progress_status.json').read_text())['configuration_digest'], result['data_name'])['data']
        omega = np.linspace(0, np.pi, 128)
        actual = production_spectra(result['A'], result['Q'], omega)
        truth = production_spectra(data['A'], data['Q'], omega)
        edges = list(zip(*np.where(data['mask'])))
        losses = [np.linalg.norm(actual[:, i, j]-truth[:, i, j])/max(np.linalg.norm(truth[:, i, j]), 1e-30) for i, j in edges]
        order = np.argsort(losses); selected = [edges[k] for k in (order[0], order[len(order)//2], order[-1])]
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
        for ax, (i, j) in zip(axes, selected):
            ax.plot(omega, truth[:, i, j], label='Truth'); ax.plot(omega, actual[:, i, j], label='Estimate')
            ax.set(title=f'{j} -> {i}', xlabel='Frequency (rad/sample)'); ax.legend()
        fig.tight_layout(); fig.savefig(root/'plots'/(prefix+'_spectral_GC.png'), dpi=130); plt.close(fig)
    frame = pd.DataFrame([r['row'] for r in latent if r['meta']['stage'] == 'MATCHED' and r['meta']['method'] == 'IND-DENSE'])
    if len(frame):
        fig, axes = plt.subplots(2, 3, figsize=(12, 7))
        for ax, field in zip(axes.ravel(), ('active_RMSE', 'B_RMSE', 'H_u_NRMSE', 'GC_AUPRC', 'active_spectral_gc_NRMSE', 'Q_RMSE')):
            for q, group in frame.groupby('q_method'):
                group = group.sort_values(['network', 'replicate'])
                ax.plot(np.arange(len(group)), group[field], 'o-', label=q)
            ax.set(title=field, xlabel='Dataset (network, replicate order)'); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(root/'plots'/'RAW_Q_vs_Q_FIX_010_A_GC_recovery.png', dpi=150); plt.close(fig)

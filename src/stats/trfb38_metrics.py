"""38B component, total-response and unchanged production-network metrics."""
from types import SimpleNamespace
import numpy as np
from src.stats.gp_ard_diagnostics import coefficient_metrics, production_spectra
from src.stats.bq38_metrics import spectral_result
from src.stats.gp_moment_meg_metrics import point_ranking
from src.stats.scale84_metrics import latent_metrics
from src.stats.edge_uq_reporting import correlation
from src.stats.latent_checkpoint_audit import edge_stability, support_stability
from src.ssm.trfb38_basis import project_B
from src.ssm.tempered_screen import frozen_screen_scores
from src.ssm.multiscore_screens import select_sources
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius


def total_response(A, B, horizon=100):
    """Unit impulse for each input independently; process noise is zero."""
    A, B = np.asarray(A), np.asarray(B)
    result = np.zeros((horizon, *B.shape[1:]))
    for t in range(horizon):
        if t < len(B):
            result[t] += B[t]
        for k in range(1, min(len(A), t)+1):
            result[t] += A[k-1]@result[t-k]
    return result


def curve_metrics(estimate, truth):
    error = estimate-truth
    norm_a, norm_b = np.linalg.norm(estimate), np.linalg.norm(truth)
    energy_a, energy_b = np.sum(estimate**2), np.sum(truth**2)
    active = norm_b > 0
    return dict(RMSE=float(np.sqrt(np.mean(error**2))),
        NRMSE=float(np.linalg.norm(error)/norm_b) if active else float('nan'),
        correlation=correlation(estimate, truth),
        cosine_similarity=float(np.sum(estimate*truth)/(norm_a*norm_b)) if active and norm_a > 0 else float('nan'),
        peak_lag_error=abs(int(np.argmax(np.sum(estimate**2, axis=1)))-int(np.argmax(np.sum(truth**2, axis=1)))) if active else float('nan'),
        integrated_energy_relative_error=float(abs(energy_a-energy_b)/energy_b) if active else float('nan'),
        integrated_energy_absolute_error=float(abs(energy_a-energy_b)))


def network_metrics(A, alpha, Q, data, config, stats, rule, retained=None):
    m = len(Q); off = ~np.eye(m, dtype=bool)
    retained = np.ones((m, m), bool) if retained is None else retained
    omega = np.linspace(0, np.pi, config['n_frequencies'])
    truth = production_spectra(data['A'], data['Q'], omega)
    adapter = SimpleNamespace(A_mean_matrices_=A, n_states=m, alpha_mean_=alpha)
    recovery = coefficient_metrics(adapter, data, {})[0]
    spectral, gc_ranking, gc_scores = spectral_result(A, Q, data, truth, omega, retained, {})
    scores = dict(A=np.linalg.norm(A, axis=0), GC=gc_scores)
    scores['A'][~retained] = 0.
    a_ranking = point_ranking(data['mask'][off], scores['A'][off], {}, 'lag_vector_norm')
    recovery.update(offdiag_A_RMSE=float(np.sqrt(np.mean((np.asarray(A)-data['A'])[:, off]**2))),
        self_A_RMSE=float(np.sqrt(np.mean((np.asarray(A)-data['A'])[:, ~off]**2))))
    screen = None
    if np.all(np.isfinite(alpha[off])):
        values = frozen_screen_scores(alpha, stats['S_zz'], stats['S_zx'])
        scores.update(values['scores'])
        screen = np.eye(m, dtype=bool)
        for target, sources in enumerate(select_sources(values['ranks'], rule)):
            screen[target, sources] = True
    row = dict(**recovery, **spectral, A_AUPRC=a_ranking['AUPRC'], GC_AUPRC=gc_ranking['AUPRC'])
    return row, scores, screen, truth


def checkpoint_metrics(model, data, config, rule, previous=None):
    raw = model.smooth(data['y'], data['u'], model.A_mean_matrices_)
    row, scores, screen, _ = network_metrics(np.asarray(model.A_mean_matrices_), model.alpha_mean_, model.Q,
        data, config, raw['sufficient_statistics'], rule,
        None if model.active_sources is None else model.retained_)
    projected_theta, padded, projected = project_B(data['B'], model.trf_basis_)
    B = np.asarray(model.B_matrices)
    row.update(iteration=model.n_iter_, B_RMSE=float(np.sqrt(np.mean((B-padded)**2))),
        B_RMSE_vs_projected_truth=float(np.sqrt(np.mean((B-projected)**2))),
        basis_projection_relative_error=float(np.linalg.norm(projected-padded)/np.linalg.norm(padded)),
        observed_log_likelihood=raw['log_likelihood'])
    if model.history_:
        row.update(model.history_[-1])
    off = ~np.eye(model.n_states, dtype=bool)
    if previous is not None and screen is not None:
        row.update(support_stability(screen, previous['screen'], off))
        for name in scores:
            row.update({name+'_'+k:v for k,v in edge_stability(scores[name], previous['scores'][name], off, 20).items()})
        row['ranking_reference_iteration'] = previous['iteration']
    state = dict(iteration=model.n_iter_, scores=scores, screen=screen)
    return row, state, raw


def evaluate(model, data, config, rule, oracle=False):
    if oracle:
        row, scores, screen, truth = network_metrics(np.asarray(model.A_mean_matrices_), model.alpha_mean_, model.Q,
            data, config, model.oracle_stats_, rule)
        raw = None
        row.update(model.history_[-1])
        row['iteration'] = model.n_iter_
    else:
        row, _, raw = checkpoint_metrics(model, data, config, rule)
        latent = latent_metrics(model.smoothed_state_mean_, data['x'], {})
        latent['normalized_state_MSE'] = float(np.sum((model.smoothed_state_mean_-data['x'])**2)/
            np.sum((data['x']-data['x'].mean(axis=0))**2))
        row.update(latent)
    projection, padded, projected = project_B(data['B'], model.trf_basis_)
    theta_truth = data.get('Theta_true', projection)
    B = np.asarray(model.B_matrices)
    H, true_H = total_response(model.A_mean_matrices_, B), total_response(data['A'], padded)
    per_source = []
    active = np.any(padded != 0, axis=(0, 2))
    for i in range(model.n_states):
        per_source.append(dict(source=i, true_B_active=bool(active[i]),
            **{'B_'+k:v for k,v in curve_metrics(B[:, i], padded[:, i]).items()},
            **{'H_u_'+k:v for k,v in curve_metrics(H[:, i], true_H[:, i]).items()},
            Theta_RMSE=float(np.sqrt(np.mean((model.Theta_[i]-theta_truth[i])**2)))))
    q, true_q = np.diag(model.Q), np.diag(data['Q'])
    row.update(B_RMSE=float(np.sqrt(np.mean((B-padded)**2))),
        B_active_source_RMSE=float(np.sqrt(np.mean((B[:, active]-padded[:, active])**2))),
        B_RMSE_vs_projected_truth=float(np.sqrt(np.mean((B-projected)**2))),
        B_correlation=correlation(B, padded), B_cosine_similarity=float(np.sum(B*padded)/(np.linalg.norm(B)*np.linalg.norm(padded))),
        B_lag_curve_NRMSE=float(np.mean([s['B_NRMSE'] for s in per_source if s['true_B_active']])),
        B_peak_lag_error=float(np.mean([s['B_peak_lag_error'] for s in per_source if s['true_B_active']])),
        B_integrated_energy_relative_error=float(np.mean([s['B_integrated_energy_relative_error'] for s in per_source if s['true_B_active']])),
        Theta_RMSE=float(np.sqrt(np.mean((model.Theta_-theta_truth)**2))),
        Theta_Frobenius_error=float(np.linalg.norm(model.Theta_-theta_truth)),
        Theta_reference='matched truth' if 'Theta_true' in data else 'best basis projection; diagnostic only',
        H_u_NRMSE=float(np.mean([s['H_u_NRMSE'] for s in per_source if np.isfinite(s['H_u_NRMSE'])])),
        H_u_correlation=correlation(H, true_H),
        H_u_peak_time_error=float(np.mean([s['H_u_peak_lag_error'] for s in per_source if np.isfinite(s['H_u_peak_lag_error'])])),
        H_u_integrated_energy_relative_error=float(np.mean([s['H_u_integrated_energy_relative_error'] for s in per_source if np.isfinite(s['H_u_integrated_energy_relative_error'])])),
        Q_RMSE=float(np.sqrt(np.mean((q-true_q)**2))), Q_correlation=correlation(q, true_q),
        Q_correlation_note='undefined when true Q is constant' if np.ptp(true_q) == 0 else '',
        minimum_Q_ratio=float(np.min(q/true_q)), maximum_Q_ratio=float(np.max(q/true_q)),
        floor_events=sum(len(r['sources']) for r in model.Q_floor_activations_),
        converged=bool(model.converged_), n_iter=model.n_iter_, numerically_valid=True,
        final_radius=float(var_companion_spectral_radius(model.A_mean_matrices_)))
    labels = []
    if not model.converged_:
        labels.append('CONVERGENCE_FAILURE')
    ratios = [r['q_min_over_median'] for r in model.qshrink_trace_]
    low_Q = len(ratios) >= 25 and all(r < .05 for r in ratios[-25:]) and row['Q_relative_change'] >= 1e-4
    if len(model.Q_floor_activations_) >= 2 or low_Q:
        labels.append('Q_COLLAPSE')
    if 'Theta_true' not in data and row.get('basis_projection_relative_error', 0) > .05:
        labels.append('BASIS_MISMATCH')
    row['failure_labels'] = ';'.join(labels)
    return dict(row=row, source_recovery=per_source, B=B, B_true=padded, B_projected=projected,
                Theta=model.Theta_, Theta_true=theta_truth, H_u=H, H_u_true=true_H)

"""38C reporting adapters only; 38B fitting, scoring and spectral GC unchanged."""
import numpy as np
from scipy.linalg import svdvals, cho_factor, cho_solve
from src.ssm.trfb38_basis import trf_features, gaussian_basis
from src.ssm.trfb38_joint_mstep import observed_moments
from src.stats.trfb38_identifiability import local_geometry
from src.stats.gp_ard_diagnostics import production_spectra
from src.stats.gp_moment_meg_metrics import point_ranking


def summary(values, prefix):
    values = np.asarray(values, float)
    return {prefix+'_mean':float(np.mean(values)), prefix+'_median':float(np.median(values)),
            prefix+'_p90':float(np.quantile(values, .9)), prefix+'_max':float(np.max(values))}


def mean_geometry(x, phi, label, p=5):
    moments = observed_moments(x, phi, p)
    X, U = moments['X_rows'], phi[p:]
    n, m = len(X), x.shape[1]
    rows = local_geometry(moments, X, U, m, p, geometry=label)
    centered_X, centered_U = X-X.mean(axis=0), U-U.mean(axis=0)
    standardized_X = centered_X/np.std(X, axis=0, ddof=0)
    standardized_U = centered_U/np.std(U, axis=0, ddof=0)
    left, singular_X, _ = np.linalg.svd(standardized_X, full_matrices=False)
    right, singular_U, _ = np.linalg.svd(standardized_U, full_matrices=False)
    rank_X = int(np.sum(singular_X > np.finfo(float).eps*max(X.shape)*singular_X[0]))
    rank_U = int(np.sum(singular_U > np.finfo(float).eps*max(U.shape)*singular_U[0]))
    secondary = float(svdvals(left[:, :rank_X].T@right[:, :rank_U])[0])
    for row in rows:
        source = row['source']
        indices = np.arange(p)*m+source
        self_X = standardized_X[:, indices]
        gram = standardized_U.T@standardized_U
        cross = standardized_U.T@self_X
        explained = np.sum(cross*cho_solve(cho_factor(gram, lower=True), cross), axis=0)/n
        design = np.hstack((self_X, standardized_U))
        singular = svdvals(design)
        row.update(gram_condition_number=row['condition_number'],
            condition_number=float(singular[0]/singular[-1]),
            smallest_singular_value=float(singular[-1]), largest_singular_value=float(singular[0]),
            self_predictable_fraction_mean=float(np.mean(explained)),
            full_AR_canonical_correlation_secondary=min(1., secondary),
            n_geometry_rows=n, column_scaling='centered population SD',
            condition_definition='standardized design singular-value ratio')
    return rows


def evaluate(core, data, meta, config):
    row = {**core['row'], **meta}
    m = len(data['Q']); off = ~np.eye(m, dtype=bool)
    error = core['A']-data['A']
    row.update(A_all_RMSE=float(np.sqrt(np.mean(error**2))), A_active_RMSE=row['active_RMSE'],
        A_zero_RMSE=row['zero_RMSE'], A_self_RMSE=row['self_A_RMSE'], A_cross_RMSE=row['offdiag_A_RMSE'],
        A_relative_error=row['A_relative_frobenius_error'],
        B_relative_error=float(np.linalg.norm(core['B']-data['B'])/np.linalg.norm(data['B'])),
        iterations=int(row['n_iter']), GC_NRMSE=row['active_spectral_gc_NRMSE'],
        Q_relative_error=float(np.linalg.norm(core['Q']-data['Q'])/np.linalg.norm(data['Q'])))
    omega = np.linspace(0, np.pi, config['n_frequencies'])
    GC = production_spectra(core['A'], core['Q'], omega)
    gc_scores = np.trapezoid(GC, omega, axis=0)
    a_rank = point_ranking(data['mask'][off], np.linalg.norm(core['A'], axis=0)[off], {}, 'lag_vector_norm')
    gc_rank = point_ranking(data['mask'][off], gc_scores[off], {}, 'unchanged integrated production transfer GC')
    row.update(A_AUROC=a_rank['ROC_AUC'], GC_AUROC=gc_rank['ROC_AUC'])
    if abs(a_rank['AUPRC']-row['A_AUPRC']) > 1e-12 or abs(gc_rank['AUPRC']-row['GC_AUPRC']) > 1e-12:
        raise AssertionError('38C adapter changed historical A/GC ranking semantics')
    q = np.diag(core['Q'])
    row.update(Q_min=float(q.min()), Q_median=float(np.median(q)), Q_max=float(q.max()),
        Q_min_over_median=float(q.min()/np.median(q)), Q_CV=float(q.std(ddof=0)/q.mean()), trace_Q=float(q.sum()))
    phi = trf_features(np.vstack((data['input_prehistory'], data['u'])), gaussian_basis())[-len(data['u']):]
    true_rows = mean_geometry(data['x'], phi, 'TRUE')
    geometry = true_rows.copy()
    row.update(summary([r['canonical_correlation'] for r in true_rows], 'canonical_corr_true'))
    row.update(condition_number_true_median=float(np.median([r['condition_number'] for r in true_rows])))
    if meta['branch'] == 'LATENT':
        posterior = mean_geometry(core['smoothed_mean'], phi, 'POSTERIOR_MEAN')
        geometry += posterior
        row.update(summary([r['canonical_correlation'] for r in posterior], 'canonical_corr_posterior'))
        row.update(condition_number_posterior_median=float(np.median([r['condition_number'] for r in posterior])),
            state_MSE=row['smoothed_state_MSE'], state_NRMSE=float(np.sqrt(row['normalized_state_MSE'])),
            state_correlation_global=row['global_correlation'], state_correlation_per_source_median=row['median_source_correlation'])
        # Keep the previous covariance-inclusive geometry clearly secondary.
        secondary = [r for r in core['identifiability'] if r['geometry'] == 'posterior' and r['iteration'] == row['iterations']]
        if secondary:
            row['canonical_corr_posterior_moment_secondary_median'] = float(np.median([r['canonical_correlation'] for r in secondary]))
    else:
        for field in ('canonical_corr_posterior_mean', 'canonical_corr_posterior_median', 'canonical_corr_posterior_p90',
                      'canonical_corr_posterior_max', 'condition_number_posterior_median', 'state_MSE', 'state_NRMSE',
                      'state_correlation_global', 'state_correlation_per_source_median'):
            row[field] = float('nan')
    row['condition_number_median'] = row['condition_number_true_median']
    row['input_response_horizon'] = 100
    return dict(row=row, geometry=[{**meta, **r} for r in geometry],
                checkpoints=[{**meta, **r} for r in core['checkpoint_metrics']],
                source_recovery=[{**meta, **r} for r in core['source_recovery']])

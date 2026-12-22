"""37K storage-exact Kalman/RTS moments for the frozen GP-MOMENT estimator.

Keep the historical float64 arithmetic and ascending statistics accumulation.
Only buffer lifetimes change: overwrite filtered covariances during RTS, retain
one gain, and store just the lag-covariance rows consumed by regression.
"""
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from src.ssm.kalman_varx_p import _safe_logdet_spd
from src.ssm.ssm_varx_p_simulator import make_exogenous_regressor


def compact_smoother(y, u, F, G, Q_aug, R, C_aug, nb, n_states,
                     monitor, prefix, iteration=0, guard=None):
    y, u = np.asarray(y, float), np.asarray(u, float)
    if u.ndim == 1:
        u = u[:, None]
    T, ny = y.shape
    d, m = len(F), n_states
    pred, filt = np.zeros((T, d)), np.zeros((T, d))
    pp, pf = np.zeros((T, d, d)), np.zeros((T, d, d))
    I = np.eye(d)
    previous_mean, previous_cov = np.zeros(d), 10.*I
    log_likelihood, failures = 0., 0
    started = time.perf_counter()
    with monitor.timer(prefix+'/KALMAN_FILTER', iteration=iteration):
        for t in range(T):
            if guard and t % 25 == 0:
                guard()
            phi = make_exogenous_regressor(u, t, nb)
            if t == 0:
                mean_pred, cov_pred = previous_mean+G@phi, previous_cov+Q_aug
            else:
                mean_pred, cov_pred = F@previous_mean+G@phi, F@previous_cov@F.T+Q_aug
            cov_pred = (cov_pred+cov_pred.T)/2
            innovation = y[t]-C_aug@mean_pred
            S, logdet = _safe_logdet_spd(C_aug@cov_pred@C_aug.T+R)
            try:
                factor = cho_factor(S, lower=True, check_finite=False)
                gain = cho_solve(factor, C_aug@cov_pred, check_finite=False).T
                quad = innovation@cho_solve(factor, innovation, check_finite=False)
            except np.linalg.LinAlgError:
                failures += 1
                pinv = np.linalg.pinv(S)
                gain, quad = cov_pred@C_aug.T@pinv, innovation@pinv@innovation
            mean_filt = mean_pred+gain@innovation
            residual = I-gain@C_aug
            cov_filt = residual@cov_pred@residual.T+gain@R@gain.T
            cov_filt = (cov_filt+cov_filt.T)/2
            log_likelihood -= .5*(ny*np.log(2*np.pi)+logdet+quad)
            pred[t], pp[t], filt[t], pf[t] = mean_pred, cov_pred, mean_filt, cov_filt
            previous_mean, previous_cov = mean_filt, cov_filt
    filter_seconds = time.perf_counter()-started
    # No view into pf escapes before all backwards updates have finished.
    started = time.perf_counter()
    with monitor.timer(prefix+'/RTS_SMOOTHER', iteration=iteration):
        means, covs = filt.copy(), pf
        lag_covs = np.zeros((T, m, d))
        for t in range(T-2, -1, -1):
            if guard and t % 25 == 0:
                guard()
            try:
                gain = cho_solve(cho_factor(pp[t+1], lower=True, check_finite=False), F@pf[t], check_finite=False).T
            except np.linalg.LinAlgError:
                failures += 1
                gain = pf[t]@F.T@np.linalg.pinv(pp[t+1])
            # Use the full historical matrix product before slicing. Changing
            # its BLAS shape can change rounding and near-tied screen rankings.
            lag_covs[t+1] = (covs[t+1]@gain.T)[:m, :d]
            means[t] = filt[t]+gain@(means[t+1]-pred[t+1])
            covs[t] = pf[t]+gain@(covs[t+1]-pp[t+1])@gain.T
            covs[t] = (covs[t]+covs[t].T)/2
    # Predicted covariances and filter covariances are deliberately not exposed.
    # This internal API is for posterior sufficient statistics, not diagnostics
    # requiring the complete collection of historical covariance buffers.
    return {'filter': {'x_filt': filt, 'log_likelihood': float(log_likelihood)},
            'smoother': {'x_smooth': means, 'P_smooth': covs, 'P_lag_one': lag_covs},
            'log_likelihood': float(log_likelihood), 'SPD_Cholesky_fallback_count': failures,
            'timing': {'filter_seconds': filter_seconds, 'RTS_seconds': time.perf_counter()-started}}

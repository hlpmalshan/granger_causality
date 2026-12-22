import unittest
from unittest.mock import patch
import numpy as np
from scipy.linalg import block_diag
from src.ssm.trfb38_basis import gaussian_basis, trf_features, reconstruct_B, trf_drive
from src.ssm.trfb38_joint_mstep import observed_moments, solve_target, basis_moments, joint_statistics
from src.ssm.bq38_moments import posterior_moments, residual_covariance
from src.ssm.restart38_kalman import drive_smoother, companion
from src.ssm.qshrink38_covariance import diagonal_shrinkage


class JointTests(unittest.TestCase):
    def test_joint_solver_against_stacked_regression_and_conditional_covariance(self):
        rng = np.random.default_rng(3882110)
        x = np.zeros((120, 2)); phi = rng.normal(size=(120, 4))
        for t in range(2, len(x)):
            x[t] = .3*x[t-1]-.1*x[t-2]+np.array([[.3, -.2, .1, .4], [.1, .2, -.3, .2]])@phi[t]+rng.normal(size=2)*.1
        moments = observed_moments(x, phi, 2)
        Z = np.hstack((moments['X_rows'], phi[2:]))
        prior = np.diag([.01, .2, .01, .2])
        q = .37
        mean, covariance, record = solve_target(moments, q, prior)
        regularizer = np.zeros((4, 8)); regularizer[:, :4] = np.linalg.cholesky(prior+1e-8*np.eye(4)).T
        reference = np.linalg.lstsq(np.vstack((Z/np.sqrt(q), regularizer)),
            np.vstack((x[2:]/np.sqrt(q), np.zeros((4, 2)))), rcond=None)[0]
        np.testing.assert_allclose(mean, reference, rtol=1e-9, atol=1e-10)
        conditional = np.linalg.solve(moments['S_XX']/q+prior+1e-8*np.eye(4), np.eye(4))
        np.testing.assert_allclose(covariance, conditional, rtol=1e-12, atol=1e-12)
        self.assertFalse(record['machine_ridge_used'])

    def test_all_posterior_blocks_against_full_gaussian_conditioning(self):
        rng = np.random.default_rng(3882111)
        T, m, p = 9, 2, 2
        d = m*p
        A = np.array([.25*np.eye(m), -.04*np.eye(m)])
        C, Q, R = np.eye(m), .5*np.eye(m), .6*np.eye(m)
        u = rng.normal(size=(T, 2)); G = gaussian_basis()
        theta = rng.normal(size=(m, 2, 4))*.1
        phi = trf_features(u, G); drive = trf_drive(theta, phi)
        y = rng.normal(size=(T, m))
        F = companion(A); Qaug = np.zeros((d, d)); Qaug[:m, :m] = Q
        Caug = np.hstack((C, np.zeros((m, d-m))))
        mu, covariance = np.zeros(T*d), np.zeros((T*d, T*d))
        covariance[:d, :d] = 10*np.eye(d)+Qaug
        mu[:m] = drive[0]
        for t in range(1, T):
            a, b = slice(t*d, (t+1)*d), slice((t-1)*d, t*d)
            mu[a] = F@mu[b]; mu[t*d:t*d+m] += drive[t]
            covariance[a, :t*d] = F@covariance[b, :t*d]
            covariance[:t*d, a] = covariance[a, :t*d].T
            covariance[a, a] = F@covariance[b, b]@F.T+Qaug
        H = block_diag(*([Caug]*T))
        V = H@covariance@H.T+block_diag(*([R]*T))
        gain = np.linalg.solve(V, H@covariance).T
        posterior_mean = mu+gain@(y.ravel()-H@mu)
        posterior_cov = covariance-gain@H@covariance
        reference = dict(smoother=dict(x_smooth=posterior_mean.reshape(T, d),
            P_smooth=np.array([posterior_cov[t*d:(t+1)*d, t*d:(t+1)*d] for t in range(T)]),
            P_lag_one=np.array([np.zeros((d, d))]+[posterior_cov[t*d:(t+1)*d, (t-1)*d:t*d] for t in range(1, T)])))
        # Remove only historical numerical innovation jitter for the exact Gaussian oracle.
        def zero_jitter(S):
            return S, float(np.linalg.slogdet(S)[1])
        with patch('src.ssm.restart38_kalman._safe_logdet_spd', side_effect=zero_jitter):
            actual = drive_smoother(y, drive, A, C, Q, R, full=True)
        expected = basis_moments(posterior_moments(reference, u, 21, m), G, 2)
        obtained = basis_moments(posterior_moments(actual, u, 21, m), G, 2)
        for key in ('S_XX', 'S_Xx', 'S_xx', 'S_XU', 'S_Ux', 'S_UU'):
            np.testing.assert_allclose(obtained[key], expected[key], rtol=1e-11, atol=1e-11)
        for a, b in zip(joint_statistics(obtained), joint_statistics(expected)):
            np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-11)
        # Production jitter semantics remain tested against the historical dense path.
        dense = drive_smoother(y, drive, A, C, Q, R, solver='DENSE_HISTORICAL', full=True)
        optimized = drive_smoother(y, drive, A, C, Q, R, full=True)
        for key in ('x_smooth', 'P_smooth', 'P_lag_one'):
            np.testing.assert_allclose(optimized['smoother'][key], dense['smoother'][key], rtol=1e-10, atol=1e-11)
        raw = posterior_moments(optimized, u, 21, m)
        reduced = basis_moments(raw, G, 2)
        direct_Sw = residual_covariance(raw, np.hstack(A), np.hstack(reconstruct_B(theta, G)))
        trf_Sw = residual_covariance(reduced, np.hstack(A), theta.reshape(m, -1))
        np.testing.assert_allclose(direct_Sw, trf_Sw, rtol=1e-12, atol=1e-12)
        for method in ('Q_RAW', 'Q_FIX_010'):
            np.testing.assert_allclose(diagonal_shrinkage(direct_Sw, T-1, method)['Q'],
                                       diagonal_shrinkage(trf_Sw, T-1, method)['Q'], rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    unittest.main()

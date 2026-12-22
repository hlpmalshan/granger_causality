"""Joint point A/Theta means with the historical conditional q(A) covariance.

For target i the objective is .5/q_i E[(x_i-beta'z)^2] + .5 a'P_A a.
Thus precision is S_zz/q_i + diag(P_A,0). Theta is empirical-Bayes point
estimated: ARD uses (S_XX/q_i+P_A)^-1, not the joint marginal A covariance.
Historical posterior jitter applies only to A. No scientific Theta ridge.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def basis_moments(raw, basis, n_inputs):
    k = basis.shape[1]
    order = [r*n_inputs+j for j in range(n_inputs) for r in range(k)]
    transform = np.kron(basis, np.eye(n_inputs))[:, order]
    return dict(S_XX=raw['S_XX'], S_Xx=raw['S_Xx'], S_xx=raw['S_xx'],
        S_XU=raw['S_XU']@transform, S_Ux=transform.T@raw['S_Ux'],
        S_UU=transform.T@raw['S_UU']@transform, U=raw['U']@transform, N_eff=raw['N_eff'])


def joint_statistics(moments):
    gram = np.block([[moments['S_XX'], moments['S_XU']],
                     [moments['S_XU'].T, moments['S_UU']]])
    cross = np.vstack((moments['S_Xx'], moments['S_Ux']))
    return .5*(gram+gram.T), cross


def machine_solve(precision, rhs):
    """Unregularized Cholesky first, historical 1e-10 trace ridge only on failure."""
    precision = .5*(precision+precision.T)
    epsilon = 0.
    try:
        factor = cho_factor(precision, lower=True)
    except np.linalg.LinAlgError:
        epsilon = 1e-10*float(np.trace(precision))/len(precision)
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise np.linalg.LinAlgError('No positive scale for historical machine ridge')
        factor = cho_factor(precision+epsilon*np.eye(len(precision)), lower=True)
    solution = cho_solve(factor, rhs)
    if not np.all(np.isfinite(solution)):
        raise FloatingPointError('Nonfinite joint-regression solution')
    return solution, epsilon


def solve_target(moments, q, prior_A, posterior_jitter=1e-8, diagnostics=True):
    gram, cross = joint_statistics(moments)
    d = len(prior_A)
    precision = gram/q
    precision[:d, :d] += prior_A + posterior_jitter*np.eye(d)
    mean, epsilon = machine_solve(precision, cross/q)
    # A remains conditionally Gaussian with Theta fixed at its point estimate.
    covariance, conditional_epsilon = machine_solve(precision[:d, :d], np.eye(d))
    record = dict(machine_ridge_used=bool(epsilon or conditional_epsilon), machine_ridge_value=epsilon,
                  conditional_A_machine_ridge_value=conditional_epsilon, solver_used='Cholesky')
    if diagnostics:
        eigen = np.linalg.eigvalsh(precision)
        record.update(joint_gram_condition=float(eigen[-1]/eigen[0]) if eigen[0] > 0 else float('inf'),
                      joint_gram_min_eigenvalue=float(eigen[0]), joint_gram_max_eigenvalue=float(eigen[-1]),
                      gram_definition='posterior normal precision S_zz/q + A prior + historical A jitter')
    return mean, .5*(covariance+covariance.T), record


def conditional_theta(moments, A):
    rhs = moments['S_Ux']-moments['S_XU'].T@A.T
    theta, epsilon = machine_solve(moments['S_UU'], rhs)
    return theta.T, epsilon


def observed_moments(x, phi, p=5):
    """Oracle conditions on first p observed states: T-p transitions, explicit."""
    x, phi = np.asarray(x), np.asarray(phi)
    X = np.hstack([x[p-k:len(x)-k] for k in range(1, p+1)])
    U, y = phi[p:], x[p:]
    return dict(S_XX=X.T@X, S_Xx=X.T@y, S_xx=y.T@y, S_XU=X.T@U,
                S_Ux=U.T@y, S_UU=U.T@U, U=phi, N_eff=len(y), X_rows=X, x_rows=y)

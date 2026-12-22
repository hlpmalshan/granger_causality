"""Posterior state/input moments for the explicit 38A point B/diagonal Q updates."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from src.ssm.ssm_varx_p_simulator import make_exogenous_regressor


def posterior_moments(raw, u, nb, n_states):
    """Use exactly the historical transition indices t=1,...,T-1.

    X is the previous full companion state, x the current first state block,
    and U the deterministic padded input lag vector. State cross-covariances
    enter both S_XX and S_Xx. Input/state cross moments need only state means.
    """
    means = raw['smoother']['x_smooth']
    covs = raw['smoother']['P_smooth']
    lag = raw['smoother']['P_lag_one']
    u = np.asarray(u, float)
    if u.ndim == 1:
        u = u[:,None]
    T,d = means.shape
    m,du = n_states, nb*u.shape[1]
    if len(u) != T:
        raise ValueError('Input and state series lengths differ')
    U = np.asarray([make_exogenous_regressor(u,t,nb) for t in range(T)])
    values = dict(S_XX=np.zeros((d,d)), S_Xx=np.zeros((d,m)),
        S_xx=np.zeros((m,m)), S_XU=np.zeros((d,du)),
        S_Ux=np.zeros((du,m)), S_UU=np.zeros((du,du)))
    for t in range(1,T):
        X,x,inputs = means[t-1],means[t,:m],U[t]
        values['S_XX'] += covs[t-1]+np.outer(X,X)
        values['S_Xx'] += lag[t,:m,:d].T+np.outer(X,x)
        values['S_xx'] += covs[t,:m,:m]+np.outer(x,x)
        values['S_XU'] += np.outer(X,inputs)
        values['S_Ux'] += np.outer(inputs,x)
        values['S_UU'] += np.outer(inputs,inputs)
    for key in ('S_XX','S_xx','S_UU'):
        values[key] = .5*(values[key]+values[key].T)
    values.update(N_eff=max(T-1,0), U=U)
    return values


def centered_statistics(moments, B):
    """The conditional A likelihood must subtract the current B contribution."""
    B = np.asarray(B)
    cross = moments['S_Xx']-moments['S_XU']@B.T
    diagonal = (np.diag(moments['S_xx'])-2*np.sum(B*moments['S_Ux'].T,axis=1)
                +np.sum((B@moments['S_UU'])*B,axis=1))
    return dict(S_zz=moments['S_XX'],S_zx=cross,S_xx=diagonal,
        n_transitions=moments['N_eff'],offsets=moments['U']@B.T,raw_moments=moments)


def update_B(moments, A):
    gram = moments['S_UU']
    condition = float(np.linalg.cond(gram))
    rhs = moments['S_Ux']-moments['S_XU'].T@np.asarray(A).T
    epsilon = 0.
    try:
        if not np.isfinite(condition) or condition >= 1/np.finfo(float).eps:
            raise np.linalg.LinAlgError('Numerically rank deficient input Gram matrix')
        B = cho_solve(cho_factor(gram,lower=True),rhs).T
        if not np.all(np.isfinite(B)):
            raise np.linalg.LinAlgError('Nonfinite unregularized input solve')
    except np.linalg.LinAlgError:
        epsilon = 1e-10*float(np.trace(gram))/len(gram)
        if epsilon <= 0 or not np.isfinite(epsilon):
            raise np.linalg.LinAlgError('No positive-scale input Gram matrix')
        B = cho_solve(cho_factor(gram+epsilon*np.eye(len(gram)),lower=True),rhs).T
    if not np.all(np.isfinite(B)):
        raise FloatingPointError('Nonfinite B update')
    return B,condition,epsilon


def residual_diagonal(moments, A, B):
    """Section 22 exactly; no extra q(A) covariance or shrinkage term."""
    A,B = np.asarray(A),np.asarray(B)
    if moments['N_eff'] <= 0:
        raise ValueError('No valid transition for diagonal Q estimation')
    numerator = (np.diag(moments['S_xx'])-2*np.sum(A*moments['S_Xx'].T,axis=1)
        -2*np.sum(B*moments['S_Ux'].T,axis=1)
        +np.sum((A@moments['S_XX'])*A,axis=1)
        +2*np.sum((A@moments['S_XU'])*B,axis=1)
        +np.sum((B@moments['S_UU'])*B,axis=1))
    return numerator/moments['N_eff']


def residual_covariance(moments, A, B):
    """Diagnostic full E[rr']; never feed off-diagonal terms into Q."""
    A,B = np.asarray(A),np.asarray(B)
    ax,bu,ab = A@moments['S_Xx'],B@moments['S_Ux'],A@moments['S_XU']@B.T
    total = (moments['S_xx']-ax-ax.T-bu-bu.T+A@moments['S_XX']@A.T
             +ab+ab.T+B@moments['S_UU']@B.T)/moments['N_eff']
    return .5*(total+total.T)

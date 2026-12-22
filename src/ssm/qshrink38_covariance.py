"""Finite-dimensional OAS/RBLW on posterior innovation moments, then diagonal Q.

OAS follows 36B joint_edge_geometry.pilot_covariance (finite-p Eq.23).
That draws-only/ddof=1 interface cannot consume S_w and N_eff, so this
matrix-only API retains its exact coefficient and is regression-tested against it.
31G's generic shrinker always adds an eigenvalue ridge; that is inappropriate
here because RAW and the innovation trace must remain historical.
"""
import numpy as np
from src.ssm.bq38_moments import residual_covariance,residual_diagonal

FIXED={'Q_FIX_0025':.025,'Q_FIX_005':.05,'Q_FIX_010':.10,'Q_FIX_020':.20,'Q_FIX_040':.40}
CANDIDATES=('Q_RAW','Q_RBLW','Q_OAS',*FIXED)


def innovation_covariance(moments,A,B):
    S=residual_covariance(moments,A,B)
    # Keep the historical row-wise arithmetic bitwise for the RAW control.
    np.fill_diagonal(S,residual_diagonal(moments,A,B))
    return S


def diagonal_shrinkage(S_w,n,method,floor=1e-8,fixed_lambda=None):
    S=np.asarray(S_w,dtype=np.float64)
    if S.ndim!=2 or S.shape[0]!=S.shape[1] or not len(S) or n<=0 or not np.all(np.isfinite(S)):
        raise ValueError('Expected finite square innovation covariance and positive N_eff')
    S=.5*(S+S.T)
    d=len(S)
    scale=float(np.max(np.abs(S)))
    normalized=S/scale if scale else S
    s1=float(np.trace(normalized)); s2=float(np.sum(normalized*normalized))
    D=s2-s1*s1/d
    epsilon=64*np.finfo(float).eps*max(s2,s1*s1/d)
    minimum=float(np.linalg.eigvalsh(normalized).min())
    if minimum < -1e-10 or np.trace(S)<0:
        raise FloatingPointError('Expected innovation covariance is not positive semidefinite')
    if fixed_lambda is not None:
        lam=float(fixed_lambda)
        if not np.isfinite(lam) or not 0<=lam<=1:
            raise ValueError('Fixed lambda must lie in [0,1]')
    elif method=='Q_RAW':
        lam=0.
    elif method in FIXED:
        lam=FIXED[method]
    elif method in ('Q_OAS','Q_RBLW'):
        if D<=epsilon:
            lam=1.
        elif method=='Q_OAS':
            lam=float(np.clip(((1-2/d)*s2+s1*s1)/((n+1-2/d)*D),0,1))
        else:
            lam=float(np.clip((((n-2)/n)*s2+s1*s1)/((n+2)*D),0,1))
    else:
        raise ValueError('Unknown Q method: '+method)
    raw=np.diag(S).copy()
    mu=float(np.trace(S)/d)
    shrunk=(1-lam)*raw+lam*mu
    # A numerical floor can increase trace. Report both traces, never conceal
    # the exception or rescale Q to compensate for floor activation.
    fed=np.maximum(shrunk,floor)
    return dict(Q=np.diag(fed),q_raw=raw,q_shrunk=fed,q_before_floor=shrunk,lambda_value=lam,mu=mu,
        trace_Sw=float(np.trace(S)),trace_Q=float(fed.sum()),trace_before_floor=float(shrunk.sum()),
        trace_floor_increment=float(fed.sum()-shrunk.sum()),floor_sources=np.flatnonzero(shrunk<floor).tolist(),
        shrinkage_Frobenius=float(np.linalg.norm(shrunk-raw)),N_eff=int(n),d=d,
        normalized_sphericity_gap=D,normalized_sphericity_tolerance=epsilon)

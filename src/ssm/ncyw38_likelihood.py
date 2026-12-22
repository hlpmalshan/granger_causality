"""Filter-only exact historical innovations likelihood for gated 38I profiles.

The block equations are copied from qualified restart38_kalman. No RTS arrays,
smoother, fitting loop, new regularization or changed initial/ghost state.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.kalman_varx_p import _safe_logdet_spd


def observed_loglikelihood(y,drive,A,C,Q,R,guard=None):
    y,drive,A,C,Q,R=[np.ascontiguousarray(v,dtype=np.float64) for v in (y,drive,A,C,Q,R)]
    T,ny=y.shape; p,m,_=A.shape; d=p*m
    if drive.shape!=(T,m) or C.shape!=(ny,m) or Q.shape!=(m,m) or R.shape!=(ny,ny):
        raise ValueError('Invalid fixed-nuisance likelihood dimensions')
    Ast=np.hstack(A); previous_mean=np.zeros(d); previous_cov=10*np.eye(d)
    Pminus=np.empty((d,d)); top=np.empty((m,d)); loglik=0.
    for t in range(T):
        if guard and t%25==0:
            guard()
        if t==0:
            mean=previous_mean.copy(); mean[:m]+=drive[t]
            Pminus[:]=previous_cov; Pminus[:m,:m]+=Q
        else:
            mean=np.empty(d); mean[:m]=Ast@previous_mean+drive[t]; mean[m:]=previous_mean[:-m]
            np.matmul(Ast,previous_cov,out=top)
            Pminus[:m,:m]=top@Ast.T+Q; Pminus[:m,m:]=top[:,:d-m]
            Pminus[m:,:m]=Pminus[:m,m:].T; Pminus[m:,m:]=previous_cov[:d-m,:d-m]
        Pminus[:]=.5*(Pminus+Pminus.T)
        innovation=y[t]-C@mean[:m]; rawS=C@Pminus[:m,:m]@C.T+R
        S,_=_safe_logdet_spd(rawS); factor=cho_factor(S,lower=True,check_finite=False)
        L=Pminus[:,:m]@C.T; gain=cho_solve(factor,L.T,check_finite=False).T
        previous_mean=mean+gain@innovation
        # Historical innovation jitter enters the gain but not Joseph's R.
        covariance=Pminus-gain@L.T-gain@(S-rawS)@gain.T
        previous_cov=.5*(covariance+covariance.T)
        loglik-=.5*(ny*np.log(2*np.pi)+2*np.log(np.diag(factor[0])).sum()+innovation@cho_solve(factor,innovation,check_finite=False))
    if not np.isfinite(loglik):
        raise FloatingPointError('Nonfinite historical observed innovations likelihood')
    return float(loglik)

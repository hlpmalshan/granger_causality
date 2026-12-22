"""Historical innovations likelihood without RTS/buffers; exact moment E-step."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.kalman_varx_p import _safe_logdet_spd
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.trfb38_basis import gaussian_basis,trf_features,trf_drive


def features(data):
    return trf_features(np.vstack((data['input_prehistory'],data['u'])),gaussian_basis())[-len(data['u']):]


def score(data,param,phi=None,guard=None):
    """Same t0, jitter, gain and Joseph-equivalent covariance as38L/38K."""
    phi=features(data) if phi is None else phi
    A,theta,Q=param['A'],param['Theta'],param['Q']; C,R=data['C'],data['R']; y=data['y']
    p,m,_=A.shape; d=p*m; Ast=np.hstack(A); g=trf_drive(theta,phi)
    previous_mean=np.zeros(d); previous_cov=10.*np.eye(d); Qaug=np.zeros((d,d)); Qaug[:m,:m]=Q
    residuals=np.empty_like(y)
    likelihood=0.
    try:
        for t in range(len(y)):
            if guard and t%25==0:
                guard()
            if t==0:
                mean=previous_mean.copy(); mean[:m]+=g[t]; minus=previous_cov+Qaug
            else:
                mean=np.empty(d); mean[:m]=Ast@previous_mean+g[t]; mean[m:]=previous_mean[:-m]
                top=Ast@previous_cov; minus=np.empty((d,d)); minus[:m,:m]=top@Ast.T+Q
                minus[:m,m:]=top[:,:d-m]; minus[m:,:m]=minus[:m,m:].T; minus[m:,m:]=previous_cov[:d-m,:d-m]
            minus=.5*(minus+minus.T)
            innovation=y[t]-C@mean[:m]; rawS=C@minus[:m,:m]@C.T+R; S,_=_safe_logdet_spd(rawS)
            residuals[t]=innovation
            factor=cho_factor(S,lower=True,check_finite=False); L=minus[:,:m]@C.T
            gain=cho_solve(factor,L.T,check_finite=False).T
            logdet=2*float(np.log(np.diag(factor[0])).sum()); quad=innovation@cho_solve(factor,innovation,check_finite=False)
            previous_mean=mean+gain@innovation
            covariance=minus-gain@L.T-gain@(S-rawS)@gain.T
            previous_cov=.5*(covariance+covariance.T)
            likelihood-=.5*(len(C)*np.log(2*np.pi)+logdet+quad)
    except np.linalg.LinAlgError:
        # Preserve the existing dense fallback instead of new regularization.
        raw=drive_smoother(y,g,A,C,Q,R,'DENSE_HISTORICAL',full=True,guard=guard)
        likelihood=raw['log_likelihood']
        residuals=y-raw['filter']['x_pred'][:,:m]@C.T
    if not np.isfinite(likelihood):
        raise FloatingPointError('Nonfinite observed innovations likelihood')
    return dict(loglik=float(likelihood),likelihood_per_time=float(likelihood/len(y)),whiteness=whiteness(residuals))



def whiteness(residuals):
    e=residuals-residuals.mean(axis=0)
    norm0=np.linalg.norm(e.T@e/len(e))**2
    if norm0<=0:
        raise FloatingPointError("Degenerate innovation covariance")
    return float(sum(np.linalg.norm(e[h:].T@e[:-h]/(len(e)-h))**2 for h in range(1,21))/norm0)

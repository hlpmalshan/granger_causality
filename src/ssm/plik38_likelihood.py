"""Historical innovations likelihood without RTS/buffers; exact moment E-step."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.kalman_varx_p import _safe_logdet_spd
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.bq38_moments import posterior_moments
from src.ssm.trfb38_joint_mstep import joint_statistics
from src.ssm.trfb38_basis import gaussian_basis,trf_features,trf_drive,reconstruct_B


def features(data):
    return trf_features(np.vstack((data['input_prehistory'],data['u'])),gaussian_basis())[-len(data['u']):]


def innovations(data,param,phi=None,guard=None):
    """Same t0, jitter, gain and Joseph-equivalent covariance as38L/38K."""
    phi=features(data) if phi is None else phi
    A,theta,Q=param['A'],param['Theta'],param['Q']; C,R=data['C'],data['R']; y=data['y']
    p,m,_=A.shape; d=p*m; Ast=np.hstack(A); g=trf_drive(theta,phi)
    previous_mean=np.zeros(d); previous_cov=10.*np.eye(d); Qaug=np.zeros((d,d)); Qaug[:m,:m]=Q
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
            factor=cho_factor(S,lower=True,check_finite=False); L=minus[:,:m]@C.T
            gain=cho_solve(factor,L.T,check_finite=False).T
            logdet=2*float(np.log(np.diag(factor[0])).sum()); quad=innovation@cho_solve(factor,innovation,check_finite=False)
            previous_mean=mean+gain@innovation
            covariance=minus-gain@L.T-gain@(S-rawS)@gain.T
            previous_cov=.5*(covariance+covariance.T)
            likelihood-=.5*(len(C)*np.log(2*np.pi)+logdet+quad)
    except np.linalg.LinAlgError:
        # Preserve the existing dense fallback instead of new regularization.
        return float(drive_smoother(y,g,A,C,Q,R,'DENSE_HISTORICAL',guard=guard)['log_likelihood'])
    if not np.isfinite(likelihood):
        raise FloatingPointError('Nonfinite observed innovations likelihood')
    return float(likelihood)


def expectation(data,param,phi=None,guard=None):
    phi=features(data) if phi is None else phi
    raw=drive_smoother(data['y'],trf_drive(param['Theta'],phi),param['A'],data['C'],param['Q'],data['R'],guard=guard)
    moments=posterior_moments(raw,phi,1,len(param['Q'])); n=moments['N_eff']; G,H=joint_statistics(moments)
    return dict(G=G/n,H=H/n,s=np.diag(moments['S_xx'])/n,N=n,observed_loglik=float(raw['log_likelihood']))


def B(param):
    return reconstruct_B(param['Theta'],gaussian_basis())

"""Exact true-parameter KF/RTS with streamed backward covariance storage.

The arithmetic and initialization match the validated 37H smoother. Only
current-state covariance blocks are retained from the backward pass; inference
does not need the production estimator's lag-one covariance or stored gains.
"""
import time
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.kalman_varx_p import _safe_logdet_spd
from src.ssm.ssm_varx_p_simulator import (build_var_companion_matrix,build_varx_companion_input_matrix,
    build_companion_process_covariance,build_companion_observation_matrix,make_exogenous_regressor)


def oracle_smoother(data,monitor,guard=None):
    y,u=np.asarray(data['y'],float),np.asarray(data['u'],float)
    if u.ndim==1:
        u=u[:,None]
    m=len(data['Q'])
    p,nb=len(data['A']),len(data['B'])
    with monitor.stage('COMPANION_BUILD'):
        F=build_var_companion_matrix(data['A'])
        G=build_varx_companion_input_matrix(data['B'],m,p)
        Q_aug=build_companion_process_covariance(data['Q'],p)
        C_aug=build_companion_observation_matrix(data['C'],p)
    T,ny=y.shape
    d=len(F)
    pred,filt=np.zeros((T,d)),np.zeros((T,d))
    pp,pf=np.zeros((T,d,d)),np.zeros((T,d,d))
    filtered_covariance=np.empty((T,m,m))
    smoothed_covariance=np.empty((T,m,m))
    I=np.eye(d)
    previous_mean,previous_cov=np.zeros(d),10.*I
    log_likelihood,failures=0.,0
    started=time.perf_counter()
    with monitor.stage('KALMAN_FILTER'):
        for t in range(T):
            if guard and t%25==0:
                guard()
            phi=make_exogenous_regressor(u,t,nb)
            if t==0:
                mean_pred,cov_pred=previous_mean+G@phi,previous_cov+Q_aug
            else:
                mean_pred,cov_pred=F@previous_mean+G@phi,F@previous_cov@F.T+Q_aug
            cov_pred=(cov_pred+cov_pred.T)/2
            innovation=y[t]-C_aug@mean_pred
            S,logdet=_safe_logdet_spd(C_aug@cov_pred@C_aug.T+data['R'])
            try:
                factor=cho_factor(S,lower=True,check_finite=False)
                gain=cho_solve(factor,C_aug@cov_pred,check_finite=False).T
                quad=innovation@cho_solve(factor,innovation,check_finite=False)
            except np.linalg.LinAlgError:
                failures+=1
                pinv=np.linalg.pinv(S)
                gain,quad=cov_pred@C_aug.T@pinv,innovation@pinv@innovation
            mean_filt=mean_pred+gain@innovation
            residual=I-gain@C_aug
            cov_filt=residual@cov_pred@residual.T+gain@data['R']@gain.T
            cov_filt=(cov_filt+cov_filt.T)/2
            log_likelihood-=.5*(ny*np.log(2*np.pi)+logdet+quad)
            pred[t],pp[t],filt[t],pf[t]=mean_pred,cov_pred,mean_filt,cov_filt
            filtered_covariance[t]=cov_filt[:m,:m]
            previous_mean,previous_cov=mean_filt,cov_filt
    filter_seconds=time.perf_counter()-started
    started=time.perf_counter()
    with monitor.stage('RTS_SMOOTHER'):
        means=filt.copy()
        next_cov=pf[-1].copy()
        smoothed_covariance[-1]=next_cov[:m,:m]
        for t in range(T-2,-1,-1):
            if guard and t%25==0:
                guard()
            try:
                gain=cho_solve(cho_factor(pp[t+1],lower=True,check_finite=False),F@pf[t],check_finite=False).T
            except np.linalg.LinAlgError:
                failures+=1
                gain=pf[t]@F.T@np.linalg.pinv(pp[t+1])
            means[t]=filt[t]+gain@(means[t+1]-pred[t+1])
            cov=pf[t]+gain@(next_cov-pp[t+1])@gain.T
            cov=(cov+cov.T)/2
            smoothed_covariance[t]=cov[:m,:m]
            next_cov=cov
    rts_seconds=time.perf_counter()-started
    return {'filtered_mean':filt[:,:m].copy(),'smoothed_mean':means[:,:m].copy(),
        'filtered_covariance':filtered_covariance,'smoothed_covariance':smoothed_covariance,
        'log_likelihood':float(log_likelihood),'SPD_Cholesky_fallback_count':failures,
        'filter_seconds':filter_seconds,'RTS_seconds':rts_seconds}

"""Exact companion/block filtering and RTS with the historical jitter semantics."""
from contextlib import nullcontext
import time
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.kalman_varx_p import _safe_logdet_spd

SOLVERS=('DENSE_HISTORICAL','BLOCK_FILTER_DENSE_RTS','BLOCK_FILTER_STRUCTURED_RTS')
PROFILE_FIELDS=('mean_prediction_seconds','covariance_prediction_seconds','innovation_covariance_seconds',
    'innovation_solve_seconds','filter_mean_update_seconds','filter_covariance_update_seconds',
    'RTS_cross_construction_seconds','RTS_factorization_seconds','RTS_solve_seconds','RTS_mean_update_seconds',
    'RTS_covariance_update_seconds','lag_covariance_seconds')


def companion(A):
    A=np.asarray(A,dtype=np.float64)
    p,m,_=A.shape
    F=np.zeros((p*m,p*m))
    F[:m]=np.hstack(A)
    if p>1:
        F[m:,:-m]=np.eye((p-1)*m)
    return F


def drive_smoother(y,g,A,C,Q,R,solver='BLOCK_FILTER_STRUCTURED_RTS',full=False,monitor=None,
                   prefix='E_STEP',iteration=0,guard=None):
    """The inference API has no u, q, B, basis, or lag-design dependency.

    DENSE_HISTORICAL is a drive-interface arithmetic bridge. Production dense
    fallback still invokes the unmodified historical compact solver directly.
    Full buffers are retained only for validation; production overwrites Pf.
    """
    if solver not in SOLVERS:
        raise ValueError('Unknown exact solver')
    y,g,A,C,Q,R=[np.ascontiguousarray(a,dtype=np.float64) for a in (y,g,A,C,Q,R)]
    T,ny=y.shape
    p,m,_=A.shape
    d=p*m
    if g.shape!=(T,m) or C.shape!=(ny,m) or Q.shape!=(m,m):
        raise ValueError('Invalid state/observation/drive dimensions')
    F=companion(A) if solver!='BLOCK_FILTER_STRUCTURED_RTS' else None
    Ast=np.hstack(A)
    H=np.zeros((ny,d)); H[:,:m]=C
    Qaug=np.zeros((d,d)); Qaug[:m,:m]=Q
    pred,filt=np.zeros((T,d)),np.zeros((T,d))
    pp,pf=np.empty((T,d,d)),np.empty((T,d,d))
    previous_mean=np.zeros(d); previous_cov=10.*np.eye(d)
    identity=np.eye(d)
    likelihood=0.; failures=0
    profile={k:0. for k in PROFILE_FIELDS}
    top=np.empty((m,d)); Pminus=np.empty((d,d)); cross=np.empty((d,d))
    drive=np.zeros(d)
    start_all=time.perf_counter(); start_filter=start_all
    context=monitor.timer(prefix+'/KALMAN_FILTER',iteration=iteration) if monitor else nullcontext()
    try:
        with context:
            for t in range(T):
                if guard and t%25==0:
                    guard()
                start=time.perf_counter()
                drive[:m]=g[t]
                if t==0:
                    mean=previous_mean+drive
                elif solver=='DENSE_HISTORICAL':
                    mean=F@previous_mean+drive
                else:
                    mean=np.empty(d)
                    mean[:m]=Ast@previous_mean+g[t]
                    mean[m:]=previous_mean[:-m]
                profile['mean_prediction_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                if t==0:
                    Pminus[:]=previous_cov+Qaug
                elif solver=='DENSE_HISTORICAL':
                    Pminus[:]=F@previous_cov@F.T+Qaug
                else:
                    np.matmul(Ast,previous_cov,out=top)
                    Pminus[:m,:m]=top@Ast.T+Q
                    Pminus[:m,m:]=top[:,:d-m]
                    Pminus[m:,:m]=Pminus[:m,m:].T
                    Pminus[m:,m:]=previous_cov[:d-m,:d-m]
                Pminus[:]=.5*(Pminus+Pminus.T)
                profile['covariance_prediction_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                innovation=y[t]-(H@mean if solver=='DENSE_HISTORICAL' else C@mean[:m])
                rawS=H@Pminus@H.T+R if solver=='DENSE_HISTORICAL' else C@Pminus[:m,:m]@C.T+R
                S,legacy_logdet=_safe_logdet_spd(rawS)
                profile['innovation_covariance_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                if solver=='DENSE_HISTORICAL':
                    factor=cho_factor(S,lower=True,check_finite=False)
                    gain=cho_solve(factor,H@Pminus,check_finite=False).T
                    logdet=legacy_logdet
                else:
                    factor=cho_factor(S,lower=True,check_finite=False)
                    L=Pminus[:,:m]@C.T
                    gain=cho_solve(factor,L.T,check_finite=False).T
                    logdet=2*float(np.log(np.diag(factor[0])).sum())
                quad=innovation@cho_solve(factor,innovation,check_finite=False)
                profile['innovation_solve_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                filtered=mean+gain@innovation
                profile['filter_mean_update_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                if solver=='DENSE_HISTORICAL':
                    residual=identity-gain@H
                    covariance=residual@Pminus@residual.T+gain@R@gain.T
                else:
                    # Historical gain uses S with innovation jitter, but its
                    # Joseph update uses unjittered R. This equivalent term
                    # preserves that existing behavior (user approved).
                    covariance=Pminus-gain@L.T-gain@(S-rawS)@gain.T
                covariance=.5*(covariance+covariance.T)
                profile['filter_covariance_update_seconds']+=time.perf_counter()-start
                likelihood-=.5*(ny*np.log(2*np.pi)+logdet+quad)
                pred[t],pp[t],filt[t],pf[t]=mean,Pminus,filtered,covariance
                previous_mean,previous_cov=filtered,covariance
        filter_seconds=time.perf_counter()-start_filter
        means=filt.copy()
        covs=pf.copy() if full else pf
        lag=np.zeros((T,d if full else m,d))
        start_rts=time.perf_counter()
        context=monitor.timer(prefix+'/RTS_SMOOTHER',iteration=iteration) if monitor else nullcontext()
        with context:
            for t in range(T-2,-1,-1):
                if guard and t%25==0:
                    guard()
                start=time.perf_counter()
                if solver=='BLOCK_FILTER_STRUCTURED_RTS':
                    cross[:,:m]=pf[t]@Ast.T
                    cross[:,m:]=pf[t,:,:d-m]
                    rhs=cross.T
                else:
                    rhs=F@pf[t]
                profile['RTS_cross_construction_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                factor=cho_factor(pp[t+1],lower=True,check_finite=False)
                profile['RTS_factorization_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                gain=cho_solve(factor,rhs,check_finite=False).T
                profile['RTS_solve_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                product=covs[t+1]@gain.T
                lag[t+1]=product if full else product[:m]
                profile['lag_covariance_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                means[t]=filt[t]+gain@(means[t+1]-pred[t+1])
                profile['RTS_mean_update_seconds']+=time.perf_counter()-start
                start=time.perf_counter()
                covs[t]=pf[t]+gain@(covs[t+1]-pp[t+1])@gain.T
                covs[t]=.5*(covs[t]+covs[t].T)
                profile['RTS_covariance_update_seconds']+=time.perf_counter()-start
        rts_seconds=time.perf_counter()-start_rts
    except np.linalg.LinAlgError as error:
        if solver=='DENSE_HISTORICAL':
            # Use the historical pseudoinverse/regularization branches without
            # adding any new jitter or approximate smoother behavior.
            from src.ssm.gp_moment_meg import timed_smoother
            selector=np.zeros((d,m)); selector[:m]=np.eye(m)
            raw=timed_smoother(y,g,F,selector,Qaug,R,H,1)
            if not full:
                raw['smoother']['P_lag_one']=raw['smoother']['P_lag_one'][:,:m]
        else:
            raw=drive_smoother(y,g,A,C,Q,R,'DENSE_HISTORICAL',full,monitor,prefix,iteration,guard)
        raw['runtime_fallback']=True
        raw['fallback_reason']=repr(error)
        return raw
    filtering=dict(x_filt=filt,log_likelihood=float(likelihood))
    if full:
        filtering.update(x_pred=pred,P_pred=pp,P_filt=pf)
    profile.update(total_filter_seconds=filter_seconds,total_RTS_seconds=rts_seconds,
        total_E_step_seconds=time.perf_counter()-start_all)
    return dict(filter=filtering,smoother=dict(x_smooth=means,P_smooth=covs,P_lag_one=lag),
        log_likelihood=float(likelihood),SPD_Cholesky_fallback_count=failures,
        timing=dict(filter_seconds=filter_seconds,RTS_seconds=rts_seconds),profile=profile,runtime_fallback=False)

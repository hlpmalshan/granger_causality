"""Independent GLS/errors-in-variables/HOYW VARX: no latent inference loop."""
import time
import numpy as np
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from src.ssm.trfb38_basis import gaussian_basis,trf_features,reconstruct_B

ORACLE='TRUE_X_ORACLE_VARX'
NAIVE='PROXY_NAIVE_VARX'
NC='NC_VARX'
HOYW='HOYW_IV_VARX'
METHODS=(ORACLE,NAIVE,NC,HOYW)


def sym(value):
    return .5*(value+value.T)


def gls_projection(y,C,R):
    """Known C/R only. The R=0 branch is solely for controlled qualification."""
    started=time.perf_counter(); y,C,R=[np.asarray(a,dtype=np.float64) for a in (y,C,R)]
    ny,m=C.shape
    if y.ndim!=2 or y.shape[1]!=ny or R.shape!=(ny,ny) or not all(np.isfinite(a).all() for a in (y,C,R)):
        raise ValueError('Invalid finite GLS observation arrays')
    if not np.allclose(R,R.T,rtol=0,atol=1e-12):
        raise ValueError('Observation covariance is not symmetric')
    U,s,Vh=np.linalg.svd(C,full_matrices=False)
    rank=int(np.sum(s>max(C.shape)*np.finfo(float).eps*s[0]))
    if rank!=m:
        raise ValueError('38I requires full column rank C; no source truncation')
    if np.count_nonzero(R)==0:
        W=(Vh.T/s)@U.T; V=np.zeros((m,m)); information_covariance=V.copy()
        condition=float((s[0]/s[-1])**2); solver='ZERO_NOISE_CONTROL_SVD_LEFT_INVERSE'
    else:
        rf=cho_factor(R,lower=True); RinvC=cho_solve(rf,C)
        information=sym(C.T@RinvC); condition=float(np.linalg.cond(information))
        try:
            gf=cho_factor(information,lower=True)
            W=cho_solve(gf,RinvC.T); information_covariance=cho_solve(gf,np.eye(m)); solver='CHOLESKY_SOLVES'
        except np.linalg.LinAlgError:
            L=np.tril(rf[0]); whitened=solve_triangular(L,C,lower=True)
            q,tri=np.linalg.qr(whitened,mode='reduced')
            W=solve_triangular(tri,q.T@solve_triangular(L,np.eye(ny),lower=True))
            invtri=solve_triangular(tri,np.eye(m)); information_covariance=invtri@invtri.T; solver='WHITENED_QR_FALLBACK'
        V=sym(W@R@W.T)
    z=y@W.T; eigen=np.linalg.eigvalsh(V)
    diagnostics=dict(rank_C=rank,cond_CtRinvC=condition,WC_identity_error=float(np.linalg.norm(W@C-np.eye(m))),
        V_identity_relative_error=float(np.linalg.norm(V-information_covariance)/max(np.linalg.norm(V),1e-30)),
        V_trace=float(np.trace(V)),V_min_eig=float(eigen[0]),V_max_eig=float(eigen[-1]),
        V_condition_number=float(eigen[-1]/eigen[0]) if eigen[0]>0 else np.nan,
        projection_solver=solver,projection_runtime=time.perf_counter()-started,
        parameter_feedback_independent=True)
    return dict(z=z,W=W,V=V,V_information=sym(information_covariance),row=diagnostics)


def features(u,input_prehistory):
    u=np.asarray(u,dtype=np.float64)
    if u.ndim==1:
        u=u[:,None]
    history=np.asarray(input_prehistory,dtype=np.float64)
    if history.shape!=(20,u.shape[1]):
        raise ValueError('38I requires the exact saved 20-sample observed input prehistory')
    return trf_features(np.vstack((history,u)),gaussian_basis())[-len(u):]


def design(series,phi,p,first_t,instruments=False):
    series,phi=[np.asarray(a,dtype=np.float64) for a in (series,phi)]
    if series.ndim!=2 or phi.ndim!=2 or len(series)!=len(phi) or first_t<(2*p if instruments else p) or first_t>=len(series):
        raise ValueError('Observed lag history is unavailable; never pad latent/proxy lags')
    indices=np.arange(first_t,len(series))
    regressors=np.hstack([series[indices-k] for k in range(1,p+1)]+[phi[indices]])
    result=dict(response=series[indices],regressors=regressors,time_indices=indices,
        N_eff=len(indices),first_valid_t=int(indices[0]),last_valid_t=int(indices[-1]))
    if instruments:
        result['instruments']=np.hstack([series[indices-k] for k in range(p+1,2*p+1)]+[phi[indices]])
    return result


def noise_gram(V,p,n_features):
    V=np.asarray(V); d=p*len(V)+n_features; D=np.zeros((d,d))
    D[:p*len(V),:p*len(V)]=np.kron(np.eye(p),V)
    return D


def symmetric_solve(Srr,Szr,correction):
    """The specified eigenvalue-floor rule, independent of recovery outcomes."""
    started=time.perf_counter(); gram=sym(Srr-correction)
    eigen,U=np.linalg.eigh(gram); floor=max(1e-10,float(eigen[-1])/1e8)
    used=bool(eigen[0]<floor); repaired=np.maximum(eigen,floor) if used else eigen
    stable=sym((U*repaired)@U.T) if used else gram
    repair=float(np.linalg.norm(stable-gram)/max(np.linalg.norm(gram),np.finfo(float).tiny))
    repair_seconds=time.perf_counter()-started; started=time.perf_counter()
    theta=cho_solve(cho_factor(stable,lower=True),Szr.T).T
    nfloor=int(np.sum(eigen<floor))
    row=dict(raw_min_eigenvalue=float(eigen[0]),raw_max_eigenvalue=float(eigen[-1]),
        raw_condition_number=float(np.linalg.cond(gram)),negative_eigenvalue_count=int((eigen<0).sum()),
        negative_eigenvalue_mass=float(-eigen[eigen<0].sum()),measurement_correction_trace=float(np.trace(correction)),
        raw_gram_trace=float(np.trace(Srr)),correction_trace_fraction=float(np.trace(correction)/np.trace(Srr)),
        stabilization_used=used,n_floored_eigenvalues=nfloor,floor_value=floor,
        post_condition_number=float(repaired[-1]/repaired[0]),relative_frobenius_repair=repair,
        CORRECTED_GRAM_GEOMETRY_WEAK=bool(nfloor/len(eigen)>.10 or repair>.05),
        gram_repair_runtime=repair_seconds,solve_runtime=time.perf_counter()-started,solve_effective_rank=len(eigen))
    return dict(theta=theta,row=row,raw_gram=gram,stabilized_gram=stable,raw_eigenvalues=eigen)


def fit_moments(series,phi,V,p,first_t,method,svd_rtol=1e-10):
    """Fit one registered estimator; TRUE_X receives x explicitly, others only z."""
    if method not in METHODS:
        raise ValueError('Unregistered independent moment method')
    started=time.perf_counter(); build=time.perf_counter(); m=np.asarray(series).shape[1]
    rows=design(series,phi,p,first_t,instruments=method==HOYW); X,Z=rows['regressors'],rows['response']; n=rows['N_eff']
    Srr=sym(X.T@X/n); Szr=Z.T@X/n
    correction=noise_gram(V,p,phi.shape[1]) if method==NC else np.zeros_like(Srr)
    moments_seconds=time.perf_counter()-build
    if method==HOYW:
        H=rows['instruments']; Srh=X.T@H/n; Szh=Z.T@H/n
        clock=time.perf_counter(); U,s,Vh=np.linalg.svd(Srh,full_matrices=False)
        keep=(s>0)&(s>=svd_rtol*s[0]) if len(s) and s[0]>0 else np.zeros_like(s,dtype=bool)
        theta=((Szh@Vh[keep].T)/s[keep])@U[:,keep].T if keep.any() else np.full_like(Szh,np.nan)
        result=dict(theta=theta,raw_gram=Srh,stabilized_gram=None,raw_eigenvalues=None,
            row=dict(solve_effective_rank=int(keep.sum()),raw_condition_number=float(s[0]/s[-1]) if s[-1]>0 else np.inf,
                gram_repair_runtime=0.,solve_runtime=time.perf_counter()-clock,SVD_relative_cutoff=svd_rtol,
                discarded_singular_values=s[~keep].tolist(),singular_values=s.tolist(),CORRECTED_GRAM_GEOMETRY_WEAK=False))
        result.update(S_zh=Szh,S_rh=Srh)
    else:
        result=symmetric_solve(Srr,Szr,correction)
    theta=result['theta']; A=np.asarray([theta[:,k*m:(k+1)*m] for k in range(p)])
    theta_B=theta[:,p*m:]; theta_trf=theta_B.reshape(m,-1,4)
    result.update(A=A,Theta=theta_trf,Theta_B=theta_B,B=reconstruct_B(theta_trf,gaussian_basis()),S_zr=Szr,S_rr=Srr,D_V=correction)
    result['row'].update(method=method,N_eff=n,first_valid_t=rows['first_valid_t'],last_valid_t=rows['last_valid_t'],
        regressor_dimension=X.shape[1],moment_build_runtime=moments_seconds,core_fit_runtime=time.perf_counter()-started,
        coefficients_finite=bool(np.isfinite(theta).all()),mean_convention='uncentered moments; no intercept',A_projection_used=False)
    return result


def corrected_Q(z,phi,V,A,theta_B,p,first_t,floor=1e-8):
    """Literal Q_FIX010 diagonal mapping after measurement correction, no PSD repair.

    A finite-sample corrected residual can be indefinite/negative. The historical
    shrinkage API rejects those diagnostics before flooring, so apply its exact
    fixed .10 mapping here and retain every raw entry instead of hiding negatives.
    """
    rows=design(z,phi,p,first_t); theta=np.hstack([*A,theta_B])
    residual=rows['response']-rows['regressors']@theta.T
    S_e=sym(residual.T@residual/rows['N_eff'])
    measurement=V+sum(a@V@a.T for a in A)
    corrected=sym(S_e-measurement); q=np.diag(corrected); mu=float(q.mean())
    before=.9*q+.1*mu; after=np.maximum(before,floor)
    return dict(Q=np.diag(after),S_e=S_e,S_w_corrected=corrected,measurement_residual_correction=measurement,
        row=dict(Q_corrected_raw_min_diag=float(q.min()),Q_corrected_negative_diag_count=int((q<0).sum()),
            Q_fix010_floor_count=int((before<floor).sum()),Q_floor_count=int((before<floor).sum()),
            Q_raw_trace=float(q.sum()),Q_fix010_trace_before_floor=float(before.sum()),Q_floor_trace_increment=float((after-before).sum()),
            Q_policy='direct projected-residual correction; Q_FIX010; no EM or A posterior uncertainty'))

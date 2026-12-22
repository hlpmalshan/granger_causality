"""Native conditional A covariance diagnostics; no calibration or inference layer."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2
from src.stats.edge_uq_reporting import covariance_groups

LABEL='NATIVE_POSTERIOR_DIAGNOSTIC_ONLY'


def coverage(A, row_covariances, data,retained=None):
    A=np.asarray(A); truth=np.asarray(data['A']); p,m,_=A.shape
    groups=covariance_groups(row_covariances,p,m)
    variance=np.diagonal(groups,axis1=2,axis2=3).transpose(2,0,1)
    usable=np.isfinite(variance)&(variance>0)&np.isfinite(A)
    retained=np.ones((m,m),bool) if retained is None else np.asarray(retained,bool)
    deterministic=np.broadcast_to(~retained,A.shape)
    if np.any(A[deterministic]!=0) or np.any(variance[deterministic]!=0):
        raise AssertionError('Hard-excluded native coefficients must have zero mean and variance')
    se=np.sqrt(np.where(usable,variance,np.nan)); z=(A-truth)/se
    off=np.broadcast_to(~np.eye(m,dtype=bool),A.shape)
    active=off&np.broadcast_to(data['mask'],A.shape)
    masks=dict(all=np.ones_like(off),active=active&(truth!=0),zero=off&(truth==0),
               self=~off,cross=off,active_edge_all_lags=active)
    rows=[]; result={}
    for label,mask in masks.items():
        zz=z[mask]; valid=np.isfinite(zz); widths=3.92*np.where(deterministic,0.,se)[mask]
        pointmass=(deterministic&(truth==0))[mask]
        count=int(mask.sum())
        row=dict(coefficient_type=label,n_coefficients=count,covariance_usable_count=int(valid.sum()),
            coverage_95=float(np.mean((valid&(abs(zz)<=1.96))|pointmass)) if count else np.nan,
            deterministic_excluded_count=int(deterministic[mask].sum()),
            z_error_mean=float(np.mean(zz[valid])) if valid.any() else np.nan,
            z_error_SD=float(np.std(zz[valid],ddof=1)) if valid.sum()>1 else np.nan,
            interval_width_mean=float(np.nanmean(widths)) if np.isfinite(widths).any() else np.nan,
            interval_width_median=float(np.nanmedian(widths)) if np.isfinite(widths).any() else np.nan,
            diagnostic_label=LABEL)
        rows.append(row)
        result.update({f'A_coverage_95_{label}':row['coverage_95'],f'z_error_SD_{label}':row['z_error_SD'],
            f'z_error_mean_{label}':row['z_error_mean'],f'A_interval_width_{label}_mean':row['interval_width_mean'],
            f'A_interval_width_{label}_median':row['interval_width_median']})
    edges=[]
    for i in range(m):
        for j in range(m):
            cov=(groups[i,j]+groups[i,j].T)*.5; error=A[:,i,j]-truth[:,i,j]
            finite=bool(np.isfinite(cov).all() and np.isfinite(error).all())
            eigen=np.linalg.eigvalsh(cov) if finite else np.full(p,np.nan)
            tolerance=p*np.finfo(float).eps*max(abs(eigen).max(),np.finfo(float).tiny) if finite else np.nan
            rank=int(np.sum(eigen>tolerance)) if finite else 0
            branch='CHOLESKY'; ridge=0.; d2=np.nan
            if not retained[i,j]:
                branch='DEGENERATE_HARD_SUPPORT_POINT_MASS'; d2=0. if np.all(error==0) else np.inf
            elif finite and eigen[0]>=-tolerance:
                if rank<p:
                    ridge=1e-10*max(float(np.trace(cov))/p,np.finfo(float).tiny)
                    branch='TRACE_MACHINE_RIDGE_RANK_DEFICIENT'
                try:
                    d2=float(error@cho_solve(cho_factor(cov+ridge*np.eye(p),lower=True),error))
                except np.linalg.LinAlgError:
                    if ridge==0:
                        ridge=1e-10*max(float(np.trace(cov))/p,np.finfo(float).tiny)
                        branch='TRACE_MACHINE_RIDGE_CHOLESKY_FAILURE'
                        try:
                            d2=float(error@cho_solve(cho_factor(cov+ridge*np.eye(p),lower=True),error))
                        except np.linalg.LinAlgError:
                            branch='UNUSABLE'
                    else:
                        branch='UNUSABLE'
            else:
                branch='UNUSABLE'
            edges.append(dict(target=i,source=j,true_active=bool(data['mask'][i,j] and i!=j),
                self_group=i==j,D2=d2,coverage_95=bool(np.isfinite(d2) and d2<=chi2.ppf(.95,p)),
                effective_rank=rank,minimum_eigenvalue=float(eigen[0]),
                condition_number=float(eigen[-1]/eigen[0]) if finite and eigen[0]>0 else np.inf,
                solve_branch=branch,machine_ridge=ridge,diagnostic_label=LABEL))
    for label in ('all','active','zero','self','cross'):
        chosen=[r for r in edges if label=='all' or label=='active' and r['true_active'] or
            label=='zero' and not r['self_group'] and not r['true_active'] or
            label=='self' and r['self_group'] or label=='cross' and not r['self_group']]
        d=np.array([r['D2'] for r in chosen]); valid=~np.isnan(d)
        result.update({f'A_group_coverage_95_{label}':float(np.mean([r['coverage_95'] for r in chosen])) if chosen else np.nan,
            f'A_group_mahalanobis_mean_{label}':float(np.mean(d[valid])) if valid.any() else np.nan,
            f'A_group_mahalanobis_median_{label}':float(np.median(d[valid])) if valid.any() else np.nan})
    result['native_covariance_finite']=bool(np.isfinite(row_covariances).all() and (usable|deterministic).all())
    result['native_covariance_full_rank']=all(r['effective_rank']==p for r in edges)
    return result,rows,edges

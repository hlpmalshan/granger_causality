"""Unmodified empirical state-error bridges and unbounded gap arithmetic."""
import numpy as np
from src.stats.edge_uq_reporting import correlation


def interpolate_states(truth,mean,alpha):
    if not 0 <= alpha <= 1:
        raise ValueError('Primary state bridge cannot extrapolate')
    if alpha == 0:
        return np.array(truth,copy=True)
    if alpha == 1:
        return np.array(mean,copy=True)
    return (1-alpha)*np.asarray(truth)+alpha*np.asarray(mean)


def state_error(estimate,truth):
    error=np.asarray(estimate)-truth
    denominator=float(np.sum((truth-np.mean(truth,axis=0))**2))
    return dict(state_error_MSE=float(np.mean(error**2)),state_error_RMSE=float(np.sqrt(np.mean(error**2))),
        state_error_NRMSE=float(np.sqrt(np.sum(error**2)/denominator)),
        state_corr=correlation(estimate,truth),state_source_corr_median=float(np.median([
            correlation(estimate[:,i],truth[:,i]) for i in range(truth.shape[1])])),
        error_frobenius=float(np.linalg.norm(error)))


def ratio(numerator,denominator,scale=1.,epsilon_factor=64.):
    tolerance=epsilon_factor*np.finfo(float).eps*max(1.,abs(scale))
    return float(numerator/denominator) if abs(denominator)>tolerance else float('nan')


def gap_fraction(value,oracle,full,higher=False):
    numerator=oracle-value if higher else value-oracle
    denominator=oracle-full if higher else full-oracle
    return ratio(numerator,denominator,max(abs(oracle),abs(full)))


def matched_error_points(first,second,fields):
    a=sorted(first,key=lambda r:r['state_error_MSE']); b=sorted(second,key=lambda r:r['state_error_MSE'])
    low=max(a[0]['state_error_MSE'],b[0]['state_error_MSE'])
    high=min(a[-1]['state_error_MSE'],b[-1]['state_error_MSE'])
    targets=sorted({r['state_error_MSE'] for r in a+b if low<=r['state_error_MSE']<=high})
    rows=[]
    for target in targets:
        row=dict(state_error_MSE=target,interpolation_inside_both_ranges=True)
        for field in fields:
            av=float(np.interp(target,[r['state_error_MSE'] for r in a],[r[field] for r in a]))
            bv=float(np.interp(target,[r['state_error_MSE'] for r in b],[r[field] for r in b]))
            row.update({field+'_first':av,field+'_second':bv,'delta_'+field:bv-av})
        rows.append(row)
    return rows

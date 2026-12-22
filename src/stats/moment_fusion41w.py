"""Joint residualized VARX scatter, causal pooling, and paired score reliability."""
import numpy as np

from src.stats.nuisance_amplitude41s import residualize, lag_overlap


def lag_response(series, p=5):
    return np.column_stack([*(series[p-lag:len(series)-lag] for lag in range(1,p+1)), series[p:]])


def projected_noise(F, V, p=5):
    bands = lag_overlap(F,p)
    ordered=np.column_stack((bands[:,1:],bands[:,0]))
    return np.kron(np.vstack((ordered, np.r_[bands[:,0], len(F)-np.sum(F*F)])),V)


def observed_scatter(z, F, V):
    residual = residualize(F,lag_response(z))
    scatter = residual.T @ residual
    return scatter-projected_noise(F,V), scatter, residual


def psd_cap(post, observed, tolerance):
    low,high = 0.,1.
    if np.linalg.eigvalsh(observed)[0] >= -tolerance:
        return high
    for _ in range(24):
        mid = (low+high)/2
        if np.linalg.eigvalsh((1-mid)*post+mid*observed)[0] >= -tolerance:
            low=mid
        else:
            high=mid
    return low


def fused(post, observed, alpha, kind, cap=1.):
    requested = (1-alpha)*post+alpha*observed
    used = alpha
    if kind=='FUSE-PSD-CAP':
        used=min(cap,alpha)
    if kind=='FUSE-SHRINK':
        # Equal Frobenius weight for the requested mixture and the posterior.
        used=alpha/2
    result = (1-used)*post+used*observed
    if kind in ('FUSE-JOINT-PSD','FUSE-SHRINK'):
        values,vectors=np.linalg.eigh(result)
        if values[0]<0:
            result=(vectors*np.maximum(values,0))@vectors.T
    return (result+result.T)/2,used,np.linalg.norm(result-requested)/max(np.linalg.norm(requested),1e-30)


def memory(history, current, count, rate, change=None):
    """Pool per-transition scatters. Discount applies once per chronological block."""
    total=np.zeros_like(current)
    mass=squares=0.
    past=len(history)
    for index,(scat,n) in enumerate([*history,(current,count)]):
        weight=rate**(past-index)
        if change is not None:
            weight*=np.prod(change[index:])
        total+=weight*scat
        mass+=weight*n
        squares+=weight**2*n
    return count*total/mass,mass**2/squares


def score_columns(residual, a, directions):
    width=a.shape[1]
    Z,X=residual[:,:width],residual[:,width:]
    E=X-Z@a.T
    return np.column_stack([(Z@axis)*E[:,target,None] for target,axis in directions])


def reliability(post_residual, obs_residual, a, directions, post_score, obs_score, change, strength):
    """Estimate paired block fluctuations in common, fixed projected coordinates."""
    P=score_columns(post_residual,a,directions)
    O=score_columns(obs_residual,a,directions)
    blocks=np.array_split(np.arange(len(P)),10)
    p=np.array([P[ix].mean(axis=0) for ix in blocks])
    o=np.array([O[ix].mean(axis=0) for ix in blocks])
    pc,oc=p-p.mean(axis=0),o-o.mean(axis=0)
    vp,vo,cov=np.mean(pc*pc,axis=0),np.mean(oc*oc,axis=0),np.mean(pc*oc,axis=0)
    difference=vp+vo-2*cov
    def weight(w):
        return float(np.clip(np.sum(w*(vp-cov))/max(np.sum(w*difference),1e-30),0,1))
    base=weight(np.ones_like(vp))
    cosine=float(post_score@obs_score/max(np.linalg.norm(post_score)*np.linalg.norm(obs_score),1e-30))
    norm_ratio=float(np.linalg.norm(obs_score)/max(np.linalg.norm(post_score),1e-30))
    agreement=max(cosine,0)*min(norm_ratio,1/max(norm_ratio,1e-30))
    weights={'FUSE-FIXED':.20,'FUSE-VARIANCE-WEIGHTED':base,
             'FUSE-AGREEMENT-WEIGHTED':base*agreement,
             'FUSE-TEMPORAL-RELIABILITY':base*(.5+.5*change),
             'FUSE-PROJECTED-RELIABILITY':weight(strength)*np.sqrt(agreement)}
    return weights,dict(paired_covariance=float(cov.mean()),posterior_variance=float(vp.mean()),
                        observation_variance=float(vo.mean()),score_cosine=cosine,score_norm_ratio=norm_ratio)

"""Fixed posterior group screening and restricted VARX refits."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata

from src.stats import sparse41_geometry as geometry
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius

TOL = 1e-10
RIDGE = 1e-6


def columns(p, m):
    return np.arange(p*m).reshape(p, m).T


def submatrix(a, ids):
    return a[np.ix_(ids, ids)]


def scale(g):
    return max(float(np.diag(g).mean()), np.finfo(float).tiny)


def screening(g, h, fixed, groups, nuisance):
    ids = groups.ravel()
    matrix, cross = geometry.fwl(g, h-g@fixed, ids, nuisance, TOL)
    return matrix, cross


def score(g, residual, groups):
    within = [geometry.eig(submatrix(g, ids), TOL) for ids in groups]
    values = geometry.score_blocks(residual, groups, within, TOL*scale(g))[:,0]
    return values


def pursuit(g, h, p, maximum, norm_score=False):
    groups = np.arange(len(h)).reshape(-1,p)
    ridge = RIDGE*scale(g)
    regularized = g + ridge*np.eye(len(g))
    selected, path = [], []
    base = np.array([submatrix(g, group) for group in groups])
    for step in range(maximum):
        active = groups[selected].ravel()
        candidate = np.setdiff1d(np.arange(len(groups)),selected)
        idx = groups[candidate]
        conditional = base[candidate].copy()
        residual = h[idx].copy()
        if len(active):
            factor = cho_factor(submatrix(regularized,active))
            coupling = g[np.ix_(idx.ravel(),active)]
            fit = cho_solve(factor,h[active])
            residual -= (coupling@fit).reshape(-1,p)
            solved = cho_solve(factor,coupling.T).T
            conditional -= coupling.reshape(-1,p,len(active)) @ solved.reshape(-1,p,len(active)).transpose(0,2,1)
        adjusted = conditional + ridge*np.eye(p)
        spectrum = np.linalg.eigvalsh(conditional)
        admissible = np.trace(base[candidate],axis1=1,axis2=2)>p*TOL*scale(g)
        if not admissible.any():
            break
        if norm_score:
            values = np.linalg.norm(residual,axis=1)
        else:
            solved = np.linalg.solve(adjusted,residual[...,None])[...,0]
            values = np.sqrt(np.maximum(np.sum(residual*solved,axis=1),0))
        values[~admissible] = -np.inf
        best = int(np.argmax(values))
        selected.append(int(candidate[best]))
        active = groups[selected].ravel()
        gain = .5*h[active]@np.linalg.solve(submatrix(regularized,active),h[active])
        path.append(dict(step=step+1, group=selected[-1], score=values[best],
            conditional_min=spectrum[best,0], effective_rank=int((spectrum[best]>ridge).sum()),
            excluded=int((~admissible).sum()), ridge=ridge, screening_objective_reduction=gain))
    return selected,path


def refit(g, h, ids, ridge_fraction):
    if not len(ids):
        return np.empty(0),dict(rank=0, ridge=0., condition=None, minimum=None, coefficient_norm=0.)
    restricted = submatrix(g,ids)
    s,v,keep = geometry.eig(restricted,TOL)
    ridge = ridge_fraction*scale(g)
    if ridge:
        beta = v @ ((v.T@h[ids])/(np.maximum(s,0)+ridge))
    else:
        beta = v[:,keep] @ ((v[:,keep].T@h[ids])/s[keep])
    return beta,dict(rank=int(keep.sum()),ridge=ridge,
        condition=float(s[-1]/s[0]) if keep.all() else np.inf,minimum=s[0],
        coefficient_norm=np.linalg.norm(beta),rank_deficient=bool(not keep.all()))


def stable(a):
    """Backtrack only cross dynamics toward the zero-cross model."""
    radius = var_companion_spectral_radius(a)
    if radius < .995:
        return a,radius,radius,1.
    self_only = a*np.eye(a.shape[1])
    delta = a-self_only
    for factor in (2.**-np.arange(1,17)):
        trial = self_only+factor*delta
        after = var_companion_spectral_radius(trial)
        if after < .995:
            return trial,radius,after,float(factor)
    return None,radius,None,0.


def ranking(labels, values):
    order = np.argsort(-values,kind='stable')
    ordered = labels[order]
    # Historical AP uses stable target/source ordering on ties. AUROC averages ties.
    n = labels.sum()
    ap = np.sum(np.cumsum(ordered)*ordered/np.arange(1,len(labels)+1))/max(n,1)
    auc = (rankdata(values)[labels].sum()-n*(n+1)/2)/(n*(len(labels)-n)) if 0<n<len(labels) else np.nan
    return float(ap),float(auc)


def validate():
    rng = np.random.default_rng(4102)
    x = np.linalg.qr(rng.normal(size=(30,9)))[0]
    g = x.T@x
    beta = np.array([0,0,0,1,2,3,0,0,0.])
    h = x.T@(x@beta)
    chosen,path = pursuit(g,h,3,2)
    assert chosen[0]==1
    np.testing.assert_allclose(refit(g,h,np.arange(3,6),0)[0],beta[3:6],atol=1e-12)
    np.testing.assert_allclose(path[0]['score']**2/2,path[0]['screening_objective_reduction'])
    for s in range(2):
        best = []
        for candidate in set(range(3))-set(chosen[:s]):
            ids = np.concatenate([np.arange(3*j,3*j+3) for j in chosen[:s]+[candidate]])
            b = np.linalg.solve(submatrix(g+RIDGE*scale(g)*np.eye(9),ids),h[ids])
            best.append(h[ids]@b/2)
        np.testing.assert_allclose(max(best),path[s]['screening_objective_reduction'])
    residualized = x[:,:6]-x[:,6:]@np.linalg.lstsq(x[:,6:],x[:,:6],rcond=None)[0]
    np.testing.assert_allclose(geometry.fwl(g,h,np.arange(6),np.arange(6,9),TOL)[0],
                               residualized.T@residualized,atol=1e-12)
    assert columns(3,4)[2].tolist()==[2,6,10]
    correlated = np.array([[1.,0,1.],[0,1,1.],[0,0,.1]])
    wrong,_ = pursuit(correlated.T@correlated,correlated.T@np.array([1.,1,0]),1,2)
    assert wrong[0]==2
    a = np.array([[[.3,2.],[2.,.4]]])
    safe,_,after,_ = stable(a)
    assert after<.995
    np.testing.assert_array_equal(np.diagonal(safe,axis1=1,axis2=2),np.diagonal(a,axis1=1,axis2=2))
    return ['lag indexing','noiseless and correlated pursuit','brute-force objective gain',
            'restricted least squares','explicit FWL','fixed-self stability']

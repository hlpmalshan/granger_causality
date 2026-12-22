"""Restricted fits and curvature diagnostics for 41C."""
import numpy as np

from src.stats import greedy41 as greedy, sparse41_geometry as geometry

ALPHAS = (.01,.1,.3,1.,3.,10.)
ETAS = (.1,.25,.5,.75)
MATCH = (.1,1.,10.)


def restricted(g,h,ids,anchor,weight,truth):
    """One eigendecomposition for the entire statistical regularization path."""
    matrix = greedy.submatrix(g,ids)
    values,vectors,keep = geometry.eig(matrix,greedy.TOL)
    d = np.maximum(values,0)*weight
    a = vectors.T@anchor
    rhs = (vectors.T@h[ids])*weight
    minimum_norm = np.zeros_like(a)
    minimum_norm[keep] = rhs[keep]/d[keep]
    delta = minimum_norm-a
    identifiable = np.where(keep,delta,0.)
    rhs = np.where(keep,rhs,0.)
    error = a-vectors.T@truth
    return d,vectors,keep,minimum_norm,delta,identifiable,rhs,error


def path(g,h,anchor,truth,mask,q,n,methods):
    p,m,_ = anchor.shape
    cross = ~np.eye(m,dtype=bool)
    group = greedy.columns(p,m)
    original = np.hstack(anchor)
    start = original*np.tile(mask|~cross,(1,p))
    estimates = {method:start.copy() for method in methods}
    penalties = dict.fromkeys(methods,0.)
    identifiable_update = np.zeros_like(start)
    projected_anchor_updates = {alpha:np.zeros_like(start) for alpha in MATCH}
    rows = []
    for target in range(m):
        ids = group[mask[target]].ravel()
        if not len(ids):
            continue
        d,v,keep,ls,delta,identifiable,rhs,error = restricted(g,h[target],ids,
            start[target,ids],n/q[target],np.hstack(truth)[target,ids])
        base = start[target,ids]
        identifiable_update[target,ids] = v@identifiable
        for method,value in methods:
            ridge = 0.
            if method=='FULL-REFIT':
                new = v@ls
            elif method=='DAMPED-REFIT':
                new = base+value*(v@delta)
            elif method in ('RIDGE-REFIT','ANCHORED-REFIT','DENSE-ANCHORED'):
                ridge = value*max(d.mean(),np.finfo(float).tiny)
                if method=='RIDGE-REFIT':
                    new = v@(rhs/(d+ridge))
                    penalties[(method,value)] += .5*ridge*(new@new)
                else:
                    attenuation = np.where(keep,d/(d+ridge),0.)
                    update = v@(attenuation*identifiable)
                    new = base+update
                    penalties[(method,value)] += .5*ridge*(update@update)
                    if method=='ANCHORED-REFIT' and value in MATCH:
                        projected_anchor_updates[value][target,ids] = update
                    for band,indices in enumerate(np.array_split(np.flatnonzero(keep),3)):
                        if len(indices):
                            rows.append(dict(target=target,method=method,alpha=value,band=band,
                                lambda_actual=ridge,rank=int(keep.sum()),nullity=int((~keep).sum()),
                                min_eigenvalue=d.min(),max_eigenvalue=d.max(),curvature_mean=d[indices].mean(),
                                condition=d[-1]/d[0] if keep.all() else np.inf,
                                unrestricted_energy=(identifiable[indices]**2).sum(),
                                anchored_energy=((identifiable*attenuation)[indices]**2).sum(),
                                attenuation=attenuation[indices].mean(),anchor_error_energy=(error[indices]**2).sum(),
                                final_error_energy=((error+attenuation*identifiable)[indices]**2).sum()))
            else:
                new = base
            estimates[(method,value)][target,ids] = new
            if method in ('FULL-REFIT','RIDGE-REFIT'):
                rows.append(dict(target=target,method=method,alpha=value,lambda_actual=ridge,
                    rank=int(keep.sum()),nullity=int((~keep).sum()),min_eigenvalue=d.min(),max_eigenvalue=d.max(),
                    condition=d[-1]/d[0] if keep.all() else np.inf,update_norm=np.linalg.norm(new-base)))
    ls_norm = np.linalg.norm(identifiable_update)
    etas = {}
    for alpha,update in projected_anchor_updates.items():
        if ('ANCHORED-REFIT',alpha) in methods:
            eta = np.linalg.norm(update)/ls_norm if ls_norm else 0.
            etas[alpha] = eta
            estimates[('MATCHED-DAMPED',alpha)] = start+eta*identifiable_update
            np.testing.assert_allclose(np.linalg.norm(eta*identifiable_update),np.linalg.norm(update),atol=1e-11)
    def unpack(packed):
        return packed.reshape(m,p,m).transpose(1,0,2).copy()
    return {key:unpack(value) for key,value in estimates.items()},unpack(start),etas,penalties,rows


def nuisance_fit(g,h,a,theta,true_a,true_theta,mask,q,n,treatment,alpha):
    p,m,_ = a.shape
    groups = greedy.columns(p,m)
    z = p*m
    matrix = np.column_stack([np.hstack(a),theta]).copy()
    truth = np.column_stack([np.hstack(true_a),true_theta])
    exog = np.arange(z,len(g))
    diagnostics = []
    for i in range(m):
        cross = groups[mask[i]].ravel()
        nuisance = np.r_[groups[i],exog]
        fixed = matrix[i,nuisance].copy()
        if treatment=='FIXED-TRUE-NUISANCE':
            matrix[i,nuisance] = truth[i,nuisance]
        free = {'PROFILE-EXOG':exog,'PROFILE-BOTH':nuisance}.get(treatment,np.array([],int))
        center = matrix[i,cross].copy()
        matrix[i,:z] *= np.isin(np.arange(z),groups[i])
        matrix[i,free] = 0.
        rhs = h[i]-g@matrix[i]
        block,profiled = geometry.fwl(g,rhs,cross,free,greedy.TOL)
        rank = condition = None
        if len(free):
            nuisance_gram = greedy.submatrix(g,free)
            info = geometry.conditioning(nuisance_gram,greedy.TOL)
            rank,condition = info['rank'],info['condition']
        ridge = alpha*max(float(np.diag(block).mean()),1e-30) if len(cross) else 0.
        if len(cross):
            matrix[i,cross] = (np.linalg.solve(block+ridge*np.eye(len(cross)),profiled+ridge*center)
                               if alpha else geometry.pinv(block,greedy.TOL)@profiled)
        if len(free):
            matrix[i,free] = geometry.pinv(nuisance_gram,greedy.TOL)@(rhs[free]-g[np.ix_(free,cross)]@matrix[i,cross])
        mismatch = -g[np.ix_(cross,nuisance)]@(fixed-truth[i,nuisance])
        original = np.trace(greedy.submatrix(g,cross))
        diagnostics.append(dict(target=i,nuisance_rank=rank,nuisance_condition=condition,
            mismatch_norm=np.linalg.norm(mismatch)*n/q[i],retained_excitation=np.trace(block)/original if original else None,
            nuisance_change=np.linalg.norm(matrix[i,nuisance]-fixed),lambda_actual=ridge*n/q[i]))
    fitted = matrix[:,:z].reshape(m,p,m).transpose(1,0,2).copy()
    return fitted,matrix[:,z:],diagnostics


def validate():
    x = np.diag([.1,1.,10.,0.])
    truth = np.array([2.,3.,4.,0.])
    anchor = np.array([1.,2.,3.,5.])
    h = x@truth
    d,v,keep,ls,delta,identifiable,rhs,_ = restricted(x,h,np.arange(4),anchor,3.,truth)
    for alpha in ALPHAS:
        ridge = alpha*d.mean()
        direct = np.linalg.solve(3*x+ridge*np.eye(4),3*h+ridge*anchor)
        np.testing.assert_allclose(anchor+v@(d/(d+ridge)*identifiable),direct,atol=1e-12)
        np.testing.assert_allclose(direct[-1],anchor[-1],atol=1e-12,rtol=0.)
    rng = np.random.default_rng(4103)
    design = rng.normal(size=(25,4))
    g = design.T@design
    h = design.T@(design@truth)
    a,b = geometry.fwl(g,h,[0,1],[2,3],greedy.TOL)
    np.testing.assert_allclose(np.linalg.solve(a,b),np.linalg.solve(g,h)[:2],atol=1e-12)
    return greedy.validate()+['weighted anchored normal equations','identifiable attenuation and null space',
        'joint nuisance solve versus FWL']

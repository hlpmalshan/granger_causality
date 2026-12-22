"""Expected-log-transition Gaussian state factor and shared recurrent update."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from src.ssm.bq38_moments import posterior_moments
from src.ssm.restart38_kalman import companion


def sym(a):
    return (a+a.T)*.5


def coefficient(gram,cross,q,prior):
    means,covs,roots = [],[],[]
    for i,v in enumerate(q):
        precision = sym(gram/v)+np.diag(prior[i])
        factor = cho_factor(precision,lower=True,check_finite=False)
        means.append(cho_solve(factor,cross[i]/v,check_finite=False))
        root = solve_triangular(np.tril(factor[0]).T,np.eye(len(gram)),check_finite=False)
        covs.append(sym(root@root.T))
        roots.append(root)
    return np.stack(means),np.stack(covs),np.stack(roots)


def correction(cov,q):
    return sym(np.einsum('iab,i->ab',cov,1/q))


def precision_factor(delta):
    values,vectors = np.linalg.eigh(sym(delta))
    if values[0] < -1e-12*max(values[-1],1.):
        raise ValueError('Non-PSD expected-log-transition correction')
    keep = values>0.
    return (vectors[:,keep]*np.sqrt(values[keep])).T


def condition(mean,cov,H,value,R):
    cross = cov@H.T
    factor = cho_factor(sym(H@cross+R),lower=True,check_finite=False)
    innovation = value-H@mean
    terms = cho_solve(factor,np.column_stack([innovation,cross.T]),check_finite=False)
    loglik = -.5*(len(H)*np.log(2*np.pi)+2*np.log(np.diag(factor[0])).sum()+innovation@terms[:,0])
    return mean+cross@terms[:,0],sym(cov-cross@terms[:,1:]),loglik


def smooth(y,phi,b,a,q,C,R,delta=None,initial_q=None,guard=None):
    """Apply one zero observation to companion s[t] for transition t+1."""
    T,m = len(y),len(q)
    d = a.shape[1]
    initial_q = q if initial_q is None else initial_q
    drive = phi@b.T
    H = np.column_stack([C,np.zeros((len(C),d-m))])
    pseudo = precision_factor(delta) if delta is not None else np.empty((0,d))
    eye = np.eye(len(pseudo))
    pp,pf = np.empty((T,d,d)),np.empty((T,d,d))
    mp,mf = np.empty((T,d)),np.empty((T,d))
    init_var = np.r_[10+initial_q,np.full(d-m,10.)]
    init_mean = np.r_[drive[0],np.zeros(d-m)]
    total = 0.
    for t in range(T):
        if guard and t%50==0:
            guard()
        if t:
            prev = pf[t-1]
            v = a@prev
            pp[t,:m,:m] = v@a.T+np.diag(q)
            pp[t,:m,m:] = v[:,:d-m]
            pp[t,m:,:m] = v[:,:d-m].T
            pp[t,m:,m:] = prev[:d-m,:d-m]
            mp[t] = np.r_[a@mf[t-1]+drive[t],mf[t-1,:d-m]]
        else:
            pp[t],mp[t] = np.diag(init_var),init_mean
        mean,cov,inc = condition(mp[t],pp[t],H,y[t],R)
        total += inc
        if len(pseudo) and t<T-1:
            mean,cov,inc = condition(mean,cov,pseudo,np.zeros(len(pseudo)),eye)
            total += inc+.5*len(pseudo)*np.log(2*np.pi)
        mf[t],pf[t] = mean,cov
    cov = pf
    means = mf.copy()
    lag = np.zeros((T,m,d))
    for t in range(T-2,-1,-1):
        cross = np.column_stack([pf[t]@a.T,pf[t,:,:d-m]])
        gain = cho_solve(cho_factor(sym(pp[t+1]),lower=True,check_finite=False),cross.T,check_finite=False).T
        means[t] = mf[t]+gain@(means[t+1]-mp[t+1])
        lag[t+1] = cov[t+1,:m]@gain.T
        cov[t] = sym(pf[t]+gain@(cov[t+1]-pp[t+1])@gain.T)
    raw = {'smoother':dict(x_smooth=means,P_smooth=cov,P_lag_one=lag)}
    stats = posterior_moments(raw,phi,1,m)
    offset = d//m-1
    window = posterior_moments({'smoother':{k:v[offset:] for k,v in raw['smoother'].items()}},phi[offset:],1,m)
    init_second = (means[0]-init_mean)**2+np.diag(cov[0])
    init = -.5*(d*np.log(2*np.pi)+np.log(init_var).sum()+init_second@ (1/init_var))
    r_factor = cho_factor(R,lower=True,check_finite=False)
    err = y-means[:,:m]@C.T
    sum_cov = cov[:,:m,:m].sum(axis=0)
    measurement = -.5*(T*(len(C)*np.log(2*np.pi)+2*np.log(np.diag(r_factor[0])).sum())+
        np.sum(err*cho_solve(r_factor,err.T,check_finite=False).T)+
        np.trace(cho_solve(r_factor,C@sum_cov@C.T,check_finite=False)))
    second = transition(stats,a,b)
    energy = init+measurement-.5*((T-1)*(m*np.log(2*np.pi)+np.log(q).sum())+second@(1/q))
    pseudo_energy = -.5*np.sum(delta*stats['S_XX']) if delta is not None else 0.
    return dict(stats=stats,window=window,mean=means[:,:m],var=np.diagonal(cov[:,:m,:m],axis1=1,axis2=2).copy(),
        lag=lag,initial=init,measurement=measurement,entropy=total-energy-pseudo_energy,log_partition=total)


def transition(s,a,b):
    w = np.column_stack([a,b])
    cross = np.vstack([s['S_Xx'],s['S_Ux']]).T
    gram = np.block([[s['S_XX'],s['S_XU']],[s['S_XU'].T,s['S_UU']]])
    return np.diag(s['S_xx'])-2*np.sum(w*cross,axis=1)+np.sum((w@gram)*w,axis=1)


def elbo(post,a,cov,b,q,prior):
    s = post['stats']
    transition_term = -.5*(s['N_eff']*(len(q)*np.log(2*np.pi)+np.log(q).sum())+
        transition(s,a,b)@(1/q)+np.sum(correction(cov,q)*s['S_XX']))
    logdet = sum(np.linalg.slogdet(c)[1] for c in cov)
    kl = .5*(np.sum(prior*(a*a+np.diagonal(cov,axis1=1,axis2=2)))-a.size-np.log(prior).sum()-logdet)
    return post['initial']+post['measurement']+transition_term+post['entropy']-kl


def update(post,b,q,prior):
    s = post['stats']
    return coefficient(s['S_XX'],s['S_Xx'].T-b@s['S_XU'].T,q,prior)


def unpack(a,p):
    return a.reshape(len(a),p,len(a)).transpose(1,0,2).copy()

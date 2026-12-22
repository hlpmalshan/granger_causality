"""Gaussian innovations and companion RTS sensitivities for source TRF weights."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from src.ssm.restart38_kalman import companion
from src.ssm.bq38_moments import posterior_moments
from src.stats.sparse41_geometry import packed, sym


def design(phi,m):
    return np.kron(np.eye(m),phi[None,:])


def conditional(obs,param,phi,guard=None):
    from src.ssm.restart38_kalman import drive_smoother
    a = param['A']
    p,m,_ = a.shape
    theta = param['Theta'].reshape(m,-1)
    raw = drive_smoother(obs['y'],phi@theta.T,a,obs['C'],param['Q'],obs['R'],guard=guard)
    smoother = raw['smoother']
    moments = posterior_moments({'smoother':{k:v[p-1:] for k,v in smoother.items()}},phi[p-1:],1,m)
    return dict(rep=packed(moments),mean=smoother['x_smooth'][:,:m].copy(),
        variance=np.diagonal(smoother['P_smooth'][:,:m,:m],axis1=1,axis2=2).copy(),
        likelihood=raw['log_likelihood'],theta=theta)


def affine_rts(y,phi,a,C,Q,R,guard=None):
    """Filter the intercept and all parameter sensitivities in the same pass."""
    T,ny = y.shape
    p,m,_ = a.shape
    d,nb = p*m,m*phi.shape[1]
    F = companion(a)
    Ast = F[:m]
    pp,pf = np.empty((T,d,d)),np.empty((T,d,d))
    means = np.empty((T,d,1+nb))
    J,h = np.zeros((nb,nb)),np.zeros(nb)
    cov = 10.*np.eye(d)
    state = np.zeros((d,1+nb))
    constant = 0.
    for t in range(T):
        if guard and t%25==0:
            guard()
        if t:
            top = Ast@cov
            predicted = pp[t]
            predicted[:m,:m] = top@Ast.T+Q
            predicted[:m,m:] = top[:,:d-m]
            predicted[m:,:m] = predicted[:m,m:].T
            predicted[m:,m:] = cov[:d-m,:d-m]
            state = np.vstack([Ast@state,state[:d-m]])
        else:
            pp[t] = cov
            pp[t,:m,:m] += Q
            predicted = pp[t]
        state[:m,1:] += design(phi[t],m)
        prediction = C@state[:m]
        d_t,L = y[t]-prediction[:,0],prediction[:,1:]
        joint = predicted[:,:m]@C.T
        factor = cho_factor(sym(C@joint[:m]+R),lower=True,check_finite=False)
        whitened = solve_triangular(factor[0],np.column_stack([d_t,L]),lower=True,check_finite=False)
        J += whitened[:,1:].T@whitened[:,1:]
        h += whitened[:,1:].T@whitened[:,0]
        constant -= .5*(ny*np.log(2*np.pi)+2*np.log(np.diag(factor[0])).sum()+whitened[:,0]@whitened[:,0])
        gain = cho_solve(factor,joint.T,check_finite=False).T
        state += gain@np.column_stack([d_t,-L])
        pf[t] = sym(predicted-gain@joint.T)
        means[t] = state
        cov = pf[t]
    lag = np.zeros((T,m,d))
    for t in range(T-2,-1,-1):
        if guard and t%25==0:
            guard()
        cross = np.column_stack([pf[t]@Ast.T,pf[t,:,:d-m]])
        gain = cho_solve(cho_factor(pp[t+1],lower=True,check_finite=False),cross.T,check_finite=False).T
        prediction = np.vstack([Ast@means[t],means[t,:d-m]])
        prediction[:m,1:] += design(phi[t+1],m)
        means[t] += gain@(means[t+1]-prediction)
        lag[t+1] = pf[t+1,:m]@gain.T
        pf[t] = sym(pf[t]+gain@(pf[t+1]-pp[t+1])@gain.T)
    return dict(J=sym(J),h=h,likelihood_zero=constant,affine=means,cov=pf,lag=lag)


def b_posterior(fit,alpha):
    J,h = fit['J'],fit['h']
    precision = alpha*np.trace(J)/len(J)
    if precision <= 0:
        raise ValueError('Degenerate observed input design')
    factor = cho_factor(J+precision*np.eye(len(J)),lower=True,check_finite=False)
    center = cho_solve(factor,h,check_finite=False)
    chol_precision = np.tril(factor[0])
    # Root R satisfying R R' = posterior covariance.
    root = solve_triangular(chol_precision.T,np.eye(len(J)),lower=False,check_finite=False)
    conditional = fit['likelihood_zero']+h@center-.5*center@J@center
    marginal = fit['likelihood_zero']+.5*h@center+.5*len(J)*np.log(precision)-np.log(np.diag(chol_precision)).sum()
    return center,root,precision,conditional,marginal


def evaluate(fit,phi,b,p,m,root=None):
    """Return raw state moments and exact moments with x minus D b as response."""
    mean = fit['affine'][:,:,0]+fit['affine'][:,:,1:]@b
    s = slice(p-1,None)
    raw = dict(smoother=dict(x_smooth=mean[s],P_smooth=fit['cov'][s],P_lag_one=fit['lag'][s]))
    G,H,K = packed(posterior_moments(raw,phi[s],1,m))
    G,H,K = G.copy(),H.copy(),K.copy()
    d = p*m
    theta = b.reshape(m,-1)
    W = np.column_stack([np.zeros((m,d)),theta])
    H_adjusted = H-W@G
    K_adjusted = sym(K-W@H.T-H@W.T+W@G@W.T)
    variance = np.diagonal(fit['cov'][:,:m,:m],axis1=1,axis2=2).copy()
    state_b_norm = 0.
    if root is not None:
        n = len(phi)-p
        state_b = np.zeros((m,len(b)))
        for t in range(len(phi)):
            current = fit['affine'][t,:m,1:]@root
            variance[t] += np.sum(current**2,axis=1)
            if t<p:
                continue
            lagged = fit['affine'][t-1,:,1:]@root
            drive = design(phi[t],m)@root
            adjusted = current-drive
            G[:d,:d] += (lagged@lagged.T)/n
            H[:,:d] += (current@lagged.T)/n
            K += (current@current.T)/n
            H_adjusted[:,:d] += (adjusted@lagged.T)/n
            K_adjusted += (adjusted@adjusted.T)/n
            state_b += current@root.T/n
        state_b_norm = np.linalg.norm(state_b)
    likelihood = fit['likelihood_zero']+fit['h']@b-.5*b@fit['J']@b
    return dict(rep=(G,H,K),adjusted=(G,H_adjusted,K_adjusted),mean=mean[:,:m].copy(),
        variance=variance,likelihood=likelihood,theta=theta,state_b_norm=state_b_norm)


def conditional_em(fit,phi,a,q,b,precision,tolerance=1e-7,limit=10000):
    """Exact EM update using the observed score and complete-data curvature."""
    m = len(q)
    complete = np.kron(np.diag(1/np.diag(q)),phi[1:].T@phi[1:])
    complete += np.kron(np.diag(1/(10+np.diag(q))),np.outer(phi[0],phi[0]))
    C = complete+precision*np.eye(len(b))
    J = fit['J']+precision*np.eye(len(b))
    factor = cho_factor(C,lower=True)
    h = fit['h']
    preconditioned = cho_solve(factor,np.column_stack([h,J]))
    for iteration in range(1,limit+1):
        delta = preconditioned[:,0]-preconditioned[:,1:]@b
        b = b+delta
        relative_score = np.linalg.norm(h-J@b)/max(1.,np.linalg.norm(h))
        if relative_score<tolerance:
            break
    return b,iteration,relative_score

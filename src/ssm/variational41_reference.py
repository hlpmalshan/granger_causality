"""Block Gibbs conditionals with exact deterministic companion shifts."""
import numpy as np
from numba import njit
from src.ssm.gp_nonvar_gibbs import _solve_lower, _solve_upper_from_lower


@njit(cache=True)
def ffbs(y,drive,F,C,q,R,noise):
    T,m = drive.shape
    d = F.shape[0]
    H = np.zeros((C.shape[0],d))
    H[:,:m] = C
    mean = np.zeros(d)
    cov = 10.*np.eye(d)
    process = np.zeros((d,d))
    process[:m,:m] = np.diag(q)
    pf,pp = np.empty((T,d,d)),np.empty((T,d,d))
    mf,mp = np.empty((T,d)),np.empty((T,d))
    for t in range(T):
        if t:
            mean = F@mean
            cov = F@cov@F.T
        mean[:m] += drive[t]
        cov += process
        pp[t],mp[t] = cov,mean
        cross = cov@H.T
        S = H@cross+R
        gain = np.linalg.solve((S+S.T)*.5,cross.T).T
        mean = mean+gain@(y[t]-H@mean)
        cov = cov-gain@cross.T
        cov = (cov+cov.T)*.5
        pf[t],mf[t] = cov,mean
    path = np.empty((T,d))
    path[-1] = mf[-1]+np.linalg.cholesky(pf[-1])@noise[-1]
    for t in range(T-2,-1,-1):
        # Earlier blocks are deterministic given the next companion vector.
        cross = pf[t,d-m:]@F.T
        gain = np.linalg.solve(pp[t+1],cross.T).T
        variance = pf[t,d-m:,d-m:]-gain@cross.T
        mean_oldest = mf[t,d-m:]+gain@(path[t+1]-mp[t+1])
        path[t,:d-m] = path[t+1,m:]
        path[t,d-m:] = mean_oldest+np.linalg.cholesky((variance+variance.T)*.5)@noise[t,:m]
    return path


@njit(cache=True)
def sample_rows(gram,cross,q,prior,noise):
    coefs = np.empty_like(cross)
    for i in range(len(q)):
        precision = (gram+gram.T)*(.5/q[i])+np.diag(prior[i])
        factor = np.linalg.cholesky(precision)
        mean = _solve_upper_from_lower(factor,_solve_lower(factor,cross[i]/q[i]))
        coefs[i] = mean+_solve_upper_from_lower(factor,noise[i])
    return coefs


@njit(cache=True)
def sample_chunk(y,drive,C,q,R,prior,a,p,start,length,burn,rng):
    m,d = a.shape
    draws = np.empty((length,m,d))
    moments_z = np.empty((length,d,d))
    moments_xz = np.empty((length,m,d))
    moments_x = np.empty((length,m,m))
    alignment = np.empty(length)
    F = np.zeros((d,d))
    F[m:,:d-m] = np.eye(d-m)
    kept = 0
    for i in range(start,start+length):
        a_old = a
        F[:m] = a_old
        sampled = ffbs(y,drive,F,C,q,R,rng.standard_normal((len(y),d)))
        z, x = np.ascontiguousarray(sampled[:-1]),np.ascontiguousarray(sampled[1:,:m])
        gram = z.T@z
        cross = (x-drive[1:]).T@z
        a = sample_rows(gram,cross,q,prior,rng.standard_normal((m,d)))
        if i>=burn:
            nz = len(z)-p+1
            z,x = z[p-1:],x[p-1:]
            draws[kept] = a
            moments_z[kept] = z.T@z/nz
            moments_xz[kept] = x.T@z/nz
            moments_x[kept] = x.T@x/nz
            alignment[kept] = np.sum(a_old*moments_xz[kept])
            kept += 1
    return a,draws[:kept],moments_z[:kept],moments_xz[:kept],moments_x[:kept],alignment[:kept]

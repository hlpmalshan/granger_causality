"""Dense trajectory and conditional simulation fixtures for 41E."""
import numpy as np
from scipy.linalg import block_diag
from src.ssm import variational41 as method
from src.ssm.variational41_reference import ffbs, sample_rows
from src.ssm.restart38_kalman import companion, drive_smoother


def dense(y,phi,b,a,q,C,R,delta):
    T,m = len(y),len(q)
    d = a.shape[1]
    F = companion(method.unpack(a,d//m))
    inject = np.eye(d)[:,:m]
    H = np.column_stack([C,np.zeros((len(C),d-m))])
    drive = phi@b.T
    drift = np.zeros((T,d))
    drift[0,:m] = drive[0]
    v = np.zeros((T,d,d+(T-1)*m))
    v[0,:,:d] = np.eye(d)
    for t in range(1,T):
        v[t] = F@v[t-1]
        v[t,:,d+(t-1)*m:d+t*m] = inject
        drift[t] = F@drift[t-1]+inject@drive[t]
    prior = np.diag(np.r_[10+q,np.full(d-m,10.),np.tile(q,T-1)])
    observed = np.vstack([np.kron(np.eye(T),H),np.kron(np.eye(T)[:-1],method.precision_factor(delta))])
    r = block_diag(np.kron(np.eye(T),R),np.eye(len(observed)-T*len(C)))
    w = observed@v.reshape(T*d,-1)
    covariance = np.linalg.solve(np.diag(1/np.diag(prior))+w.T@np.linalg.solve(r,w),np.eye(len(prior)))
    mean = covariance@w.T@np.linalg.solve(r,np.r_[y.ravel(),np.zeros(len(observed)-y.size)]-observed@drift.ravel())
    joint_cov = v.reshape(T*d,-1)@covariance@v.reshape(T*d,-1).T
    entropy = .5*(len(covariance)*(1+np.log(2*np.pi))+np.linalg.slogdet(covariance)[1])
    return (drift.ravel()+v.reshape(T*d,-1)@mean).reshape(T,d),joint_cov,entropy


def validate():
    rng = np.random.default_rng(4105)
    rows = []
    for p in (1,2,5):
        T,m = 12,2
        d = m*p
        a = np.zeros((m,d))
        a[:,:m] = [[.35,.13],[-.09,.4]]
        a += rng.normal(0,.025,a.shape)
        q = np.array([.5,.7])
        C,R = np.array([[1.,.2],[.1,.9],[-.3,.8]]),np.eye(3)*.45
        phi,b,y = rng.normal(size=(T,4)),rng.normal(size=(m,4)),rng.normal(size=(T,3))
        prior = np.full_like(a,12.)
        covariance = np.tile(.014*np.eye(d),(m,1,1))
        delta = method.correction(covariance,q)
        fit = method.smooth(y,phi,b,a,q,C,R,delta)
        actual_mean,V,entropy = dense(y,phi,b,a,q,C,R,delta)
        state_vars = V.diagonal().reshape(T,d)[:,:m]
        covariance_lag = np.array([V[t*d:t*d+m,(t-1)*d:t*d] for t in range(1,T)])
        Szz = sum(V[t*d:(t+1)*d,t*d:(t+1)*d] for t in range(T-1))+actual_mean[:-1].T@actual_mean[:-1]
        Sxz = covariance_lag.sum(axis=0)+actual_mean[1:,:m].T@actual_mean[:-1]
        errors = {
            'coordinate state mean':np.max(abs(fit['mean']-actual_mean[:,:m])),
            'state marginal variance':np.max(abs(fit['var']-state_vars)),
            'lagged covariance and boundaries':np.max(abs(fit['lag'][1:]-covariance_lag)),
            'recurrent second moments':np.max(abs(fit['stats']['S_XX']-Szz)),
            'latent cross moments':np.max(abs(fit['stats']['S_Xx'].T-Sxz)),
            'TRF cross moments':np.max(abs(fit['stats']['S_Ux']-phi[1:].T@actual_mean[1:,:m])),
            'direct Gaussian entropy':abs(entropy-fit['entropy']),
        }
        plugin = method.smooth(y,phi,b,a,q,C,R)
        zero = method.smooth(y,phi,b,a,q,C,R,np.zeros_like(delta))
        raw = drive_smoother(y,phi@b.T,method.unpack(a,p),C,np.diag(q),R)
        errors['zero correction'] = np.max(abs(zero['mean']-plugin['mean']))
        errors['historical mean with innovation jitter'] = np.max(abs(raw['smoother']['x_smooth'][:,:m]-plugin['mean']))
        a1,c1,_ = method.update(fit,b,q,prior)
        s = fit['stats']
        for i in range(m):
            P = s['S_XX']/q[i]+np.diag(prior[i])
            np.testing.assert_allclose(c1[i]@P,np.eye(d),atol=1e-10)
            np.testing.assert_allclose(P@a1[i],(s['S_Xx'].T-b@s['S_XU'].T)[i]/q[i],atol=1e-10)
        before = method.elbo(fit,a,covariance,b,q,prior)
        mid = method.elbo(fit,a1,c1,b,q,prior)
        after = method.elbo(method.smooth(y,phi,b,a1,q,C,R,method.correction(c1,q)),a1,c1,b,q,prior)
        direct = fit['log_partition']-.5*(np.sum(prior*(a*a+np.diagonal(covariance,axis1=1,axis2=2)))
                      -a.size-np.log(prior).sum()-sum(np.linalg.slogdet(c)[1] for c in covariance))
        errors['ELBO normalizer identity'] = abs(before-direct)
        errors['ELBO monotonicity'] = max(0.,before-mid,mid-after)
        for key,error in errors.items():
            assert error<2e-7,(p,key,error)
            rows.append(dict(p=p,check=key,error=error,tolerance=2e-7,status='PASS'))
        z = rng.normal(size=d)
        draws = a+rng.normal(0,np.sqrt(.014),size=(20000,m,d))
        sampled = ((draws-a)@z)**2 @ (1/q)
        exact = z@delta@z
        error = abs(sampled.mean()/exact-1)
        assert error<.04
        rows.append(dict(p=p,check='Monte Carlo A uncertainty penalty',error=error,tolerance=.04,status='PASS'))
        if p==2:
            F = companion(method.unpack(a,p))
            states = np.array([ffbs(y,phi@b.T,F,C,q,R,rng.normal(size=(T,d)))[:,:m] for _ in range(1800)])
            zerr = np.max(abs(states.mean(axis=0)-plugin['mean'])/np.sqrt(plugin['var']))
            assert zerr < .12
            ar_draws = np.array([sample_rows(s['S_XX'],(s['S_Xx'].T-b@s['S_XU'].T),q,prior,rng.normal(size=a.shape))
                                 for _ in range(2000)])
            ar_err = np.max(abs(ar_draws.mean(axis=0)-a1)/np.sqrt(np.diagonal(c1,axis1=1,axis2=2)))
            assert ar_err<.12
            rows += [dict(p=p,check=label,error=error,tolerance=.12,status='PASS')
                     for label,error in [('FFBS mean Monte Carlo',zerr),('Gaussian row sampler Monte Carlo',ar_err)]]
    return rows

"""Independent dense Gaussian and Monte Carlo checks for 41D."""
import numpy as np
from scipy.linalg import block_diag
from src.ssm import marginal41 as method
from src.ssm.restart38_kalman import companion


def validate():
    rng = np.random.default_rng(4104)
    T,m,p,k = 11,2,2,2
    d,nb = p*m,k*m
    a = np.array([[[.35,.12],[0.,.24]],[[.04,0.],[.03,-.02]]])
    C = np.array([[1.,.1],[.2,.9]])
    q,r = np.diag([.45,.6]),np.eye(2)*.12
    phi,y = rng.normal(size=(T,k)),rng.normal(size=(T,m))
    F = companion(a)
    injection = np.eye(d)[:,:m]
    observation = np.kron(np.eye(T),C@injection.T)
    innovation = np.zeros((T*d,d+(T-1)*m))
    b_design = np.zeros((T*d,nb))
    innovation[:d,:d] = np.eye(d)
    b_design[:d] = injection@method.design(phi[0],m)
    for t in range(1,T):
        past,now = slice((t-1)*d,t*d),slice(t*d,(t+1)*d)
        innovation[now] = F@innovation[past]
        innovation[now,d+(t-1)*m:d+t*m] = injection
        b_design[now] = F@b_design[past]+injection@method.design(phi[t],m)
    noise = block_diag(10*np.eye(d)+injection@q@injection.T,*([q]*(T-1)))
    K = innovation@noise@innovation.T
    V = observation@K@observation.T+np.kron(np.eye(T),r)
    H = observation@b_design
    fit = method.affine_rts(y,phi,a,C,q,r)
    J = H.T@np.linalg.solve(V,H)
    h = H.T@np.linalg.solve(V,y.ravel())
    np.testing.assert_allclose(fit['J'],J,atol=1e-11)
    np.testing.assert_allclose(fit['h'],h,atol=1e-11)
    center,root,prior,_,_ = method.b_posterior(fit,.01)
    cov_b = root@root.T
    np.testing.assert_allclose((J+prior*np.eye(nb))@cov_b,np.eye(nb),atol=1e-10)
    np.testing.assert_allclose((J+prior*np.eye(nb))@center,h,atol=1e-10)
    joint = np.block([[K+b_design@b_design.T/prior,b_design/prior],
                      [b_design.T/prior,np.eye(nb)/prior]])
    O = np.column_stack([observation,np.zeros((T*m,nb))])
    gain = np.linalg.solve(O@joint@O.T+np.kron(np.eye(T),r),O@joint).T
    covariance = method.sym(joint-gain@O@joint)
    mean = gain@y.ravel()
    point = method.evaluate(fit,phi,center,p,m)
    marg = method.evaluate(fit,phi,center,p,m,root)
    zero = method.evaluate(fit,phi,center,p,m,np.zeros_like(root))
    np.testing.assert_allclose(mean[-nb:],center,atol=1e-10)
    np.testing.assert_allclose(mean[:-nb].reshape(T,d)[:,:m],marg['mean'],atol=1e-10)
    np.testing.assert_array_equal(marg['mean'],point['mean'])
    np.testing.assert_allclose(marg['variance'],np.diag(covariance)[:-nb].reshape(T,d)[:,:m],atol=1e-10)
    sensitivity = fit['affine'][:,:,1:].reshape(T*d,nb)
    np.testing.assert_allclose(sensitivity@cov_b,covariance[:-nb,-nb:],atol=1e-10)
    for current,old in zip(zero['adjusted'],point['adjusted']):
        np.testing.assert_allclose(current,old,atol=1e-12)
    z,y_adjusted,G_adjusted = [],[],[]
    for t in range(p,T):
        ix = np.arange(t*d,t*d+m)
        iz = np.arange((t-1)*d,t*d)
        L = np.eye(T*d+nb)[ix]
        L[:,-nb:] = -method.design(phi[t],m)
        direct = covariance[ix,:][:,iz]
        extra = sensitivity[ix]@cov_b@sensitivity[iz].T
        np.testing.assert_allclose(direct,fit['lag'][t]+extra,atol=1e-10)
        assert np.linalg.eigvalsh(sensitivity[ix]@cov_b@sensitivity[ix].T).min()>-1e-10
        z.append(covariance[np.ix_(iz,iz)]+np.outer(mean[iz],mean[iz]))
        y_adjusted.append(L@covariance[:,iz]+np.outer(L@mean,mean[iz]))
        residual = L.copy()
        residual[:,iz] -= np.hstack(a)
        G_adjusted.append(residual@covariance@residual.T+np.outer(residual@mean,residual@mean))
    g,c,kmat = marg['adjusted']
    Ast = np.hstack(a)
    np.testing.assert_allclose(g[:d,:d],np.mean(z,axis=0),atol=1e-10)
    np.testing.assert_allclose(c[:,:d],np.mean(y_adjusted,axis=0),atol=1e-10)
    np.testing.assert_allclose(kmat-Ast@c[:,:d].T-c[:,:d]@Ast.T+Ast@g[:d,:d]@Ast.T,
                               np.mean(G_adjusted,axis=0),atol=1e-10)
    samples = rng.normal(size=(30000,nb))@root.T
    simulated = samples@sensitivity[:m].T
    exact = sensitivity[:m]@cov_b@sensitivity[:m].T
    np.testing.assert_allclose(np.cov(simulated,rowvar=False),exact,atol=.05*np.trace(exact))
    # Fisher identity, including dependence of the first-state mean on b.
    b = rng.normal(size=nb)
    smoothed = fit['affine'][:,:,0]+fit['affine'][:,:,1:]@b
    first = smoothed[0,:m]-method.design(phi[0],m)@b
    complete_score = method.design(phi[0],m).T@(first/(10+np.diag(q)))
    for t in range(1,T):
        D = method.design(phi[t],m)
        residual = smoothed[t,:m]-Ast@smoothed[t-1]-D@b
        complete_score += D.T@(residual/np.diag(q))
    np.testing.assert_allclose(complete_score,h-J@b,atol=1e-10)
    em,it,error = method.conditional_em(fit,phi,a,q,b,prior,tolerance=1e-10)
    np.testing.assert_allclose(em,center,atol=1e-8)
    assert error<1e-10
    return ['explicit batch innovations and Gaussian B posterior','joint Gaussian state means and cross-covariances',
        'conditional lag correction and PSD covariance increment','joint residual covariance and Sigma_B=0 limit',
        'Monte Carlo conditional mean covariance','Fisher identity and equivalent conditional EM']

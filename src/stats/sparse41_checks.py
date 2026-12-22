"""Independent numerical fixtures for 41A."""
import numpy as np
from src.stats import sparse41_geometry as geo


def validate(tol):
    results = {}
    rng = np.random.default_rng(41)
    X, y = rng.normal(size=(100,6)), rng.normal(size=100)
    X[:,0] += X[:,3]
    gram = X.T@X/len(X)
    h = X.T@y/len(X)
    c,n = [0,1,2],[3,4,5]
    g,b = geo.fwl(gram,h,c,n,tol)
    regressors = X[:,n]
    projection = regressors@np.linalg.pinv(regressors)
    xr, yr = X[:,c]-projection@X[:,c], y-projection@y
    np.testing.assert_allclose(g,xr.T@xr/len(X),atol=1e-12)
    np.testing.assert_allclose(b,xr.T@yr/len(X),atol=1e-12)
    results['explicit_FWL_matches_Schur'] = True
    test = np.column_stack([np.eye(3),np.eye(3)[:,0],np.zeros(3)])
    ng,keep = geo.normalized(test.T@test,tol)
    assert not keep[-1] and ng[0,3]==1 and np.max(abs(ng[:3,:3]-np.eye(3)))==0
    results['scalar_orthogonal_duplicate_and_zero'] = True
    data = np.eye(4)[:,[0,1,2,3,1,1]]
    g = data.T@data
    pair,within = geo.block_pairs(g,[np.arange(i,i+2) for i in (0,2,4)],tol)
    np.testing.assert_allclose([pair[0,1],pair[0,2],pair[1,2]],[0,1,0],atol=1e-12)
    assert within[-1][-1].sum()==1
    results['block_orthogonal_overlap_rank'] = True
    r = geo.conditioning(np.diag([1.,2.,4.]),tol)
    assert (r['min_eigenvalue'],r['max_eigenvalue'],r['rank'],r['condition'])==(1.,4.,3,4.)
    results['restricted_eigenvalues'] = True
    group = [np.arange(2)]
    s = np.array([[4.,1.],[1.,2.]])
    eps = 1e-10
    p = np.array([.2,-.7])
    f = geo.score_blocks(p,group,[geo.eig(s,tol)],eps)[0,0]
    np.testing.assert_allclose(f,np.sqrt(p@np.linalg.solve(s+eps*np.eye(2),p)),atol=1e-12)
    results['regularized_proxy_matches_direct_solve'] = True
    state = np.arange(42).reshape(14,3)
    phi = np.zeros((14,4))
    z = geo.design(state,phi,5)
    for t in range(5,14):
        for j in range(3):
            np.testing.assert_array_equal(z[t-5,j:15:3],state[t-5:t,j][::-1])
    results['lag_groups'] = True
    try:
        geo.eig(np.diag([-1.,2.]),tol)
    except FloatingPointError:
        results['non_PSD_rejected'] = True
    else:
        raise AssertionError('Non-PSD input passed')
    return results

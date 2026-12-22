"""Residualized errors-in-variables moments and restricted nuisance elimination."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from src.stats.directional_amplitude41r import geometry, sym


def exogenous_basis(U):
    left,values,_=np.linalg.svd(U,full_matrices=False)
    keep=values>max(U.shape)*np.finfo(float).eps*values[0]
    return left[:,keep],values


def residualize(F,X):
    return X-F@(F.T@X)


def lag_overlap(F,p):
    """Sum M[t,s] over t-l=s-k, for l=1..p and k=0..p."""
    n=len(F)
    bands=np.empty(p+1)
    bands[0]=n-np.sum(F*F)
    for lag in range(1,p+1):
        bands[lag]=-np.sum(F[:-lag]*F[lag:])
    return bands[abs(np.arange(1,p+1)[:,None]-np.arange(p+1))]


def corrected_residualized(F,Z,X,V,p=5):
    lag,response=residualize(F,Z),residualize(F,X)
    coefficients=lag_overlap(F,p)
    return (sym(lag.T@lag-np.kron(coefficients[:,1:],V)),
            lag.T@response-np.kron(coefficients[:,:1],V))


def nuisance_basis(a,protected,target,mode,truth=None):
    columns=[]
    labels=[]
    if mode!='N0':
        for lag in range(5):
            v=np.zeros(100)
            v[lag*20+target]=1.
            columns.append(v)
            labels.append(f'self_lag_{lag+1}')
    if mode in ('N2','ORACLE'):
        mask=~protected[target].copy()
        mask[target]=False
        background=(truth[target]-a[target] if mode=='ORACLE' else a[target])*np.tile(mask,5)
        norm=np.linalg.norm(background)
        if norm>1e-12:
            columns.append(background/norm)
            labels.append('oracle_unprotected_error' if mode=='ORACLE' else 'aggregate_unprotected')
    return np.column_stack(columns) if columns else np.empty((100,0)),labels


def orthogonal(G,r,D,N):
    H=sym(D.T@G@D)
    score=D.T@r
    result=dict(H=H,score=score,K=np.empty((len(score),0)),J=np.empty((0,0)),basis=N,
                score_n=np.empty(0),rotation=np.eye(N.shape[1]),dropped=0,reason=None,
                orthogonality=0.,condition_n=1.)
    if not N.shape[1]:
        return result
    J=sym(N.T@G@N)
    values,vec=eigh(J)
    tol=max(1.,np.max(abs(values)))*1e-10
    rank=values>tol
    result['dropped']=int((~rank).sum())
    if np.any(values < -tol) or not rank.any():
        result['reason']='indefinite_or_unidentified_nuisance'
        return result
    rotation=vec[:,rank] if not rank.all() else np.eye(len(values))
    basis=N@rotation
    J=sym(basis.T@G@basis)
    info=geometry(J)
    if info['condition']>1e4:
        result['reason']='nuisance_condition'
        return result
    chol=cho_factor(J,lower=True)
    cross=D.T@G@basis
    nuisance=basis.T@r
    operator=cho_solve(chol,cross.T).T
    residual=np.max(abs(cross-operator@J))
    np.testing.assert_allclose(cross,operator@J,rtol=1e-9,atol=1e-8)
    result.update(H=sym(H-operator@cross.T),score=score-operator@nuisance,
                  K=cross,J=J,basis=basis,score_n=nuisance,rotation=rotation,
                  chol=chol,orthogonality=residual,condition_n=info['condition'])
    return result


def retained(H,reference):
    try:
        return eigh(H,reference,eigvals_only=True)
    except np.linalg.LinAlgError:
        return np.full(len(H),np.nan)

"""Time-indexed nuisance-adjusted estimating scores and their uncertainty."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from src.stats import nuisance_amplitude41s as orth


def temporal_overlap(F,p=5):
    """Per-transition lag overlaps for two implicitly residualized errors."""
    n=len(F)
    bands=[1-np.sum(F*F,axis=1)]
    for shift in range(1,p+1):
        left,right=F[:-shift],F[shift:]
        # diag(M P M) for the shift operator P.
        value=np.einsum('ni,ij,nj->n',F,left.T@right,F)
        product=np.sum(left*right,axis=1)
        value[:-shift]-=product
        value[shift:]-=product
        bands.append(value)
    return np.stack(bands,axis=1)[:,abs(np.arange(1,p+1)[:,None]-np.arange(p+1))]


def corrected_scores(Z,y,coefficient,L,target,V=None,overlap=None):
    scores=(Z@L)*(y-Z@coefficient)[:,None]
    if V is not None:
        fitted=coefficient.reshape(5,len(V))@V
        cross=overlap[:,:,0,None]*V[:,target]
        gram=np.einsum('tlk,kj->tlj',overlap[:,:,1:],fitted)
        scores-=(cross-gram).reshape(len(Z),-1)@L
    return scores


def hac_cov(scores,chol,bandwidth):
    centered=scores-scores.mean(axis=0)
    influence=cho_solve(chol,centered.T).T
    covariance=influence.T@influence
    for h in range(1,min(len(scores),bandwidth+1)):
        cross=influence[h:].T@influence[:-h]
        covariance+=(1-h/(bandwidth+1))*(cross+cross.T)
    covariance=(covariance+covariance.T)/2
    if not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance)[0]<-1e-12:
        raise ArithmeticError('Invalid HAC covariance')
    return covariance


def uncertainty(system,D,base,Z,y,target,q_est,q_true,V=None,overlap=None,bandwidths=(10,21,40)):
    H,score=system['H'],system['score']
    factor=cho_factor(H,lower=True)
    alpha=cho_solve(factor,score)
    basis=system['basis']
    L=D
    coefficient=base+D@alpha
    if basis.shape[1]:
        weights=cho_solve(system['chol'],system['K'].T)
        L=D-basis@weights
        eta=cho_solve(system['chol'],system['score_n']-system['K'].T@alpha)
        coefficient=coefficient+basis@eta
    # Compare the aggregate corrected scores both at baseline and at the profiled solution.
    at_base=corrected_scores(Z,y,base,L,target,V,overlap).sum(axis=0)
    at_optimum=corrected_scores(Z,y,coefficient,L,target,V,overlap)
    np.testing.assert_allclose(at_base,score,rtol=1e-8,atol=1e-7)
    np.testing.assert_allclose(at_optimum.sum(axis=0),np.zeros(len(alpha)),atol=1e-7)
    covariance={band:hac_cov(at_optimum,factor,band) for band in bandwidths}
    result=dict(alpha=alpha,L=L,factor=factor,covariance=covariance,
                SE=np.sqrt(np.maximum(np.diag(covariance[21]),0.)),
                score_residual=float(np.linalg.norm(at_optimum.sum(axis=0))),
                score_identity_residual=float(np.linalg.norm(at_base-score)))
    if V is None:
        model=cho_solve(factor,np.eye(len(H)))
        result.update(SE_model=np.sqrt(q_est*np.diag(model)),
                      SE_model_true_Q=np.sqrt(q_true*np.diag(model)),
                      SE_model_max_linear=np.sqrt(q_est*np.linalg.eigvalsh(model)[-1]),
                      SE_model_sum=np.sqrt(q_est*np.sum(model)))
    return result

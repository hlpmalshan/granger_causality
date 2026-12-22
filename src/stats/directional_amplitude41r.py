"""Measurement-error moments and rowwise amplitude estimation on fixed lag rays."""
import numpy as np
from scipy.linalg import eigh, solve_triangular
from scipy.optimize import lsq_linear

from src.stats import coefficient_fidelity41q as q
from src.varx.ncyw38_moments import design, gls_projection, noise_gram, sym


def moments(series,phi,b,noise=None):
    sample=design(series,phi,5,5)
    lag=sample['regressors'][:,:100]
    inputs=phi[5:]
    response=sample['response']
    gram=lag.T@lag
    if noise is not None:
        gram=gram-len(lag)*noise_gram(noise,5,0)
    return sym(gram),lag.T@(response-inputs@b.T),lag,response


def directions(a,protected):
    result={}
    for target in range(len(a)):
        sources=np.flatnonzero(protected[target])
        ix=np.arange(5)[:,None]*len(a)+sources[None,:]
        amplitudes=np.linalg.norm(a[target,ix],axis=0)
        keep=amplitudes>q.ZERO
        sources,ix,amplitudes=sources[keep],ix[:,keep],amplitudes[keep]
        if len(sources):
            d=np.zeros((a.shape[1],len(sources)))
            d[ix,np.arange(len(sources))]=a[target,ix]/amplitudes
            np.testing.assert_allclose(d.T@d,np.eye(len(sources)),atol=1e-12)
            result[target]=(sources,d,amplitudes)
    return result


def geometry(gram):
    values=np.linalg.eigvalsh(gram)
    tolerance=max(gram.shape)*np.finfo(float).eps*max(1.,np.max(abs(values)))
    singular=np.sort(abs(values))
    scale=np.sqrt(np.maximum(np.diag(gram),tolerance))
    correlation=gram/scale[:,None]/scale[None,:]
    np.fill_diagonal(correlation,0.)
    return dict(minimum=values[0],maximum=values[-1],rank=int(np.sum(singular>tolerance)),
                condition=singular[-1]/max(singular[0],tolerance),nonpositive=int(np.sum(values<=tolerance)),
                coherence=np.max(abs(correlation)),tolerance=tolerance,eigenvalues=values)


def projection(G,h,a,target,d,naive):
    hessian=sym(d.T@G@d)
    score=d.T@(h[:,target]-G@a[target])
    ref=sym(d.T@naive@d)
    try:
        relative=float(eigh(hessian,ref,eigvals_only=True)[0])
    except np.linalg.LinAlgError:
        relative=np.nan
    return hessian,score,relative


def eligibility(info,relative,corrected=True):
    issues=[]
    if info['nonpositive']:
        issues.append('nonpositive')
    if info['condition']>1e4:
        issues.append('conditioning')
    if corrected and (not np.isfinite(relative) or relative<.05):
        issues.append('relative_curvature')
    return issues


def bounded(H,score,r):
    anchor=.05*np.trace(H)/len(r)
    matrix=H+anchor*np.eye(len(r))
    lower,upper=-.75*r,2*r
    factor=np.linalg.cholesky(matrix)
    rhs=solve_triangular(factor,score,lower=True)
    answer=lsq_linear(factor.T,rhs,bounds=(lower,upper),method='bvls',tol=1e-12)
    x=answer.x
    gradient=matrix@x-score
    residual=np.max(abs(x-np.clip(x-gradient,lower,upper)))/max(1.,np.linalg.norm(score,np.inf))
    primal=max(0.,np.max(lower-x),np.max(x-upper))
    if not answer.success or residual>1e-8 or primal>1e-12:
        raise ArithmeticError('Bounded amplitude solve failed KKT or feasibility')
    return x,dict(anchor=anchor,KKT=residual,primal=primal,iterations=answer.nit)


def score_decomposition(G,h,a,truth,b,btrue,lag,response,phi,target,d,active,protected):
    error=truth[target]-a[target]
    cols=error.reshape(5,20)
    groups={'protected_active_amplitude':np.zeros_like(error),'protected_active_direction':np.zeros_like(error)}
    for mask,name in [(protected[target]&~active[target],'false_protected'),
                      (active[target]&~protected[target],'missed_active'),
                      (q.OFF[target]&~active[target]&~protected[target],'unprotected_inactive'),
                      (~q.OFF[target],'self_dynamics')]:
        groups[name]=(cols*mask[None,:]).ravel()
    for j in range(len(d.T)):
        use=d[:,j]!=0
        source=np.flatnonzero(use)[0]%20
        if active[target,source]:
            ix=np.arange(5)*20+source
            along=d[:,j]*(d[:,j]@error)
            groups['protected_active_amplitude']+=along
            groups['protected_active_direction'][ix]=error[ix]-along[ix]
    covered=sum(groups.values())
    groups['unresolved_protected']=error-covered
    contributions={name:d.T@(G@component) for name,component in groups.items()}
    innovation=response[:,target]-lag@truth[target]-phi@btrue[target]
    contributions['exogenous_mismatch']=d.T@(lag.T@(phi@(btrue[target]-b[target])))
    contributions['innovation']=d.T@(lag.T@innovation)
    expected=d.T@(h[:,target]-G@a[target])
    np.testing.assert_allclose(sum(contributions.values()),expected,rtol=1e-9,atol=1e-8)
    return contributions

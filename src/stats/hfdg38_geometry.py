"""Observed innovations/HFD edge-deletion evidence; no estimator or inference."""
import math
import time
import numpy as np
from src.stats.edge_uq_validation import smooth_at
from src.stats.edge_orthogonal_uq import fisher_row_moments,hac_meat,sym
from src.stats.likelihood_curvature_diagnostic import canonical_terms
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.kalman_varx_p import _safe_logdet_spd
from src.ssm.trfb38_basis import gaussian_basis,trf_features
from src.stats.observed_information_fd import GRADIENT_TOLERANCE,STABILITY_TOLERANCE

PRIMARY_EPS=3e-5
AUDIT_EPS=1e-4
SVD_RTOL=1e-10
LABEL='OBSERVED_SCORE_HFD_SUPPORT_DIAGNOSTIC_ONLY'


def canonical_data(data,fit):
    """Exact observed prehistory and input-major TRF conversion, no zero padding."""
    phi=trf_features(np.vstack((data['input_prehistory'],data['u'])),gaussian_basis())[-len(data['u']):]
    theta=np.asarray(fit['Theta']).reshape(len(fit['Q']),-1)
    return dict(A=np.asarray(fit['A'],dtype=np.float64),B=theta[None],Q=np.asarray(fit['Q'],dtype=np.float64),
        C=data['C'],R=data['R'],y=data['y'],u=phi)


def score_at(data,A,target,source,backend='block',guard=None):
    """Fisher-identity observed TOTAL gradient, plus canonical innovation terms.

    The temporal HAC sequence is NEVER replaced by the Fisher decomposition.
    Recomputing the posterior makes the total Fisher identity an observed score,
    rather than a conditional-regression or complete-data gradient.
    """
    if guard:
        guard()
    if backend=='canonical':
        posterior=smooth_at(data,A=A)
        terms=canonical_terms(posterior['filter'])
    elif backend=='block':
        drive=data['u']@data['B'][0].T
        posterior=drive_smoother(data['y'],drive,A,data['C'],data['Q'],data['R'],
            'BLOCK_FILTER_STRUCTURED_RTS',full=True,guard=guard)
        # The validated block filter saves predictions. Reconstruct exactly the
        # canonical Gaussian innovations expression (same jitter and pinv).
        f=posterior['filter']; m=len(data['Q']); C=data['C']
        innovations=data['y']-f['x_pred'][:,:m]@C.T
        covariances=np.array([_safe_logdet_spd(C@p[:m,:m]@C.T+data['R'])[0] for p in f['P_pred']])
        terms=-.5*(C.shape[0]*np.log(2*np.pi)+np.linalg.slogdet(covariances)[1]+
            np.einsum('ti,tij,tj->t',innovations,np.linalg.pinv(covariances),innovations))
        if not np.isclose(math.fsum(terms),posterior['log_likelihood'],rtol=1e-11,atol=1e-7):
            raise ArithmeticError('Canonical innovation terms disagree with qualified block likelihood')
    else:
        raise ValueError('Unknown HFD score backend')
    columns=np.arange(len(A))*len(data['Q'])+source
    moment=fisher_row_moments(posterior,data['u'],A,data['B'],data['Q'])
    gradient=moment['scores'][target][:,columns].sum(axis=0)
    result=dict(total_score=gradient,innovation_terms=terms,log_likelihood=float(math.fsum(terms)),
        fallback=bool(posterior.get('runtime_fallback',False)))
    del moment,posterior
    return result


def signed_svd_inverse(matrix,rtol=SVD_RTOL):
    """Preserve signs/indefinite bread; exactly >= cutoff, no ridge or floor."""
    matrix=sym(np.asarray(matrix,dtype=np.float64))
    def unavailable(reason):
        return np.full_like(matrix,np.nan),dict(rank=0,effective_rank=0,discarded_singular_values=[],singular_values=[],
            min_eigenvalue=np.nan,max_eigenvalue=np.nan,condition_number=np.inf,numerical_failure=reason)
    if not np.isfinite(matrix).all():
        return unavailable('NONFINITE_MATRIX')
    try:
        U,s,Vh=np.linalg.svd(matrix,full_matrices=False)
    except np.linalg.LinAlgError:
        return unavailable('SVD_DID_NOT_CONVERGE')
    keep=(s>0)&(s>=rtol*s[0]) if len(s) and s[0]>0 else np.zeros_like(s,dtype=bool)
    inverse=(Vh[keep].T/s[keep])@U[:,keep].T if keep.any() else np.zeros_like(matrix)
    eigen=np.linalg.eigvalsh(matrix)
    return inverse,dict(rank=int(keep.sum()),effective_rank=int(keep.sum()),
        discarded_singular_values=s[~keep].tolist(),singular_values=s.tolist(),
        min_eigenvalue=float(eigen[0]),max_eigenvalue=float(eigen[-1]),
        condition_number=float(s[0]/s[-1]) if s[-1]>0 else np.inf)


def column(data,anchor,target,source,lag,epsilon,backend='block',guard=None):
    step=epsilon*max(1.,abs(anchor[lag,target,source])); values=[]
    for sign in (1.,-1.):
        A=anchor.copy(); A[lag,target,source]+=sign*step
        values.append(score_at(data,A,target,source,backend,guard))
    plus,minus=values; T=len(data['y'])
    return dict(H_column=-(plus['total_score']-minus['total_score'])/(2*step*T),
        innovation_score=(plus['innovation_terms']-minus['innovation_terms'])/(2*step),
        total_likelihood_gradient=(plus['log_likelihood']-minus['log_likelihood'])/(2*step),
        fallback_count=int(plus['fallback'])+int(minus['fallback']),step=step)


def assemble(base,columns,target,source,epsilon,T):
    H=np.column_stack([v['H_column'] for v in columns]); Hsym=sym(H)
    scores=np.column_stack([v['innovation_score'] for v in columns])
    mean=scores.mean(axis=0); analytic=base['total_score']/T
    gradient_error=float(np.linalg.norm(mean-analytic)/max(np.linalg.norm(analytic),1e-8))
    Hplus,hd=signed_svd_inverse(Hsym)
    J=hac_meat(scores,bandwidth=10)/T  # Historical uncentered SUM meat -> mean scale.
    V=sym(Hplus@J@Hplus.T)/T
    Vplus,vd=signed_svd_inverse(V)
    delta=Hplus@mean; W=float(delta@Vplus@delta)
    covariance_budget=64*np.finfo(float).eps*max(float(np.linalg.norm(V,2)),1.) if np.isfinite(V).all() else np.nan
    w_budget=64*np.finfo(float).eps*max(float(np.linalg.norm(delta)**2*np.linalg.norm(Vplus,2)),1.) if np.isfinite(delta).all() and np.isfinite(Vplus).all() else np.nan
    rounded=bool(W<0 and W>=-w_budget)
    valid=bool(hd['rank']>0 and vd['rank']>0 and np.isfinite(scores).all() and np.isfinite(J).all() and np.isfinite(V).all()
        and vd['min_eigenvalue']>=-covariance_budget and W>=-w_budget and gradient_error<=GRADIENT_TOLERANCE)
    score=float(np.sqrt(max(W,0.)/5)) if valid else np.nan
    row=dict(target=target,source=source,epsilon=epsilon,HFD_valid=valid,HFD_score_status='VALID' if valid else 'HFD_SCORE_INVALID',
        observed_score_norm=float(np.linalg.norm(mean)),observed_gradient_relative_error=gradient_error,
        score_vectors_finite=bool(np.isfinite(scores).all()),HAC_finite=bool(np.isfinite(J).all()),
        HFD_rank=hd['rank'],HFD_effective_rank=hd['effective_rank'],HFD_min_eigenvalue=hd['min_eigenvalue'],
        HFD_max_eigenvalue=hd['max_eigenvalue'],HFD_condition_number=hd['condition_number'],
        HFD_discarded_singular_values=hd['discarded_singular_values'],
        HFD_numerical_failure=hd.get('numerical_failure',''),sandwich_numerical_failure=vd.get('numerical_failure',''),
        HFD_asymmetry=float(np.linalg.norm(H-H.T)/max(1.,np.linalg.norm(H))),
        HFD_delta_norm=float(np.linalg.norm(delta)),sandwich_trace=float(np.trace(V)),
        sandwich_min_eigenvalue=vd['min_eigenvalue'],sandwich_max_eigenvalue=vd['max_eigenvalue'],
        sandwich_condition_number=vd['condition_number'],sandwich_effective_rank=vd['rank'],
        HFD_SUPPORT_SCORE=score,W_sandwich=W,W_roundoff_zeroed=rounded,
        diagnostic_label=LABEL,score_interpretation='OBSERVED_LIKELIHOOD_SUPPORT_EVIDENCE',
        fallback_count=sum(v['fallback_count'] for v in columns))
    row.update({f'HFD_delta_lag_{k+1}':float(v) for k,v in enumerate(delta)})
    return dict(row=row,H=H,H_sym=Hsym,J=J,V=V,delta=delta,score_mean=mean,time_scores=scores)


def edge(data,fit,target,source,epsilon=PRIMARY_EPS,backend='block',guard=None,cache=None):
    started=time.perf_counter(); adapted=canonical_data(data,fit); anchor=adapted['A'].copy()
    anchor[:,target,source]=0.
    def cached(token,calculate):
        return calculate() if cache is None else cache(token,calculate)
    base=cached('base',lambda:score_at(adapted,anchor,target,source,backend,guard))
    cols=[cached(f'c{lag}',lambda lag=lag:column(adapted,anchor,target,source,lag,epsilon,backend,guard)) for lag in range(5)]
    result=assemble(base,cols,target,source,epsilon,len(data['y']))
    result['row'].update(edge_zero_anchor_exact=bool(np.all(anchor[:,target,source]==0)),
        runtime_seconds=time.perf_counter()-started)
    return result

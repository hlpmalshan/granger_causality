"""38H mixed row priors; fixed rescue precision has no ARD state."""
import numpy as np
from src.ssm.hybrid_gp_refit import array_hash

KAPPAS=(.25,.5,1.,2.,4.,8.)
METHODS=('SOFT_RESCUE_K025','SOFT_RESCUE_K050','SOFT_RESCUE_K100',
         'SOFT_RESCUE_K200','SOFT_RESCUE_K400','SOFT_RESCUE_K800')


def method(kappa):
    return METHODS[KAPPAS.index(kappa)]


def masks(core):
    core=np.asarray(core,bool)
    if core.ndim!=2 or core.shape[0]!=core.shape[1] or not np.diag(core).all():
        raise ValueError('Frozen 38F support must be square and include self')
    self_mask=np.eye(len(core),dtype=bool)
    return self_mask,core&~self_mask,~core&~self_mask


def precision_scales(S_zz,Q,p=5):
    """Use the exact IND A likelihood precision, excluding all priors/jitter."""
    S_zz,Q=np.asarray(S_zz),np.asarray(Q); m=len(Q)
    if S_zz.shape!=(p*m,p*m) or not np.isfinite(S_zz).all() or np.any(np.diag(Q)<=0):
        raise ValueError('Invalid converged-IND likelihood moments')
    group_diagonal=np.diag(S_zz).reshape(p,m).mean(axis=0)
    d=np.maximum(1e-12,group_diagonal[None,:]/np.diag(Q)[:,None])
    if not np.isfinite(d).all():
        raise FloatingPointError('Nonfinite fixed rescue scale')
    return dict(d=d,S_zz=np.array(S_zz,copy=True),Q_anchor=Q.copy(),
        S_zz_SHA256=array_hash(S_zz),Q_SHA256=array_hash(Q),
        definition='max(1e-12, trace(S_zz[g,g]/Q_ii)/5); no prior or jitter')


def row_prior(target,core,alpha,K_precision,d,kappa,self_precision=1e-4):
    """All p*m coefficients participate, with full posterior row covariance."""
    if kappa not in KAPPAS:
        raise ValueError('Only the six prospective finite strengths are fitted')
    m=len(core); p=len(K_precision); prior=np.zeros((p*m,p*m))
    for source in range(m):
        columns=np.arange(p)*m+source
        if source==target:
            block=self_precision*np.eye(p)
        elif core[target,source]:
            if not np.isfinite(alpha[target,source]) or alpha[target,source]<=0:
                raise ValueError('Core precision must have a valid ARD state')
            block=alpha[target,source]*K_precision
        else:
            if not np.isnan(alpha[target,source]):
                raise ValueError('Rescue edges cannot have an ARD state')
            block=kappa*d[target,source]*np.eye(p)
        prior[np.ix_(columns,columns)]=block
    return prior


def tier_names(core):
    own,_,rescue=masks(core)
    names=np.full(core.shape,'CORE_TGP_ETA025',object)
    names[rescue]='RESCUE_FIXED_INDEPENDENT'; names[own]='SELF'
    return names

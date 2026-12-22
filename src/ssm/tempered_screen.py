"""Exactly 37F's ALPHA and MOMENT scores; no additional screening statistic."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve,eigh
from src.ssm.multiscore_screens import quadratic_score,warm_support
from src.ssm.tempered_kernels import provenance
from src.ssm.hybrid_gp_refit import array_hash


def frozen_screen_scores(alpha,S_zz,S_zx):
    alpha,G,H=map(np.asarray,(alpha,S_zz,S_zx))
    m=len(alpha)
    off=~np.eye(m,dtype=bool)
    if G.shape!=(5*m,5*m) or H.shape!=(5*m,m) or not np.all(np.isfinite(alpha[off])&(alpha[off]>0)):
        raise ValueError("Frozen screen moment dimensions or alpha invalid")
    scores={s:np.full((m,m),np.nan) for s in ("ALPHA","MOMENT")}
    scores["ALPHA"][off]=-np.log(alpha[off])
    for j in range(m):
        group=np.arange(5)*m+j
        gram=G[np.ix_(group,group)]
        ridge=1e-8*max(float(np.trace(gram))/5,1.)
        gram=(gram+gram.T)/2+ridge*np.eye(5)
        cross=H[group,:]
        try:
            solved=cho_solve(cho_factor(gram,lower=True),cross)
        except np.linalg.LinAlgError:
            eigen,vectors=eigh(gram)
            if np.any(eigen<=0) or not np.all(np.isfinite(eigen)):
                raise FloatingPointError("SCREEN_SCORE_NUMERICAL_FAILURE")
            solved=vectors@((vectors.T@cross)/eigen[:,None])
        for i in range(m):
            if i!=j:
                scores["MOMENT"][i,j]=quadratic_score(cross[:,i],solved[:,i])
    ranks={s:np.zeros((m,m),dtype=int) for s in scores}
    for score in scores:
        if not np.all(np.isfinite(scores[score][off])):
            raise FloatingPointError("SCREEN_SCORE_NUMERICAL_FAILURE")
        for i in range(m):
            ordered=sorted((j for j in range(m) if j!=i),key=lambda j:(-scores[score][i,j],j))
            ranks[score][i,ordered]=np.arange(1,m)
    return {"scores":scores,"ranks":ranks}


def make_support(alpha,A,values,rule,rule_SHA256):
    support=warm_support(alpha,A,values["ranks"],rule,rule_SHA256)
    classes=provenance(values["ranks"],support["sources"])
    support.update(provenance=classes,provenance_SHA256=array_hash(classes))
    return support

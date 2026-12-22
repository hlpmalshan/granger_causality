"""Restricted observed Gaussian likelihood without posterior parameter updates."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def likelihood(y,drive,a,C,q,R):
    """Batch likelihoods sharing the same posterior-generating parameters."""
    if y.ndim==2:
        y=y[:,:,None]
    length,ny,draws=y.shape
    m,width=a.shape
    mean=np.zeros((width,draws))
    P=10*np.eye(width)
    Q=np.diag(q)
    total=np.zeros(draws)
    for i in range(length):
        if i:
            product=a@P
            prediction=np.empty_like(P)
            prediction[:m,:m]=product@a.T+Q
            prediction[:m,m:]=product[:,:width-m]
            prediction[m:,:m]=prediction[:m,m:].T
            prediction[m:,m:]=P[:width-m,:width-m]
            mean=np.concatenate((a@mean,mean[:width-m]),axis=0)
        else:
            prediction=P.copy()
            prediction[:m,:m]+=Q
        mean[:m]+=drive[i,:,None]
        innovation=y[i]-C@mean[:m]
        cross=prediction[:,:m]@C.T
        S=C@cross[:m]+R
        factor=cho_factor((S+S.T)/2,lower=True,check_finite=False)
        gain=cho_solve(factor,cross.T,check_finite=False).T
        mean+=gain@innovation
        P=prediction-gain@cross.T
        P=(P+P.T)/2
        total-=.5*(ny*np.log(2*np.pi)+2*np.log(np.diag(factor[0])).sum()+
                   np.sum(innovation*cho_solve(factor,innovation,check_finite=False),axis=0))
    return total


def directional(likelihood,a,vectors,step=.001,mixed=()):
    """Central directional score and minus Hessian. Only requested cross terms."""
    base=likelihood(a)
    size=len(vectors)
    score=np.zeros((size,len(base)))
    info=np.zeros((len(base),size,size))
    for i,vector in enumerate(vectors):
        plus,minus=likelihood(a+step*vector),likelihood(a-step*vector)
        score[i]=(plus-minus)/(2*step)
        info[:,i,i]=(2*base-plus-minus)/step**2
    for i,j in mixed:
        left,right=step*vectors[i],step*vectors[j]
        value=-(likelihood(a+left+right)-likelihood(a+left-right)-
                likelihood(a-left+right)+likelihood(a-left-right))/(4*step**2)
        info[:,i,j]=info[:,j,i]=value
    return base,score,info


def diagonal_covariance_estimates(scatter,baseline,decay=.8,strength=100.):
    """Soft diagonal process scatters with a Gamma pseudo-posterior.

    Every entry is (number of transitions, summed expected squared residual).
    The retrospective estimate discounts registered past/future windows
    separately. It is a fractional-scatter smoother, not a Wishart smoother.
    """
    counts=np.asarray([row[0] for row in scatter])
    values=np.asarray([row[1] for row in scatter])
    index=len(counts)-1
    q=np.asarray(baseline)
    weights=decay**(index-np.arange(len(counts)))
    first=(counts[-1],values[-1])
    result={'COV-BASE':q,'COV-LOCAL':first[1]/first[0],
            'COV-SHRINK':(first[1]+strength*q)/(first[0]+strength),
            'COV-POOLED':values.sum(axis=0)/counts.sum(),'COV-EWMA':(weights@values)/(weights@counts)}
    result['COV-VI-FILTER']=(strength*q+weights@values)/(strength+weights@counts)
    return result

"""Fixed-variational-factor smoothing and exact low-rank posterior contractions."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from src.ssm import variational41 as vb
from src.stats.nuisance_amplitude41s import residualize


def gain(P,H,R):
    cross=P@H.T
    return cho_solve(cho_factor(vb.sym(H@cross+R),lower=True,check_finite=False),
                     cross.T,check_finite=False).T


def covariance_plan(a,q,C,R,delta,length):
    """The observation-independent part of variational41.smooth."""
    m=len(q)
    width=a.shape[1]
    H=np.column_stack([C,np.zeros((len(C),width-m))])
    pseudo=vb.precision_factor(delta)
    identity=np.eye(len(pseudo))
    filtered=np.empty((length,width,width))
    predicted=np.empty_like(filtered)
    observation=np.empty((length,width,len(C)))
    shrink=np.empty((length-1,width,len(pseudo)))
    J=np.empty((length-1,width,width))
    for i in range(length):
        if i:
            prev=filtered[i-1]
            product=a@prev
            P=predicted[i]
            P[:m,:m]=product@a.T+np.diag(q)
            P[:m,m:]=product[:,:width-m]
            P[m:,:m]=product[:,:width-m].T
            P[m:,m:]=prev[:width-m,:width-m]
            cross=np.column_stack([prev@a.T,prev[:,:width-m]])
            J[i-1]=cho_solve(cho_factor(vb.sym(P),lower=True,check_finite=False),cross.T,check_finite=False).T
        else:
            predicted[i]=np.diag(np.r_[10+q,np.full(width-m,10.)])
        P=predicted[i]
        K=observation[i]=gain(P,H,R)
        posterior=vb.sym(P-K@(P@H.T).T)
        if len(pseudo) and i<length-1:
            K=shrink[i]=gain(posterior,pseudo,identity)
            posterior=vb.sym(posterior-K@(posterior@pseudo.T).T)
        filtered[i]=posterior
    # Future transitions retain the first d-m coordinates of each previous
    # companion vector. Only its last m coordinates have conditional variation.
    for i in range(length-2,-1,-1):
        filtered[i]=vb.sym(filtered[i]+J[i]@(filtered[i+1]-predicted[i+1])@J[i].T)
    return dict(H=H,pseudo=pseudo,K=observation,Kpseudo=shrink,J=J,P=filtered,a=a)


def means(plan,y,drive):
    """Supports a batch of observations on the same frozen covariance plan."""
    if y.ndim==2:
        y=y[:,:,None]
    a=plan['a']
    H,pseudo=plan['H'],plan['pseudo']
    T,width,m=len(y),a.shape[1],len(a)
    forward=np.empty((T,width,y.shape[-1]))
    predicted=np.empty_like(forward)
    for i in range(T):
        value=predicted[i]
        value[:m]=drive[i,:,None]+(a@forward[i-1] if i else 0.)
        value[m:]=forward[i-1,:width-m] if i else 0.
        state=value+plan['K'][i]@(y[i]-H@value)
        if len(pseudo) and i<T-1:
            state-=plan['Kpseudo'][i]@(pseudo@state)
        forward[i]=state
    for i in range(T-2,-1,-1):
        forward[i]+=plan['J'][i]@(forward[i+1]-predicted[i+1])
    return forward


def contraction(P,J,weights,start,m,deterministic_shift=False):
    """Sum covariance of [weighted S[t-1], weighted X[t]] for each F column."""
    width=P.shape[1]
    rank=weights.shape[1]
    ix=np.arange(width)
    top=np.arange(m)
    W=np.zeros((rank,width+m,width))
    total=np.zeros((rank,width+m,width+m))
    for i in range(len(P)):
        if i:
            W=W@J[i-1]
        if start<=i+1<len(P):
            W[:,ix,ix]+=weights[i+1-start,:,None]
        if i>=start:
            W[:,width+top,top]+=weights[i-start,:,None]
        if i==len(P)-1:
            contribution=P[i]
            product=W
        elif deterministic_shift:
            tail=J[i,-m:]
            contribution=vb.sym(P[i,-m:,-m:]-tail@P[i+1]@tail.T)
            product=W[:,:,-m:]
        else:
            contribution=vb.sym(P[i]-J[i]@P[i+1]@J[i].T)
            product=W
        total+=(product@contribution)@product.transpose(0,2,1)
    return vb.sym(total.sum(axis=0))


def local_covariances(P,J,start,m):
    cross=(P[start:,:m]@J[start-1:].transpose(0,2,1)).sum(axis=0).T
    return np.block([[P[start-1:-1].sum(axis=0),cross],
                     [cross.T,P[start:,:m,:m].sum(axis=0)]])


def moment_sets(state,F,local,contraction,start,m):
    augmented=np.column_stack((state[start-1:-1],state[start:,:m]))
    residual=residualize(F,augmented)
    point=residual.T@residual
    expected=vb.sym(point+local-contraction)
    eigen=np.linalg.eigvalsh(expected)
    if eigen[0]<-1e-10*max(1.,eigen[-1]):
        raise ArithmeticError(f'Indefinite posterior expected moment matrix: {eigen[0]}')
    return {'POST-MEAN':point,'POST-EXPECTED':expected,'POST-LOCAL':vb.sym(point+local)},augmented.T@augmented

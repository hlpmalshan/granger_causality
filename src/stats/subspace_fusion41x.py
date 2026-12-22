"""Score and information fusion in a common protected parameter space."""
import numpy as np
from scipy.linalg import cho_solve, eigh

from src.stats import directional_amplitude41r as d, nuisance_amplitude41s as n


def basis(G,h,a,D,N):
    system=n.orthogonal(G,h-G@a,D,N)
    L=D
    if system.get('chol') is not None:
        L=D-system['basis']@cho_solve(system['chol'],system['K'].T)
    return L,system


def reduced(scatter,L,a,target):
    width=len(a)
    G=scatter[:width,:width]
    h=scatter[:width,width+target]
    residual=h-G@a
    cross=L.T@residual
    energy=scatter[width+target,width+target]-2*(a@h)+a@G@a
    return d.sym(np.block([[L.T@G@L,cross[:,None]],[cross[None,:],np.array([[energy]])]]))


def positive_curvature(H,post):
    values,vectors=eigh(d.sym(H),post)
    lift=np.maximum(.05-values,0.)
    if not np.any(lift):
        return d.sym(H),0.
    transform=post@vectors
    repaired=d.sym(H+(transform*lift)@transform.T)
    return repaired,np.linalg.norm(repaired-H)/max(np.linalg.norm(H),1e-30)


def equation(P,O,weight,kind,separate=None):
    HP=P[:-1,:-1]
    HO=O[:-1,:-1]
    sP=P[:-1,-1]
    sO=O[:-1,-1]
    weight=np.broadcast_to(weight,sP.shape)
    repair=0.
    if not np.any(weight):
        return HP,sP,repair
    if kind=='PROJECTED-JOINT-PSD':
        # Fixed scalar mix in target-specific [protected design, anchor residual].
        alpha=weight[0]
        mixture=d.sym((1-alpha)*P+alpha*O)
        scale=np.sqrt(np.maximum(np.diag(P),1e-12))
        standardized=mixture/np.outer(scale,scale)
        values,vectors=np.linalg.eigh(standardized)
        if values[0]<0:
            joint=((vectors*np.maximum(values,0.))@vectors.T)*np.outer(scale,scale)
            repair=np.linalg.norm(joint-mixture)/max(np.linalg.norm(mixture),1e-30)
        else:
            joint=mixture
        H,lift=positive_curvature(joint[:-1,:-1],HP)
        return H,joint[:-1,-1],repair+lift
    if kind=='DELTA-FUSE':
        effective=HP+.05*np.trace(HP)/len(sP)*np.eye(len(sP))
        delta=np.linalg.solve(effective,np.column_stack((sP,sO)))
        return HP,effective@(delta[:,0]+weight*(delta[:,1]-delta[:,0])),repair
    if kind=='SEPARATELY-PROFILED-SCORE':
        sO=sP if separate is None else separate
    score=sP if kind=='CURVATURE-FUSE' else sP+weight*(sO-sP)
    if kind in ('CURVATURE-FUSE','SCORE-CURVATURE-FUSE'):
        H,repair=positive_curvature(HP+weight[0]*(HO-HP),HP)
        return H,score,repair
    return HP,score,repair


def risk_weights(posterior, observation, reference):
    """Unconstrained scalar risk on training draws, clipped to the declared grid range."""
    difference=observation-posterior
    valid=np.isfinite(reference)&np.isfinite(posterior)&np.isfinite(observation)
    error=np.where(valid,posterior-reference,0.)
    difference=np.where(valid,difference,0.)
    return np.clip(-np.sum(error*difference,axis=0)/np.maximum(np.sum(difference**2,axis=0),1e-30),0,1)


def block_statistics(P,O):
    p=np.array([x.mean(axis=0) for x in np.array_split(P,10)])
    o=np.array([x.mean(axis=0) for x in np.array_split(O,10)])
    p-=p.mean(axis=0)
    o-=o.mean(axis=0)
    return np.mean(p*p,axis=0),np.mean(o*o,axis=0),np.mean(p*o,axis=0)

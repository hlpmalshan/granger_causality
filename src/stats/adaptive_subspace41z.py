"""Observable group evidence and bounded local VARX parameter updates."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, null_space, solve_triangular
from scipy.optimize import lsq_linear

from src.stats import directional_amplitude41r as d, nuisance_amplitude41s as n

RANKS=('POST-GROUP-SCORE','OBS-GROUP-SCORE','POOLED-GROUP-SCORE','FUSED-GROUP-SCORE',
       'CONDITIONAL-GROUP-SCORE','CHANGE-AWARE-GROUP-SCORE')


def groups(post,local,pooled,a,support,compatibility):
    m,width=a.shape
    p=width//m
    G=post[:width,:width]
    matrices=(post,local,pooled)
    gradients=[M[:width,width:]-M[:width,:width]@a.T for M in matrices]
    I=np.eye(width)
    evidence={}
    for i in range(m):
        for j in range(m):
            if i==j:
                continue
            related=np.flatnonzero(support[i]).tolist()+[i]
            nuisance=[col for k in related if k!=j for col in k+m*np.arange(p)]
            D=I[:,j+m*np.arange(p)]
            L=D
            if nuisance:
                N=I[:,nuisance]
                W=N.T@G@N
                ridge=.05*np.trace(W)/len(W)
                L=D-N@cho_solve(cho_factor(W+ridge*np.eye(len(W)),lower=True),N.T@G@D)
            H=d.sym(L.T@G@L)
            hp=H+.05*np.trace(H)/p*np.eye(p)
            score=np.column_stack([L.T@g[:,i] for g in gradients])
            shifts=np.linalg.solve(hp,score)
            sp,sl,sm=score.T
            sf=.8*sp+.2*sm
            change=.8*sp+.2*((1-compatibility)*sl+compatibility*sm)
            agreement=float(sp@sm/max(np.linalg.norm(sp)*np.linalg.norm(sm),1e-30))
            z=d.geometry(H)
            vals=[*np.linalg.norm(score,axis=0),np.linalg.norm(sf),sf@np.linalg.solve(hp,sf),
                  change@np.linalg.solve(hp,change)]
            evidence[i,j]=dict(scores=dict(zip(RANKS,vals)),posterior=shifts[:,0],local=shifts[:,1],pooled=shifts[:,2],
                               agreement=agreement,condition=z['condition'],minimum=z['minimum'],rank=z['rank'],
                               coherence=z['coherence'],uncertainty=float(np.linalg.norm(shifts[:,1]-shifts[:,2])),
                               curvature=hp,coefficient=a[i,j+m*np.arange(p)].copy())
    return evidence


def choose_swap(evidence,support,rank_history,budget=3,row_local=False):
    """A global budget of 20, with an optional same-target constraint."""
    rank=RANKS[-1]
    incoming=[key for key,row in evidence.items() if not support[key] and row['condition']<1e4 and
              row['agreement']>0 and np.linalg.norm(row['pooled'])>=.5*row['uncertainty']]
    incoming=sorted(incoming,key=lambda key:(-evidence[key]['scores'][rank],key))[:budget]
    def protected_value(key):
        row=evidence[key]
        return row['scores'][rank]*(.5+.5*max(0.,row['agreement']))*(.5+.5*rank_history[key])
    for new in incoming:
        outgoing=[key for key in evidence if support[key] and (not row_local or key[0]==new[0])]
        if not outgoing:
            continue
        old=min(outgoing,key=lambda key:(protected_value(key),key))
        if evidence[new]['scores'][rank]>1.10*max(protected_value(old),1e-30):
            return [(new,old)]
    return []


def basis(a,evidence,selected,incoming,dimension,floor,direction_source='fused',incoming_source='fused'):
    result={}
    for key in map(tuple,np.argwhere(selected)):
        i,j=key
        original=a[:,i,j]
        mag=np.linalg.norm(original)
        row=evidence[key]
        if key in incoming and (mag<=floor or incoming_source!='existing'):
            estimate=row['posterior'] if incoming_source=='posterior' else .8*row['posterior']+.2*row['pooled']
            estimate=original+estimate
        else:
            estimate=original
        if np.linalg.norm(estimate)<=1e-12:
            continue
        radial=estimate/np.linalg.norm(estimate)
        orth=null_space(radial[None,:])
        guides=np.column_stack((row['posterior'],row['pooled'],row['local']))
        if direction_source=='posterior':
            guides=guides[:,:1]
        axes,_,_=np.linalg.svd(orth.T@guides,full_matrices=True)
        directions=orth@axes[:,:dimension] if dimension and mag>floor and key not in incoming else orth[:,:0]
        result[key]=np.column_stack((radial,directions))
    return result


def _bounded(H,score,lower,upper,orthogonal):
    anchor=.05*np.trace(H)/len(score)
    effective=H+np.diag(anchor*np.where(orthogonal,5.,1.))
    factor=np.linalg.cholesky(effective)
    target=solve_triangular(factor,score,lower=True)
    fit=lsq_linear(factor.T,target,bounds=(lower,upper),method='bvls',tol=1e-12)
    gradient=effective@fit.x-score
    residual=np.linalg.norm(fit.x-np.clip(fit.x-gradient,lower,upper),np.inf)/max(1.,np.linalg.norm(score,np.inf))
    if not fit.success or residual>1e-8:
        raise ArithmeticError('The bounded subspace solve failed its KKT check')
    return fit.x,residual


def refine(A,post,observation,axes,selected,swaps,floor,radius,radial=.20,orth_weight=.10,
           tau=.20,demotion='soft',direction_only=False):
    """Joint row update, with a conservative box inside the orthogonal trust ball."""
    m=len(selected)
    width=len(A)*m
    GP=post[:width,:width]
    GO=observation[:width,:width]
    a=np.hstack(A)
    proposal=A.copy()
    outgoing={old for _,old in swaps}
    incoming={new for new,_ in swaps}
    for i,j in outgoing:
        proposal[:,i,j]*={'soft':1.,'shrink':.75,'hard':0.}[demotion]
    flat=np.hstack(proposal)
    rows=[]
    for i in range(m):
        keys=[key for key in axes if key[0]==i]
        if not keys:
            continue
        ranges=[]; blocks=[]; lower=[]; upper=[]; weights=[]; orth=[]
        for key in keys:
            j=key[1]; direction=axes[key]
            block=np.zeros((width,direction.shape[1]))
            block[j+m*np.arange(len(A))]=direction
            mag=np.linalg.norm(proposal[:,i,j]); old=proposal[:,i,j]@direction[:,0]
            k=direction.shape[1]-1
            start=len(weights)
            if direction_only and k==0:
                continue
            if not direction_only:
                lower.append(-.75*max(mag,floor) if key not in incoming else -max(0.,old))
                upper.append(2*mag if key not in incoming else .50*max(mag,floor))
                weights.append(radial if np.isscalar(radial) else radial.get(key,.10))
                orth.append(False)
            if k:
                bound=tau*max(mag,floor)/np.sqrt(k)
                lower.extend([-bound]*k); upper.extend([bound]*k)
                weights.extend([orth_weight]*k); orth.extend([True]*k)
            block=block[:,1:] if direction_only else block
            blocks.append(block)
            ranges.append((key,start,len(weights)))
        if not blocks:
            continue
        D=np.column_stack(blocks)
        N=np.eye(width)[:,i+m*np.arange(len(A))]
        residual_p=post[:width,width+i]-GP@flat[i]
        residual_o=observation[:width,width+i]-GO@flat[i]
        sys=n.orthogonal(GP,residual_p,D,N)
        if sys['reason'] or d.eligibility(d.geometry(sys['H']),0.,False):
            continue
        L=D-sys['basis']@cho_solve(sys['chol'],sys['K'].T)
        score=sys['score']+np.asarray(weights)*(L.T@residual_o-sys['score'])
        step,kkt=_bounded(sys['H'],score,np.asarray(lower),np.asarray(upper),np.asarray(orth))
        for key,start,end in ranges:
            i,j=key
            direction=axes[key][:,1:] if direction_only else axes[key]
            previous=proposal[:,i,j].copy()
            next_a=previous+direction@step[start:end]
            if direction_only:
                next_a*=np.linalg.norm(previous)/max(np.linalg.norm(next_a),1e-30)
            proposal[:,i,j]=next_a
            rows.append(dict(target=i,source=j,k=axes[key].shape[1]-1,kkt=kkt,score_norm=np.linalg.norm(score[start:end])))
    changed=selected.copy()
    for key in outgoing:
        changed[key]=True
    np.testing.assert_array_equal(proposal[:,~changed],A[:,~changed])
    for gamma in (1.,.5,.25,.125):
        params=A+gamma*(proposal-A)
        if d.q.var_companion_spectral_radius(params)<radius:
            if direction_only:
                # Interpolation can change the norm. Normalize the accepted
                # trial itself and recheck its stability.
                old=np.linalg.norm(A[:,selected],axis=0)
                new=np.linalg.norm(params[:,selected],axis=0)
                params[:,selected]*=old/np.maximum(new,1e-30)
                if d.q.var_companion_spectral_radius(params)>=radius:
                    continue
            return params,gamma,rows
    return A.copy(),0.,rows

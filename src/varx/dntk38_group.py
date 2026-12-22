"""Exact active/inactive group-Lasso KKT residual at the frozen support threshold."""
import numpy as np
try:
    from numba import njit
except ImportError:
    njit=None


def group_kkt(G,h,theta,groups,penalty):
    residual=G@theta-h; norms=np.array([np.linalg.norm(theta[g]) for g in groups])
    epsilon=max(1e-7,1e-5*float(norms.max())); active=0.; inactive=0.
    for g,norm in zip(groups,norms):
        if norm>epsilon:
            active=max(active,float(np.linalg.norm(residual[g]+penalty*theta[g]/norm)))
        else:
            inactive=max(inactive,max(0.,float(np.linalg.norm(residual[g]))-penalty))
    return max(active,inactive),active,inactive,epsilon


def _certificate_python(G,h,beta,indices,sizes,penalty):
    gradient=G@beta-h; group_norms=np.zeros(len(sizes)); largest=0.
    for k in range(len(sizes)):
        total=0.
        for j in range(sizes[k]):
            total+=beta[indices[k,j]]**2
        group_norms[k]=np.sqrt(total); largest=max(largest,group_norms[k])
    epsilon=max(1e-7,1e-5*largest); active=0.; inactive=0.
    for k in range(len(sizes)):
        total=0.
        for j in range(sizes[k]):
            column=indices[k,j]; residual=gradient[column]
            if group_norms[k]>epsilon:
                residual+=penalty*beta[column]/group_norms[k]
            total+=residual**2
        if group_norms[k]>epsilon:
            active=max(active,np.sqrt(total))
        else:
            inactive=max(inactive,max(0.,np.sqrt(total)-penalty))
    return max(active,inactive)


certificate=njit(cache=True,nogil=True)(_certificate_python) if njit is not None else _certificate_python


def _group_fista_python(G,h,indices,sizes,penalty,initial,step,max_iter,step_tolerance,kkt_tolerance):
    beta=initial.copy(); extrapolated=beta.copy(); momentum=1.; first_iteration=0; first_kkt=np.nan; rejected=0
    samples=np.empty((max_iter//25+3,3)); count=0; last_delta=np.inf; last_kkt=np.inf
    for iteration in range(max_iter):
        candidate=extrapolated-step*(G@extrapolated-h)
        for k in range(len(sizes)):
            total=0.
            for j in range(sizes[k]):
                total+=candidate[indices[k,j]]**2
            norm=np.sqrt(total); shrink=max(0.,1-step*penalty/norm) if norm>0 else 0.
            for j in range(sizes[k]):
                candidate[indices[k,j]]*=shrink
        last_delta=float(np.max(np.abs(candidate-beta)))
        next_momentum=.5*(1.+np.sqrt(1.+4.*momentum**2))
        extrapolated=candidate+((momentum-1.)/next_momentum)*(candidate-beta)
        beta=candidate; momentum=next_momentum
        change=last_delta<step_tolerance
        if change or (first_iteration>0 and (iteration+1-first_iteration)%25==0) or iteration+1==max_iter:
            last_kkt=certificate(G,h,beta,indices,sizes,penalty)
        if change and first_iteration==0:
            first_iteration=iteration+1; first_kkt=last_kkt
            samples[count]=np.array([float(iteration+1),last_delta,last_kkt]); count+=1
        elif first_iteration>0 and (iteration+1-first_iteration)%25==0:
            samples[count]=np.array([float(iteration+1),last_delta,last_kkt]); count+=1
        if change:
            if last_kkt<=kkt_tolerance:
                if count==0 or samples[count-1,0]!=iteration+1:
                    samples[count]=np.array([float(iteration+1),last_delta,last_kkt]); count+=1
                return beta,iteration+1,True,last_kkt,last_delta,rejected,first_iteration,first_kkt,samples[:count]
            rejected+=1
    if count==0 or samples[count-1,0]!=max_iter:
        samples[count]=np.array([float(max_iter),last_delta,last_kkt]); count+=1
    return beta,max_iter,False,last_kkt,last_delta,rejected,first_iteration,first_kkt,samples[:count]


group_fista=njit(cache=True,nogil=True)(_group_fista_python) if njit is not None else _group_fista_python


def trend(samples,tolerance=1e-7):
    values=np.asarray(samples)
    if len(values)<2:
        return 'UNASSESSED'
    window=values[values[:,0]>=values[-1,0]-200]; kkt=window[:,2]
    if len(window)>1 and window[-1,0]-window[0,0]>=200 and np.max(kkt)>tolerance and np.ptp(kkt)/max(abs(kkt[0]),1e-30)<1e-3:
        return 'KKT_STALLED'
    differences=np.diff(kkt)
    if np.all(differences<=0) and kkt[-1]<kkt[0]:
        return 'STEADILY_DECREASING'
    if np.any(differences<0) and np.any(differences>0):
        return 'OSCILLATING'
    return 'INCREASING_OR_FLAT'

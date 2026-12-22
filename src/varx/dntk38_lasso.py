"""38K L1 FISTA: small coefficient changes must also satisfy fixed KKT accuracy."""
import numpy as np
try:
    from numba import njit
except ImportError:
    njit=None


def _lasso_python(G,h,penalty,initial,step,max_iter,step_tolerance,kkt_tolerance):
    beta=initial.copy(); extrapolated=beta.copy(); momentum=1.; rejected=0; last_delta=np.inf; certificate=np.inf
    first_iteration=0; first_kkt=np.nan; samples=np.empty((max_iter//25+3,3)); count=0
    for iteration in range(max_iter):
        gradient=G@extrapolated-h; candidate=extrapolated-step*gradient
        for j in range(len(beta)):
            norm=abs(candidate[j])
            candidate[j]*=max(0.,1-step*penalty/norm) if norm>0 else 0.
        last_delta=float(np.max(np.abs(candidate-beta)))
        next_momentum=.5*(1.+np.sqrt(1.+4.*momentum**2))
        extrapolated=candidate+((momentum-1.)/next_momentum)*(candidate-beta)
        beta=candidate; momentum=next_momentum
        change=last_delta<step_tolerance
        if change or (first_iteration>0 and (iteration+1-first_iteration)%25==0) or iteration+1==max_iter:
            current_gradient=G@beta-h; check=beta-step*current_gradient
            for j in range(len(beta)):
                norm=abs(check[j]); check[j]*=max(0.,1-step*penalty/norm) if norm>0 else 0.
            certificate=float(np.max(np.abs((beta-check)/step)))
        if change and first_iteration==0:
            first_iteration=iteration+1; first_kkt=certificate
            samples[count]=np.array([float(iteration+1),last_delta,certificate]); count+=1
        elif first_iteration>0 and (iteration+1-first_iteration)%25==0:
            samples[count]=np.array([float(iteration+1),last_delta,certificate]); count+=1
        if change:
            if certificate<=kkt_tolerance:
                if count==0 or samples[count-1,0]!=iteration+1:
                    samples[count]=np.array([float(iteration+1),last_delta,certificate]); count+=1
                return beta,iteration+1,True,certificate,last_delta,rejected,first_iteration,first_kkt,samples[:count]
            rejected+=1
    # A budget exhaustion remains a failure even if the last coefficient motion
    # was small. Neither tolerance is relaxed and no approximate fit is returned.
    if count==0 or samples[count-1,0]!=max_iter:
        samples[count]=np.array([float(max_iter),last_delta,certificate]); count+=1
    return beta,max_iter,False,certificate,last_delta,rejected,first_iteration,first_kkt,samples[:count]


lasso_fista_diagnostic=njit(cache=True,nogil=True)(_lasso_python) if njit is not None else _lasso_python


def lasso_fista(*args):
    return lasso_fista_diagnostic(*args)[:6]

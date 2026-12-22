"""Historical standardized group-lasso, with a physical proximal addition.

u = D a, D = sqrt(diag(S_XX/N)). The historical standardized objective f(u)
is retained exactly. The common-scale row objective is (N/q_i)*f(D a).
Adding gamma_i/2 ||a-a_old||^2 therefore adds diagonal
gamma_i*q_i/(N*D^2) in standardized coordinates. Lambda is calculated from
the original standardized cross moment, never from the proximal-shifted RHS.
"""
from src.utils.pm40_environment import configure
configure()
import numpy as np
from src.ssm.em_varx_p_known_c_group_lasso_posterior_moments import (
    solve_standardized_covariance_group_lasso,_group_proximal_gradient_core)
from src.ssm.pm40_moments import recurrent_statistics


def groups(p,m,target):return [np.arange(p,dtype=np.int64)*m+j for j in range(m) if j!=target]


def standardized(G,h,penalty_fraction):
    G=.5*(G+G.T);scale=np.sqrt(np.maximum(np.diag(G),1e-12))
    gram=G/np.outer(scale,scale);gram=.5*(gram+gram.T)
    return gram,h/scale,scale


def objective(a,G,h,group,ridge,penalty_fraction,old=None,gamma=0.,N=1,q=1.):
    gram,cross,scale=standardized(G,h,penalty_fraction);u=a*scale
    lam=penalty_fraction*max((np.linalg.norm(cross[g]) for g in group),default=0.)
    value=.5*u@gram@u-cross@u+.5*np.sum(ridge*u*u)+lam*sum(np.linalg.norm(u[g]) for g in group)
    return float(N/q*value+(.5*gamma*np.sum((a-old)**2) if old is not None else 0.))


def proximal_row(G,h,group,ridge,old,gamma,N,q,cfg):
    gram,cross,scale=standardized(G,h,cfg['lambda_fraction']);u=old*scale
    lam=cfg['lambda_fraction']*max((np.linalg.norm(cross[g]) for g in group),default=0.)
    diagonal=gamma*q/(N*scale**2)
    shifted=cross+diagonal*u;total_ridge=ridge+diagonal
    sizes=np.array([len(g) for g in group],dtype=np.int64)
    indices=np.zeros((len(group),max(sizes,default=1)),dtype=np.int64)
    for j,g in enumerate(group):indices[j,:len(g)]=g
    step=1/max(float(np.linalg.eigvalsh(gram+np.diag(total_ridge)).max()),1e-12)
    beta,iterations,converged=_group_proximal_gradient_core(np.ascontiguousarray(gram),np.ascontiguousarray(shifted),
        np.ascontiguousarray(total_ridge),np.ascontiguousarray(indices),np.ascontiguousarray(sizes),float(lam),
        np.ascontiguousarray(u),float(step),int(cfg['solver_max_iter']),float(cfg['solver_tolerance']))
    return beta/scale,dict(converged=bool(converged),iterations=int(iterations),lambda_effective=float(lam),gamma=float(gamma))


def candidate(param,moments,target,arm,cfg,guard=None):
    p,m,_=param['A'].shape;N=moments['N_eff'];S,H=recurrent_statistics(moments,param['Theta'])
    G=S/N;cross=H/N;old=np.hstack(param['A']);out=old.copy();diagnostics=[]
    ridge=np.full(p*m,cfg['ridge_A']);targets=range(m) if target is None else [target]
    for i in targets:
        if guard:guard()
        group=groups(p,m,i);q=float(param['Q'][i,i]);gamma=0.;doublings=0
        if arm in ('A','B'):
            result=solve_standardized_covariance_group_lasso(G,cross[i],group,cfg['lambda_fraction'],ridge,
                initial_beta=old[i],max_iter=cfg['solver_max_iter'],tol=cfg['solver_tolerance'])
            beta=result['beta'];record=dict(converged=result['converged'],iterations=result['n_iterations'],
                lambda_effective=result['lambda_effective'],gamma=0.)
        else:
            gamma=cfg['gamma_fraction']*float(np.trace(S))/(p*m*q)
            for doublings in range(cfg['maximum_trust_doublings']+1):
                if guard:guard()
                beta,record=proximal_row(G,cross[i],group,ridge,old[i],gamma,N,q,cfg)
                if not record['converged']:raise RuntimeError('Proximal group solver did not converge; no candidate accepted')
                movement=float(np.linalg.norm(beta-old[i])/(1+np.linalg.norm(old[i])))
                if movement<=cfg['trust_radius']:break
                gamma*=2
            else:raise RuntimeError('Trust condition unresolved within numerical doubling cap')
        if not record['converged']:raise RuntimeError('Historical group-lasso solver did not converge; no candidate accepted')
        movement=float(np.linalg.norm(beta-old[i])/(1+np.linalg.norm(old[i])))
        before=objective(old[i],G,cross[i],group,ridge,cfg['lambda_fraction'],old[i],gamma,N,q)
        after=objective(beta,G,cross[i],group,ridge,cfg['lambda_fraction'],old[i],gamma,N,q)
        if not np.isfinite(after) or after>before+1e-8*max(1,abs(before)):
            raise FloatingPointError('Group candidate increased its fixed-posterior objective')
        out[i]=beta;diagnostics.append(dict(target=i,normalized_row_movement=movement,trust_doublings=doublings,
            objective_before=before,objective_after=after,**record))
    return np.asarray(np.split(out,p,axis=1)),diagnostics

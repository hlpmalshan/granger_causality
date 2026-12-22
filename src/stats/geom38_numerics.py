"""Independent finite differences and bounded matrix-free Krylov diagnostics."""
import numpy as np
from scipy.sparse.linalg import LinearOperator,eigs,gmres,ArpackNoConvergence


def directions(layout,seed=3801600,random_count=10,level=5):
    rng=np.random.default_rng(seed);mask=layout.subset(level);items=[]
    for i in range(random_count):items.append((f'RANDOM_{i:02d}',rng.normal(size=layout.dimension)*mask))
    for key,group in layout.groups.items():
        v=group.astype(float)*mask
        if np.any(v):items.append((key,v))
    return [(key,v/np.linalg.norm(v)) for key,v in items]


def validate_jvp(x,layout,map_vector,jvp,cfg,level=5,random_count=10):
    rows=[];passed=True
    for label,v in directions(layout,cfg['direction_seed'],random_count,level):
        derivative=jvp(v);estimates=[];errors=[];branches=[]
        for eps in cfg['jvp_steps']:
            failure=None
            try:
                plus,a=map_vector(x+eps*v);minus,b=map_vector(x-eps*v)
                fd=(plus-minus)/(2*eps);error=float(np.linalg.norm(fd-derivative)/max(1e-14,np.linalg.norm(derivative)))
                branch=a['smooth_branch'] and b['smooth_branch']
            except (np.linalg.LinAlgError,FloatingPointError) as problem:
                fd=np.full_like(x,np.nan);error=float('inf');branch=False;failure=str(problem)
            estimates.append(fd);errors.append(error);branches.append(branch)
            rows.append(dict(direction=label,epsilon=eps,relative_error=error,smooth_branch=branch,level=level,failure=failure))
        agreement=float(np.linalg.norm(estimates[-1]-estimates[-2])/max(np.linalg.norm(estimates[-1]),1e-14))
        # A flat roundoff-limited plateau is a valid stable regime; require the
        # fine regime not to degrade materially from an inaccurate coarse step.
        convergence=errors[-1]<=max(cfg['jvp_error']*.1,errors[0]*1.1)
        okay=all(branches) and max(errors[-2:])<=cfg['jvp_error'] and agreement<=cfg['fd_agreement'] and convergence
        passed &=okay
        for r in rows[-len(cfg['jvp_steps']):]:r.update(direction_passed=okay,fine_step_disagreement=agreement,stable_regime=convergence)
    return dict(passed=bool(passed),rows=rows)


class KrylovBudget(RuntimeError):pass


class Counted:
    def __init__(self,operation,limit):self.operation,self.limit,self.count=operation,limit,0
    def __call__(self,v):
        if self.count>=self.limit:raise KrylovBudget('Frozen matrix-vector product budget exhausted')
        self.count+=1;return self.operation(v)


def eigenmodes(operation,dimension,cfg):
    counted=Counted(operation,cfg['krylov_products']);k=min(12,dimension-2)
    operator=LinearOperator((dimension,dimension),matvec=counted,dtype=float)
    rng=np.random.default_rng(cfg['direction_seed']+1);v0=rng.normal(size=dimension);v0/=np.linalg.norm(v0)
    status='CONVERGED';values=np.array([],complex);vectors=np.empty((dimension,0),complex)
    try:values,vectors=eigs(operator,k=k,which='LM',v0=v0,tol=1e-6,ncv=min(dimension,max(2*k+1,30)),maxiter=500)
    except ArpackNoConvergence as error:
        values,vectors=error.eigenvalues,error.eigenvectors;status='ARPACK_PARTIAL'
    except KrylovBudget:status='KRYLOV_BUDGET_EXHAUSTED'
    rows=[];order=np.argsort(-np.abs(values));values=values[order];vectors=vectors[:,order]
    for i,value in enumerate(values):
        v=vectors[:,i]
        try:
            # Real arithmetic JVPs: explicitly account for each real product.
            product=counted(v.real)+1j*counted(v.imag) if np.any(v.imag) else counted(v.real)
            residual=float(np.linalg.norm(product-value*v)/max(np.linalg.norm(v),1e-14))
        except KrylovBudget:residual=np.nan
        rows.append(dict(mode=i,eigenvalue_real=float(value.real),eigenvalue_imag=float(value.imag),abs_eigenvalue=float(abs(value)),
            eigen_residual=residual,validated=bool(np.isfinite(residual) and residual<=cfg['eigen_residual']),
            mode_type='complex' if abs(value.imag)>1e-8 else ('positive real' if value.real>=0 else 'negative real')))
    complete=status=='CONVERGED' and len(rows)==k and all(r['validated'] for r in rows)
    return dict(rows=rows,values=values,vectors=vectors,status=status,complete=complete,products=counted.count,
                estimated_spectral_radius=float(abs(values[0])) if complete else None,
                nonnormal_transient='UNASSESSED_WITHOUT_TRANSPOSE',left_modes='NOT_IMPLEMENTED_NO_CURRENT_L3_VJP')


def implicit_response(operation,g,cfg):
    counted=Counted(lambda v:v-operation(v),cfg['krylov_products']);n=len(g);history=[];solution=None;status='CONVERGED'
    operator=LinearOperator((n,n),matvec=counted,dtype=float)
    try:
        solution,info=gmres(operator,g,rtol=cfg['gmres_error'],atol=0.,restart=min(40,n),maxiter=500,
                            callback=lambda r:history.append(float(r)),callback_type='pr_norm')
        residual=float(np.linalg.norm(counted(solution)-g));relative=residual/max(np.linalg.norm(g),1e-14)
        if info!=0 or relative>cfg['gmres_error']:status='PROFILE_SENSITIVITY_ILL_CONDITIONED'
    except KrylovBudget:
        residual=relative=np.nan;status='PROFILE_SENSITIVITY_ILL_CONDITIONED'
    passed=status=='CONVERGED' and np.isfinite(relative) and relative<=cfg['gmres_error']
    return dict(solution=solution,passed=bool(passed),status=status,GMRES_iterations=len(history),products=counted.count,
                residual_norm=residual,relative_residual=relative,preconditioner='NONE',residual_history=history,
                condition_proxy=float(np.linalg.norm(solution)/max(np.linalg.norm(g),1e-14)) if solution is not None else None,
                condition_proxy_definition='response amplification ||s||/||g||; not a matrix condition number')


def energies(vector,layout):
    norm=float(np.sum(abs(vector)**2))
    return {key:float(np.sum(abs(vector[mask])**2)/norm) if norm>0 else np.nan for key,mask in layout.groups.items()}


def overlap(mode,direction):
    if np.linalg.norm(direction)==0:return np.nan
    basis=np.column_stack((mode.real,mode.imag)) if np.iscomplexobj(mode) else np.asarray(mode)[:,None]
    u,s,_=np.linalg.svd(basis,full_matrices=False);u=u[:,s>max(s[0],1e-14)*1e-10]
    return float(np.linalg.norm(u.T@direction)/np.linalg.norm(direction))

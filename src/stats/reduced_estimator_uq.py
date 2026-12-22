"""36EC-D numerical operations; the historical estimator and GC are unchanged."""
from itertools import product
import numpy as np
from scipy.linalg import lu_factor, lu_solve, subspace_angles
from src.ssm import vb_fixed_point_tangent as fp
from src.ssm.vb_fixed_point_adjoint import LinearizedSweep
from src.ssm.vb_fixed_point_data_tangent import DataLinearization
from src.ssm.ssm_varx_p_simulator import make_exogenous_regressor
from src.stats.fixed_point_jvp_workflow import model_vector
from src.stats.adjoint_krylov import edge_indices, selector_rhs
from src.stats.edge_orthogonal_uq import sym, simulate_bootstrap_batch


def relative_error(actual, reference):
    return float(np.linalg.norm(actual-reference)/max(np.linalg.norm(reference), 1e-30))


def select_geometry(C, R):
    """One column per observability quartile; minimize coherence, then condition."""
    from src.ssm.synthetic_meg_geometry import geometry_summary
    C = np.asarray(C, float)
    if C.shape != (40, 20):
        raise ValueError("Expected the qualified 40 by 20 lead field")
    white = np.linalg.solve(np.linalg.cholesky(R), C)
    obs = np.sum(white**2, axis=0)
    unit = white/np.sqrt(obs)
    coherence = unit.T@unit
    strata = np.array_split(np.lexsort((np.arange(20), obs)), 4)
    def key(indices):
        selected = np.array(sorted(indices))
        mu = np.max(abs(coherence[np.ix_(selected, selected)]-np.eye(4)))
        return float(mu), float(np.linalg.cond(white[:, selected])), tuple(selected)
    selected = np.array(sorted(min(product(*strata), key=key)))
    summary, reduced_obs, mu = geometry_summary(C[:, selected], R)
    summary.update(selected_columns=','.join(map(str, selected)),
        qualified=bool(summary['rank'] == 4), selection_uses_data_or_truth=False)
    details = [dict(source=i, original_column=int(j), observability=float(reduced_obs[i]),
        original_observability_rank=int(np.where(np.argsort(obs, kind='stable') == j)[0][0])+1,
        max_abs_coherence=float(np.max(abs(np.delete(mu[i], i))))) for i, j in enumerate(selected)]
    return C[:, selected].copy(), summary, details


def context_from_model(model, data):
    u = np.asarray(data['u']).reshape(len(data['y']), -1)
    c = dict(m=model.n_states, p=model.na, nb=model.nb, n_inputs=u.shape[1],
        C=data['C'], R=data['R'], y=data['y'], u=u,
        regressors=np.array([make_exogenous_regressor(u,t,model.nb) for t in range(len(u))]))
    for key in ('a0','b0','diagonal_prior_precision','posterior_jitter','Q_shrinkage_rho',
                'Q_update_damping','Q_floor_mode','Q_floor_value'):
        c[key] = getattr(model,key)
    if c['m'] != 4 or c['p'] != 5 or fp.layout(c)['dimension'] != 108:
        raise ValueError('Reduced experiment must retain m=4, p=5 and the physical 108-state layout')
    return c


def residuals(eta, c, tolerance):
    audit = fp.BranchAudit()
    mapped = fp.primal_T(eta,c,audit)
    rows = []
    for name,b in fp.layout(c)['blocks'].items():
        indices = slice(b['start'],b['stop'])
        absolute = float(np.linalg.norm(eta[indices]-mapped[indices]))
        relative = absolute/max(float(np.linalg.norm(eta[indices])),1e-12)
        rows.append(dict(block=name, absolute_residual=absolute, relative_residual=relative,
            tolerance=tolerance, passed=bool(relative <= tolerance)))
    return rows, audit.classification


def state_matrices(eta, c):
    A,B,Q,_ = fp.unpack(np.asarray(eta),c)
    # unpack represents A and B as target-row, lag-major matrices.
    m,p,nb = c['m'],c['p'],c['nb']
    return (np.asarray(A.value).reshape(m,p,m).transpose(1,0,2),
            np.asarray(B.value).reshape(m,nb,c['n_inputs']).transpose(1,0,2),
            np.diag(np.asarray(Q.value)))


def dense_diagnostics(G, eta, c, seed):
    L = LinearizedSweep(eta,c)
    rng = np.random.default_rng(seed)
    checks = []
    for name,b in [*fp.layout(c)['blocks'].items(),('mixed',dict(start=0,stop=len(eta)))]:
        v=np.zeros(len(eta));v[b['start']:b['stop']]=rng.normal(size=b['stop']-b['start'])
        v /= np.linalg.norm(v)
        forward=relative_error(G@v,fp.jvp_F(eta,v,c))
        reverse=relative_error(G.T@v,L.vjp_F(v))
        checks.append(dict(direction=name,JVP_relative_error=forward,VJP_relative_error=reverse,
            passed=bool(max(forward,reverse)<=1e-10)))
    singular=np.linalg.svd(G,compute_uv=False); eigen=np.linalg.eigvals(G)
    threshold=len(G)*np.finfo(float).eps*singular[0]
    rank=int(np.sum(singular>threshold))
    inverse=lu_solve(lu_factor(G),np.eye(len(G))) if rank==len(G) else None
    solve_error=relative_error(G@inverse,np.eye(len(G))) if inverse is not None else np.inf
    checks.append(dict(direction='inverse',true_solve_residual=solve_error,
        passed=bool(solve_error<=1e-10 and rank==len(G))))
    spectrum=[dict(index=k,singular_value=float(singular[k]),eigen_real=float(eigen[k].real),
        eigen_imag=float(eigen[k].imag),numerical_rank=rank,condition_number=float(singular[0]/singular[-1]),
        nonnormality=float(np.linalg.norm(G.T@G-G@G.T)/max(np.linalg.norm(G)**2,1e-30))) for k in range(len(G))]
    return inverse,checks,spectrum,L


def data_directions(c, seed, count=2):
    rng=np.random.default_rng(seed)
    panel=[]
    for _ in range(count):
        v=rng.normal(size=c['y'].shape)
        panel.append(v/np.sqrt(np.mean(v*v)))
    return panel


def validate_data_jvp(eta,c,cache,panel,epsilons):
    rows=[]
    for k,dy in enumerate(panel):
        analytic=cache.apply(dy)
        fd=[(fp.primal_T(eta,dict(c,y=c['y']+e*dy))-
             fp.primal_T(eta,dict(c,y=c['y']-e*dy)))/(2*e) for e in epsilons]
        stable=[relative_error(fd[i],fd[i+1])<=1e-7 for i in range(len(fd)-1)]
        # The finest member of the first stable adjacent pair is fixed by the grid.
        chosen=next((i+1 for i,ok in enumerate(stable) if ok),None)
        blocks=fp.layout(c)['blocks']
        for i,e in enumerate(epsilons):
            for name,b in [*blocks.items(),('all',dict(start=0,stop=len(eta)))]:
                sl=slice(b['start'],b['stop'])
                error=relative_error(analytic[sl],fd[i][sl])
                rows.append(dict(direction=k,epsilon=e,block=name,relative_error=error,
                    adjacent_relative_difference=relative_error(fd[i],fd[i+1]) if i+1<len(fd) else np.nan,
                    selected_reference=bool(chosen==i),
                    passed=bool(chosen is not None and relative_error(analytic,fd[chosen])<=1e-7)))
    return rows


def fitted_draw(eta,c,seed,zero_mean=False):
    A,B,Q=state_matrices(eta,c)
    if zero_mean: B=np.zeros_like(B)
    return simulate_bootstrap_batch(A,B,Q,c['C'],c['R'],c['u'],[seed])['y'][0]


def perturbation_covariance(forcing, responses, c):
    Sigma=np.cov(np.asarray(forcing),rowvar=False,ddof=1)
    V=np.cov(np.asarray(responses),rowvar=False,ddof=1)
    return sym(Sigma),sym(V)


def covariance_geometry(V, reference):
    V,reference=sym(np.asarray(V)),sym(np.asarray(reference))
    eigen,U=np.linalg.eigh(V); reigen,R=np.linalg.eigh(reference)
    diagonal=np.diag(V); rdiagonal=np.diag(reference)
    def correlation(v):
        s=np.sqrt(np.maximum(np.diag(v),0))
        return np.divide(v,np.outer(s,s),out=np.zeros_like(v),where=np.outer(s,s)>0)
    def effective(e):
        positive=e[e>0];p=positive/max(positive.sum(),1e-30)
        return float(np.exp(-np.sum(p*np.log(p))))
    ratios=np.divide(diagonal,rdiagonal,out=np.full_like(diagonal,np.nan),where=rdiagonal>0)
    eratio=np.divide(eigen,reigen,out=np.full_like(eigen,np.nan),where=reigen>0)
    def finite_stat(values,operation):
        usable=values[np.isfinite(values)]
        return float(operation(usable)) if len(usable) else np.nan
    # A one-dimensional leading eigenspace is reported only at a 10% relative gap.
    identifiable=(len(eigen)>1 and (eigen[-1]-eigen[-2])>.1*abs(eigen[-1]) and
                  (reigen[-1]-reigen[-2])>.1*abs(reigen[-1]))
    return dict(relative_Frobenius_error=relative_error(V,reference),
        trace_ratio=float(np.trace(V)/max(np.trace(reference),1e-30)),
        diagonal_ratio_min=finite_stat(ratios,np.min),diagonal_ratio_median=finite_stat(ratios,np.median),
        diagonal_ratio_max=finite_stat(ratios,np.max),
        correlation_difference=float(np.linalg.norm(correlation(V)-correlation(reference))),
        eigenvalue_ratio_min=finite_stat(eratio,np.min),eigenvalue_ratio_median=finite_stat(eratio,np.median),
        eigenvalue_ratio_max=finite_stat(eratio,np.max),effective_rank=effective(eigen),
        reference_effective_rank=effective(reigen),leading_eigenspace_identifiable=bool(identifiable),
        principal_angle=float(subspace_angles(U[:,-1:],R[:,-1:])[0]) if identifiable else np.nan)


def implicit_validation_gate(records,maximum_error=.05,numerical_floor=1e-6):
    ordered=sorted(records,key=lambda r:r['amplitude'])
    monotone=all(a['relative_error']<b['relative_error'] or a['relative_error']<=numerical_floor
        for a,b in zip(ordered[:-1],ordered[1:]))
    passed=bool(ordered and all(r['refit_valid'] for r in ordered) and
        ordered[0]['relative_error']<=maximum_error and monotone)
    return passed,bool(monotone)


def covariance_summary(V,c):
    rows=[]
    for name,b in [*fp.layout(c)['blocks'].items(),('all',dict(start=0,stop=len(V)))]:
        sub=V[b['start']:b['stop'],b['start']:b['stop']]; eig=np.linalg.eigvalsh(sym(sub))
        rows.append(dict(block=name,trace=float(np.trace(sub)),minimum_eigenvalue=float(eig[0]),
            maximum_eigenvalue=float(eig[-1]),numerical_rank=int(np.linalg.matrix_rank(sub)),
            diagonal_min=float(np.diag(sub).min()),diagonal_max=float(np.diag(sub).max())))
    return rows


def projection_checks(G,inverse,Sigma,V,c):
    rows=[];edge_rows=[]
    for i in range(c['m']):
        for j in range(c['m']):
            if i==j: continue
            R=selector_rhs(c,i,j); Z=inverse.T@R
            projected=Z.T@Sigma@Z; full=R.T@V@R
            error=relative_error(projected,full)
            solve_error=relative_error(G.T@Z,R)
            rows.append(dict(target=i,source=j,relative_error=error,true_adjoint_residual=solve_error,
                passed=bool(max(error,solve_error)<=1e-10)))
            eigen=np.linalg.eigvalsh(sym(full))
            edge_rows.append(dict(target=i,source=j,trace=float(np.trace(full)),
                minimum_eigenvalue=float(eigen[0]),maximum_eigenvalue=float(eigen[-1]),
                numerical_rank=int(np.linalg.matrix_rank(full)),
                diagonal_min=float(np.diag(full).min()),diagonal_max=float(np.diag(full).max())))
    return rows,edge_rows


def mc_comparison(responses,c,levels,center_error=None):
    rows=[]
    for small,large in zip(levels[:-1],levels[1:]):
        a=np.cov(responses[:small],rowvar=False,ddof=1)
        b=np.cov(responses[:large],rowvar=False,ddof=1)
        for i in range(c['m']):
            for j in range(c['m']):
                if i==j: continue
                idx=edge_indices(c,i,j);Va=a[np.ix_(idx,idx)];Vb=b[np.ix_(idx,idx)]
                da,db=np.linalg.eigvalsh(Va),np.linalg.eigvalsh(Vb)
                rows.append(dict(M=small,next_M=large,target=i,source=j,
                    relative_covariance_change=relative_error(Va,Vb),
                    relative_edge_eigenvalue_change=float(np.median(abs(da-db)/np.maximum(abs(db),np.finfo(float).tiny))),
                    relative_edge_eigenvalue_vector_change=relative_error(da,db),
                    relative_diagonal_change=relative_error(np.diag(Va),np.diag(Vb)),
                    group_D2=float(center_error[idx]@np.linalg.solve(Va,center_error[idx])) if center_error is not None else np.nan,
                    next_group_D2=float(center_error[idx]@np.linalg.solve(Vb,center_error[idx])) if center_error is not None else np.nan))
    return rows


def select_mc(rows, levels):
    for M in levels[:-1]:
        part=[r for r in rows if r['M']==M]
        if (part and np.median([r['relative_covariance_change'] for r in part])<=.05 and
            np.median([r['relative_edge_eigenvalue_change'] for r in part])<=.05):
            return M
    return levels[-1]


def spectral_values(eta,c,edges):
    from src.gc.spectral_varx_gc import compute_pairwise_transfer_spectral_gc_diagonal_Q,integrate_spectral_score
    A,_,Q=state_matrices(eta,c)
    if np.any(np.diag(Q)<=0): raise ValueError('Invalid Q for spectral GC')
    omega=np.linspace(0,np.pi,128)
    curve=np.array([compute_pairwise_transfer_spectral_gc_diagonal_Q(A,Q,w) for w in omega])
    return np.array([[integrate_spectral_score(omega,curve[:,i,j])[metric]
        for metric in ('integral','peak')] for i,j in edges])


def spectral_gradient(eta,c,edges,epsilons=(1e-4,3e-5,1e-5)):
    indices=np.r_[np.arange(c['m']**2*c['p']),
        np.arange(fp.layout(c)['blocks']['Q']['start'],fp.layout(c)['blocks']['Q']['stop'])]
    gradients=[]
    for eps in epsilons:
        gradient=np.zeros((len(edges),2,len(eta)))
        for k in indices:
            step=eps*max(1.,abs(eta[k]));v=np.zeros_like(eta);v[k]=step
            gradient[:,:,k]=(spectral_values(eta+v,c,edges)-spectral_values(eta-v,c,edges))/(2*step)
        gradients.append(gradient)
    stable=[relative_error(gradients[k],gradients[k+1])<=1e-5 for k in range(len(gradients)-1)]
    chosen=next((k+1 for k,ok in enumerate(stable) if ok),None)
    return (gradients[chosen] if chosen is not None else None),dict(
        derivative_valid=chosen is not None,selected_epsilon=epsilons[chosen] if chosen is not None else np.nan,
        adjacent_relative_difference_1=relative_error(gradients[0],gradients[1]),
        adjacent_relative_difference_2=relative_error(gradients[1],gradients[2]),
        B_and_alpha_gradients_exactly_zero=True)


def hfd_benchmark(data,folder,digest,root,progress):
    from src.stats.observed_information_fd import (EPSILONS,row_information,certify_information,
        direction_audit,profile_sandwich)
    from src.stats.edge_orthogonal_uq import fisher_row_moments,hac_meat
    from src.stats.edge_uq_validation import smooth_at
    from src.stats.debiasing_operator_geometry import solve_system
    A=np.asarray(data['A']);p,m=A.shape[:2];width=p*m
    score=fisher_row_moments(smooth_at(data),data['u'],A,data['B'],data['Q'])['scores'][:,:,:width]
    covariance=np.zeros((m*width,m*width));delta=np.zeros(m*width);checks=[]
    valid=True
    for i in range(m):
        estimates={e:row_information(data,i,e,folder/f'r{i}',digest,progress,root) for e in EPSILONS}
        cert=certify_information(estimates)
        errors=[relative_error(estimates[e]['likelihood_gradient'],score[i].sum(axis=0)) for e in EPSILONS]
        gradient_valid=any(max(errors[k:k+2])<=1e-4 for k in range(2))
        h=sym(estimates[1e-4]['raw']);g=score[i].sum(axis=0)
        # Independent whole-row scalar likelihood audit includes every lag coordinate.
        progress.heartbeat_enabled=False
        cc,gg=direction_audit(data,i,np.arange(width),estimates,g,
            folder=folder/f'r{i}'/'audit',digest=digest,root=root,likelihood_arithmetic='stable_innovations')
        progress.heartbeat_enabled=True
        directions_valid=all(r['stable_curvature'] for r in cc) and all(r['stable_gradient'] for r in gg)
        correction,solve_audit=solve_system(h,g)
        row_valid=cert['valid'] and gradient_valid and directions_valid and solve_audit['status']=='success'
        record=dict(cert,target=i,gradient_valid=gradient_valid,directions_valid=directions_valid,
            valid=bool(row_valid),score_norm=float(np.linalg.norm(g)))
        checks.append(record)
        if not row_valid: valid=False;continue
        inverse=np.linalg.solve(h,np.eye(width))
        V=sym(inverse@hac_meat(score[i],10)@inverse.T)
        for j in range(m):
            if i==j:continue
            group=np.arange(p)*m+j
            profile=profile_sandwich(score[i],h,group,10)['covariance']
            if relative_error(V[np.ix_(group,group)],profile)>1e-10:
                raise ArithmeticError('HFD full/profile covariance mismatch')
        sl=slice(i*width,(i+1)*width);covariance[sl,sl]=V;delta[sl]=correction
    return dict(valid=bool(valid),A_covariance=covariance,correction=delta,validation=checks)

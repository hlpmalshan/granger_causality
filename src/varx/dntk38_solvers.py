"""Frozen-quadratic sparse updates. No observations, truth, or E-step inputs."""
from src.utils.dntk38_environment import configure
configure()
import time
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import linprog
import clarabel
from src.ssm.em_varx_p_known_c_group_lasso_posterior_moments import _group_proximal_gradient_core
from src.varx.dntk38_lasso import lasso_fista_diagnostic
from src.varx.dntk38_group import group_fista,group_kkt,trend

OLS='PM_OLS'; LASSO='PM_LASSO'; GLASSO='PM_GROUP_LASSO'; DANTZIG='PM_DANTZIG'; GDANTZIG='PM_GROUP_DANTZIG'
METHODS=(OLS,LASSO,GLASSO,DANTZIG,GDANTZIG)
SPARSE=METHODS[1:]; DANTZIGS=(DANTZIG,GDANTZIG)


class SolverFailure(RuntimeError):
    category='38K_IMPLEMENTATION_FAILURE'


def maximum(h,groups,method):
    return float(max(np.linalg.norm(h[g]) for g in groups)) if method in (GLASSO,GDANTZIG) else float(np.max(abs(h)))


def norms(theta,groups):
    return np.array([np.linalg.norm(theta[g]) for g in groups])


def support(theta,groups,relative=1e-5):
    values=norms(theta,groups); epsilon=max(1e-7,relative*float(np.max(values)))
    return values>epsilon,epsilon


def proximal(theta,groups,amount):
    out=theta.copy()
    for g in groups:
        norm=float(np.linalg.norm(out[g])); out[g]*=max(0.,1-amount/norm) if norm>0 else 0.
    return out


def solve(G,h,groups,method,regularization,options,initial=None):
    started=time.perf_counter(); G=np.asarray(G,float); h=np.asarray(h,float); d=len(h)
    if not np.isfinite(G).all() or not np.isfinite(h).all() or regularization<0:
        raise SolverFailure('Nonfinite quadratic or invalid regularization')
    scale=max(1.,maximum(h,groups,method)); tolerance=options['feasibility_relative_tolerance']*scale
    record=dict(method=method,regularization=float(regularization),constraint_scale=scale,
        feasibility_tolerance=tolerance,warm_start_used=False)
    if method in SPARSE and regularization>=maximum(h,groups,method):
        # A feasible zero attains the nonnegative sparsity objective's lower
        # bound. For Lasso this is exactly its zero KKT boundary as well.
        theta=np.zeros(d)
        record.update(solver_name='ANALYTIC_ZERO_OPTIMUM',solver_status='OPTIMAL_ZERO_BOUND',iterations=0,
            primal_objective=0.,max_constraint_violation=0.,analytic_endpoint=True)
    elif method in DANTZIGS and regularization==0:
        theta=cho_solve(cho_factor(G,lower=True),h)
        residual=h-G@theta
        violation=float(np.max(abs(residual))) if method==DANTZIG else float(norms(residual,groups).max())
        record.update(solver_name='ANALYTIC_ZERO_RADIUS_UNIQUE_OLS',solver_status='OPTIMAL_UNIQUE_EQUALITY',iterations=0,
            primal_objective=float(np.sum(abs(theta))) if method==DANTZIG else float(norms(theta,groups).sum()),
            max_constraint_violation=violation,analytic_endpoint=True)
    elif method==OLS:
        theta=cho_solve(cho_factor(G,lower=True),h)
        record.update(solver_name='CHOLESKY_UNREGULARIZED',solver_status='SOLVED',iterations=1,
            primal_objective=float(.5*theta@G@theta-h@theta),max_constraint_violation=float(np.max(abs(h-G@theta))))
    elif method in (LASSO,GLASSO):
        penalty_groups=[np.array([j],dtype=np.int64) for j in range(d)] if method==LASSO else groups
        lengths=np.array([len(g) for g in penalty_groups],dtype=np.int64)
        indices=np.zeros((len(lengths),int(max(lengths))),dtype=np.int64)
        for k,g in enumerate(penalty_groups):
            indices[k,:len(g)]=g
        L=float(np.linalg.eigvalsh(G)[-1]); step=1/max(L,1e-12)
        starting=np.zeros(d) if initial is None else np.array(initial,copy=True)
        if method==LASSO:
            kkt_limit=options['proximal_KKT_relative_tolerance']*max(1.,np.max(abs(h)))
            cap=options.get('lasso_max_iterations',500000)
            theta,iterations,converged,_,delta,rejected,first,first_kkt,trace=lasso_fista_diagnostic(np.ascontiguousarray(G),np.ascontiguousarray(h),
                float(regularization),starting,step,cap,options['proximal_step_tolerance'],kkt_limit)
            record.update(iteration_cap=cap,coefficient_change=delta,coefficient_change_only_stops_rejected=int(rejected),
                KKT_tolerance=kkt_limit,stopping_rule='coefficient change AND unchanged KKT certificate')
        else:
            cap=options['proximal_max_iterations']; kkt_limit=options['proximal_KKT_relative_tolerance']
            theta,iterations,converged,_,delta,rejected,first,first_kkt,trace=group_fista(
                np.ascontiguousarray(G),np.ascontiguousarray(h),np.ascontiguousarray(indices),np.ascontiguousarray(lengths),
                float(regularization),starting,step,cap,options['proximal_step_tolerance'],kkt_limit)
            record.update(iteration_cap=cap,coefficient_change=delta,coefficient_change_only_stops_rejected=int(rejected),
                KKT_tolerance=kkt_limit,stopping_rule='coefficient change AND maximum active/inactive group L2 KKT violation')
        gradient=G@theta-h; prox=proximal(theta-gradient/L,penalty_groups,regularization/L)
        proxy_certificate=float(np.max(abs(L*(theta-prox))))
        certificate=proxy_certificate
        if method==GLASSO:
            certificate,active_kkt,inactive_kkt,epsilon=group_kkt(G,h,theta,groups,regularization)
            record.update(KKT_active=active_kkt,KKT_inactive=inactive_kkt,KKT_support_epsilon=epsilon,
                KKT_definition='max active-group stationarity L2 and inactive-group dual-norm excess')
        record.update(iteration_at_first_change_convergence=int(first),KKT_at_first_change_convergence=float(first_kkt),
            final_iteration=int(iterations),final_KKT=certificate,extra_iterations_after_change_convergence=int(iterations-first) if first else 0,
            convergence_trace=trace.tolist(),KKT_progress_trend=trend(trace,kkt_limit),
            KKT_stalled=trend(trace,kkt_limit)=='KKT_STALLED',proximal_gradient_KKT_proxy=proxy_certificate)
        if not converged or certificate>kkt_limit:
            failure=SolverFailure(f'{method} failed joint coefficient/KKT stopping: iterations={iterations}, KKT={certificate}')
            failure.category='GROUP_LASSO_KKT_NONCONVERGENCE' if method==GLASSO else 'LASSO_KKT_NONCONVERGENCE'
            failure.diagnostics=dict(record,theta=theta.tolist(),method=method,regularization=float(regularization),
                KKT_residual=certificate,coefficient_change=delta)
            raise failure
        penalty=float(sum(np.linalg.norm(theta[g]) for g in penalty_groups))
        record.update(solver_name='GROUP_FISTA_EXACT_KKT_STOP_V3' if method==GLASSO else 'FISTA_SINGLETON_GROUPS_KKT_STOP_V2',
            solver_status='SOLVED_KKT_CERTIFIED',iterations=int(iterations),warm_start_used=initial is not None,
            primal_objective=float(.5*theta@G@theta-h@theta+regularization*penalty),
            max_constraint_violation=0.,KKT_residual=certificate)
    elif method==DANTZIG:
        upper=np.vstack((np.hstack((G,-G)),np.hstack((-G,G))))
        bound=np.r_[h+regularization,regularization-h]
        result=linprog(np.ones(2*d),A_ub=upper,b_ub=bound,bounds=(0,None),method='highs-ds',
            options=dict(primal_feasibility_tolerance=options['LP_tolerance'],dual_feasibility_tolerance=options['LP_tolerance'],
                maxiter=options['LP_max_iterations'],presolve=True))
        if not result.success or result.status!=0:
            raise SolverFailure('Dantzig LP did not solve optimally: '+str(result.message))
        theta=result.x[:d]-result.x[d:]; violation=max(0.,float(np.max(abs(h-G@theta)))-regularization)
        record.update(solver_name='SCIPY_HIGHS_DUAL_SIMPLEX',solver_status='OPTIMAL',iterations=int(result.nit),
            primal_objective=float(np.sum(abs(theta))),max_constraint_violation=violation,
            LP_split_objective=float(result.fun),solver_message=result.message)
    elif method==GDANTZIG:
        ng=len(groups); nv=d+ng; matrices=[]; rhs=[]; cones=[]
        # Exact translation/scaling theta=OLS+tau*delta makes residual SOC
        # radii one, removing h-G*theta cancellation in narrow cones. This
        # changes neither objective nor feasible coefficients.
        center=cho_solve(cho_factor(G,lower=True),h)
        center_residual=h-G@center
        for k,g in enumerate(groups):
            # Slack = [t_g, theta_g] lies in SOC.
            block=np.zeros((len(g)+1,nv)); block[0,d+k]=-1.; block[1:,g]=-regularization*np.eye(len(g))
            matrices.append(sparse.csc_matrix(block)); rhs.extend(np.r_[0.,center[g]]); cones.append(clarabel.SecondOrderConeT(len(g)+1))
        for g in groups:
            # Slack = [tau, h_g-G_g theta] lies in SOC.
            block=np.zeros((len(g)+1,nv)); block[1:,:d]=G[g]
            matrices.append(sparse.csc_matrix(block)); rhs.extend(np.r_[1.,center_residual[g]/regularization])
            cones.append(clarabel.SecondOrderConeT(len(g)+1))
        settings=clarabel.DefaultSettings(); settings.verbose=False; settings.max_threads=1
        settings.direct_solve_method='qdldl'; settings.max_iter=options['SOCP_max_iterations']
        settings.tol_gap_abs=settings.tol_gap_rel=settings.tol_feas=options['SOCP_tolerance']
        solver=clarabel.DefaultSolver(sparse.csc_matrix((nv,nv)),np.r_[np.zeros(d),np.ones(ng)],
            sparse.vstack(matrices,format='csc'),np.array(rhs),cones,settings)
        solution=solver.solve()
        if str(solution.status)!='Solved':
            raise SolverFailure('Group Dantzig requires full-accuracy Solved status: '+str(solution.status)+
                f'; primal={solution.r_prim}; dual={solution.r_dual}; gap={abs(solution.obj_val-solution.obj_val_dual)}')
        theta=center+regularization*np.array(solution.x[:d]); violation=max(0.,max(np.linalg.norm((h-G@theta)[g]) for g in groups)-regularization)
        record.update(solver_name='CLARABEL_0.11.1_QDLDL_SOCP',solver_status=str(solution.status),iterations=int(solution.iterations),
            primal_objective=float(norms(theta,groups).sum()),max_constraint_violation=float(violation),
            conic_primal_objective=float(solution.obj_val),conic_dual_objective=float(solution.obj_val_dual),
            conic_primal_residual=float(solution.r_prim),conic_dual_residual=float(solution.r_dual),
            exact_reparameterization='theta=OLS+tau*delta; all residual SOC radii one',
            warm_start_note='Clarabel default Python API has no supplied primal warm start; fixed model solved at full accuracy')
    else:
        raise ValueError('Unregistered frozen M-step')
    if not np.isfinite(theta).all() or record['max_constraint_violation']>tolerance:
        raise SolverFailure('Unqualified/nonfinite '+method+' solution: '+str(record))
    record.update(relative_constraint_violation=record['max_constraint_violation']/scale,solver_runtime=time.perf_counter()-started)
    return dict(theta=theta,row=record)

"""Restart-boundary resumable GMRES with original-equation residual checks."""
import time
import numpy as np
from scipy.sparse.linalg import LinearOperator,gmres


def edge_indices(context,target,source):
    m,p=context["m"],context["p"]
    if not (0<=target<m and 0<=source<m) or target==source:
        raise ValueError("A directed off-diagonal edge is required")
    return target*p*m+np.arange(p)*m+source


def selector_rhs(context,target,source):
    from src.ssm.vb_fixed_point_tangent import layout
    out=np.zeros((layout(context)["dimension"],context["p"]))
    out[edge_indices(context,target,source),np.arange(context["p"])]=1.
    return out


def solve_rhs(matvec,rhs,settings,precondition=None,resume=None,save=None,progress=None):
    """Run one GMRES restart at a time; completed restart iterates are atomic units.

    Internal residual history is labeled as preconditioned relative residual.
    Every restart and the final solution get an explicit unpreconditioned check.
    A resumed run starts from exactly the last saved restart boundary.
    """
    rhs=np.asarray(rhs,float)
    d=len(rhs); denominator=max(1.,np.linalg.norm(rhs))
    state={"x":np.zeros(d),"iterations":0,"restarts":0,"operator_calls":0,
           "preconditioner_calls":0,"wall_seconds":0.,"CPU_seconds":0.,"history":[],
           "true_residual":float(np.linalg.norm(rhs)/denominator),"done":False,"status":"running"} if resume is None else resume
    if state["done"]: return state
    if np.linalg.norm(rhs)==0:
        state.update(done=True,status="converged",true_residual=0.,internal_residual=0.,solution_norm=0.,rhs_norm=0.)
        if save is not None: save(state)
        return state
    def counted(x):
        state["operator_calls"]+=1
        return matvec(x)
    def counted_preconditioner(x):
        state["preconditioner_calls"]+=1
        return precondition(x)
    operator=LinearOperator((d,d),matvec=counted,dtype=np.float64)
    M=None if precondition is None else LinearOperator((d,d),matvec=counted_preconditioner,dtype=np.float64)
    while state["iterations"]<settings["max_iterations"]:
        start=time.perf_counter(); cpu=time.process_time()
        history=[]
        remaining=settings["max_iterations"]-state["iterations"]
        restart=min(settings["restart"],remaining)
        x,info=gmres(operator,rhs,x0=state["x"],M=M,rtol=settings["internal_rtol"],atol=0.,
                     restart=restart,maxiter=1,callback=lambda residual:history.append(float(residual)),callback_type="pr_norm")
        # Never qualify from a preconditioned/internal residual alone.
        residual=float(np.linalg.norm(counted(x)-rhs)/denominator)
        for value in history:
            state["iterations"]+=1
            state["history"].append({"iteration":state["iterations"],"restart":state["restarts"]+1,
                "internal_preconditioned_relative_residual":value,"true_residual_at_restart_end":None})
        state["restarts"]+=1
        state["restart_count"]=max(0,state["restarts"]-1)
        state["history"].append({"iteration":state["iterations"],"restart":state["restarts"],
            "internal_preconditioned_relative_residual":history[-1] if history else None,
            "true_residual_at_restart_end":residual})
        state["x"]=x; state["true_residual"]=residual
        state["internal_residual"]=history[-1] if history else residual
        state["wall_seconds"]+=time.perf_counter()-start; state["CPU_seconds"]+=time.process_time()-cpu
        state["last_solver_info"]=int(info)
        if residual<=settings["true_residual_tolerance"]:
            state.update(done=True,status="converged")
        elif len(history)==0 or not np.isfinite(residual):
            state.update(done=True,status="breakdown_or_nonfinite")
        elif state["iterations"]>=settings["max_iterations"]:
            state.update(done=True,status="iteration_budget_exhausted")
        state["solution_norm"]=float(np.linalg.norm(x)); state["rhs_norm"]=float(np.linalg.norm(rhs))
        values=[h["true_residual_at_restart_end"] for h in state["history"] if h["true_residual_at_restart_end"] is not None]
        state["maximum_true_residual"]=max([float(np.linalg.norm(rhs)/denominator),*values])
        state["maximum_internal_residual"]=max([h["internal_preconditioned_relative_residual"] for h in state["history"] if h["internal_preconditioned_relative_residual"] is not None],default=0.)
        state["stagnation_indicator"]=bool(len(values)>=3 and values[-1]>=.99*values[-3])
        if save is not None: save(state)
        if progress is not None: progress(state)
        if state["done"]: break
    return state

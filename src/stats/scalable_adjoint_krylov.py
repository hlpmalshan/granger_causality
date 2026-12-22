"""Physical-residual checked GMRES/installed GCROT with atomic CU boundaries."""
import copy
import time
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres, gcrotmk


def check_recycle(state, operator_digest):
    if state is not None and state["operator_digest"] != operator_digest:
        raise ValueError("Recycle operator/network/scaling/preconditioner digest mismatch")


def solve_scaled_rhs(physical_operator, rhs, scales, precondition, settings,
                     operator_digest, recycle_dimension=0, resume=None, recycle=None,
                     save=None, progress=None):
    """GMRES uses left inverse preconditioning; GCROT uses library right M.

    Both solve D G.T D^-1 x=D r and return z=D^-1 x. Each GCROT call
    performs one outer cycle, with at most 40 new inner vectors and a total
    400-inner-step cap. SciPy's appended (None,x) is removed; genuine (C,U)
    pairs remain valid and are saved together with x at every safe boundary.
    """
    rhs, scales = np.asarray(rhs), np.asarray(scales)
    check_recycle(recycle, operator_digest)
    d = len(rhs)
    if resume is None:
        state = {"x": np.zeros(d), "iterations": 0, "cycles": 0, "operator_calls": 0,
                 "preconditioner_calls": 0, "wall_seconds": 0., "CPU_seconds": 0.,
                 "history": [], "done": False, "status": "running", "operator_digest": operator_digest,
                 "CU": copy.deepcopy(recycle["CU"]) if recycle else [], "true_residual": 1.}
    else:
        state = resume
        check_recycle(state, operator_digest)
    if state["done"]:
        return state
    def operator(x):
        state["operator_calls"] += 1
        return scales*physical_operator(x/scales)
    def inverse(x):
        state["preconditioner_calls"] += 1
        return precondition(x)
    A = LinearOperator((d, d), matvec=operator, dtype=float)
    M = LinearOperator((d, d), matvec=inverse, dtype=float)
    scaled_rhs = scales*rhs
    while state["iterations"] < settings["max_iterations"]:
        start, cpu = time.perf_counter(), time.process_time()
        remaining = settings["max_iterations"]-state["iterations"]
        residual_history = []
        if recycle_dimension:
            # scipy expands inner length by k-len(CU); compensate explicitly.
            extra = max(recycle_dimension-len(state["CU"]), 0)
            inner = min(settings["restart"], remaining)
            k = min(recycle_dimension, max(inner-1, 0))
            extra = max(k-len(state["CU"]), 0)
            before = state["preconditioner_calls"]
            x, info = gcrotmk(A, scaled_rhs, x0=state["x"], M=M,
                rtol=settings["internal_rtol"], atol=0., maxiter=1,
                m=max(1, inner-extra), k=k, CU=state["CU"], discard_C=False, truncate="oldest")
            iterations = state["preconditioner_calls"]-before
            state["CU"] = [(c, u) for c, u in state["CU"] if c is not None][-recycle_dimension:]
        else:
            x, info = gmres(A, scaled_rhs, x0=state["x"], M=M,
                rtol=settings["internal_rtol"], atol=0., restart=min(settings["restart"], remaining),
                maxiter=1, callback=lambda r: residual_history.append(float(r)), callback_type="pr_norm")
            iterations = len(residual_history)
        # This is the only stopping/qualification residual; scaling cannot hide it.
        z = x/scales
        state["operator_calls"] += 1
        rho = float(np.linalg.norm(physical_operator(z)-rhs)/max(1., np.linalg.norm(rhs)))
        state["x"], state["z"] = x, z
        state["iterations"] += iterations
        state["cycles"] += 1
        state["true_residual"] = rho
        state["history"].append({"cycle": state["cycles"], "iterations": state["iterations"],
            "true_physical_residual": rho, "internal_residual": residual_history[-1] if residual_history else None,
            "operator_calls": state["operator_calls"], "recycle_vectors": len(state["CU"])})
        state["wall_seconds"] += time.perf_counter()-start
        state["CPU_seconds"] += time.process_time()-cpu
        state["last_solver_info"] = int(info)
        if rho <= settings["true_residual_tolerance"]:
            state.update(done=True, status="converged")
        elif iterations == 0 or not np.isfinite(rho):
            state.update(done=True, status="breakdown_or_nonfinite")
        elif state["iterations"] >= settings["max_iterations"]:
            state.update(done=True, status="iteration_budget_exhausted")
        if save is not None:
            save(state)
        if progress is not None:
            progress(state)
        if state["done"]:
            break
    return state

"""36EC-B guard: explicit operators/Krylov allowed, fitting/inference forbidden."""
from contextlib import contextmanager
import sys
from unittest.mock import patch
import numpy as np


@contextmanager
def adjoint_guard():
    audit={"primal_sweep_calls":0,"JVP_calls":0,"VJP_calls":0,"linearization_builds":0,
        "fitting_attempts":0,"optimization_attempts":0,"finite_difference_attempts":0,
        "dense_production_Jacobian_attempts":0,"inverse_attempts":0,"HFD_attempts":0,
        "FFBS_Louis_attempts":0,"inference_covariance_HAC_attempts":0,"blocked_calls":[]}
    previous=sys.getprofile()
    def reject(kind,name):
        audit[kind]+=1; audit["blocked_calls"].append(name)
        raise RuntimeError("36EC-B prohibits "+name)
    def profile(frame,event,arg):
        if event=="call":
            path=frame.f_code.co_filename.replace("\\","/"); name=frame.f_code.co_name
            if name=="<module>": return
            if "/src/ssm/" in path and (name=="fit" or name.startswith("continue_vb")):
                reject("fitting_attempts",path+":"+name)
            if "/scipy/optimize/" in path and name in ("minimize","least_squares","root","fmin","differential_evolution"):
                reject("optimization_attempts",path+":"+name)
            if ("/src/ssm/" in path or "/src/stats/" in path) and ("ffbs" in name.lower() or "louis" in name.lower()):
                reject("FFBS_Louis_attempts",path+":"+name)
            if path.endswith(("observed_information_fd.py","likelihood_curvature_diagnostic.py","joint_edge_curvature.py")):
                reject("HFD_attempts",path+":"+name)
            if path.endswith(("edge_orthogonal_uq.py","edge_uq_reporting.py","edge_score_multiplier.py","scalable_debiased_varx_network.py")):
                reject("inference_covariance_HAC_attempts",path+":"+name)
            if name in ("jacobian","jacrev","jacfwd","hessian","approx_fprime","approx_derivative"):
                reject("finite_difference_attempts" if "approx" in name else "dense_production_Jacobian_attempts",path+":"+name)
            if path.endswith("vb_fixed_point_tangent.py") and name in ("primal_T","jvp_T"):
                key="primal_sweep_calls" if name=="primal_T" else "JVP_calls"; audit[key]+=1
                if audit["JVP_calls"]>100: reject("dense_production_Jacobian_attempts","hidden production forward basis sweep")
            if path.endswith("vb_fixed_point_adjoint.py"):
                if name=="_build": audit["linearization_builds"]+=1
                if name=="vjp_T" and "self" in frame.f_locals: audit["VJP_calls"]+=1
        if previous is not None: previous(frame,event,arg)
    def check_shape(shape):
        if isinstance(shape,(tuple,list)) and len(shape)>=2 and abs(shape[-1]-2460)<=32 and abs(shape[-2]-2460)<=32:
            reject("dense_production_Jacobian_attempts","allocate approximately d-by-d array")
    def allocation(original):
        def wrapped(shape,*args,**kwargs):
            check_shape(shape); return original(shape,*args,**kwargs)
        return wrapped
    def eye(original):
        def wrapped(N,M=None,*args,**kwargs):
            check_shape((N,N if M is None else M)); return original(N,M,*args,**kwargs)
        return wrapped
    def inverse(original):
        def wrapped(a,*args,**kwargs):
            if np.shape(a)[-2:]==(2460,2460): reject("inverse_attempts","production matrix inverse")
            return original(a,*args,**kwargs)
        return wrapped
    with patch.object(np,"zeros",allocation(np.zeros)),patch.object(np,"empty",allocation(np.empty)),\
         patch.object(np,"ones",allocation(np.ones)),patch.object(np,"full",allocation(np.full)),\
         patch.object(np,"eye",eye(np.eye)),patch.object(np.linalg,"inv",inverse(np.linalg.inv)):
        sys.setprofile(profile)
        try: yield audit
        finally: sys.setprofile(previous)

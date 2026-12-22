"""Bounded 36EC-A computation guard: sweeps permitted, fitting/inference forbidden."""
from contextlib import contextmanager
import sys
from unittest.mock import patch
import numpy as np


@contextmanager
def validation_guard(dimension=2460, max_primal=12, max_jvp=40):
    audit={"primal_sweep_calls":0,"JVP_calls":0,"finite_difference_attempts":0,
           "dense_Jacobian_attempts":0,"fitting_calls":0,"blocked_calls":[],
           "production_dimension":dimension,"maximum_primal_calls":max_primal,"maximum_JVP_calls":max_jvp}
    previous=sys.getprofile()
    def reject(path,name,kind):
        audit[kind]+=1; audit["blocked_calls"].append(path+":"+name)
        raise RuntimeError("36EC-A prohibits "+path+":"+name)
    def profile(frame,event,arg):
        if event=="call":
            path=frame.f_code.co_filename.replace("\\","/"); name=frame.f_code.co_name
            if "/src/ssm/" in path and (name=="fit" or name.startswith("continue_vb")):
                reject(path,name,"fitting_calls")
            banned=("observed_information_fd.py","likelihood_curvature_diagnostic.py","joint_edge_curvature.py",
                    "edge_orthogonal_uq.py","edge_uq_reporting.py","scalable_debiased_varx_network.py")
            if path.endswith(banned) and name not in ("<module>","<listcomp>","<genexpr>"):
                reject(path,name,"finite_difference_attempts" if "fd" in path or "curvature" in path else "fitting_calls")
            if name in ("jacobian","jacrev","jacfwd","hessian"):
                reject(path,name,"dense_Jacobian_attempts")
            if path.endswith("vb_fixed_point_tangent.py") and name in ("primal_T","jvp_T"):
                key="JVP_calls" if name=="jvp_T" else "primal_sweep_calls"
                audit[key]+=1
                limit=max_jvp if key=="JVP_calls" else max_primal
                if audit[key]>limit: raise RuntimeError("Bounded direction/sweep budget exceeded")
        if previous is not None: previous(frame,event,arg)
    def allocation(original):
        def wrapped(shape,*args,**kwargs):
            if isinstance(shape,(tuple,list)) and tuple(shape)==(dimension,dimension):
                reject("numpy","allocate_d_by_d","dense_Jacobian_attempts")
            return original(shape,*args,**kwargs)
        return wrapped
    def eye(original):
        def wrapped(N,M=None,*args,**kwargs):
            if N==dimension and (M is None or M==dimension):
                reject("numpy","eye_d_by_d","dense_Jacobian_attempts")
            return original(N,M,*args,**kwargs)
        return wrapped
    with patch.object(np,"zeros",allocation(np.zeros)),patch.object(np,"empty",allocation(np.empty)),\
         patch.object(np,"ones",allocation(np.ones)),patch.object(np,"full",allocation(np.full)),\
         patch.object(np,"eye",eye(np.eye)):
        sys.setprofile(profile)
        try: yield audit
        finally: sys.setprofile(previous)

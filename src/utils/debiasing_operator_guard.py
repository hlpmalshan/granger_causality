"""36EB guard extends the frozen 36EA guard without editing historical code."""
from contextlib import contextmanager
import sys
from src.utils.center_geometry_guard import forbidden_call


@contextmanager
def prohibit_expensive_computations():
    previous=sys.getprofile()
    audit={"new_HFD_directions":0,"new_VB_fits":0,"new_FFBS_trajectories":0,
        "new_central_finite_differences":0,"new_Kalman_RTS_evaluations":0,"blocked_calls":[]}
    def check(frame,event,arg):
        if event == "call":
            path=frame.f_code.co_filename.replace("\\","/")
            name=frame.f_code.co_name
            extra=("/src/ssm/" in path and (name.startswith("_update_") or name == "smooth"))
            extra |= path.endswith("/edge_orthogonal_uq.py") and name == "all_edge_sandwich"
            if extra or forbidden_call(path,name):
                audit["blocked_calls"].append(path+":"+name)
                raise RuntimeError("36EB forbids expensive computation: "+path+":"+name)
        if previous is not None:previous(frame,event,arg)
    sys.setprofile(check)
    try:yield audit
    finally:sys.setprofile(previous)

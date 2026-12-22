"""Fail before entering expensive model computations, including imported aliases."""
from contextlib import contextmanager
import sys


def forbidden_call(filename, name):
    path = filename.replace("\\","/").lower()
    if name == "<module>":return False
    if "/src/ssm/" in path:
        if "kalman" in path:return True
        if name in ("fit","_update_A","_update_B","_update_Q","_update_alpha") or name.startswith("continue_"):
            return True
    if path.endswith("/observed_information_fd.py"):
        return name not in ("relative_error",)
    if path.endswith("/likelihood_curvature_diagnostic.py"):return True
    if path.endswith("/edge_uq_validation.py"):return True
    if path.endswith("/observed_information_workflow.py"):
        return name in ("load_source","old_information","calculate_row","primary_network","secondary_network","louis_diagnostic","run","bq_model")
    if path.endswith("/edge_orthogonal_uq.py"):
        return name in ("fisher_row_moments","joint_ffbs_cached","complete_row_scores","local_louis_information",
                        "all_edge_sandwiches","orthogonal_edge","simulate_bootstrap_batch","hac_meat")
    if path.endswith("/meg_leadfield_qualification.py"):return name == "local_uq"
    return False


@contextmanager
def prohibit_expensive_computations():
    previous = sys.getprofile()
    audit = {"guard_enabled":True,"expensive_calls":0,"blocked_calls":[],
             "policy":"No fits, parameter updates, Kalman/RTS, FFBS/Louis, HFD/finite differences or likelihood/score evaluations"}
    def check(frame,event,arg):
        if event == "call" and forbidden_call(frame.f_code.co_filename,frame.f_code.co_name):
            label = f"{frame.f_code.co_filename}:{frame.f_code.co_name}"
            audit["blocked_calls"].append(label)
            raise RuntimeError(f"36EA forbids expensive computation: {label}")
        if previous is not None:previous(frame,event,arg)
    sys.setprofile(check)
    try:
        yield audit
    finally:
        sys.setprofile(previous)

"""36EC-D permits tiny dense/FD validation and refits, forbids scale-up."""
from contextlib import contextmanager
import sys


@contextmanager
def reduced_guard():
    counts=dict(fits=0,continuations=0,state_JVP=0,data_JVP=0,VJP=0,
        dense_columns=0,large_scale_attempts=0,solver_engineering_attempts=0,blocked_calls=[])
    previous=sys.getprofile()
    def reject(kind,name):
        counts[kind]+=1;counts['blocked_calls'].append(name)
        raise RuntimeError('36EC-D prohibits '+name)
    def profile(frame,event,arg):
        if event=='call':
            path=frame.f_code.co_filename.replace('\\','/');name=frame.f_code.co_name
            if name=='<module>': return
            if path.endswith(('scalable_adjoint_krylov.py','scalable_adjoint_preconditioning.py','scalable_adjoint_workflow.py')):
                reject('solver_engineering_attempts',path+':'+name)
            if path.endswith('vb_ard_varx_ssm_bq_controls.py') and name=='fit':
                if frame.f_locals['self'].n_states>4: reject('large_scale_attempts','large VB fit')
                counts['fits']+=1
            if path.endswith('vb_ard_bq_continuation.py') and name=='continue_vb_ard_bq_fit':
                if frame.f_locals['model'].n_states>4: reject('large_scale_attempts','large VB continuation')
                counts['continuations']+=1
            if path.endswith('vb_fixed_point_tangent.py') and name=='jvp_T':
                if frame.f_locals['context']['m']>4: reject('large_scale_attempts','large JVP')
                counts['state_JVP']+=1
            if path.endswith('vb_fixed_point_data_tangent.py') and name=='apply': counts['data_JVP']+=1
            if path.endswith('vb_fixed_point_adjoint.py') and name=='vjp_T':
                if frame.f_locals['self'].m>4: reject('large_scale_attempts','large VJP')
                counts['VJP']+=1
        if previous: previous(frame,event,arg)
    sys.setprofile(profile)
    try: yield counts
    finally: sys.setprofile(previous)

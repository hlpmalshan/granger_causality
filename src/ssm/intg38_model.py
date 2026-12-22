"""Only the frozen offdiagonal kernel changes; all TRF/EM/Q routines are inherited."""
import numpy as np
from src.ssm.trfb38_model import make_model as baseline_model
from src.ssm.gp_group_ard import GPGroupARD,lag_kernel

M0='BASELINE_IND_TRF_Q010'
M1='GP_TRF_Q010'


def make_model(data,method,config,q_method,monitor,support=None,guard=None):
    if support is not None or method not in (M0,M1) or q_method!='Q_FIX_010':
        raise ValueError('38E permits only two dense cold-start Q_FIX_010 primary methods')
    model=baseline_model(data,'IND-DENSE',config,q_method,monitor,guard=guard)
    if method==M1:
        # Reuse the qualified Experiment-37 kernel constructor and initialization
        # of its precision/log determinant, rather than reimplementing GP-ARD.
        prototype=GPGroupARD(na=model.na,nb=model.nb,C=model.C,B_matrices=model.B_matrices,
            Q=model.Q,R=model.R,kernel=lag_kernel(5,4.,.6),max_iter=model.max_iter,
            a0=model.a0,b0=model.b0,diagonal_prior_precision=model.diagonal_prior_precision,
            posterior_jitter=model.posterior_jitter)
        for field in ('kernel','kernel_chol','kernel_precision','kernel_logdet','independent'):
            setattr(model,field,getattr(prototype,field))
    if model.diagonal_prior_precision!=1e-4 or model.a0!=.001 or model.b0!=.001:
        raise ValueError('Historical self precision/ARD hyperprior changed')
    model.integrated_method_=method
    return model

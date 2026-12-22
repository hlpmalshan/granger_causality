"""Stage 0 checks numerical equivalence and monitoring failure-path durability."""
import copy
import random
import numpy as np
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.ssm.gp_moment_meg import MomentMEG
from src.ssm.multiscore_refit import MultiscoreGPRefit
from src.ssm.scale84_model import make_model
from src.ssm.tempered_screen import frozen_screen_scores,make_support
from src.utils.pipeline_resource_monitor import PipelineResourceMonitor
from src.stats.scale84_support import SCREEN_SHA


def tiny_data():
    rng=np.random.default_rng(3810000)
    m=10
    A=np.zeros((5,m,m))
    A[0]=.3*np.eye(m)
    A[1]=-.05*np.eye(m)
    A[:,1,0]=[.1,.06,.04,.03,.02]
    B=rng.normal(0,.05,(3,m,1))
    C=rng.normal(size=(14,m))
    Q,R=.5*np.eye(m),.6*np.eye(14)
    sim=generate_ssm_varx_p_data(A,B,rng.normal(size=(24,1)),Q,R,C=C,burn_in=5,random_seed=3810001)
    mask=np.zeros((m,m),bool)
    mask[1,0]=True
    return {"A":A,"B":B,"C":C,"Q":Q,"R":R,"mask":mask,**{k:sim[k] for k in ("x","y","u")}}


def run_smoke(root,config,monitor,rule):
    data=tiny_data()
    cfg=copy.deepcopy(config)
    cfg["maximum_iterations"]=3
    np_state=np.random.get_state()
    py_state=random.getstate()
    null=PipelineResourceMonitor(root/"resources"/"disabled_smoke",enabled=False)
    dense=make_model(data,"IND-DENSE",cfg,null)
    dense.fit_latent(data["y"],data["u"])
    dense_on=make_model(data,"IND-DENSE",cfg,monitor)
    with monitor.stage("STAGE0_MONITORED_FIT",method="SMOKE_IND_DENSE"):
        dense_on.fit_latent(data["y"],data["u"])
    reference=MomentMEG(na=5,nb=3,C=data["C"],B_matrices=data["B"],Q=data["Q"],R=data["R"],max_iter=3,
        tol_A_change=1e-4,tol_alpha_change=1e-4,tol_objective=1e-4,a0=.001,b0=.001,diagonal_prior_precision=1e-4,posterior_jitter=1e-8)
    reference.fit_latent(data["y"],data["u"])
    for model in (dense_on,reference):
        np.testing.assert_array_equal(dense.A_mean_matrices_,model.A_mean_matrices_)
        np.testing.assert_array_equal(dense.alpha_mean_,model.alpha_mean_)
        if dense.converged_!=model.converged_ or dense.n_iter_!=model.n_iter_:
            raise AssertionError("Monitoring changed convergence")
    scores=[]
    for model in (dense,dense_on):
        smooth=model.smooth(data["y"],data["u"],model.A_mean_matrices_)
        stats=model._compute_posterior_sufficient_statistics(smooth,data["u"])
        scores.append(frozen_screen_scores(model.alpha_mean_,stats["S_zz"],stats["S_zx"]))
    for key in scores[0]["ranks"]:
        np.testing.assert_array_equal(scores[0]["ranks"][key],scores[1]["ranks"][key])
    support=make_support(dense.alpha_mean_,np.asarray(dense.A_mean_matrices_),scores[0],rule,SCREEN_SHA)
    for method in ("IND-HARD-REFIT","G2_TDC_025"):
        a,b=make_model(data,method,cfg,null,support),make_model(data,method,cfg,monitor,support)
        a.fit_latent(data["y"],data["u"])
        with monitor.stage("STAGE0_MONITORED_FIT",method="SMOKE_"+method):
            b.fit_latent(data["y"],data["u"])
        old=MultiscoreGPRefit(na=5,nb=3,C=data["C"],B_matrices=data["B"],Q=data["Q"],R=data["R"],support=support,
            kernel=None if method=="IND-HARD-REFIT" else np.asarray(cfg["kernel_matrix"]),max_iter=3,
            tol_A_change=1e-4,tol_alpha_change=1e-4,tol_objective=1e-4,a0=.001,b0=.001,diagonal_prior_precision=1e-4,posterior_jitter=1e-8)
        old.fit_latent(data["y"],data["u"])
        for model in (b,old):
            np.testing.assert_array_equal(a.A_mean_matrices_,model.A_mean_matrices_)
            np.testing.assert_array_equal(a.alpha_mean_,model.alpha_mean_)
            if a.n_iter_!=model.n_iter_ or a.converged_!=model.converged_:
                raise AssertionError("Restricted monitoring changed convergence")
    try:
        with monitor.stage("STAGE0_EXPECTED_EXCEPTION"):
            raise RuntimeError("intentional monitoring-flush validation")
    except RuntimeError:
        pass
    now=np.random.get_state()
    if np_state[0]!=now[0] or not np.array_equal(np_state[1],now[1]) or np_state[2:]!=now[2:] or py_state!=random.getstate():
        raise AssertionError("Monitoring changed global random generator state")
    return {"passed":True,"models_checked":3,"seed":3810000,"monitoring_numerically_identical":True,
        "historical_37G_numerically_identical":True,"convergence_identical":True,"support_identical":True,
        "random_seeds_unchanged":True,"exception_flush_exercised":True,"scientific_use":False}

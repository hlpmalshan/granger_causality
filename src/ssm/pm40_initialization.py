"""Historical cold A, with controlled perturbations independent of truth."""
import copy
import numpy as np
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.hybrid_gp_refit import array_hash


def initializations(p=5,m=20,du=1):
    base=np.zeros((p,m,m));base[0]=.35*np.eye(m);base[1]=-.05*np.eye(m)
    starts=[];records=[]
    for start,seed in enumerate((None,101,202)):
        delta=np.zeros_like(base)
        if seed is not None:
            noise=np.random.default_rng(seed).normal(size=base.shape)
            delta=.05*np.linalg.norm(base)*noise/np.linalg.norm(noise)
        factor=1.;A=base+delta
        while var_companion_spectral_radius(A)>=.95:
            factor*=.5
            if factor<2.**-60:raise ValueError('Could not construct stable controlled initialization')
            A=base+factor*delta
        starts.append(dict(A=A,Theta=np.zeros((m,du,4)),Q=.5*np.eye(m)))
        records.append(dict(start=start,seed=seed,requested_relative_perturbation=0. if seed is None else .05,
            actual_relative_perturbation=float(np.linalg.norm(A-base)/np.linalg.norm(base)),perturbation_scale=factor,
            spectral_radius=float(var_companion_spectral_radius(A)),A_SHA256=array_hash(A)))
    return starts,records


def for_stage(starts,stage,start,oracle_nuisance=None):
    param=copy.deepcopy(starts[start])
    if stage=='I':
        if oracle_nuisance is None:raise ValueError('Stage I needs the explicitly authorized true B/Q')
        param['Theta']=oracle_nuisance['Theta'].copy();param['Q']=oracle_nuisance['Q'].copy()
    return param

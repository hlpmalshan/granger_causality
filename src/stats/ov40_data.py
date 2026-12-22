"""Independent observable trials, with a separate post-freeze test path."""
import numpy as np
from src.stats.ov40_support import system,system_key,historical,unit
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.stats.rhoc38_data import paired_input
from src.ssm.hybrid_gp_refit import array_hash
from src.ssm.pm40_moments import observed_inputs

def parameters(seed):
    root,key=system(seed)
    data=historical(root,key)['data']
    keys=('A','B','C','R','Q','Theta_true','mask')
    return {k:data[k] for k in keys}

def trials(root,cfg,digest,seed,rho,role,guard=None):
    if role=='test':
        frozen=unit(root,digest,'CONFIRMATION_FREEZE')
        if frozen is None or len(frozen['selections'])!=36:
            raise ValueError('Test generation requires all 36 frozen confirmation selections')
        if seed not in cfg['confirmation']:
            raise ValueError('Development systems do not generate test trials')
    roles={'train':0,'validation':1,'test':2}
    def generate():
        true=parameters(seed)
        values=[]
        for i in range(1 if role=='train' else 3):
            if guard:
                guard()
            serial=np.random.SeedSequence([cfg['trial_master_seed'],seed,round(rho*100),roles[role],i])
            si,sp,sv=map(int,serial.generate_state(3,dtype=np.uint64))
            burn=cfg['burn_in']
            u=paired_input(1000+burn,rho,cfg['stimulus_variance'],si)
            sim=generate_ssm_varx_p_data(true['A'],true['B'],u,true['Q'],true['R'],C=true['C'],burn_in=burn,random_seed=sp)
            noise=np.random.default_rng(sv).multivariate_normal(np.zeros(40),true['R'],size=1000)
            data=dict(true,u=sim['u'],x=sim['x'],y=sim['x']@true['C'].T+noise,input_prehistory=u[burn-20:burn])
            row=dict(seed=seed,rho=rho,role=role,trial=i,stimulus_seed=si,process_seed=sp,measurement_seed=sv,
                **{k+'_SHA256':array_hash(data[k]) for k in ('A','B','C','R','Q','u','x','y')})
            values.append(dict(data=data,observed=observed_inputs(data),manifest=row))
        return values
    return unit(root,digest,f'TRIAL_{system_key(seed,rho)}_{role}',generate)

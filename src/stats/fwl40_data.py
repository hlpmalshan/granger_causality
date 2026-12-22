"""Reuse archived mechanism trials and generate disjoint prospective trials."""
import json
import numpy as np
from src.stats.fwl40_support import ROOT37,ROOT38,REQUESTED,DEV,RET,PC,system_key,unit,jobs
from src.stats.ov40_support import unit as old_unit
from src.ssm.gp_ard_simulation import generalized_network
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.stats.rhoc38_data import paired_input
from src.ssm.trfb38_basis import gaussian_basis,reconstruct_B
from src.ssm.hybrid_gp_refit import array_hash
from src.ssm.pm40_moments import observed_inputs

def parent(cfg,key):
    return old_unit(PC,cfg['parent_digest'],key)

def historical_parameters(cfg,seed):
    data=parent(cfg,f'TRIAL_{system_key(seed,0.)}_train')[0]['data']
    return {k:data[k] for k in ('A','B','Theta_true','Q','C','R','mask')}

def generated(seed,template):
    setup=json.loads((ROOT37/'experiment_config.json').read_text())
    basis_config=json.loads((ROOT38/'experiment_config.json').read_text())
    A,mask,audit=generalized_network(20,seed,5,setup['lag_extension'])
    rng=np.random.default_rng(seed+19)
    short=np.asarray([rng.normal(0,scale,(20,1)) for scale in setup['B_scales']])
    energy=np.linalg.norm(short,axis=(0,2))
    theta=np.zeros((20,1,4))
    rng=np.random.default_rng(seed+basis_config['Theta_truth_seed_offset'])
    basis=gaussian_basis()
    for source in range(20):
        if energy[source]==0:
            continue
        while True:
            candidate=rng.normal(size=(1,1,4))
            norm=np.linalg.norm(reconstruct_B(candidate,basis))
            if np.isfinite(norm) and norm>=1e-8:
                theta[source]=candidate[0]*(energy[source]/norm)
                break
    B=reconstruct_B(theta,basis)
    if np.sum(B[3:]**2)/np.sum(B**2)<1e-8:
        raise FloatingPointError('Historical long-lag TRF degeneracy gate')
    return dict(A=A,mask=mask,B=B,Theta_true=theta,C=template['C'],R=template['R'],
        Q=setup['Q_true_scalar']*np.eye(20)),audit

def prospective(cfg):
    template=historical_parameters(cfg,370102)
    systems={};rejected=[];accepted=[]
    for requested in REQUESTED:
        seed=max(requested,accepted[-1]+1) if accepted else requested
        while True:
            try:
                data,audit=generated(seed,template)
            except (ValueError,FloatingPointError) as error:
                rejected.append(dict(seed=seed,requested_seed=requested,reason=str(error)))
                seed+=1
            else:
                break
        systems[str(seed)]=dict(data=data,audit=dict(audit,requested_seed=requested,seed=seed))
        accepted.append(seed)
    return dict(systems=systems,seeds=accepted,rejections=rejected)

def trials(root,cfg,digest,seed,rho,role,guard=None):
    if role=='test':
        networks=unit(root,digest,'NETWORKS')['seeds']
        frozen=unit(root,digest,'CONFIRMATION_FREEZE')
        if seed not in networks or frozen is None or len(frozen['selections'])!=len(jobs('CONF',networks)):
            raise ValueError('Prospective test access requires the complete 40D confirmation freeze')
    key=f'TRIAL_{system_key(seed,rho)}_{role}'
    def generate():
        if seed in DEV+RET and rho in (0.,.95):
            original=parent(cfg,key)
            return [dict(t,manifest=dict(t['manifest'],origin='EXACT_40C_RETROSPECTIVE')) for t in original]
        if seed in DEV+RET:
            true=historical_parameters(cfg,seed)
        else:
            true=unit(root,digest,'NETWORKS')['systems'][str(seed)]['data']
        role_index={'train':0,'validation':1,'test':2}[role]
        values=[]
        for index in range(1 if role=='train' else 3):
            if guard:
                guard()
            sequence=np.random.SeedSequence([cfg['trial_master_seed'],seed,round(rho*100),role_index,index])
            si,sp,sv=map(int,sequence.generate_state(3,dtype=np.uint64))
            burn=cfg['burn_in']
            u=paired_input(1000+burn,rho,cfg['stimulus_variance'],si)
            sim=generate_ssm_varx_p_data(true['A'],true['B'],u,true['Q'],true['R'],C=true['C'],burn_in=burn,random_seed=sp)
            noise=np.random.default_rng(sv).multivariate_normal(np.zeros(40),true['R'],size=1000)
            data=dict(true,u=sim['u'],x=sim['x'],y=sim['x']@true['C'].T+noise,input_prehistory=u[burn-20:burn])
            manifest=dict(seed=seed,rho=rho,role=role,trial=index,stimulus_seed=si,process_seed=sp,measurement_seed=sv,
                origin='NEW_40D',**{k+'_SHA256':array_hash(data[k]) for k in ('A','B','C','R','Q','u','x','y')})
            values.append(dict(data=data,observed=observed_inputs(data),manifest=manifest))
        return values
    return unit(root,digest,key,generate)

"""41A source lineage, matched posterior representations and checkpoint work."""
import json
import time
from pathlib import Path
from unittest.mock import patch

import src.utils.fwl40_environment as env

ROOT = env.native('results/experiment_41a_sparse_identifiability')
PARENT = env.native('results/experiment_40h')
SCALE = env.native('results/experiment_37j_full_production_84x155')
DESIGN = Path('experiments/experiment_41a/config.json')
native = env.native
with patch.object(env, 'native', lambda p: ROOT if str(p).endswith(
        'experiment_40e_observable_trajectory_stabilization') else native(p)):
    from src.stats import trajectory40_data as engine
from src.stats.trajectory40_fit import spectra
from src.stats.trajectory40_workflow import evaluate
from src.stats.fwl40_jobs import full_sweep
from src.stats.gp_moment_meg_support import file_hash
from src.stats.rhoc38_data import paired_input
from src.ssm.bq38_moments import posterior_moments
from src.ssm.gp_ard_simulation import generalized_network
from src.ssm.ncyw38_likelihood import observed_loglikelihood
from src.ssm.ov40_innovations import features
from src.ssm.pm40_initialization import initializations
from src.ssm.pm40_moments import observed_inputs, smooth
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.ssm.trfb38_basis import gaussian_basis, reconstruct_B, trf_drive
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import unit
from src.utils.restart38_environment import verify_threads
from src.stats import sparse41_geometry as geo
import numpy as np
import pandas as pd
import psutil


def jobs(cfg, stage):
    for kind, seeds in cfg['stages'][stage].items():
        for seed in seeds:
            for rho in cfg['rho']:
                yield dict(stage=stage, kind=kind, seed=seed, rho=rho)


def key(job):
    return f"{job['stage']}_{job['kind']}_{job['seed']}_r{round(job['rho']*100):03d}"


def source_signature(path, name):
    return json.loads((path/'artifacts'/f'{name}.sha256.json').read_text())['SHA256']


def trial_name(item):
    return f"TRIAL_{item['seed']}_r{round(item['rho']*100):03d}_train"


def archive_name(item, sweep):
    return f"STATE_CONF_{item['seed']}_r{round(item['rho']*100):03d}_s0_0.25_{sweep:03d}"


def configuration():
    cfg = json.loads(DESIGN.read_text())
    archive = json.loads((PARENT/'experiment_config.json').read_text())
    pdigest = configuration_digest(archive)
    if json.loads((PARENT/'_COMPLETED.json').read_text())['configuration_digest'] != pdigest:
        raise ValueError('40H completion does not match its saved configuration')
    cfg.update(parent_digest=pdigest, numerical=archive['numerical'],
        n_frequencies=archive['n_frequencies'], burn_in=archive['burn_in'],
        stimulus_variance=archive['stimulus_variance'])
    cfg['scale_digest'] = configuration_digest(json.loads((SCALE/'experiment_config.json').read_text()))
    cfg['scale_geometry_sha'] = source_signature(SCALE,cfg['scale_geometry_artifact'])
    cfg['archive_hashes'] = {}
    for stage in cfg['stages']:
        for item in jobs(cfg,stage):
            if item['kind']=='archived':
                names = [trial_name(item)] + [archive_name(item,s) for s in cfg['archive_sweeps']]
                cfg['archive_hashes'].update({n:source_signature(PARENT,n) for n in names})
    files = sorted(Path('src/stats').glob('sparse41_*.py'))
    files += sorted(Path('experiments/experiment_41a').glob('*.py'))
    files += [Path(p) for p in cfg['source_files']]
    cfg['code'] = {p.as_posix():file_hash(p) for p in files}
    return cfg


def historical(cfg, name):
    if source_signature(PARENT,name)!=cfg['archive_hashes'][name]:
        raise ValueError(f'Frozen 40H source changed: {name}')
    return unit(PARENT,cfg['parent_digest'],name)


def generated(cfg, item):
    m, ny, T, p = cfg['generated'][item['kind']]
    seed, rho = item['seed'], item['rho']
    if source_signature(SCALE,cfg['scale_geometry_artifact']) != cfg['scale_geometry_sha']:
        raise ValueError('Frozen scale geometry changed')
    if item['kind']=='large':
        geom = unit(SCALE,cfg['scale_digest'],cfg['scale_geometry_artifact'])['data']
        C, R = geom['C'][:ny,:m].copy(), geom['R'][:ny,:ny].copy()
    else:
        rng = np.random.default_rng(seed+100)
        C = rng.normal(0,1/np.sqrt(ny),(ny,m))
        C /= np.median(np.linalg.norm(C,axis=0))
        R = cfg['R_scalar']*np.eye(ny)
    A, mask, audit = generalized_network(m,seed,p,cfg['lag_extension'])
    basis = gaussian_basis()
    rng = np.random.default_rng(seed+19)
    energy = np.linalg.norm([rng.normal(0,s,(m,1)) for s in cfg['B_scales']],axis=(0,2))
    theta = np.random.default_rng(seed+cfg['theta_seed_offset']).normal(size=(m,1,basis.shape[1]))
    theta *= (energy/np.linalg.norm(reconstruct_B(theta,basis),axis=(0,2)))[:,None,None]
    B, Q = reconstruct_B(theta,basis), cfg['Q_scalar']*np.eye(m)
    burn = cfg['burn_in']
    si, sp, sv = map(int,np.random.SeedSequence([cfg['master_seed'],seed]).generate_state(3,dtype=np.uint64))
    u = paired_input(T+burn,rho,cfg['stimulus_variance'],si)
    sim = generate_ssm_varx_p_data(A,B,u,Q,R,C=C,burn_in=burn,random_seed=sp)
    x = sim['x']
    noise = np.random.default_rng(sv).multivariate_normal(np.zeros(ny),R,size=T)
    data = dict(A=A, mask=mask, Theta_true=theta, B=B, Q=Q, C=C, R=R, x=x,
        y=x@C.T+noise, u=sim['u'], input_prehistory=u[burn-20:burn])
    return dict(data=data, observed=observed_inputs(data),
                manifest=dict(seed=seed,rho=rho,stimulus_seed=si,process_seed=sp,measurement_seed=sv,**audit))


def data_for(root, digest, cfg, item):
    if item['kind']=='archived':
        return historical(cfg, trial_name(item))[0]
    return unit(root,digest,key(item)+'_DATA',lambda:generated(cfg,item))


def post_representations(obs, param, phi, guard):
    p, m, _ = param['A'].shape
    raw = drive_smoother(obs['y'],trf_drive(param['Theta'],phi),param['A'],
                        obs['C'],param['Q'],obs['R'],guard=guard)
    sm = raw['smoother']
    mean = sm['x_smooth'][:,:m].copy()
    np.testing.assert_allclose(sm['x_smooth'][p-1:-1],
        geo.design(mean,phi,p)[:,:p*m],rtol=2e-7,atol=2e-8)
    # Slice at p-1 since the inherited moments start at t=1. This gives
    # exactly the same t=p,...,T-1 window as the explicit ORACLE-X design.
    matched = posterior_moments({'smoother':{k:v[p-1:] for k,v in sm.items()}},phi[p-1:],1,m)
    post, mean_rep = geo.packed(matched), geo.explicit(mean,phi,p)
    cov = sm['P_smooth']
    lag = sm['P_lag_one']
    n = matched['N_eff']
    expected = (cov[p-1:-1].mean(axis=0),lag[p:,:m].mean(axis=0),cov[p:,:m,:m].mean(axis=0))
    actual = (post[0][:p*m,:p*m]-mean_rep[0][:p*m,:p*m],
              post[1][:,:p*m]-mean_rep[1][:,:p*m],post[2]-mean_rep[2])
    for a,b in zip(actual,expected):
        np.testing.assert_allclose(a,b,rtol=2e-7,atol=2e-8)
    np.testing.assert_allclose(post[0][:,p*m:],mean_rep[0][:,p*m:],rtol=2e-7,atol=2e-8)
    np.testing.assert_allclose(post[1][:,p*m:],mean_rep[1][:,p*m:],rtol=2e-7,atol=2e-8)
    # Louis compares the full transition likelihood (including early states).
    full = matched['S_XX'].copy()
    for t in range(p-1):
        s = sm['x_smooth'][t]
        full += cov[t] + np.outer(s,s)
    return mean, mean_rep, post, full, raw['log_likelihood'], n


def end_parameters(root,digest,cfg,item,obs,guard):
    if item['kind']=='archived':
        return [(s,historical(cfg,archive_name(item,s))) for s in cfg['archive_sweeps']]
    p, m = cfg['generated'][item['kind']][3],obs['C'].shape[1]
    def initial():
        return initializations(p,m,obs['u'].shape[1])[0][0]
    post = None
    def trajectory(s, previous):
        nonlocal post
        param = previous['param']
        # The baseline retains its original 1..T-1 estimation window.
        if post is None:
            post = smooth(obs,param,guard)
        param, post, _, rejections = full_sweep(obs,param,post,'FWL',cfg['numerical'],guard)
        return dict(param=param,rejected=bool(rejections),sweep=s)
    name = key(item)
    states = [unit(root,digest,name+'_FIT_000',lambda:dict(param=initial(),sweep=0,rejected=False))]
    for s in range(1,max(cfg['generated_sweeps'])+1):
        states.append(unit(root,digest,f'{name}_FIT_{s:03d}',lambda:trajectory(s,states[-1])))
    return [(s,states[s]) for s in cfg['generated_sweeps']]


def directions(g, mask, estimated, scores, p, tol):
    """Deterministic within-row directions picked from diagnostics only."""
    m = len(mask)
    true_edges = np.argwhere(mask)
    missed = np.argwhere(mask & ~estimated)
    # Allocate one row per diagnostic, retaining up to two orthogonal contrasts.
    for label, edges in [('active',true_edges),('missed',missed)]:
        if len(edges):
            i,j = edges[np.lexsort((edges[:,1],edges[:,0],-scores[tuple(edges.T)]))[0]]
            yield label, int(i), [int(j)]
    pair = None
    groups = list(np.arange(m*p).reshape(p,m).T)
    coherence,_ = geo.block_pairs(g[:p*m,:p*m],groups,tol)
    for i in range(m):
        ac,ic = np.flatnonzero(mask[i]),np.flatnonzero(~mask[i] & (np.arange(m)!=i))
        if len(ac) and len(ic):
            links = coherence[np.ix_(ac,ic)]
            if np.isfinite(links).any():
                a,b = np.unravel_index(np.nanargmax(links),links.shape)
                row = (links[a,b],i,int(ac[a]),int(ic[b]))
                if pair is None or row[0]>pair[0]:
                    pair = row
    if pair is not None:
        yield 'coherent_pair_weak', pair[1], list(pair[2:])


def information(obs, param, phi, full, mask, estimated, g, baseline, cfg, guard):
    p,m,_ = param['A'].shape
    drive = trf_drive(param['Theta'],phi)
    def likelihood(A):
        return observed_loglikelihood(obs['y'],drive,A,obs['C'],param['Q'],obs['R'],guard)
    np.testing.assert_allclose(likelihood(param['A']),baseline,rtol=1e-10,atol=1e-8)
    strengths = np.linalg.norm(param['A'],axis=0)
    result = []
    for label,target,sources in directions(g,mask,estimated,strengths,p,cfg['tolerance']):
        ids = np.concatenate([np.arange(p)*m+j for j in sources])
        matrix = full[np.ix_(ids,ids)]/param['Q'][target,target]
        values,vectors = np.linalg.eigh(geo.sym(matrix))
        # Weakest and strongest complete-information directions within the selected groups.
        basis = vectors[:,[0,-1]]
        delta = np.zeros((2,p,m,m))
        for j,column in enumerate(ids):
            delta[:,column//m,target,column%m] = basis[j,:]
        complete = basis.T @ matrix @ basis
        steps = []
        for h in cfg['information_steps']:
            def fd(direction):
                return -(likelihood(param['A']+h*direction)+likelihood(param['A']-h*direction)-2*baseline)/h**2
            a,b,c = fd(delta[0]),fd(delta[1]),fd(delta.sum(axis=0)/np.sqrt(2))
            cross = c-.5*(a+b)
            steps.append(np.array([[a,cross],[cross,b]]))
        observed = steps[-1]
        difference = np.linalg.norm(observed-steps[0])/max(np.linalg.norm(observed),1.)
        eig = np.linalg.eigvalsh(observed)
        missing = complete-observed
        fraction = np.linalg.eigvalsh((missing/np.sqrt(np.diag(complete))) /
                                     np.sqrt(np.diag(complete))[:,None])
        result.append(dict(subspace=label,target=target,sources=','.join(map(str,sources)),
            complete_min=values[0],complete_max=values[-1],observed_min=eig[0],observed_max=eig[-1],
            observed_condition=np.linalg.cond(observed), negative_eigenvalues=int((eig<0).sum()),
            missing_min=fraction[0],missing_max=fraction[-1],
            weak_direction_missing_fraction=missing[0,0]/complete[0,0],
            strong_direction_missing_fraction=missing[1,1]/complete[1,1],
            step_disagreement=difference,reliable=bool(difference<=cfg['information_agreement']),
            information_scope='conditional_B_Q_C_R', method='observed_finite_difference_Louis_difference',
            matrix_complete=complete.ravel().tolist(),matrix_observed=observed.ravel().tolist()))
    return result


def resource_guard():
    if psutil.virtual_memory().available < 768 * 2**20:
        raise MemoryError('41A paused below 768 MiB available physical memory. Resume after freeing RAM.')


def run_job(root, digest, cfg, item):
    verify_threads()
    resource_guard()
    start = time.perf_counter()
    task = key(item)
    trial = data_for(root,digest,cfg,item)
    data,obs = trial['data'],trial['observed']
    p,m,_ = data['A'].shape
    phi = features(obs)
    ref = dict(A=data['A'],Theta=data['Theta_true'],Q=data['Q'])
    mask = data['mask'].copy()
    np.fill_diagonal(mask,False)
    gc = unit(root,digest,task+'_TRUE_GC',lambda:spectra(ref,cfg))
    states = end_parameters(root,digest,cfg,item,obs,resource_guard)
    meta = dict(**item,job=task,Mx=m,My=len(data['C']),T=len(phi),p=p,N_eff=len(phi)-p,
                estimator='40H scalar FWL eta=0.25' if item['kind']=='archived' else '40D FWL eta=0.25',
                geometry_window='t=p..T-1; original fit t=1..T-1')
    def output(rep,name,param,sweep):
        t = time.perf_counter()
        diagnostics,gn,support = geo.diagnose(rep,param,ref,mask,cfg['tolerance'],item['seed'],
                                              cfg['matched_random_supports'])
        tables = {k:pd.DataFrame(rows).assign(representation=name,sweep=sweep,**meta)
                  for k,rows in diagnostics.items()}
        return dict(tables=tables,gram=rep[0],cross=rep[1],response=rep[2],normalized=gn,
                    support=support,wall_seconds=time.perf_counter()-t)
    def reference():
        # With an archived data series there is no latent prehistory. All four
        # geometries therefore omit the same p early transitions.
        rep = geo.explicit(data['x'],phi,p)
        X = geo.design(data['x'],phi,p)
        target = data['x'][p:]
        shifted = p-1
        # Independent inherited moment path on the explicit oracle design.
        z = np.vstack([X[:1,:p*m],X[:,:p*m]])
        z[0:-1] = X[:,:p*m]
        z[1:,:m] = target
        np.testing.assert_allclose(z[:-1],X[:,:p*m])
        zero = np.broadcast_to(0.,(len(z),p*m,p*m))
        moments = posterior_moments({'smoother':dict(x_smooth=z,P_smooth=zero,
            P_lag_one=zero[:,:m])},phi[shifted:],1,m)
        for a,b in zip(rep,geo.packed(moments)):
            np.testing.assert_allclose(a,b,atol=2e-9,rtol=2e-9)
        _,_,oracle,_,_,_ = post_representations(obs,ref,phi,resource_guard)
        anchor = states[-1][1]['param']  # fixed evaluation support/reference across the trajectory
        return [output(rep,'ORACLE-X',anchor,-1),output(oracle,'ORACLE-POST',anchor,-1)]
    unit(root,digest,task+'_ORACLE',reference)
    for sweep,state in states:
        def calculate():
            t = time.perf_counter()
            param = state['param']
            mean, mean_rep, post_rep, full, ll, _ = post_representations(obs,param,phi,resource_guard)
            if 'state_mean' in state:
                np.testing.assert_allclose(mean,state['state_mean'],rtol=2e-7,atol=2e-8)
            em = output(mean_rep,'EST-MEAN',param,sweep)
            ep = output(post_rep,'EST-POST',param,sweep)
            metrics = evaluate(param,mean,spectra(param,cfg),data,gc)
            metrics.update(state_NRMSE=np.sqrt(metrics['state_NMSE']),observed_loglik=ll,
                           loglik_per_observation=ll/len(phi),**meta,sweep=sweep)
            z = geo.design(mean,phi,p)
            a = np.hstack(param['A'])
            self_mask = np.tile(np.eye(m,dtype=bool),(1,p))
            metrics.update(self_drive_RMS=np.sqrt(np.mean((z[:,:p*m]@(a*self_mask).T)**2)),
                cross_drive_RMS=np.sqrt(np.mean((z[:,:p*m]@(a*~self_mask).T)**2)),
                exogenous_drive_RMS=np.sqrt(np.mean(trf_drive(param['Theta'],phi)[p:]**2)))
            info = []
            if item['kind']!='large' and sweep in (states[0][0],states[-1][0]):
                info = [dict(v,**meta,sweep=sweep) for v in information(obs,param,phi,full,mask,
                       ep['support'],post_rep[0],ll,cfg,resource_guard)]
            return dict(estimate=[em,ep],recovery=metrics,information=info,
                        wall_seconds=time.perf_counter()-t)
        unit(root,digest,f'{task}_S{sweep:03d}',calculate)
    return dict(**meta,manifest=trial['manifest'],wall_seconds=time.perf_counter()-start,
                worker_peak_RSS=getattr(psutil.Process().memory_info(),'peak_wset',None))


def execute_job(root,digest,cfg,item):
    return unit(root,digest,key(item)+'_DONE',lambda:run_job(root,digest,cfg,item))

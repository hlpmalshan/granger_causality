"""Historical-stream common prefixes and exact historical T-specific IND fits."""
import copy
import json
from pathlib import Path
import numpy as np
from src.stats.plik38_support import *
from src.stats.rhoc38_data import paired_input
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.ssm.intg38_model import make_model,M0
from src.ssm.restart38_model import ConvergenceFailure
from src.ssm.hybrid_gp_refit import array_hash
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model


def common_prefix(data,item,cfg):
    n,r,rho=case(item); oldcfg=cfg['baseline_configuration']; burn=oldcfg['inherited']['burn_in']
    # Use the already pinned38L seed record, not an unpinned ancestor config.
    records=json.loads((LROOT/'edge_intervention_manifest.json').read_text())
    seed_record=next(row for row in records if case(row)==case(item))
    seeds={name:int(seed_record[name]) for name in ('input_seed','process_seed','observation_seed')}
    def generate(offset):
        u=paired_input(2000+burn,rho,oldcfg['stimulus_target_variance'],seeds['input_seed']+offset)
        raw=generate_ssm_varx_p_data(data['A'],data['B'],u,data['Q'],data['R'],C=data['C'],burn_in=burn,random_seed=seeds['process_seed']+offset)
        noise=np.random.default_rng(seeds['observation_seed']+offset).multivariate_normal(np.zeros(len(data['C'])),data['R'],2000)
        return {**data,'u':raw['u'],'x':raw['x'],'y':raw['x']@data['C'].T+noise,'input_prehistory':u[burn-20:burn].copy()}
    result=generate(0)
    errors={name+'_prefix_error':float(np.linalg.norm(result[name][:1000]-data[name])/max(np.linalg.norm(data[name]),np.finfo(float).tiny)) for name in ('x','u','y')}
    reuse=all(v<1e-12 for v in errors.values()) and np.array_equal(result['input_prehistory'],data['input_prehistory'])
    if not reuse:
        result=generate(cfg['independent_panel_seed_offset'])
    return dict(completed=True,data=result,prefix_errors=errors,T_PANEL_REUSES_HISTORICAL_PREFIX=bool(reuse),
        independent_panel_seed_offset=0 if reuse else cfg['independent_panel_seed_offset'],seeds=seeds,
        array_SHA256={name:array_hash(value) for name,value in result.items() if isinstance(value,np.ndarray)})


def slice_data(value,T):
    return {name:array[:T].copy() if name in ('x','u','y') else array for name,array in value['data'].items()}


def baseline(root,digest,item,T,cfg,monitor,guard,progress):
    k=key(*case(item)); common=unit(root,digest,'COMMON_'+k); data=slice_data(common,T)
    if T==1000 and common['T_PANEL_REUSES_HISTORICAL_PREFIX']:
        return dict(completed=True,converged=True,param=parameters(old('B_'+k)),history=[],T=T,
            status='REUSED_EXACT_HISTORICAL_IND',T_PANEL_REUSES_HISTORICAL_PREFIX=True)
    path=filesystem_path(root)/'checkpoints'/('BASE_'+k+f'_T{T}')/'model.pkl'; path.parent.mkdir(parents=True,exist_ok=True)
    model=load_model(path,digest); fitcfg=copy.deepcopy(cfg['baseline_configuration']); fitcfg['T']=T
    if model is None:
        model=make_model(data,M0,fitcfg,'Q_FIX_010',monitor,guard=guard)
    model.attach_monitor(monitor,'38M_T_IND',guard); monitor.model=model
    def checkpoint(current):
        save_model(current,path,digest)
        progress(f'T={T} historical IND iteration{current.n_iter_}'); guard()
    status='CONVERGED_HISTORICAL_POLICY'
    try:
        model.fit_latent(data['y'],data['u'],checkpoint)
    except ConvergenceFailure as error:
        status=str(error); checkpoint(model)
    return dict(completed=True,converged=bool(model.converged_),param=dict(A=np.asarray(model.A_mean_matrices_),Theta=model.Theta_.copy(),Q=model.Q.copy()),
        history=model.history_,T=T,status=status,T_PANEL_REUSES_HISTORICAL_PREFIX=common['T_PANEL_REUSES_HISTORICAL_PREFIX'],
        iterations=int(model.n_iter_),hyperparameters_retuned=False)

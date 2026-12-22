"""Reuse 38C confirmation exactly; develop with the frozen 38B/C generators."""
import numpy as np
from src.stats.spgp38_support import CROOT,read_parent,key,metadata,legacy_record
from src.stats.trfb38_data import matched
from src.stats.rhoc38_data import paired_input,stimulus_diagnostics
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.utils.qshrink38_io import unit
from src.utils.gp_nonvar_io import checkpoint_load
from src.ssm.hybrid_gp_refit import array_hash


def dataset(root,digest,n,rep,rho,cfg):
    if n>=370106:
        return read_parent(CROOT,'DATA_'+key(n,rep,rho))
    record=legacy_record(n,rep)
    legacy=unit(record['root'],record['digest'],record['name'])
    augmented=dict(data=legacy['data'],audit=dict(legacy['audit'],observation_seed=metadata(n,rep,rho,'')['observation_seed']))
    unit(root,digest,f'LEGACY_{n}r{rep}',lambda:augmented)
    local=dict(record,root=str(root),digest=digest,name=f'LEGACY_{n}r{rep}')
    reference=unit(root,digest,f'MATCHED_{n}r{rep}',lambda:matched(local,cfg))
    original=reference['data']; audit=reference['audit']; burn=cfg['inherited']['burn_in']
    u=paired_input(cfg['T']+burn,rho,cfg['stimulus_target_variance'],n+200)
    sim=generate_ssm_varx_p_data(original['A'],original['B'],u,original['Q'],original['R'],C=original['C'],burn_in=burn,random_seed=n+300)
    noise=np.random.default_rng(audit['observation_seed']).multivariate_normal(np.zeros(cfg['M_y']),original['R'],cfg['T'])
    values={**original,'u':sim['u'],'x':sim['x'],'y':sim['x']@original['C'].T+noise,'input_prehistory':u[burn-20:burn].copy()}
    if rho==.95:
        for name in ('A','B','Theta_true','C','Q','R','u','x','y','input_prehistory'):
            np.testing.assert_array_equal(values[name],original[name])
    return dict(data=values,audit=dict(audit,rho_u=rho,matched_095_bitwise=rho==.95,
        stimulus_diagnostics=stimulus_diagnostics(values['u'],rho,cfg['stimulus_target_variance']),
        array_SHA256={k:array_hash(np.asarray(v)) for k,v in values.items() if isinstance(v,np.ndarray)}))

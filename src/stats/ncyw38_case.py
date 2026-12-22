"""One scientifically safe independent-moment work unit: four fits on one case."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from src.varx.ncyw38_moments import *
from src.stats.ncyw38_support import PARENT,DROOT,D_PARENT,IND,HARD,ALIASES,config_at
from src.stats.ncyw38_metrics import recovery,edge_table,missed_metrics,proxy_state_metrics
from src.stats.ncyw38_qualification import proxy_noise_diagnostics
from src.stats.gp_ard_diagnostics import production_spectra
from src.ssm.hybrid_gp_refit import array_hash
from src.stats.gp_moment_meg_support import unit as historical_unit
from src.utils.edge_uq_experiment_support import configuration_digest


def historical_runtime(name,fit):
    p=PARENT/'logs'/(name+'_cost.json')
    if p.exists():
        c=json.loads(p.read_text())
        if c.get('original_wall_seconds',0)>0:
            return float(c['original_wall_seconds'])
        if c.get('wall_seconds',0)>0:
            return float(c['wall_seconds'])
    return float(fit.get('row',{}).get('runtime_seconds',np.nan))


def context_38d(data,meta):
    if meta['scope']!='CONF' or not (DROOT/'dataset_manifest.csv').exists():
        return []
    manifest=pd.read_csv(DROOT/'dataset_manifest.csv')
    selected=manifest[(manifest.network_seed==meta['network_seed'])&(manifest.replicate==meta['replicate'])&(manifest.rho_u==meta['rho_u'])]
    if len(selected)!=1:
        return [dict(meta,context_status='NA_NO_UNIQUE_MATCH',context_only=True)]
    fields=('A','B','Theta_true','Q','R','C','u','y','x')
    if not all(selected.iloc[0][field+'_SHA256']==array_hash(data[field]) for field in fields):
        return [dict(meta,context_status='NA_ARRAYS_NOT_IDENTICAL',context_only=True)]
    boundary=historical_unit(D_PARENT,configuration_digest(config_at(D_PARENT)),
        f'DATA_{meta["network_seed"]}r{meta["replicate"]}_r{round(100*meta["rho_u"]):03d}')['data']
    if not np.array_equal(boundary['input_prehistory'],data['input_prehistory']):
        return [dict(meta,context_status='NA_INPUT_PREHISTORY_DIFFERS',context_only=True)]
    rows=[]
    for file,label in (('tp_posterior_moment_metrics.csv','38D_TP_POSTERIOR_MOMENT_CEILING'),
        ('true_parameter_smoother_metrics.csv','38D_TRUE_PARAMETER_SMOOTHER')):
        p=DROOT/file
        if not p.exists():
            continue
        f=pd.read_csv(p)
        if not all(c in f for c in ('network_seed','replicate','rho_u')):
            continue
        f=f[(f.network_seed==meta['network_seed'])&(f.replicate==meta['replicate'])&(f.rho_u==meta['rho_u'])]
        rows.extend(dict(r,scope=meta['scope'],context_method=label,context_status='EXACT_ARRAY_MATCH',context_only=True,
            excluded_from_new_method_gates=True,original_training_N_eff=999) for r in f.to_dict('records'))
    return rows or [dict(meta,context_status='NA_NO_MATCHED_CONTEXT_ROWS',context_only=True)]


def calculate(data,ind,hard,support,config,meta,case_key,guard=None):
    started=time.perf_counter()
    if guard:
        guard()
    if data['y'].shape!=(config['T'],config['M_y']) or data['C'].shape!=(config['M_y'],config['M_x']):
        raise ValueError('Historical case dimensions do not match frozen 38I model')
    projection=gls_projection(data['y'],data['C'],data['R'])
    timer=time.perf_counter(); phi=features(data['u'],data['input_prehistory']); feature_seconds=time.perf_counter()-timer
    if phi.shape[1]!=config['K_B']:
        raise ValueError('38I production expects the historical one-input/four-TRF design')
    fits={}; first=config['first_valid_t']; p=config['p']; V=projection['V']; proxy=projection['z']
    for method in METHODS:
        if guard:
            guard()
        timer=time.perf_counter()
        fitted=fit_moments(data['x'] if method==ORACLE else proxy,phi,V,p,first,method,config['HOYW_SVD_relative_cutoff'])
        if fitted['row']['coefficients_finite']:
            process=corrected_Q(proxy,phi,V,fitted['A'],fitted['Theta_B'],p,first)
            fitted['row'].update(process['row']); fitted.update({k:v for k,v in process.items() if k!='row'})
        else:
            fitted['Q']=np.full((config['M_x'],config['M_x']),np.nan)
            fitted['row'].update(Q_policy='UNAVAILABLE_NONFINITE_COEFFICIENTS',Q_floor_count=0)
        fitted['row'].update(meta,method=method,projection_runtime=projection['row']['projection_runtime'],
            feature_build_runtime=feature_seconds,total_method_runtime=projection['row']['projection_runtime']+feature_seconds+time.perf_counter()-timer,
            fitted_N_eff=config['N_eff'],reused=False)
        fits[method]=fitted
    for method,value,name in ((IND,ind,'B_'+case_key),(HARD,hard,'T_'+case_key+'_e025')):
        fits[method]=dict(A=value['A'],B=value['B'],Theta=value['Theta'],Q=value['Q'],
            row=dict(meta,method=method,reused=True,total_method_runtime=0.,historical_EM_runtime=historical_runtime(name,value),
                fitted_N_eff=999,N_eff=999,first_valid_t=1,last_valid_t=config['T']-1,Q_policy='38F_POINT_A_Q_POLICY'))
    fit_done=time.perf_counter(); omega=np.linspace(0,np.pi,config['n_frequencies'])
    true_spectra=production_spectra(data['A'],data['Q'],omega)
    for method,fitted in fits.items():
        if guard:
            guard()
        clock=time.perf_counter(); evaluated=recovery(fitted,data,config,true_spectra)
        fitted['row'].update(evaluated['row'],evaluation_runtime=time.perf_counter()-clock)
        fitted['gc_energy']=evaluated['energy']; fitted['gc_edges']=evaluated['gc_edges']
    table=edge_table(fits,data,support['retained'],V,config,meta,true_spectra)
    for method,fitted in fits.items():
        fitted['row'].update(missed_metrics(table['edges'],ALIASES[method]))
        fitted['row'].update(next(row for row in table['support'] if row['method']==method))
        if method==NC:
            fitted['row'].update(table['escape'])
            # table metadata describes the shared case, not the individual fit.
            fitted['row']['method']=method
    diagnostics=proxy_noise_diagnostics(projection,data['x'])
    projection['row'].update(proxy_state_metrics(proxy,data['x']))
    identity_ok=projection['row']['WC_identity_error']<=config['projection_validation']['WC_identity_absolute']
    covariance_ok=projection['row']['V_identity_relative_error']<=config['projection_validation']['V_equivalence_relative']
    numeric=bool(identity_ok and covariance_ok and fits[NC]['row']['coefficients_finite'] and
        np.isfinite(fits[NC]['stabilized_gram']).all() and fits[NC]['row']['post_condition_number']<=config['gram_condition_limit']*(1+1e-6))
    em=fits[HARD]['row']['historical_EM_runtime']; nc=fits[NC]['row']['total_method_runtime']
    runtime=dict(meta,projection_runtime=projection['row']['projection_runtime'],moment_build_runtime=fits[NC]['row']['moment_build_runtime']+feature_seconds,
        gram_repair_runtime=fits[NC]['row']['gram_repair_runtime'],solve_runtime=fits[NC]['row']['solve_runtime'],total_NC_runtime=nc,
        HOYW_runtime=fits[HOYW]['row']['total_method_runtime'],historical_EM_runtime=em,runtime_ratio_NC_to_EM=nc/em if em>0 else np.nan,
        shared_estimation_wall_seconds=fit_done-started,evaluation_wall_seconds=time.perf_counter()-fit_done,total_case_wall_seconds=time.perf_counter()-started)
    return dict(fits=fits,projection=projection,proxy_noise=diagnostics,phi=phi,**table,runtime=runtime,
        context_38d=context_38d(data,meta),numerically_valid=numeric,completed=True,meta=meta)

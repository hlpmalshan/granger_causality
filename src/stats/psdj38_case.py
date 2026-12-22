"""38J case work units: covariance estimation first, evaluation strictly afterward."""
import copy
import time
import numpy as np
from src.varx.psdj38_covariance import prepare,fit,coefficients,METHODS,PSD,ISO
from src.varx.ncyw38_moments import gls_projection,features,corrected_Q,design,sym,NC
from src.stats.psdj38_support import REFERENCES,RAW,HARD,ALIASES
from src.stats.psdj38_metrics import recovery,coefficient_diagnostics,edge_table,summarize_edges,a_metrics
from src.stats.gp_ard_diagnostics import production_spectra


def calculate(data,historical,retained,cfg,meta,methods,guard=None,validation=False):
    started=time.perf_counter(); p=cfg['p']; first=cfg['first_valid_t']
    if guard:
        guard()
    projection=gls_projection(data['y'],data['C'],data['R']); phi=features(data['u'],data['input_prehistory'])
    shared=prepare(projection['z'],phi,projection['V'],p,first)
    reference=historical['projection']
    relative_V=np.linalg.norm(projection['V']-reference['V'])/np.linalg.norm(reference['V'])
    if not (relative_V<=1e-12 and np.allclose(projection['W'],reference['W'],rtol=1e-12,atol=1e-12)
        and np.array_equal(phi,historical['phi'])):
        raise ValueError('Validated 38I projection/input design changed')
    fits={}
    for method in REFERENCES:
        source=NC if method==RAW else method
        f=copy.deepcopy(historical['fits'][source]); f['row'].update(meta,method=method,reused=True)
        fits[method]=f
    # No truth, saved fitted parameters or historical support enter these fits.
    for method in methods:
        if guard:
            guard()
        f=fit(shared,method,cfg['condition_limit'],cfg['CV_guard'],guard)
        if f['row']['coefficients_finite']:
            process=corrected_Q(projection['z'],phi,projection['V'],f['A'],f['Theta_B'],p,first)
            f['row'].update(process['row']); f.update({k:v for k,v in process.items() if k!='row'})
        f['row'].update(meta,method=method,reused=False,fitted_N_eff=cfg['N_eff'])
        fits[method]=f
    fit_done=time.perf_counter(); truth=production_spectra(data['A'],data['Q'],np.linspace(0,np.pi,cfg['n_frequencies']))
    for method,f in fits.items():
        if method in methods:
            if guard:
                guard()
            timer=time.perf_counter(); evaluated=recovery(f,data,cfg,truth)
            f['row'].update(evaluated['row'],evaluation_runtime=time.perf_counter()-timer)
            f['gc_energy']=evaluated['energy']
        f['row'].update(coefficient_diagnostics(f['A']))
        f['row'].update(spectral_radius_raw=f['row']['raw_spectral_radius'],spectral_radius_A=f['row']['raw_spectral_radius'],
            is_stable_raw=f['row']['stationary_VAR'])
    table=edge_table(fits,data,retained,historical['edges'],meta)
    for method,f in fits.items():
        f['row'].update(summarize_edges(table['edges'],ALIASES[method]))
        f['row'].update(next(r for r in table['support'] if r['method']==method))
    evaluation_seconds=time.perf_counter()-fit_done
    sensitivity_started=time.perf_counter(); sensitivity=[]
    if meta['scope']=='DEV' and not validation:
        for limit in cfg['development_condition_sensitivity']:
            for method in methods:
                if guard:
                    guard()
                value=fits[method] if limit==cfg['condition_limit'] else fit(shared,method,limit,cfg['CV_guard'],guard)
                sensitivity.append(dict(value['row'],**{k:v for k,v in meta.items() if k not in value['row']},
                    sensitivity_condition_limit=limit,used_for_selection=False,
                    **a_metrics(value['A'],data,retained)))
    runtime=dict(meta,projection_runtime=projection['row']['projection_runtime'],**{k:shared['row'][k] for k in ('residualization_runtime','whitening_runtime')},
        historical_EM_runtime=historical['fits'][HARD]['row']['historical_EM_runtime'],
        solve_runtime=sum(fits[m]['row'].get('solve_runtime',0.) for m in methods),
        evaluation_runtime=evaluation_seconds,condition_sensitivity_runtime=time.perf_counter()-sensitivity_started,total_runtime=time.perf_counter()-started,
        independent_branch_runtime=fit_done-started)
    for method in METHODS:
        runtime[ALIASES[method]+'_runtime']=fits[method]['row']['total_estimation_runtime'] if method in methods else np.nan
    em=runtime['historical_EM_runtime']; runtime['runtime_ratio_to_EM']=runtime['independent_branch_runtime']/em if em>0 else np.nan
    for method in methods:
        f=fits[method]; core=f['row']['total_estimation_runtime']+shared['row']['preparation_runtime']+projection['row']['projection_runtime']
        f['row'].update(total_method_runtime=core,historical_EM_runtime=em,runtime_ratio_to_EM=core/em if em>0 else np.nan)
    geometry=shared['row']
    valid=bool(projection['row']['WC_identity_error']<=1e-8 and relative_V<=1e-12 and
        geometry['residualization_relative_error']<=1e-10 and geometry['whitening_identity_error']<=1e-8 and
        geometry['raw_Schur_reconstruction_relative_error']<=1e-10)
    return dict(fits=fits,**table,shared=shared,projection=projection,phi=phi,sensitivity=sensitivity,runtime=runtime,
        meta=meta,completed=True,methods=list(methods),implementation_valid=valid,
        validation=dict(passed=valid,V_relative_to_38I=relative_V,**geometry,
            WC_identity_error=projection['row']['WC_identity_error'],production_cases_promoted=0))


def decomposition(data,case,retained,method,cfg,meta):
    rows=design(data['x'],case['phi'],cfg['p'],cfg['first_valid_t']); X,Z=rows['regressors'],rows['response']; n=len(X)
    trueG=sym(X.T@X/n); truecross=Z.T@X/n; observed=case['shared']['Szr']; gram=case['fits'][method].get('gram')
    result=[]
    for label,G,cross in (('TRUE_GRAM_TRUE_CROSS',trueG,truecross),('TRUE_GRAM_OBS_CROSS',trueG,observed),
        ('SHRUNK_GRAM_TRUE_CROSS',gram,truecross),('SHRUNK_GRAM_OBS_CROSS',gram,observed)):
        A=coefficients(G,cross,cfg['p'],cfg['M_x'])['A'] if G is not None else np.full_like(data['A'],np.nan)
        result.append(dict(meta,method=label,shrinkage_method=method,synthetic_diagnostic_only=True,
            used_for_selection=False,**a_metrics(A,data,retained)))
    return dict(completed=True,rows=result,meta=meta)

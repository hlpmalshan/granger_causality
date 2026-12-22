"""Strict posterior/outer-update regression gates and measured solver selection."""
import copy
import gc
import json
from pathlib import Path
import time
import numpy as np
from src.utils.restart38_environment import PARENT
from src.stats.restart38_support import STAGES,parent_configuration,parent_unit
from src.stats.opt38_support import parent_fit,identify_hard_case,hard_model
from src.utils.restart38_io import unit as artifact
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.utils.opt38_monitor import OptimizationMonitor
from src.ssm.gp_moment_meg import timed_smoother
from src.ssm.compact84_smoother import compact_smoother
from src.ssm.restart38_kalman import drive_smoother,SOLVERS,PROFILE_FIELDS
from src.ssm.restart38_drive import lagged_input_features,compute_exogenous_drive
from src.ssm.restart38_model import sufficient_statistics,convert_model
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius


def validation_states():
    return [('V1_C00',parent_fit('regression_C00_370106_0_IND-DENSE_fit')['model']),
        ('V2_C10',parent_fit('primary_C10_370106_0_IND-DENSE_fit')['model']),
        ('V3_C01_HARD',hard_model(identify_hard_case()))]


def relative(a,b):
    a,b=np.asarray(a),np.asarray(b)
    selected=np.isfinite(a)&np.isfinite(b)
    if not np.array_equal(np.isfinite(a),np.isfinite(b)):
        return float('inf')
    return float(np.linalg.norm(a[selected]-b[selected])/(np.linalg.norm(b[selected])+1e-12))


def error_row(a,b,case,solver,name,statistic=False):
    a,b=np.asarray(a),np.asarray(b)
    finite=bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)))
    rel=relative(a,b)
    return dict(case=case,solver=solver,array=name,max_absolute_error=float(np.max(np.abs(a-b))) if a.size else 0.,
        relative_Frobenius_error=rel,passed=bool(finite and np.allclose(a,b,rtol=1e-9,atol=1e-10) and (not statistic or rel<=1e-9)))


def raw_step(model,data,solver,full=False):
    monitor=OptimizationMonitor(Path('.'),enabled=False)
    model._refresh_companion(model.A_mean_matrices_)
    start=time.perf_counter()
    if solver=='DENSE_HISTORICAL':
        if full:
            raw=timed_smoother(data['y'],data['u'],model.F,model.G,model.Q_aug,model.R,model.C_aug,model.nb)
        else:
            raw=compact_smoother(data['y'],data['u'],model.F,model.G,model.Q_aug,model.R,model.C_aug,model.nb,
                model.n_states,monitor,'BENCHMARK')
    else:
        g=compute_exogenous_drive(model.B_matrices,lagged_input_features(data['u'],model.nb))
        raw=drive_smoother(data['y'],g,model.A_mean_matrices_,model.C,model.Q,model.R,solver,full)
    before=time.perf_counter()
    stats=sufficient_statistics(model,raw,data['u'])
    statistics_seconds=time.perf_counter()-before
    total=time.perf_counter()-start
    profile={**raw.get('profile',{}),'sufficient_statistics_seconds':statistics_seconds,'total_E_step_seconds':total,
        'total_filter_seconds':raw['timing']['filter_seconds'],'total_RTS_seconds':raw['timing']['RTS_seconds']}
    return raw,stats,profile


def outer_once(model,data):
    before=model.history_[-1].get('observed_log_likelihood') if model.history_ else None
    model.monitor_iteration_=len(model.history_)+1
    raw=model.smooth(data['y'],data['u'],model.A_mean_matrices_)
    model.regression_step(model._compute_posterior_sufficient_statistics(raw,data['u']))
    final=model.smooth(data['y'],data['u'],model.A_mean_matrices_)
    row=model.history_[-1]
    ll=float(final['log_likelihood'])
    row.update(observed_log_likelihood=ll,observed_log_likelihood_relative_change=abs(ll-before)/max(abs(before),1.) if before is not None else float('inf'))
    model.n_iter_=len(model.history_)
    model.smoothed_state_mean_=final['smoother']['x_smooth'][:,:model.n_states].copy()
    model.filtered_state_mean_=final['filter']['x_filt'][:,:model.n_states].copy()


def parameter_errors(left,right,case,solver,iteration):
    result=dict(case=case,solver=solver,iteration=iteration)
    for field,label in (('A_mean_matrices_','A'),('B_matrices','B'),('Q','Q'),('alpha_mean_','alpha')):
        result['D_'+label]=relative(getattr(left,field),getattr(right,field))
    result['objective_relative_error']=abs(left.history_[-1]['ELBO']-right.history_[-1]['ELBO'])/max(abs(right.history_[-1]['ELBO']),1.)
    result['radius_absolute_error']=abs(var_companion_spectral_radius(left.A_mean_matrices_)-var_companion_spectral_radius(right.A_mean_matrices_))
    return result


def validate(root,digest,progress):
    cached=artifact(root,digest,'solver_validation')
    if cached is not None:
        return cached
    root=Path(root)
    data=parent_unit('data_370106_0')['data']
    arrays=[]; single=[]; multi=[]; gates=[]
    monitor=OptimizationMonitor(root/'disabled',enabled=False)
    for case,parent in validation_states():
        progress.set('posterior equivalence '+case)
        reference,reference_stats,_=raw_step(parent,data,'DENSE_HISTORICAL',True)
        for solver in SOLVERS[1:]:
            try:
                raw,stats,_=raw_step(parent,data,solver,True)
                current=[]
                for section,key in (('filter','x_pred'),('filter','P_pred'),('filter','x_filt'),('filter','P_filt'),
                    ('smoother','x_smooth'),('smoother','P_smooth'),('smoother','P_lag_one')):
                    current.append(error_row(raw[section][key],reference[section][key],case,solver,section+'/'+key))
                for key in ('S_zz','S_zx','S_xx'):
                    current.append(error_row(stats[key],reference_stats[key],case,solver,key,True))
                for key in reference_stats['raw_moments']:
                    current.append(error_row(stats['raw_moments'][key],reference_stats['raw_moments'][key],case,solver,'raw/'+key,True))
                ll=abs(raw['log_likelihood']-reference['log_likelihood'])
                arrays.extend(current)
                gates.append(dict(case=case,solver=solver,passed=bool(all(r['passed'] for r in current) and ll<=1e-8),
                    likelihood_absolute_error=ll,runtime_fallback=raw.get('runtime_fallback',False)))
                del raw,stats
                a=convert_model(parent,'DENSE_HISTORICAL',monitor)
                b=convert_model(parent,solver,monitor)
                outer_once(a,data); outer_once(b,data)
                row=parameter_errors(b,a,case,solver,1)
                row['passed']=all(row[k]<=1e-9 for k in ('D_A','D_B','D_Q','D_alpha','objective_relative_error','radius_absolute_error'))
                single.append(row)
                del a,b
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as error:
                gates.append(dict(case=case,solver=solver,passed=False,error=repr(error)))
        del reference,reference_stats
        gc.collect()
    representative=validation_states()[-1][1]
    for solver in SOLVERS[1:]:
        if not all(r['passed'] for r in gates if r['solver']==solver) or not all(r['passed'] for r in single if r['solver']==solver):
            continue
        a=convert_model(representative,'DENSE_HISTORICAL',monitor)
        b=convert_model(representative,solver,monitor)
        for iteration in range(1,21):
            progress.set(f'20-iteration regression {solver} {iteration}/20')
            outer_once(a,data); outer_once(b,data)
            row=parameter_errors(b,a,'V3_C01_HARD',solver,iteration)
            row['passed']=all(row[k]<=1e-8 for k in ('D_A','D_B','D_Q','D_alpha'))
            multi.append(row)
        del a,b
    allowed=['DENSE_HISTORICAL']
    for solver in SOLVERS[1:]:
        okay=(sum(r['solver']==solver for r in gates)==3 and all(r['passed'] for r in gates if r['solver']==solver)
            and sum(r['solver']==solver for r in single)==3 and all(r['passed'] for r in single if r['solver']==solver)
            and sum(r['solver']==solver for r in multi)==20 and all(r['passed'] for r in multi if r['solver']==solver))
        if okay:
            allowed.append(solver)
    atomic_csv(gates,root/'kalman_rts_equivalence.csv')
    atomic_csv(arrays,root/'kalman_rts_array_errors.csv')
    atomic_csv(single,root/'kalman_rts_one_iteration_regression.csv')
    atomic_csv(multi or [dict(status='NOT_RUN_NO_EQUIVALENT_STRUCTURED_CANDIDATE')],root/'kalman_rts_multi_iteration_regression.csv')
    result=dict(allowed=allowed,candidate_status={s:'EQUIVALENT' if s in allowed else 'STRUCTURED_KALMAN_RTS_EQUIVALENCE_FAILURE' for s in SOLVERS})
    return artifact(root,digest,'solver_validation',lambda:result)


def benchmark(root,digest,validation,progress):
    cached=artifact(root,digest,'solver_benchmark')
    if cached is not None:
        return cached
    root=Path(root)
    data=parent_unit('data_370106_0')['data']
    parent=validation_states()[-1][1]
    rows=[]; profiles=[]
    for solver in validation['allowed']:
        timings=[]
        for index in range(25):
            progress.set(f'E-step benchmark {solver} {index+1}/25')
            raw,stats,profile=raw_step(parent,data,solver,False)
            if index>=5:
                timings.append(profile['total_E_step_seconds'])
                if solver=='DENSE_HISTORICAL':
                    # Profile the same dense arithmetic through the validated
                    # g interface separately; selection uses actual legacy time.
                    g=compute_exogenous_drive(parent.B_matrices,lagged_input_features(data['u'],parent.nb))
                    measured=drive_smoother(data['y'],g,parent.A_mean_matrices_,parent.C,parent.Q,parent.R,solver,False)
                    profile={**profile,**measured.get('profile',{}),'profile_scope':'instrumented_dense_drive_bridge'}
                    del measured
                profiles.append(dict(solver=solver,repeat=index-4,**profile))
            del raw,stats
        rows.append(dict(solver=solver,median_E_step_seconds=float(np.median(timings)),p90_E_step_seconds=float(np.quantile(timings,.9)),
            warmup_E_steps=5,timed_E_steps=20))
    dense=next(r for r in rows if r['solver']=='DENSE_HISTORICAL')
    best=min(rows,key=lambda r:r['median_E_step_seconds'])
    speed=dense['median_E_step_seconds']/best['median_E_step_seconds']
    if best['solver']!='DENSE_HISTORICAL' and speed<1.10:
        best=dense
    selected=dict(solver=best['solver'],median_E_step_seconds=best['median_E_step_seconds'],
        speedup=dense['median_E_step_seconds']/best['median_E_step_seconds'],
        status='SELECTED_FASTEST_EQUIVALENT_SOLVER' if best['solver']!='DENSE_HISTORICAL' else 'STRUCTURED_SOLVER_NOT_FASTER')
    for row in rows:
        row['speedup_vs_historical']=dense['median_E_step_seconds']/row['median_E_step_seconds']
    atomic_csv(rows,root/'kalman_rts_benchmark.csv')
    fields=(*PROFILE_FIELDS,'sufficient_statistics_seconds','total_filter_seconds','total_RTS_seconds','total_E_step_seconds')
    for names,file in ((fields[:6],'kalman_filter_profile'),(fields[6:12],'rts_profile'),(fields,'e_step_profile')):
        output=[]
        for solver in validation['allowed']:
            matching=[r for r in profiles if r['solver']==solver]
            for field in names:
                values=[r[field] for r in matching if field in r]
                output.append(dict(solver=solver,component=field,median_seconds=float(np.median(values)) if values else None,
                    p90_seconds=float(np.quantile(values,.9)) if values else None))
        atomic_csv(output,root/(file+'.csv'))
    atomic_json(selected,root/'selected_solver.json')
    return artifact(root,digest,'solver_benchmark',lambda:selected)

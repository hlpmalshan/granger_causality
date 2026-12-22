"""Truth-only panel selection and one-step edge response; never an EM loop."""
import numpy as np
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.hybrid_gp_refit import array_hash
from src.stats.pblk38_diagnostics import ols,pressure


def panel(data,ind,retained,historical,label,include_null=False):
    missed=sorted((r for r in historical['edges'] if r['true_active'] and not r['selected_38f']),key=lambda r:(r['target'],r['source']))
    rows=[]; m=len(retained)
    for edge in missed:
        i,j=edge['target'],edge['source']; size=np.linalg.norm(data['A'][:,i,j])
        controls=[s for s in range(m) if s!=i and data['mask'][i,s] and retained[i,s]]
        control=min(controls,key=lambda s:(abs(np.linalg.norm(data['A'][:,i,s])-size),s)) if controls else None
        rows.append(dict(label,kind='MISSED',target=i,source=j,matched_missed_source=j,control_source=control,
            control_available=control is not None,truth_only_selection=True,levels=[0.,.25,.5,.75,1.]))
        if control is not None:
            rows.append(dict(label,kind='RETAINED',target=i,source=control,matched_missed_source=j,
                control_source=control,control_available=True,truth_only_selection=True,levels=[0.,.25,.5,.75,1.]))
    if include_null:
        for i in sorted({r['target'] for r in missed}):
            nulls=[s for s in range(m) if s!=i and not data['mask'][i,s]]
            if not nulls:
                continue
            j=min(nulls,key=lambda s:(-np.linalg.norm(ind['A'][:,i,s]),s))
            matched=min(r['source'] for r in missed if r['target']==i)
            rows.append(dict(label,kind='NULL',target=i,source=j,matched_missed_source=matched,
                control_source=None,control_available=True,truth_only_selection=True,levels=[0.,.5,1.]))
    return rows


def intervention(data,ind,item,level):
    A=ind['A'].copy(); i,j=item['target'],item['source']; truth=data['A'][:,i,j]
    if item['kind']=='MISSED':
        A[:,i,j]=(1-level)*ind['A'][:,i,j]+level*truth
    elif item['kind']=='RETAINED':
        A[:,i,j]=level*ind['A'][:,i,j]
    elif item['kind']=='NULL':
        A[:,i,j]=level*data['A'][:,i,item['matched_missed_source']]
    else:
        raise ValueError('Unknown intervention kind')
    unchanged=np.ones(A.shape,dtype=bool); unchanged[:,i,j]=False
    if not np.array_equal(A[unchanged],ind['A'][unchanged]):
        raise AssertionError('Intervention changed another edge')
    return A


def edge_response(data,ind,item,level,A,post,cfg,reused=False):
    i,j=item['target'],item['source']; truth=data['A'][:,i,j]
    reference=data['A'][:,i,item['matched_missed_source']] if item['kind']=='NULL' else truth
    norm=np.linalg.norm(reference)
    if norm<=0:
        raise ValueError('Response normalization requires a nonzero active reference')
    fit=ols(post['G'],post['H'],cfg['p'],cfg['M_x']); output=fit['A'][:,i,j]; incoming=A[:,i,j]
    inratio=float(np.linalg.norm(incoming)/norm); outratio=float(np.linalg.norm(output)/norm)
    denom=np.linalg.norm(output)*np.linalg.norm(truth)
    row=dict({k:v for k,v in item.items() if k!='levels'},level=float(level),R_in=inratio,R_out=outratio,
        reinforcement_score=outratio-inratio,cosine_similarity=float(output@truth/denom) if denom>0 else np.nan,
        lag_vector_RMSE=float(np.sqrt(np.mean((output-truth)**2))),
        lag_vector_relative_error=float(np.linalg.norm(output-truth)/np.linalg.norm(truth)) if np.linalg.norm(truth)>0 else np.nan,
        lag_peak_index_error=int(abs(np.argmax(abs(output))-np.argmax(abs(truth)))) if np.linalg.norm(truth)>0 else np.nan,
        null_output_norm=float(np.linalg.norm(output)) if item['kind']=='NULL' else np.nan,
        response_normalization='matched active truth' if item['kind']=='NULL' else 'own true lag-vector norm',
        reference_norm=float(norm),observed_loglik=float(post['info']['observed_log_likelihood']),
        input_A_SHA256=array_hash(A),B_SHA256=array_hash(ind['B']),Q_SHA256=array_hash(ind['Q']),
        input_spectral_radius=float(var_companion_spectral_radius(A)),input_stability_projected=False,
        reused_III_posterior=bool(reused),E_steps=0 if reused else 1,
        response_map_name='POSTERIOR_RESPONSE_MAP',**pressure(post['G'],post['H'],i,j,cfg['p'],cfg['M_x']))
    for lag in range(cfg['p']):
        row[f'A_in_lag{lag+1}']=float(incoming[lag]); row[f'A_out_lag{lag+1}']=float(output[lag])
    return row


def summarize_curve(rows):
    rows=sorted(rows,key=lambda r:r['level']); x=np.array([r['R_in'] for r in rows]); y=np.array([r['R_out'] for r in rows])
    if len(np.unique(x))>1:
        slope,intercept=np.linalg.lstsq(np.c_[x,np.ones(len(x))],y,rcond=None)[0]
    else:
        slope=intercept=np.nan
    local=[]
    for a,b in zip(rows,rows[1:]):
        delta=b['R_in']-a['R_in']; valid=abs(delta)>1e-12*max(1.,abs(a['R_in']),abs(b['R_in']))
        local.append(dict(level_a=a['level'],level_b=b['level'],slope=(b['R_out']-a['R_out'])/delta if valid else np.nan,
            input_norm_denominator_valid=valid))
    first,last=rows[0],rows[-1]
    return dict(kind=first['kind'],network_seed=first['network_seed'],replicate=first['replicate'],rho_u=first['rho_u'],
        target=first['target'],source=first['source'],matched_missed_source=first['matched_missed_source'],
        R_in0=first['R_in'],R_in1=last['R_in'],R_out0=first['R_out'],R_out1=last['R_out'],
        output_gain=last['R_out']-first['R_out'],pressure_rank_improvement=first['pressure_rank']-last['pressure_rank'],
        pressure_norm_gain=last['pressure_group_norm']-first['pressure_group_norm'],
        loglik_delta=last['observed_loglik']-first['observed_loglik'],
        likelihood_flat_allowance=1e-8*max(1.,abs(first['observed_loglik'])),
        response_slope=float(slope),response_intercept=float(intercept),local_slopes=local,
        complete=len(rows)==(3 if first['kind']=='NULL' else 5),input_norm_monotonic=bool(np.all(np.diff(x)>=0)))


def response_decision(curves,complete):
    missed=[r for r in curves if r['kind']=='MISSED' and r['complete']]
    result=dict(phaseB_diagnosis='INCONCLUSIVE',EDGE_SPECIFIC_A_FEEDBACK_SUPPORTED=False,
        LOW_EDGE_STATE_SELF_REINFORCING=False,n_missed_curves=len(missed))
    if not complete or not missed:
        return result
    med=lambda name:float(np.median([r[name] for r in missed]))
    supported=med('R_out0')<=.25 and med('R_out1')>=.60 and med('output_gain')>=.35 and med('pressure_rank_improvement')>=5
    reinforcing=bool(np.median([r['R_out0']-r['R_in1'] for r in missed])<0 and med('response_slope')>=.5)
    flat=all(abs(r['loglik_delta'])<=r['likelihood_flat_allowance'] for r in missed)
    attenuated=sum(r['loglik_delta'] < -r['likelihood_flat_allowance'] for r in missed)>len(missed)/2
    diagnosis='EDGE_SPECIFIC_A_FEEDBACK_SUPPORTED' if supported else 'LIKELIHOOD_PREFERS_ATTENUATED_EDGE' if attenuated else 'LIKELIHOOD_GEOMETRY_FLAT' if flat else 'EDGE_RESPONSE_MIXED'
    return dict(result,phaseB_diagnosis=diagnosis,EDGE_SPECIFIC_A_FEEDBACK_SUPPORTED=bool(supported),
        LOW_EDGE_STATE_SELF_REINFORCING=reinforcing,median_R_out0=med('R_out0'),median_R_out1=med('R_out1'),
        median_output_gain=med('output_gain'),median_pressure_rank_improvement=med('pressure_rank_improvement'),
        median_response_slope=med('response_slope'),median_loglik_delta=med('loglik_delta'),
        retained_control_curves=sum(r['kind']=='RETAINED' and r['complete'] for r in curves),
        null_control_curves=sum(r['kind']=='NULL' and r['complete'] for r in curves),
        bistability_proven=False,exact_EM_fixed_point_map=False)

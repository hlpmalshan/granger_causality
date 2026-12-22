"""38N movement metrics and descriptive tail classifications."""
import numpy as np
from src.ssm.plik38_likelihood import B

BLOCK_COLUMNS=('A_change_norm','B_change_norm','Q_change_norm','total_change_norm',
               'tested_target_A_change','other_rows_A_change','target_B_change','other_rows_B_change',
               'gain_per_parameter_movement','relative_gain_per_parameter_movement')


def movement(before,after,target,source):
    a0=before['A'].copy(); a1=after['A'].copy()
    # Exclude the fixed edge from movement; retain the full block norm in the
    # denominator, exactly as the requested normalized A formula specifies.
    a1[:,target,source]=a0[:,target,source]
    b0,b1=B(before),B(after); q0,q1=before['Q'],after['Q']
    delta=lambda a,b:float(np.linalg.norm(b-a)/(1+np.linalg.norm(a)))
    da,db,dq=delta(a0,a1),delta(b0,b1),delta(q0,q1)
    other=np.arange(a0.shape[1])!=target
    return dict(A_change_norm=da,B_change_norm=db,Q_change_norm=dq,
        total_change_norm=float(np.sqrt(da*da+db*db+dq*dq)),
        tested_target_A_change=delta(a0[:,target],a1[:,target]),
        other_rows_A_change=delta(a0[:,other],a1[:,other]),
        target_B_change=delta(b0[:,target],b1[:,target]),other_rows_B_change=delta(b0[:,other],b1[:,other]),
        Q_change=dq,A_change_absolute=float(np.linalg.norm(a1-a0)),
        B_change_absolute=float(np.linalg.norm(b1-b0)),Q_change_absolute=float(np.linalg.norm(q1-q0)))


def row_from_history(h,prior,consecutive,block=None):
    ll,old=h['observed_loglik'],h['previous_observed_loglik']
    delta=ll-old; relative=abs(delta)/(1+abs(old))
    row=dict(iteration=h['iteration'],observed_loglik=ll,previous_observed_loglik=old,
        delta_loglik=delta,relative_delta_loglik=relative,
        damping_used=h['gamma']<1.,damping_factor=h['gamma'],spectral_radius=h['spectral_radius'],
        tested_edge_constraint_error=h['tested_edge_constraint_error'],
        historical_nuisance_relative_change=h['nuisance_relative_change'],
        original_convergence_met=consecutive>=3 and h['nuisance_relative_change']<1e-6,
        blockwise_metrics_available=block is not None)
    row.update(block if block is not None else {k:float('nan') for k in BLOCK_COLUMNS})
    if block is not None:
        row['gain_per_parameter_movement']=abs(delta)/(block['total_change_norm']+1e-15)
        row['relative_gain_per_parameter_movement']=relative/(block['total_change_norm']+1e-15)
    series=prior+[row]
    for window in (5,10,20,30):
        reference=series[-window]['previous_observed_loglik'] if len(series)>=window else None
        row[f'R_loglik_{window}']=abs(ll-reference)/(1+abs(reference)) if reference is not None else float('nan')
    row['diagnostic_plateau_met']=bool(len(series)>=20 and row['R_loglik_20']<1e-6 and
                                      max(r['relative_delta_loglik'] for r in series[-20:])<1e-7)
    return row


def from_history(history):
    rows=[]; consecutive=0
    for h in history:
        consecutive=consecutive+1 if h['relative_likelihood_change']<1e-7 else 0
        rows.append(row_from_history(h,rows,consecutive))
    return rows


def finite_stat(values,fn):
    values=np.asarray(values,float)
    return float(fn(values)) if len(values) and np.all(np.isfinite(values)) else float('nan')


def tail_summary(rows,window):
    tail=rows[-window:]
    if len(tail)<window:
        raise ValueError('Tail window unavailable')
    means=lambda k:finite_stat([r[k] for r in tail],np.mean)
    return dict(tail_window=window,tail_mean_abs_delta_loglik=float(np.mean([abs(r['delta_loglik']) for r in tail])),
        tail_max_abs_delta_loglik=max(abs(r['delta_loglik']) for r in tail),
        tail_total_loglik_gain=tail[-1]['observed_loglik']-tail[0]['previous_observed_loglik'],
        tail_mean_relative_loglik_change=means('relative_delta_loglik'),
        tail_max_relative_loglik_change=max(r['relative_delta_loglik'] for r in tail),
        tail_mean_A_movement=means('A_change_norm'),tail_mean_B_movement=means('B_change_norm'),
        tail_mean_Q_movement=means('Q_change_norm'),tail_mean_total_movement=means('total_change_norm'),
        tail_mean_gain_per_movement=means('gain_per_parameter_movement'),
        damping_fraction=float(np.mean([r['damping_used'] for r in tail])),
        mean_damping_factor=means('damping_factor'),spectral_radius_min=min(r['spectral_radius'] for r in tail),
        spectral_radius_max=max(r['spectral_radius'] for r in tail),spectral_radius_final=tail[-1]['spectral_radius'])


def classify(rows,cfg):
    tail=rows[-20:]; last=rows[-1]
    medians={k:finite_stat([r[k+'_change_norm'] for r in tail],np.median) for k in ('A','B','Q','total')}
    known=all(np.isfinite(v) for v in medians.values())
    plateau=last['diagnostic_plateau_met']
    drift=bool(plateau and known and medians['total']>1e-6)
    reasons=[]; signs=[]
    for r in tail:
        allowance=1e-8*max(1.,abs(r['previous_observed_loglik']))
        if abs(r['delta_loglik'])>allowance:
            signs.append(np.sign(r['delta_loglik']))
    reversals=sum(a!=b for a,b in zip(signs,signs[1:]))
    if reversals>=cfg['oscillation_sign_reversals']:
        reasons.append('SIGN_REVERSALS_BEYOND_HISTORICAL_NUMERICAL_ALLOWANCE')
    if sum(r['damping_used'] for r in tail)/len(tail)>.25:
        reasons.append('DAMPING_MORE_THAN_25_PERCENT')
    near=sum(r['spectral_radius']>=cfg['near_stability_radius'] for r in tail)
    if near>=cfg['near_stability_count']:
        reasons.append('REPEATED_APPROACH_TO_STABILITY_BOUNDARY')
    gain=last['observed_loglik']-tail[0]['previous_observed_loglik']
    progressing=bool(last['R_loglik_20']>=1e-6 and gain>0)
    stall=bool(not plateau and known and max(r['total_change_norm'] for r in tail)<=cfg['numerical_stall_movement']
               and gain<=0 and not reasons)
    if last['original_convergence_met']:
        label='CONVERGED_BY_ORIGINAL_RULE'
    elif reasons:
        label='OSCILLATORY_OR_DAMPING_LIMITED'
    elif drift:
        label='LIKELIHOOD_FLAT_PARAMETER_DRIFT'
    elif progressing:
        label='STILL_PROGRESSING_AT_100' if last['iteration']==100 else 'STILL_PROGRESSING_AT_END'
    elif stall:
        label='NUMERICAL_STALL'
    else:
        label='UNCLASSIFIED'
    dominant='UNAVAILABLE'
    if known:
        high=max(medians[k] for k in ('A','B','Q'))
        winners=[k for k in ('A','B','Q') if np.isclose(medians[k],high,rtol=1e-8,atol=1e-15)]
        dominant=winners[0]+'_DOMINANT_DRIFT' if len(winners)==1 else 'MIXED_DRIFT'
    return dict(classification=label,LIKELIHOOD_PLATEAU_20=plateau,PERSISTENT_PARAMETER_DRIFT=drift if known else None,
        dominant_drift=dominant,median_A_movement=medians['A'],median_B_movement=medians['B'],
        median_Q_movement=medians['Q'],median_total_movement=medians['total'],
        final20_likelihood_gain=gain,R_loglik_20=last['R_loglik_20'],
        oscillation_reasons=reasons,sign_reversals=reversals,near_stability_count=near,
        blockwise_metrics_available=known,stageB_eligible=label in ('STILL_PROGRESSING_AT_100','LIKELIHOOD_FLAT_PARAMETER_DRIFT'))

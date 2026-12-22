"""38O observational diagnostics; none alters the EM update or stopping rule."""
import math
import numpy as np


def augment(row,history):
    row=dict(row)
    prior=history[-50]['previous_observed_loglik'] if len(history)>=50 else None
    row['R_loglik_50']=abs(row['observed_loglik']-prior)/(1+abs(prior)) if prior is not None else np.nan
    for block in ('A','B','Q'):
        row[block+'_change']=row[block+'_change_norm']
    row['total_parameter_change']=row['total_change_norm']
    values={k:row[k+'_change'] for k in ('A','B','Q')}
    top=max(values.values())
    winners=[k for k,v in values.items() if np.isclose(v,top,rtol=1e-8,atol=1e-15)]
    row['dominant_moving_block']=winners[0] if len(winners)==1 else 'MIXED'
    row['original_strict_convergence']=row['original_convergence_met']
    row['diagnostic_likelihood_plateau']=row['diagnostic_plateau_met']
    row['strict_convergence']=row['original_convergence_met']
    row['diagnostic_plateau']=row['diagnostic_plateau_met']
    return row


def contraction(rows,window=50):
    tail=rows[-window:];positive=[r for r in tail if r['delta_loglik']>0 and np.isfinite(r['delta_loglik'])]
    ratios=[b['delta_loglik']/a['delta_loglik'] for a,b in zip(tail,tail[1:])
            if a['delta_loglik']>0 and b['delta_loglik']>0 and b['iteration']==a['iteration']+1]
    rho=np.nan
    if len(positive)>=10:
        x=np.array([r['iteration'] for r in positive],float); y=np.log([r['delta_loglik'] for r in positive])
        slope=float(np.linalg.lstsq(np.c_[np.ones(len(x)),x-x.mean()],y,rcond=None)[0][1])
        rho=math.exp(slope) if slope<700 else float('inf')
    current=rows[-1]['R_loglik_20'];projected=np.nan
    if np.isfinite(current) and current<1e-6:
        projected=0
    elif 0<rho<1 and np.isfinite(current) and current>0:
        projected=max(0,int(math.floor(math.log(1e-6/current)/math.log(rho)))+1)
    return dict(estimated_local_contraction_rho=rho,
        median_positive_increment_ratio=float(np.median(ratios)) if len(ratios)>=5 else np.nan,
        positive_increment_count=len(positive),adjacent_positive_ratio_count=len(ratios),window=min(window,len(rows)),
        projected_iterations_to_plateau=projected,projection_changes_iteration_cap=False)


def trajectory_status(state):
    if state is None:return 'PENDING'
    if state.converged:return 'STRICTLY_CONVERGED'
    if state.status in ('PROFILE_NUMERICAL_FAILURE','ROW_PROFILE_MONOTONICITY_FAILURE','STABLE_PROFILE_STEP_FAILURE'):
        return 'NUMERICAL_FAILURE'
    if len(state.history_)<1600:return 'IN_PROGRESS'
    if state.long_history[-1]['diagnostic_likelihood_plateau']:
        return 'LIKELIHOOD_PLATEAU_BUT_PARAMETER_NOT_CONVERGED'
    return 'STILL_PROGRESSING_AT_1600'


def endpoint(alpha,rows):
    pair=[r for r in rows if r['alpha']==alpha]
    strict=[r for r in pair if r['trajectory_status']=='STRICTLY_CONVERGED']
    gap=None;value=None;winner=None
    if len(strict)==2:
        s0=next(r for r in strict if r['start_label']=='S0_IND');s2=next(r for r in strict if r['start_label']=='S2_TRUTH')
        gap=s2['observed_loglik']-s0['observed_loglik']
        status='RELIABLE_SAME_BASIN' if abs(gap)<=2 else 'RELIABLE_DISTINCT_CONVERGED_BASINS'
        best=min(strict,key=lambda r:(-r['observed_loglik'],r['start_label']))
        value,winner=best['observed_loglik'],best['start_label']
    elif len(strict)==1:status='PROVISIONAL_ONE_START_CONVERGED'
    else:status='UNRESOLVED_NO_STRICT_CONVERGENCE'
    return dict(alpha=alpha,endpoint_status=status,reliable=len(strict)==2,strict_starts=len(strict),
        delta_start=gap,best_validated_profile_likelihood=value,winning_start=winner,
        global_optimum_claimed=False)


def decision(endpoints,rows,complete):
    usable=all(r['reliable'] for r in endpoints) and len(endpoints)==2
    contrast='PROFILE_ENDPOINT_COMPARISON_UNRESOLVED';delta=None
    diagnosis='INCONCLUSIVE';mechanism='UNRESOLVED';next_experiment='COMPLETE_38O_FROZEN_FOUR_TRAJECTORIES'
    if usable:
        values={r['alpha']:r['best_validated_profile_likelihood'] for r in endpoints};delta=values[1.]-values[0.]
        if delta>2:
            contrast='TRUTH_FAVORED_AFTER_FULL_L3_PROFILING';diagnosis='OBSERVED_PROFILE_FAVORS_TRUE_EDGE'
            mechanism='OPTIMIZATION_OR_FIXED_POINT_FAILURE_SUPPORTED'
            next_experiment='VALIDATE_PROFILE_TRUTH_PREFERENCE_ON_MILD_AND_SEVERE_MISSED_EDGES'
        elif delta < -2:
            contrast='ATTENUATION_FAVORED_AFTER_FULL_L3_PROFILING';diagnosis='OBSERVED_PROFILE_FAVORS_ATTENUATED_EDGE'
            mechanism='OBSERVED_LIKELIHOOD_IDENTIFICATION_PROBLEM_SUPPORTED'
            next_experiment='VALIDATE_PROFILE_ATTENUATION_PREFERENCE_ON_MILD_AND_SEVERE_MISSED_EDGES'
        else:
            contrast='ENDPOINTS_LIKELIHOOD_EQUIVALENT';diagnosis='OBSERVED_PROFILE_ENDPOINTS_EQUIVALENT'
            mechanism='WEAK_PROFILE_IDENTIFIABILITY_SUPPORTED';next_experiment='MEDIAN_EDGE_INTERMEDIATE_ALPHA_PROFILE'
        if any(r['endpoint_status']=='RELIABLE_DISTINCT_CONVERGED_BASINS' for r in endpoints):
            diagnosis='DISTINCT_CONVERGED_BASINS_COMPLICATE_PROFILE';mechanism='MULTIBASIN_GEOMETRY_SUPPORTED'
    exhausted=bool(complete and any(r['final_iteration']==1600 and not r['strict_convergence'] for r in rows))
    if any(r['trajectory_status'] in ('NUMERICAL_FAILURE','CHECKPOINT_FAILURE') for r in rows):
        diagnosis='NUMERICAL_FAILURE';mechanism='UNRESOLVED';next_experiment='FIX_L3_NUMERICAL_OR_CHECKPOINT_FAILURE'
    elif exhausted and not usable:
        diagnosis='ORDINARY_L3_EM_UNRESOLVED_BY_1600';mechanism='COMPUTATIONAL_BOTTLENECK_PREVENTS_DIAGNOSIS'
        next_experiment='FULL_MAP_L3_ACCELERATION_DIAGNOSTIC'
    return dict(primary_contrast=contrast,delta_L3=delta,primary_diagnosis=diagnosis,
        mechanistic_consequence=mechanism,NEXT_EXPERIMENT=next_experiment,
        computational_status='L3_ORDINARY_EM_IMPRACTICAL_WITHIN_1600' if exhausted and not usable else 'WITHIN_FROZEN_SCOPE',
        complete=complete,both_endpoints_reliable=usable,one_edge_only=True,global_maximum_claimed=False)

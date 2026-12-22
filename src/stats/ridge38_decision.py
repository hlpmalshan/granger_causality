"""38N local plateau reliability, basin and next-step interpretation."""
import numpy as np
from src.ssm.plik38_likelihood import B
from src.ssm.ridge38_continuation import CONFIRMED
from src.stats.ridge38_metrics import classify


def summarize_continuation(value,cfg):
    state=value['state']; rows=value['diagnostic_history']; delta=state.observed_loglik-state.origin_ll
    relative=abs(delta)/(1+abs(state.origin_ll)); metrics=classify(rows,cfg)
    result=dict(status=state.status,n_iterations=len(state.history_),new_iterations=len(state.history_)-100,
        original_convergence_met=state.converged,plateau_confirmed=state.status==CONFIRMED,
        observed_loglik=state.observed_loglik,observed_loglik_100=state.origin_ll,
        delta_loglik_100_to_end=delta,relative_loglik_100_to_end=relative,
        iteration100_likelihood_value_status='ITER100_LIKELIHOOD_VALUE_STABLE' if relative<1e-6 else 'ITER100_LIKELIHOOD_VALUE_NOT_STABLE',
        **metrics)
    for key,first,last in [('A',state.origin_param['A'],state.param['A']),
                           ('B',B(state.origin_param),B(state.param)),('Q',state.origin_param['Q'],state.param['Q'])]:
        change=float(np.linalg.norm(last-first)); norm=float(np.linalg.norm(first))
        result['D_'+key]=change
        result['D_'+key+'_normalized']=change/norm if norm>0 else np.nan
        result['D_'+key+'_normalization_available']=norm>0
    return result


def compare_pair(first,second,cfg):
    """A strict local optimum is valid, but distinct settled basins take priority."""
    reliable=lambda v:bool(v and (v['summary']['original_convergence_met'] or v['summary']['plateau_confirmed']))
    a,b=reliable(first),reliable(second)
    delta=second['summary']['observed_loglik']-first['summary']['observed_loglik'] if a and b else None
    basin='UNRESOLVED'
    if delta is not None:
        basin='SAME_LIKELIHOOD_PLATEAU' if abs(delta)<=2 else 'DISTINCT_LIKELIHOOD_BASINS'
    if basin=='DISTINCT_LIKELIHOOD_BASINS':
        status='PROFILE_VALUE_UNRELIABLE'
    elif any(v and v['summary']['original_convergence_met'] for v in (first,second)):
        status='PROFILE_VALUE_RELIABLE'
    elif a and b:
        status='PROFILE_VALUE_RELIABLE'
    elif a or b:
        status='PROFILE_VALUE_PROVISIONAL'
    else:
        status='PROFILE_VALUE_UNRELIABLE'
    candidates=[v for v in (first,second) if reliable(v)]
    best=max(candidates,key=lambda v:v['summary']['observed_loglik']) if candidates else None
    result=dict(basin_classification=basin,delta_basin=delta,endpoint_reliability=status,
        profile_loglik=best['summary']['observed_loglik'] if best else None,
        winning_start=best['item']['start_label'] if best else None,
        likelihood_equivalent_parameter_nonuniqueness=False)
    if a and b:
        for key,p,q in [('A',first['state'].param['A'],second['state'].param['A']),
                         ('B',B(first['state'].param),B(second['state'].param)),('Q',first['state'].param['Q'],second['state'].param['Q'])]:
            result[key+'_between_start_relative_difference']=float(np.linalg.norm(q-p)/(1+np.linalg.norm(p)))
        result['likelihood_equivalent_parameter_nonuniqueness']=bool(basin=='SAME_LIKELIHOOD_PLATEAU' and
            max(result[k+'_between_start_relative_difference'] for k in ('A','B','Q'))>=cfg['parameter_nonuniqueness_threshold'])
    return result


def endpoint_comparison(zero,one):
    if zero['endpoint_reliability']!='PROFILE_VALUE_RELIABLE' or one['endpoint_reliability']!='PROFILE_VALUE_RELIABLE':
        return dict(endpoint_decision='ENDPOINT_COMPARISON_UNRESOLVED',delta_loglik=None)
    delta=one['profile_loglik']-zero['profile_loglik']
    return dict(delta_loglik=delta,endpoint_decision='TRUTH_FAVORED' if delta>2 else
                'ATTENUATION_FAVORED' if delta < -2 else 'ENDPOINTS_LIKELIHOOD_EQUIVALENT')


def decide(trajectories,basins,endpoints,complete):
    counts=dict(ridge=sum(r.get('LIKELIHOOD_RIDGE_SUPPORTED',False) for r in trajectories),
        progressing=sum(r.get('classification') in ('STILL_PROGRESSING_AT_100','STILL_PROGRESSING_AT_END') or
                        (r.get('stageA_classification')=='STILL_PROGRESSING_AT_100' and r.get('relative_loglik_100_to_end',0)>=1e-6) for r in trajectories),
        oscillatory=sum(r.get('classification')=='OSCILLATORY_OR_DAMPING_LIMITED' for r in trajectories),
        numerical=sum(r.get('status') in ('PROFILE_NUMERICAL_FAILURE','ROW_PROFILE_MONOTONICITY_FAILURE') or
                      r.get('classification')=='NUMERICAL_STALL' for r in trajectories))
    def majority(predicate):
        chosen=[r for r in trajectories if predicate(r)]
        return len(chosen)>4 and {r['edge_kind'] for r in chosen}=={'MISSED','RETAINED'}
    diagnosis='INCONCLUSIVE'
    if counts['numerical']:
        diagnosis='L3_NUMERICAL_IMPLEMENTATION_PROBLEM'
    elif any(r['basin_classification']=='DISTINCT_LIKELIHOOD_BASINS' for r in basins):
        diagnosis='MULTIPLE_LOCAL_LIKELIHOOD_BASINS'
    elif complete and majority(lambda r:r.get('classification')=='OSCILLATORY_OR_DAMPING_LIMITED'):
        diagnosis='DAMPING_OR_STABILITY_LIMITED_OPTIMIZATION'
    elif complete and majority(lambda r:r.get('LIKELIHOOD_RIDGE_SUPPORTED',False)):
        diagnosis='FLAT_NUISANCE_LIKELIHOOD_RIDGE'
    elif complete and majority(lambda r:r.get('classification') in ('STILL_PROGRESSING_AT_100','STILL_PROGRESSING_AT_END') or
                              (r.get('stageA_classification')=='STILL_PROGRESSING_AT_100' and r.get('relative_loglik_100_to_end',0)>=1e-6)):
        diagnosis='INSUFFICIENT_L3_ITERATION_BUDGET'
    elif complete and any(counts.values()):
        diagnosis='MIXED_CONVERGENCE_GEOMETRY'
    usable=len(endpoints)==4 and all(r['endpoint_reliability']=='PROFILE_VALUE_RELIABLE' for r in endpoints)
    strict=bool(trajectories) and all(r.get('original_convergence_met',False) for r in trajectories)
    consequence='UNRESOLVED'; next_experiment='REVIEW_38N_CONVERGENCE_GEOMETRY'
    if complete and usable and any(r.get('plateau_confirmed') for r in trajectories):
        consequence='L3_PROFILE_VALUES_CAN_BE_USED_WITH_LIKELIHOOD_PLATEAU_RULE'
    elif complete and usable and strict:
        consequence='L3_PROFILE_VALUES_REQUIRE_STRICT_PARAMETER_CONVERGENCE'
    if diagnosis in ('L3_NUMERICAL_IMPLEMENTATION_PROBLEM','DAMPING_OR_STABILITY_LIMITED_OPTIMIZATION'):
        consequence='L3_PROFILE_OPTIMIZATION_MUST_BE_REDESIGNED'
        next_experiment='FIX_L3_CONSTRAINED_EM_BEFORE_SCIENTIFIC_INTERPRETATION'
    elif diagnosis=='FLAT_NUISANCE_LIKELIHOOD_RIDGE' and usable:
        next_experiment='RESUME_38M_PRIORITY_ENDPOINT_COMPARISON_USING_VALIDATED_PLATEAU_RULE'
    elif diagnosis=='INSUFFICIENT_L3_ITERATION_BUDGET':
        next_experiment='EXTEND_ONLY_38M_PRIORITY_L3_ENDPOINTS'
    elif diagnosis=='MULTIPLE_LOCAL_LIKELIHOOD_BASINS':
        next_experiment='MULTISTART_CONTINUATION_L3_PROFILE'
    return dict(primary_diagnosis=diagnosis,secondary_consequence=consequence,NEXT_EXPERIMENT=next_experiment,
                counts=counts,complete=complete,all_four_endpoint_values_reliable=usable,
                historical_38M_modified=False,full_38M_resumed=False,strict_38M_rule_changed=False,
                likelihood_plateau_rule_is_diagnostic=True)

"""38I separates edge identification, conditional localization and point fitting."""
import numpy as np
from src.stats.ncyw38_support import NC,NAIVE,HOYW,ORACLE,IND,HARD
from src.stats.ncyw38_gates import aggregate,confirmation_gate,correction_value
from src.stats.ncyw38_profile_summary import summarize


def localize(edges,profiles,rank_gain):
    lookup={tuple(r[k] for k in ('network_seed','replicate','rho_u','target','source')):r for r in profiles}
    rows=[]
    for edge in edges:
        if not edge['true_active'] or edge['selected_38f']:
            continue
        identity=tuple(edge[k] for k in ('network_seed','replicate','rho_u','target','source'))
        p=lookup.get(identity); row=dict(edge)
        oracle=bool(edge['ORACLE_rank']<=edge['K_i'] and edge['ORACLE_error']<edge['IND_error'])
        independent=bool((edge['NC_rank']<=edge['K_i'] or edge['NC_escape2']) and
            (edge['NC_error']<edge['IND_error'] or edge['NC_rank']<=edge['IND_rank']-rank_gain))
        hoyw=bool(edge['HOYW_rank']<=edge['K_i'] and (edge['HOYW_error']<edge['IND_error'] or edge['HOYW_rank']<=edge['IND_rank']-rank_gain))
        positive=bool(p and p.get('profile_gain_beyond_numerical_tolerance',False))
        flat=bool(p and p.get('profile_optimizer_success',False) and not positive)
        if not oracle:
            label='FINITE_SAMPLE_VARX_IDENTIFIABILITY_LIMIT'
        elif independent and positive:
            label='PARAMETER_FEEDBACK_FIXED_POINT_SUPPRESSION_SUPPORTED'
        elif independent and flat:
            label='OBSERVED_LIKELIHOOD_EDGE_IDENTIFIABILITY_WEAK'
        elif not independent and not hoyw and flat:
            label='OBSERVATION_PROJECTION_INFORMATION_LOSS'
        elif not independent and not hoyw:
            label='PROJECTION_STAGE_SIGNAL_LOSS_PROFILE_UNASSESSED'
        else:
            label='INCONCLUSIVE'
        row.update(oracle_identifies=oracle,NC_identifies=independent,HOYW_identifies=hoyw,localization=label,
            profile_assessed=p is not None,profile_delta_loglik=p.get('profile_delta_loglik',np.nan) if p else np.nan,
            profile_c_hat=p.get('profile_c_hat',np.nan) if p else np.nan,
            profile_evidence_tolerance=p.get('profile_evidence_tolerance',np.nan) if p else np.nan)
        rows.append(row)
    return rows


def decide(development,confirmation,profiles,development_decision,config,status,reason=None):
    profile_summary=summarize(profiles)
    localization=localize([e for v in development+confirmation for e in v['edges']],profiles,
        config['confirmation_limits']['missed_rank_gain_over_IND'])
    common=dict(profile_summary=profile_summary,localization=localization,
        full_estimator_success='NOT_ASSESSED_AS_PRODUCTION_ESTIMATOR',new_38F_integration_performed=False)
    if status=='NC_VARX_IMPLEMENTATION_FAILURE':
        return dict(common,primary_diagnosis=status,edge_identification_success=False,complete=False,next_pipeline_step='Resolve implementation qualification before scientific evaluation')
    if reason or len(development)!=18 or len(confirmation)!=18 or not all(v['numerically_valid'] for v in development+confirmation):
        return dict(common,primary_diagnosis='INCONCLUSIVE',edge_identification_success=False,complete=False,next_pipeline_step='Complete the frozen independent-moment study')
    confirmation_result=confirmation_gate(confirmation,config)
    dev=aggregate(development); conf=confirmation_result['summary']; nc,naive,ind,hard,hoyw=[conf['methods'][m] for m in (NC,NAIVE,IND,HARD,HOYW)]
    strong_escape=bool(dev['escape']['n_missed'] and conf['escape']['n_missed'] and
        2*dev['escape']['n_missed_captured']>=dev['escape']['n_missed'] and 2*conf['escape']['n_missed_captured']>=conf['escape']['n_missed'])
    ordinary=confirmation_result['passed']; strong=bool(ordinary and strong_escape and profile_summary['profile_evidence_supports_independent_candidates'])
    labels=[r['localization'] for r in localization]
    estimate_gain=bool(nc['A_active_RMSE']<naive['A_active_RMSE'] or nc['A_norm_AUPRC']>naive['A_norm_AUPRC'])
    missed_gain=bool(nc['MISSED_ACTIVE_LAG_VECTOR_RMSE']<ind['MISSED_ACTIVE_LAG_VECTOR_RMSE'] or
        nc['MISSED_ACTIVE_RANK_MEAN']<=ind['MISSED_ACTIVE_RANK_MEAN']-config['confirmation_limits']['missed_rank_gain_over_IND'])
    ho_signal=bool(hoyw['support_valid'] and (hoyw['pooled_recall']>hard['pooled_recall'] or
        hoyw['MISSED_ACTIVE_LAG_VECTOR_RMSE']<ind['MISSED_ACTIVE_LAG_VECTOR_RMSE']))
    weak_count=sum(v['fits'][NC]['row']['CORRECTED_GRAM_GEOMETRY_WEAK'] for v in development+confirmation)
    if strong:
        diagnosis='INDEPENDENT_NC_EDGE_IDENTIFIER_STRONGLY_VALIDATED'
    elif ordinary:
        diagnosis='INDEPENDENT_NC_EDGE_IDENTIFIER_VALIDATED'
    elif 'PARAMETER_FEEDBACK_FIXED_POINT_SUPPRESSION_SUPPORTED' in labels:
        diagnosis='PARAMETER_FEEDBACK_FIXED_POINT_SUPPRESSION_SUPPORTED'
    elif 'OBSERVED_LIKELIHOOD_EDGE_IDENTIFIABILITY_WEAK' in labels:
        diagnosis='OBSERVED_LIKELIHOOD_EDGE_IDENTIFIABILITY_WEAK'
    elif 'OBSERVATION_PROJECTION_INFORMATION_LOSS' in labels:
        diagnosis='OBSERVATION_PROJECTION_INFORMATION_LOSS'
    elif ho_signal and not missed_gain:
        diagnosis='HOYW_ONLY_EDGE_SIGNAL'
    elif missed_gain and nc['A_zero_RMSE']>hard['A_zero_RMSE']:
        diagnosis='NC_RECOVERS_MISSED_EDGES_BUT_IS_TOO_NOISY_GLOBALLY'
    elif estimate_gain and not missed_gain:
        diagnosis='NC_CORRECTION_IMPROVES_ESTIMATION_BUT_NOT_MISSED_EDGES'
    elif weak_count:
        diagnosis='CORRECTED_GRAM_GEOMETRY_WEAK'
    else:
        diagnosis='NC_VARX_NO_INCREMENTAL_VALUE'
    if ordinary:
        next_step='A separate frozen NC escape-candidate + historical EM/ARD integration experiment; no integration in 38I'
    elif diagnosis=='CORRECTED_GRAM_GEOMETRY_WEAK':
        next_step='Investigate finite-sample corrected-moment geometry before changing the production estimator'
    elif diagnosis in ('OBSERVATION_PROJECTION_INFORMATION_LOSS','OBSERVED_LIKELIHOOD_EDGE_IDENTIFIABILITY_WEAK'):
        next_step='A separate observation/projection-identifiability study; retain the matched true-state oracle comparison'
    elif ho_signal:
        next_step='A separate frozen higher-lag candidate-validation study, with no production modification here'
    else:
        next_step='Use the per-edge oracle/projection/profile localization to select the next identifiability study'
    return dict(common,primary_diagnosis=diagnosis,edge_identification_success=bool(ordinary),strongly_validated=strong,
        complete=True,confirmation_result=confirmation_result,development_result=development_decision,
        corrected_gram_weak_case_count=weak_count,next_pipeline_step=next_step)

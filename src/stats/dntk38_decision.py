"""Prospective mechanism gates, with no outcome-based method winner."""
from fractions import Fraction
import numpy as np
from src.stats.dntk38_support import *
from src.stats.dntk38_metrics import aggregate_edges


def aggregate(values):
    result={}
    if not values:
        return result
    for method in (*METHODS,*REFERENCES):
        rows=[v['fits'][method]['row'] for v in values]
        edges=[r for v in values for r in v['edges'] if r['method']==method]
        metrics={k:float(np.mean([r.get(k,np.nan) for r in rows])) for k in ('A_norm_AUPRC','A_norm_AUROC','A_active_RMSE',
            'A_zero_RMSE','A_cross_RMSE','GC_AONLY_NRMSE','GC_AONLY_AUPRC','AONLY_FP_GC_ENERGY_Q95','B_RMSE','Theta_B_RMSE','H_u_NRMSE')}
        stable=all(r.get('stable_VAR',r.get('stationary_VAR',False)) for r in rows)
        result[method]=dict(n_cases=len(values),**metrics,**aggregate_edges(edges),all_raw_VARs_stable=stable)
    return result


def capable(s):
    checks=dict(recall=s['fixedK_pooled_recall']>=.95-1e-12,missed_topK=s['MISSED_ACTIVE_TOPK_FRACTION']>=.90-1e-12,
        missed_rank=s['MISSED_ACTIVE_RANK_MEDIAN']<=4,AUPRC=s['A_norm_AUPRC']>=.80-1e-12)
    return dict(passed=all(checks.values()),checks=checks)


def value(s,ind):
    recall=bool(s['active_total'] and ind['active_total'] and Fraction(s['fixedK_TP'],s['active_total'])>=Fraction(ind['fixedK_TP'],ind['active_total'])-Fraction(2,100))
    rescue=bool(s['MISSED_ACTIVE_TOPK_FRACTION']>=ind['MISSED_ACTIVE_TOPK_FRACTION']+.20-1e-12 or
        s['MISSED_ACTIVE_RANK_MEDIAN']<=ind['MISSED_ACTIVE_RANK_MEDIAN']-3)
    checks=dict(recall=recall,missed_edge_gain=rescue,AUPRC=s['A_norm_AUPRC']>=ind['A_norm_AUPRC']-.05-1e-12,
        FP_GC_Q95=s['AONLY_FP_GC_ENERGY_Q95']<=2*ind['AONLY_FP_GC_ENERGY_Q95'])
    return dict(passed=all(checks.values()),checks=checks)


def geometry(s,lasso):
    return bool(s['MISSED_ACTIVE_TOPK_FRACTION']>=lasso['MISSED_ACTIVE_TOPK_FRACTION']+.15-1e-12 or
        s['MISSED_ACTIVE_RANK_MEDIAN']<=lasso['MISSED_ACTIVE_RANK_MEDIAN']-3)


def pressure_gap(posteriors):
    keyed={}
    for post in posteriors:
        for r in post['pressure']:
            if r['reference_vector']=='PRESSURE_AT_ZERO' and r['historically_missed_38F']:
                key=(r['network_seed'],r['replicate'],r['rho_u'],r['target'],r['source'])
                keyed.setdefault(key,{})[r['posterior_regime']]=r
    complete=[v for v in keyed.values() if all(reg in v for reg in REGIMES)]
    result=dict(n_paired_missed=len(complete),primary_reference='PRESSURE_AT_ZERO',
        TRUE_to_IND_median_rank_loss=float(np.median([v[IND_POST]['pressure_rank']-v[TRUE_POST]['pressure_rank'] for v in complete])) if complete else np.nan,
        IND_to_38F_median_rank_loss=float(np.median([v[F_POST]['pressure_rank']-v[IND_POST]['pressure_rank'] for v in complete])) if complete else np.nan)
    for reg in REGIMES:
        result[reg+'_median_pressure_rank']=float(np.median([v[reg]['pressure_rank'] for v in complete])) if complete else np.nan
    return result


def decide(values,posteriors,status,reason=None):
    subsets={reg:[v for v in values if v['meta']['posterior_regime']==reg] for reg in REGIMES}
    summaries={reg:aggregate(part) for reg,part in subsets.items()}
    complete=bool(all(len(part)==18 for part in subsets.values()) and len(posteriors)==54)
    pressure=pressure_gap(posteriors); gates={}; group_value=False
    if complete:
        T,I=summaries[TRUE_POST],summaries[IND_POST]
        for method in SPARSE:
            t=capable(T[method]); v=value(I[method],I[IND]); paired=LASSO if method==DANTZIG else GLASSO
            same_geometry=geometry(I[method],I[paired]) if method in DANTZIGS else False
            s=I[method]
            strong=bool(s['MISSED_ACTIVE_TOPK_FRACTION']>=.70-1e-12 and s['ESCAPE2_MISSED_ACTIVE_RESCUE_RATE']>=.50-1e-12 and
                s['fixedK_pooled_recall']>=.92-1e-12 and s['A_norm_AUPRC']>=.50-1e-12)
            gates[method]=dict(TRUE_POST_DANTZIG_CAPABLE=t['passed'],TRUE_POST_gate=t,
                IND_POST_DANTZIG_VALUE=v['passed'],IND_POST_gate=v,DANTZIG_MSTEP_RESCUE_STRONG=strong,
                MSTEP_GEOMETRY_CONTRIBUTES=same_geometry,
                ESTEP_FIXED_POINT_SUPPRESSION_SUPPORTED=bool(t['passed'] and not v['passed'] and pressure['TRUE_to_IND_median_rank_loss']>=5))
        g,e=I[GDANTZIG],I[DANTZIG]
        comparisons={k:bool(g[k]>e[k]+1e-12) for k in ('A_norm_AUPRC','fixedK_pooled_recall','MISSED_ACTIVE_TOPK_FRACTION','GC_AONLY_AUPRC')}
        comparisons['MISSED_ACTIVE_RANK_MEDIAN']=bool(g['MISSED_ACTIVE_RANK_MEDIAN']<e['MISSED_ACTIVE_RANK_MEDIAN']-1e-12)
        group_value=bool(sum(comparisons.values())>=2 and g['A_zero_RMSE']<=1.2*e['A_zero_RMSE'])
    else:
        comparisons={}
    flags=dict(TRUE_POST_DANTZIG_CAPABLE=any(gates.get(m,{}).get('TRUE_POST_DANTZIG_CAPABLE',False) for m in DANTZIGS),
        IND_POST_DANTZIG_VALUE=any(gates.get(m,{}).get('IND_POST_DANTZIG_VALUE',False) for m in DANTZIGS),
        DANTZIG_MSTEP_RESCUE_STRONG=any(gates.get(m,{}).get('DANTZIG_MSTEP_RESCUE_STRONG',False) for m in DANTZIGS),
        MSTEP_GEOMETRY_CONTRIBUTES=any(gates.get(m,{}).get('MSTEP_GEOMETRY_CONTRIBUTES',False) for m in DANTZIGS),
        GROUP_DANTZIG_ADDS_VALUE=group_value,
        ESTEP_FIXED_POINT_SUPPRESSION_SUPPORTED=any(gates.get(m,{}).get('ESTEP_FIXED_POINT_SUPPRESSION_SUPPORTED',False) for m in DANTZIGS))
    supported=any(all(gates.get(m,{}).get(k,False) for k in ('TRUE_POST_DANTZIG_CAPABLE','IND_POST_DANTZIG_VALUE','MSTEP_GEOMETRY_CONTRIBUTES')) for m in DANTZIGS)
    insufficient=bool(complete and all(gates[m]['TRUE_POST_DANTZIG_CAPABLE'] and not gates[m]['IND_POST_DANTZIG_VALUE'] for m in SPARSE))
    true_geometry=bool(complete and any(geometry(summaries[TRUE_POST][m],summaries[TRUE_POST][LASSO if m==DANTZIG else GLASSO]) for m in DANTZIGS))
    no_value=bool(complete and flags['TRUE_POST_DANTZIG_CAPABLE'] and not flags['MSTEP_GEOMETRY_CONTRIBUTES'] and
        not true_geometry and not flags['IND_POST_DANTZIG_VALUE'])
    diagnosis='INCONCLUSIVE'
    if status in ('POSTERIOR_MOMENT_REPLAY_FAILURE','38K_IMPLEMENTATION_FAILURE'):
        diagnosis=status
    elif status=='COMPLETED' and complete and not reason:
        if flags['DANTZIG_MSTEP_RESCUE_STRONG']:
            diagnosis='DANTZIG_MSTEP_RESCUE_STRONG'
        elif supported:
            diagnosis='DANTZIG_MSTEP_RESCUE_SUPPORTED'
        elif group_value:
            diagnosis='GROUP_DANTZIG_ADDS_VALUE'
        elif flags['MSTEP_GEOMETRY_CONTRIBUTES']:
            diagnosis='MSTEP_GEOMETRY_CONTRIBUTES_BUT_IS_NOT_DOMINANT'
        elif insufficient:
            diagnosis='POSTERIOR_INFORMATION_INSUFFICIENT_FOR_ANY_MSTEP'
        elif flags['ESTEP_FIXED_POINT_SUPPRESSION_SUPPORTED']:
            diagnosis='ESTEP_FIXED_POINT_SUPPRESSION_SUPPORTED'
        elif no_value:
            diagnosis='DANTZIG_MSTEP_NO_INCREMENTAL_VALUE'
        elif not flags['TRUE_POST_DANTZIG_CAPABLE']:
            diagnosis='DANTZIG_MSTEP_NOT_COMPATIBLE_WITH_CURRENT_VARX5_STRUCTURE'
    final_ready=complete and status=='COMPLETED' and not reason
    full_EM=bool(final_ready and (flags['IND_POST_DANTZIG_VALUE'] or flags['DANTZIG_MSTEP_RESCUE_STRONG']))
    inference=bool(final_ready and any(gates[m]['IND_POST_DANTZIG_VALUE'] and gates[m]['MSTEP_GEOMETRY_CONTRIBUTES'] and
        summaries[IND_POST][m]['all_raw_VARs_stable'] for m in DANTZIGS))
    return dict(primary_diagnosis=diagnosis,execution_status=status,reason=reason,complete=complete,
        flags=flags,method_gates=gates,group_comparisons=comparisons,pressure_comparison=pressure,
        summaries=summaries,POSTERIOR_INFORMATION_INSUFFICIENT_FOR_ANY_MSTEP=insufficient,
        FULL_DANTZIG_EM_RECOMMENDED=full_EM,LYU_INFERENCE_EXTENSION_WORTH_DERIVING=inference,
        SCALE_READY=False,confirmation_opened=False,full_Dantzig_EM_performed=False,truth_selected_winner=False,
        NEXT_EXPERIMENT='Full sparse Dantzig EM is justified by the fixed gate; separate VARX5/C/R inference derivation required.' if full_EM else
            'Investigate posterior/E-step fixed-point suppression when pressure supports it; otherwise close the optimizer branch or report inconclusive mechanism.')

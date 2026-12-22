"""Final 38H attribution keeps numerical and secondary findings explicit."""
import json
import numpy as np
import pandas as pd
from src.stats.srh38_support import DIAGNOSES,HARD,method
from src.stats.srh38_gates import confirmation_gates,network_rescue,paired_safety
from src.stats.srh38_metrics import summarize_edges


def network_checks(values,hard_rows):
    rows=[]; compensation=[]
    for n in (370106,370107,370108):
        for rho in (0.,.95):
            subset=[v for v in values if v['row']['network_seed']==n and v['row']['rho_u']==rho]
            h=[v for v in hard_rows if v['network_seed']==n and v['rho_u']==rho]
            if len(subset)!=3 or len(h)!=3:
                return dict(passed=False,rows=rows,compensation_supported=False,compensation=compensation)
            s=[v['row'] for v in subset]; safety=paired_safety(s,h,'CONF')
            edges=[e for v in subset for e in v['populations']['edges']]
            pooled=summarize_edges(edges)
            gc=bool(safety['soft_means']['GC_NRMSE']<=1.03*safety['hard_means']['GC_NRMSE'] and
                safety['soft_means']['GC_AUPRC']>=safety['hard_means']['GC_AUPRC']-.01)
            tail=bool(safety['soft_means']['FP_GC_ENERGY_Q95']<=safety['hard_means']['FP_GC_ENERGY_Q95'])
            assessed=pooled['n_missed_active']>0
            rescue=bool(pooled['MISSED_ACTIVE_RMSE_REDUCTION']>=0) if assessed else True
            rows.append(dict(network_seed=n,rho_u=rho,n_missed_active=pooled['n_missed_active'],rescue_assessed=assessed,
                rescue_nonnegative=rescue,GC_preserved=gc,FP_Q95_nonincreasing=tail,passed=rescue and gc and tail))
            if assessed:
                # Hard-reference AONLY geometry is retained in per-edge fields
                # for a comparison on the exact same missed-edge population.
                missed=[e for e in edges if e['missed_active_38f']]
                hard_aonly=np.mean([e['HARD_GC_AONLY_curve_NRMSE'] for e in missed])
                delta=pooled['OLD_FP95_RETAINED_TOTAL_ENERGY_CHANGE']
                has_tail=any(e['was_38f_FP95'] and e['selected_38f'] for e in edges)
                direct=bool(pooled['MISSED_ACTIVE_RMSE_REDUCTION']>0)
                gc_gain=bool(pooled['MISSED_ACTIVE_GC_AONLY_NRMSE']<hard_aonly)
                compensation.append(dict(network_seed=n,rho_u=rho,coefficient_improved=direct,AONLY_improved=gc_gain,
                    original_retained_FP95_assessed=has_tail,original_retained_FP95_total_change=delta,
                    supported=bool(direct and gc_gain and has_tail and delta<0)))
    return dict(passed=all(r['passed'] for r in rows),rows=rows,
        compensation_supported=bool(compensation and all(r['supported'] for r in compensation)),compensation=compensation)


def decide(root,values,hard_rows,status,reason=None):
    if status in DIAGNOSES and status!='INCONCLUSIVE':
        return dict(overall_diagnosis=status,complete_evidence=False,scale_ready=False,compensation_supported=False)
    if reason or len(values)!=18 or len(hard_rows)!=18 or not all(v['completed'] for v in values):
        return dict(overall_diagnosis='INCONCLUSIVE',complete_evidence=False,scale_ready=False,compensation_supported=False)
    gates=confirmation_gates(values,hard_rows); network=network_checks(values,hard_rows)
    technical=all(g['technical'] for g in gates)
    safety=all(g['safety']['passed'] for g in gates)
    rescue=all(g['rescue']['passed'] for g in gates)
    tail=all(g['FP_tail_improved'] for g in gates)
    sensitivity_path=root/'initialization_sensitivity.json'
    sensitive=json.loads(sensitivity_path.read_text()).get('sensitive',False) if sensitivity_path.exists() else False
    leakage=False; compensation_failure=False
    for g in gates:
        s,h=g['safety']['soft_means'],g['safety']['hard_means']
        r=g['rescue']; positive_rescue_leakage=r['RESCUE_NULL_A_RMSE']>0 or r['RESCUE_NULL_GC_AONLY_Q95']>0
        leakage |= positive_rescue_leakage and (s['A_zero_RMSE']>1.05*h['A_zero_RMSE'] or s['FP_GC_ENERGY_Q95']>1.05*h['FP_GC_ENERGY_Q95'])
        rho=g['rho_u']; subset=[v for v in values if v['row']['rho_u']==rho]
        strong_A_movement=np.mean([v['row']['A_relative_change_from_38F'] for v in subset])>.05
        compensation_failure |= strong_A_movement and (s['B_RMSE']>1.05*h['B_RMSE'] or s['H_u_NRMSE']>1.05*h['H_u_NRMSE'])
    tail_safe=all(g['safety']['soft_means']['FP_GC_ENERGY_Q95']<=1.05*g['safety']['hard_means']['FP_GC_ENERGY_Q95'] for g in gates)
    if not technical:
        diagnosis='INCONCLUSIVE'
    elif leakage:
        diagnosis='SOFT_RESCUE_REOPENS_NULL_LEAKAGE'
    elif compensation_failure:
        diagnosis='SOFT_RESCUE_CAUSES_A_B_COMPENSATION'
    elif sensitive:
        diagnosis='SOFT_RESCUE_LOCAL_OPTIMUM_SENSITIVE'
    elif safety and rescue and tail and network['passed']:
        diagnosis='SOFT_RESCUE_VALIDATED'
    elif safety and rescue and tail_safe and not tail:
        diagnosis='SOFT_RESCUE_RECOVERS_MISSED_ACTIVES_BUT_FP_TAIL_PERSISTS'
    elif tail and not rescue:
        diagnosis='SOFT_RESCUE_REDUCES_FP_TAIL_BUT_DOES_NOT_RECOVER_MISSED_ACTIVES'
    elif any(g['rescue']['MISSED_ACTIVE_RMSE_REDUCTION']>=.10 or g['FP_tail_improved'] for g in gates):
        diagnosis='SOFT_RESCUE_PARTIAL_SUCCESS'
    else:
        diagnosis='SOFT_RESCUE_NO_MATERIAL_GAIN'
    return dict(overall_diagnosis=diagnosis,complete_evidence=True,scale_ready=diagnosis=='SOFT_RESCUE_VALIDATED',
        confirmation_gates=gates,network_consistency=network,initialization_sensitive=sensitive,
        compensation_supported=network['compensation_supported'],LGC_used_in_gates=False)

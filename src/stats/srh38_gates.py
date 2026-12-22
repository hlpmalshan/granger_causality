"""Prospective 38H paired gates; no confirmation outcome enters selection."""
import numpy as np
import pandas as pd
from src.stats.srh38_metrics import summarize_edges
from src.stats.srh38_support import KAPPAS,method
from src.stats.spgp38_workflow import technically_valid


def paired_safety(soft,hard,phase):
    s,h=pd.DataFrame(soft),pd.DataFrame(hard)
    ids=['network_seed','replicate','rho_u']
    if len(s)!=len(h) or sorted(map(tuple,s[ids].to_numpy()))!=sorted(map(tuple,h[ids].to_numpy())):
        raise ValueError('Unpaired 38H safety comparison')
    a,b=s.mean(numeric_only=True),h.mean(numeric_only=True)
    ratios=dict(A_zero_RMSE=1.05 if phase=='CONF' else 1.08,B_RMSE=1.05,state_MSE=1.03,GC_NRMSE=1.03)
    if phase!='TRIAGE':
        ratios['A_active_RMSE']=1.05
    if phase=='CONF':
        ratios['Q_RMSE']=1.08
    if phase in ('TRIAGE','CONF'):
        ratios['FP_GC_ENERGY_MEAN']=1.05
    if phase!='CONF':
        ratios['FP_GC_ENERGY_Q95']=1.05
    checks={k:bool(np.isfinite(a[k]) and a[k]<=limit*b[k]) for k,limit in ratios.items()}
    checks['GC_AUPRC']=bool(np.isfinite(a.GC_AUPRC) and a.GC_AUPRC>=b.GC_AUPRC-.01)
    old_unstable=sum(float(r.get('spectral_radius_before_projection',r['final_radius']))>=1 for r in hard)
    new_unstable=sum(float(r.get('spectral_radius_before_projection',r['final_radius']))>=1 for r in soft)
    checks['no_increased_final_raw_instability']=new_unstable<=old_unstable
    return dict(passed=all(checks.values()),checks=checks,
        soft_means={k:float(a[k]) for k in set(ratios)|{'GC_AUPRC','FP_GC_ENERGY_Q95','FP_GC_ENERGY_MEAN','Q_RMSE','H_u_NRMSE'}},
        hard_means={k:float(b[k]) for k in set(ratios)|{'GC_AUPRC','FP_GC_ENERGY_Q95','FP_GC_ENERGY_MEAN','Q_RMSE','H_u_NRMSE'}},
        final_raw_unstable_soft=new_unstable,final_raw_unstable_hard=old_unstable)


def technical(rows,triage=False):
    if triage:
        return bool(technically_valid(rows,6) and all(r['converged'] for r in rows))
    return all(technically_valid([r for r in rows if r['rho_u']==rho],9) and
        sum(r['converged'] for r in rows if r['rho_u']==rho)>=8 for rho in (0.,.95))


def rescue_gate(edges,phase):
    pooled=summarize_edges(edges); required=.15 if phase=='TRIAGE' else .10
    fraction=.50 if phase=='TRIAGE' else .60
    passed=bool(pooled['n_missed_active']>0 and pooled['MISSED_ACTIVE_RMSE_REDUCTION']>=required and
        pooled['MISSED_ACTIVE_IMPROVED_FRACTION']>=fraction)
    return dict(passed=passed,required_reduction=required,required_improved_fraction=fraction,**pooled)


def network_rescue(edges,by_rho=False):
    frame=pd.DataFrame(edges); rows=[]; keys=['network_seed']+(['rho_u'] if by_rho else [])
    for ids,f in frame.groupby(keys):
        ids=ids if isinstance(ids,tuple) else (ids,)
        result=rescue_gate(f.to_dict('records'),'DEV')
        assessed=result['n_missed_active']>0
        rows.append(dict(zip(keys,ids),n_missed_active=result['n_missed_active'],assessed=assessed,
            nonnegative=bool(result['MISSED_ACTIVE_RMSE_REDUCTION']>=0) if assessed else None,
            reduction=result['MISSED_ACTIVE_RMSE_REDUCTION']))
    return dict(passed=all(r['nonnegative'] for r in rows if r['assessed']),rows=rows)


def triage_summary(candidate_results,hard_rows):
    summary=[]
    for kappa in KAPPAS:
        values=candidate_results[kappa]; rows=[v['row'] for v in values]
        edges=[e for v in values for e in v['populations']['edges']]
        safety=paired_safety(rows,hard_rows,'TRIAGE'); rescue=rescue_gate(edges,'TRIAGE')
        valid=technical(rows,True)
        record=dict(kappa=kappa,method=method(kappa),technical_pass=valid,safety_pass=safety['passed'],
            rescue_pass=rescue['passed'],eligible=bool(valid and safety['passed'] and rescue['passed']),selected=False,
            **rescue,**{'mean_'+k:v for k,v in safety['soft_means'].items()},safety_details=safety)
        record['passed']=record['eligible']; summary.append(record)
        record['mean_FP_GC_MASS_FRACTION']=float(np.mean([r['FP_GC_MASS_FRACTION'] for r in rows]))
    return summary


def choose(summary):
    eligible=[r for r in summary if r['eligible']]
    if not eligible:
        return dict(selected=False,kappa=None,reason='No finite candidate passes every frozen triage requirement',confirmation_used=False)
    rank=lambda r:(r['MISSED_ACTIVE_LAG_VECTOR_RMSE'],-r['MISSED_ACTIVE_IMPROVED_20PCT_FRACTION'],
        r['mean_FP_GC_ENERGY_Q95'],r['RESCUE_NULL_GC_AONLY_Q95'],-r['mean_GC_AUPRC'],r['mean_A_zero_RMSE'],r['mean_B_RMSE'])
    ordered=sorted(eligible,key=rank); best=ordered[0]['MISSED_ACTIVE_LAG_VECTOR_RMSE']
    near=[r for r in ordered if r['MISSED_ACTIVE_LAG_VECTOR_RMSE']==best or
        (best>0 and (r['MISSED_ACTIVE_LAG_VECTOR_RMSE']-best)/best<.02)]
    selected=max(near,key=lambda r:r['kappa'])
    return dict(selected=True,kappa=selected['kappa'],method=selected['method'],confirmation_used=False,
        best_pooled_RMSE=best,near_best_kappas=[r['kappa'] for r in near],
        full_lexicographic_order=[r['kappa'] for r in ordered],reason='Prospective seven-metric order; <2% near-best override favors largest kappa')


def development_gate(values,hard_rows):
    rows=[v['row'] for v in values]; edges=[e for v in values for e in v['populations']['edges']]
    safety=paired_safety(rows,hard_rows,'DEV'); rescue=rescue_gate(edges,'DEV'); networks=network_rescue(edges)
    valid=technical(rows)
    return dict(passed=bool(safety['passed'] and rescue['passed'] and valid and networks['passed']),
        safety=safety,rescue=rescue,technical=valid,network_rescue=networks,confirmation_used=False)


def confirmation_gates(values,hard_rows):
    rows=[]
    for rho in (0.,.95):
        v=[r for r in values if r['row']['rho_u']==rho]; soft=[r['row'] for r in v]
        hard=[r for r in hard_rows if r['rho_u']==rho]
        edges=[e for r in v for e in r['populations']['edges']]
        safety=paired_safety(soft,hard,'CONF'); rescue=rescue_gate(edges,'CONF')
        rows.append(dict(rho_u=rho,safety=safety,rescue=rescue,
            FP_tail_improved=bool(safety['soft_means']['FP_GC_ENERGY_Q95']<safety['hard_means']['FP_GC_ENERGY_Q95']),
            technical=bool(technically_valid(soft,9) and sum(r['converged'] for r in soft)>=8)))
    return rows

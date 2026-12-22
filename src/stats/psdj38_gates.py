"""Prospective 38J gates. Replicates are not treated as independent networks."""
from fractions import Fraction
import numpy as np
from src.stats.psdj38_support import METHODS,ALIASES,NAIVE,RAW,ISO,DIAG,ORACLE
from src.stats.psdj38_metrics import summarize_edges


def aggregate(values):
    result={}
    if not values:
        return result
    methods=set.intersection(*(set(v['fits']) for v in values))
    for method in sorted(methods):
        rows=[v['fits'][method]['row'] for v in values]; supports=[r for v in values for r in v['support'] if r['method']==method]
        tp=sum(r['active_retained'] for r in supports); nt=sum(r['active_total'] for r in supports); total=sum(r['selected_offdiag'] for r in supports)
        valid=all(r['support_valid'] for r in supports); networks=[]
        for net in sorted({r['network_seed'] for r in supports}):
            subset=[r for r in supports if r['network_seed']==net]; at=sum(r['active_retained'] for r in subset); count=sum(r['active_total'] for r in subset)
            networks.append(dict(network_seed=net,recall=at/count if count and valid else np.nan,active_retained=at,active_total=count))
        metrics={k:float(np.mean([r.get(k,np.nan) for r in rows])) for k in ('A_active_RMSE','A_zero_RMSE','A_norm_AUPRC',
            'GC_AONLY_AUPRC','GC_AONLY_NRMSE','AONLY_FP_GC_ENERGY_Q95')}
        result[method]=dict(n_cases=len(values),active_retained=tp,active_total=nt,selected_offdiag=total,
            support_valid=valid,pooled_recall=tp/nt if nt and valid else np.nan,support_precision=tp/total if total and valid else np.nan,
            minimum_network_recall=min(r['recall'] for r in networks),network_recall_rows=networks,**metrics,
            **summarize_edges([e for v in values for e in v['edges']],ALIASES[method]))
    return result


def technical(values,method,cfg):
    rows=[v['fits'][method]['row'] for v in values if method in v['fits']]
    flags=[]
    for row in rows:
        flags.append(bool(row.get('coefficients_finite',False) and np.isfinite(row.get('post_latent_condition_number',np.nan)) and
            row['post_latent_condition_number']<=cfg['condition_limit']*(1+cfg['technical_condition_roundoff_rtol']) and
            row['A_active_RMSE']<=cfg['coefficient_explosion_RMSE_limit'] and row['A_zero_RMSE']<=cfg['coefficient_explosion_RMSE_limit']))
    return dict(passed=bool(len(rows)==18 and all(flags)),n_cases=len(rows),n_failed=sum(not f for f in flags),
        coefficients_explosion_removed=bool(rows and all(r['A_active_RMSE']<=1 and r['A_zero_RMSE']<=1 for r in rows)))


def recall_preserved(row,base):
    return bool(row['support_valid'] and base['support_valid'] and row['active_total'] and base['active_total'] and
        Fraction(row['active_retained'],row['active_total'])>=Fraction(base['active_retained'],base['active_total'])-Fraction(2,100))


def development(values,cfg):
    summary=aggregate(values); base=summary.get(NAIVE,{}); candidates={}
    for method in METHODS:
        if method not in summary:
            continue
        s=summary[method]; t=technical(values,method,cfg)
        checks=dict(technical=t['passed'],AUPRC_gain=s['A_norm_AUPRC']>=base['A_norm_AUPRC']+.02-1e-12,
            support_preserved=recall_preserved(s,base),missed_median_rank=s['MISSED_ACTIVE_RANK_MEDIAN']<=base['MISSED_ACTIVE_RANK_MEDIAN'],
            missed_topK=s['MISSED_ACTIVE_IN_TOP_K_FRACTION']>=base['MISSED_ACTIVE_IN_TOP_K_FRACTION'])
        strong=bool(s['ESCAPE2_MISSED_ACTIVE_RESCUE_RATE']>=.50 and s['MISSED_ACTIVE_LAG_VECTOR_RMSE']<base['MISSED_ACTIVE_LAG_VECTOR_RMSE'])
        global_gate=bool(t['passed'] and s['A_active_RMSE']<=1.1*base['A_active_RMSE'] and s['A_zero_RMSE']<=1.1*base['A_zero_RMSE'] and
            s['GC_AONLY_AUPRC']>base['GC_AONLY_AUPRC'] and all(v['fits'][method]['row']['is_stable_raw'] for v in values))
        candidates[method]=dict(passed=all(checks.values()),checks=checks,technical=t,strong_missed_edge_gate=strong,
            plausible_point_estimator_gate=global_gate,summary=s)
    eligible=[m for m in METHODS if candidates.get(m,{}).get('passed')]
    def rank(method):
        s=summary[method]
        finite=lambda x:float(x) if np.isfinite(x) else np.inf
        return (-s['A_norm_AUPRC'],-s['pooled_recall'],s['MISSED_ACTIVE_RANK_MEDIAN'],-s['MISSED_ACTIVE_IN_TOP_K_FRACTION'],
            s['A_active_RMSE'],s['A_zero_RMSE'],finite(s['GC_AONLY_NRMSE']),METHODS.index(method))
    eligible.sort(key=rank); tied=False
    if ISO in eligible and DIAG in eligible:
        keys=('A_norm_AUPRC','pooled_recall','MISSED_ACTIVE_RANK_MEDIAN','MISSED_ACTIVE_IN_TOP_K_FRACTION')
        tied=all(abs(summary[ISO][k]-summary[DIAG][k])<cfg['selection_tie_relative']*max(abs(summary[ISO][k]),abs(summary[DIAG][k]))
            if max(abs(summary[ISO][k]),abs(summary[DIAG][k]))>0 else summary[ISO][k]==summary[DIAG][k] for k in keys)
        if tied:
            # Treat near-tied BCV pair as ISO at the pair's higher ranked slot;
            # a better non-BCV candidate retains its position.
            index=min(eligible.index(ISO),eligible.index(DIAG)); eligible=[m for m in eligible if m not in (ISO,DIAG)]
            eligible[index:index]=[ISO,DIAG]
    selected=eligible[0] if eligible else None
    return dict(complete=len(values)==18,SHRUNK_NC_EDGE_SIGNAL_PRESENT=selected is not None,
        selected_method=selected,candidates=candidates,summary=summary,ranking=eligible,ISO_DIAG_relative_tie=tied,
        diagnostic_reference=selected or ISO,confirmation_used=False)


def confirmation(values,selected,cfg):
    summary=aggregate(values)
    if len(values)!=18 or selected not in summary:
        return dict(complete=False,passed=False,strong=False,summary=summary)
    s,b,raw=[summary[m] for m in (selected,NAIVE,RAW)]; t=technical(values,selected,cfg)
    rescue=s['ESCAPE2_MISSED_ACTIVE_RESCUE_RATE']; old=raw['ESCAPE2_MISSED_ACTIVE_RESCUE_RATE']
    checks=dict(technical=t['passed'],AUPRC=s['A_norm_AUPRC']>b['A_norm_AUPRC'],support_preserved=recall_preserved(s,b),
        missed_rank=s['MISSED_ACTIVE_RANK_MEDIAN']<b['MISSED_ACTIVE_RANK_MEDIAN'],
        missed_topK=s['MISSED_ACTIVE_IN_TOP_K_FRACTION']>=b['MISSED_ACTIVE_IN_TOP_K_FRACTION'],
        escape2=bool(rescue>=.50 or rescue>=old+.10-1e-12),no_catastrophic_network=t['passed'])
    passed=all(checks.values())
    strong=bool(passed and s['A_norm_AUPRC']>=b['A_norm_AUPRC']+.05-1e-12 and s['pooled_recall']>b['pooled_recall'] and
        s['MISSED_ACTIVE_LAG_VECTOR_RMSE']<b['MISSED_ACTIVE_LAG_VECTOR_RMSE'])
    plausible=bool(t['passed'] and s['A_active_RMSE']<=1.1*b['A_active_RMSE'] and s['A_zero_RMSE']<=1.1*b['A_zero_RMSE'] and
        s['GC_AONLY_AUPRC']>b['GC_AONLY_AUPRC'] and all(v['fits'][selected]['row']['is_stable_raw'] for v in values))
    return dict(complete=True,passed=passed,strong=strong,checks=checks,summary=summary,plausible_point_estimator=plausible)


def bottleneck(decompositions):
    summaries={}
    for method in ('TRUE_GRAM_TRUE_CROSS','TRUE_GRAM_OBS_CROSS','SHRUNK_GRAM_TRUE_CROSS','SHRUNK_GRAM_OBS_CROSS'):
        rows=[r for d in decompositions for r in d['rows'] if r['method']==method]
        summaries[method]={k:float(np.mean([r[k] for r in rows])) if rows else np.nan for k in ('A_active_RMSE','A_zero_RMSE','A_norm_AUPRC')}
    oracle=summaries['TRUE_GRAM_TRUE_CROSS']
    def near(row,reference):
        return bool(row['A_active_RMSE']<=1.1*reference['A_active_RMSE'] and row['A_zero_RMSE']<=1.1*reference['A_zero_RMSE'] and
            row['A_norm_AUPRC']>=reference['A_norm_AUPRC']-.02-1e-12)
    obs=summaries['TRUE_GRAM_OBS_CROSS']; gram=summaries['SHRUNK_GRAM_TRUE_CROSS']; actual=summaries['SHRUNK_GRAM_OBS_CROSS']
    label='UNASSESSED' if len(decompositions)!=18 else 'MIXED_OR_INTERACTION'
    if len(decompositions)==18 and all(np.isfinite(v) for s in summaries.values() for v in s.values()):
        if near(obs,oracle) and not near(gram,oracle) and not near(actual,oracle):
            label='CORRECTED_GRAM_ESTIMATION_IS_PRIMARY_BOTTLENECK'
        elif near(gram,oracle) and not near(actual,gram):
            label='OBSERVED_CROSS_MOMENT_IS_NEXT_BOTTLENECK'
    return dict(label=label,summary=summaries,synthetic_diagnostic_only=True)


def decide(dev,conf,decompositions,profiles,status,reason=None):
    diagnosis='INCONCLUSIVE'; stable=[c for c in (dev or {}).get('candidates',{}).values() if c['technical']['passed']]
    evidence=bool(profiles and any(p.get('profile_gain_beyond_numerical_tolerance') and p.get('profile_optimizer_success') and
        p.get('true_active') for p in profiles))
    location=bottleneck(decompositions)
    if status=='38J_IMPLEMENTATION_FAILURE':
        diagnosis=status
    elif status in ('COMPLETED','DEVELOPMENT_GATE_CLOSED') and not reason:
        if (conf or {}).get('strong'):
            diagnosis='SHRUNK_NC_EDGE_IDENTIFIER_STRONGLY_VALIDATED'
        elif (conf or {}).get('passed'):
            diagnosis='SHRUNK_NC_EDGE_IDENTIFIER_VALIDATED'
        elif not stable:
            diagnosis='PSD_SHRINKAGE_FAILS_TO_STABILIZE'
        elif not dev['SHRUNK_NC_EDGE_SIGNAL_PRESENT']:
            b=dev['summary'][NAIVE]
            over=all(c['summary']['A_norm_AUPRC']<b['A_norm_AUPRC'] and
                c['summary']['MISSED_ACTIVE_RANK_MEDIAN']>b['MISSED_ACTIVE_RANK_MEDIAN'] and
                c['summary']['ESCAPE2_MISSED_ACTIVE_RESCUE_RATE']<=b['ESCAPE2_MISSED_ACTIVE_RESCUE_RATE']-.10+1e-12 for c in stable)
            diagnosis='SHRINKAGE_OVERREGULARIZES_INDEPENDENT_SIGNAL' if over else 'PSD_SHRINKAGE_STABILIZES_BUT_NO_EDGE_VALUE'
        elif location['label'] in ('CORRECTED_GRAM_ESTIMATION_IS_PRIMARY_BOTTLENECK','OBSERVED_CROSS_MOMENT_IS_NEXT_BOTTLENECK'):
            diagnosis=location['label']
        elif evidence:
            diagnosis='PARAMETER_FEEDBACK_FIXED_POINT_SUPPRESSION_SUPPORTED'
        else:
            diagnosis='PSD_STABILIZATION_ONLY'
    return dict(primary_diagnosis=diagnosis,selected_method=(dev or {}).get('selected_method'),
        independent_edge_identifier_success=bool((conf or {}).get('passed')),full_point_estimator_success=bool((conf or {}).get('plausible_point_estimator')),
        SCALE_READY=False,integration_with_38F_performed=False,profile_supports_candidates=evidence,primary_bottleneck=location,
        development=dev,confirmation=conf,execution_status=status,reason=reason,
        next_experiment='Independent candidate integration only after validation; otherwise structured latent covariance, or cross-moment study when decomposition supports it')

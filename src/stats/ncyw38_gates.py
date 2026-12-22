"""38I prospective pooled/network gates, with exact count-based recall limits."""
from fractions import Fraction
import numpy as np
from src.stats.ncyw38_support import METHODS,ALL_METHODS,ALIASES,NC,NAIVE,HOYW,ORACLE,IND,HARD
from src.stats.ncyw38_metrics import missed_metrics


def fraction(n,d):
    return Fraction(int(n),int(d)) if d else None


def aggregate(values):
    edges=[e for v in values for e in v['edges']]; support=[r for v in values for r in v['support']]
    result={}
    for method in ALL_METHODS:
        rows=[v['fits'][method]['row'] for v in values]
        s=[r for r in support if r['method']==method]
        total=sum(r['active_total'] for r in s); retained=sum(r['active_retained'] for r in s); count=sum(r['selected_offdiag'] for r in s)
        valid=bool(s and all(r['support_valid'] for r in s))
        networks=[]; exact=[]
        for n in sorted({r['network_seed'] for r in s}):
            g=[r for r in s if r['network_seed']==n]; nt=sum(r['active_total'] for r in g); tp=sum(r['active_retained'] for r in g)
            value=fraction(tp,nt); exact.append(value)
            networks.append(dict(network_seed=n,active_retained=tp,active_total=nt,recall=float(value) if value is not None and valid else np.nan))
        minimum=min(v for v in exact if v is not None) if exact else None
        result[method]=dict(n_cases=len(values),active_total=total,active_retained=retained,selected_offdiag=count,
            support_valid=valid,pooled_recall=float(fraction(retained,total)) if total and valid else np.nan,
            support_precision=retained/count if count and valid else np.nan,
            minimum_network_recall=float(minimum) if minimum is not None and valid else np.nan,network_recall_rows=networks,
            A_active_RMSE=float(np.mean([r['A_active_RMSE'] for r in rows])) if rows else np.nan,
            A_zero_RMSE=float(np.mean([r['A_zero_RMSE'] for r in rows])) if rows else np.nan,
            A_norm_AUPRC=float(np.mean([r['A_norm_AUPRC'] for r in rows])) if rows else np.nan,
            **missed_metrics(edges,ALIASES[method]))
    missed=[e for e in edges if e['true_active'] and not e['selected_38f']]
    captured=sum(e['NC_escape2'] for e in missed)
    escape=dict(n_missed=len(missed),n_missed_captured=captured,NC_ESCAPE2_MISSED_ACTIVE_RESCUE_RATE=captured/len(missed) if missed else np.nan,
        NC_ESCAPE2_ACTIVE_COUNT=sum(e['NC_escape2'] and e['true_active'] for e in edges),NC_ESCAPE2_NULL_COUNT=sum(e['NC_escape2'] and not e['true_active'] for e in edges))
    return dict(methods=result,escape=escape,n_cases=len(values),numerically_valid=bool(values and all(v['numerically_valid'] for v in values)))


def min_fraction(summary):
    values=[fraction(r['active_retained'],r['active_total']) for r in summary['network_recall_rows']]
    return min(v for v in values if v is not None)


def correction_value(nc,naive):
    return bool(nc['A_norm_AUPRC']>naive['A_norm_AUPRC'] or nc['MISSED_ACTIVE_LAG_VECTOR_RMSE']<naive['MISSED_ACTIVE_LAG_VECTOR_RMSE'])


def development_gate(values):
    a=aggregate(values); n,h,v=[a['methods'][m] for m in (NC,HARD,NAIVE)]; e=a['escape']
    pooled_gain=fraction(n['active_retained'],n['active_total'])-fraction(h['active_retained'],h['active_total'])
    minimum_gain=min_fraction(n)-min_fraction(h)
    recall=pooled_gain>=Fraction(2,100); minimum=minimum_gain>=Fraction(3,100)
    rescue=bool(e['n_missed'] and 2*e['n_missed_captured']>=e['n_missed'])
    corrected=correction_value(n,v)
    signal=bool(a['numerically_valid'] and n['support_valid'] and (recall or minimum or rescue) and corrected)
    return dict(INDEPENDENT_EDGE_SIGNAL_PRESENT=signal,complete=len(values)==18,summary=a,
        pooled_recall_gain=float(pooled_gain),minimum_network_recall_gain=float(minimum_gain),
        checks=dict(pooled_recall_gain=recall,minimum_network_recall_gain=minimum,escape2_rescue=rescue,correction_adds_value=corrected),
        confirmation_used=False,profiles_scope='DEV_ONLY',independent_fit_rules_frozen=True)


def confirmation_gate(values,config):
    overall=aggregate(values); rows=[]; network_rows=[]; limits=config['confirmation_limits']
    for rho in (0.,.95):
        subset=[v for v in values if v['meta']['rho_u']==rho]; a=aggregate(subset)
        n,h,v,i=[a['methods'][m] for m in (NC,HARD,NAIVE,IND)]; e=a['escape']
        pooled=fraction(n['active_retained'],n['active_total'])>=fraction(h['active_retained'],h['active_total'])
        minimum=min_fraction(n)>=min_fraction(h)-Fraction(3,100)
        rank=bool(n['n_missed'] and n['MISSED_ACTIVE_RANK_MEAN']<=i['MISSED_ACTIVE_RANK_MEAN']-limits['missed_rank_gain_over_IND'])
        escape=bool(e['n_missed'] and 10*e['n_missed_captured']>=3*e['n_missed'])
        correction=correction_value(n,v)
        directions=[]
        for net in (370106,370107,370108):
            b=aggregate([r for r in subset if r['meta']['network_seed']==net]); nc,naive,hard=[b['methods'][m] for m in (NC,NAIVE,HARD)]
            direction=correction_value(nc,naive)
            no_material_loss=fraction(nc['active_retained'],nc['active_total'])>=fraction(hard['active_retained'],hard['active_total'])-Fraction(3,100)
            directions.append(direction)
            network_rows.append(dict(network_seed=net,rho_u=rho,correction_adds_value=direction,no_material_recall_loss=no_material_loss,
                NC_recall=nc['pooled_recall'],hard_recall=hard['pooled_recall']))
        # Broad agreement means a majority of the three scientific networks,
        # with no hidden network exceeding the approved .03 recall loss limit.
        consistent=bool(sum(directions)>=2 and all(r['no_material_recall_loss'] for r in network_rows if r['rho_u']==rho))
        checks=dict(correction_adds_value=correction,pooled_support_preserved=pooled,minimum_network_preserved=minimum,
            missed_rank_improved=rank,escape2_useful=escape,network_consistent=consistent,numerical=a['numerically_valid'])
        rows.append(dict(rho_u=rho,summary=a,checks=checks,passed=all(checks.values())))
    return dict(passed=bool(len(values)==18 and all(r['passed'] for r in rows)),complete=len(values)==18,
        rho_results=rows,network_rows=network_rows,summary=overall)

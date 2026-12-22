"""Predeclared development-only choice; confirmation cannot select another rule."""
import numpy as np
from src.stats.qshrink38_metrics import ERRORS


def comparable(row,reference):
    return bool(all(np.isfinite(row[k]) and row[k]<=1.05*reference[k] for k in ERRORS) and
        all(row[k]>=reference[k]-.02 for k in ('A_AUPRC','GC_AUPRC')))


def select(rows,maximum=2):
    feasible=[r for r in rows if r['q_method']!='Q_RAW' and r.get('feasible')]
    if not feasible:
        return dict(selected=[],reference=None,reason='NO_DEVELOPMENT_FEASIBLE_SHRINKAGE')
    # No weighted truth score. A recovery is the primary scientific quantity;
    # the remaining frozen metrics break exact ties in their declared order.
    reference=min(feasible,key=lambda r:(*(r[k] for k in ERRORS),r['q_method']))
    eligible=[r for r in feasible if comparable(r,reference)]
    stabilized=[r for r in eligible if not r.get('Q_VARIANCE_COLLAPSE_PATHOLOGY',False)]
    if stabilized:
        eligible=stabilized
    order={'Q_OAS':0,'Q_RBLW':1}
    eligible.sort(key=lambda r:(0 if r['q_method'] in order else 1,r['median_lambda'],order.get(r['q_method'],2),r['q_method']))
    return dict(selected=[r['q_method'] for r in eligible[:maximum]],reference=reference['q_method'],
        reason='FEASIBILITY_then_5pct_recovery_and_0p02_AUPRC_then_collapse_control_then_adaptive_then_least_shrinkage',
        development_only=True)


def confirmation(rows):
    raw=[r for r in rows if r['q_method']=='Q_RAW']; shrunk=[r for r in rows if r['q_method']!='Q_RAW']
    pairs={(r['network'],r['replicate']) for r in raw}
    paired=bool(len(raw)==len(shrunk)==6 and pairs=={(r['network'],r['replicate']) for r in shrunk})
    if not paired:
        return dict(passed=False,reason='INCOMPLETE_CONFIRMATION',required_pairs=6)
    average=lambda values,key:float(np.mean([r[key] for r in values]))
    a={k:average(shrunk,k) for k in (*ERRORS,'A_AUPRC','GC_AUPRC')}
    b={k:average(raw,k) for k in (*ERRORS,'A_AUPRC','GC_AUPRC')}
    raw_fail=sum(r.get('failure_category')=='SCIENTIFIC_CONVERGENCE_FAILURE' for r in raw)
    selected_fail=sum(r.get('failure_category')=='SCIENTIFIC_CONVERGENCE_FAILURE' for r in shrunk)
    checks=dict(strictly_lower_convergence_failure_rate=selected_fail<raw_fail,all_selected_converged=all(r['converged'] for r in shrunk),
        numerically_assessable=all(r.get('failure_category') not in ('NUMERICAL_LINEAR_ALGEBRA_FAILURE','WORKER_FAILURE') for r in rows),
        no_collapse=not any(r.get('Q_VARIANCE_COLLAPSE_PATHOLOGY',False) for r in shrunk),recovery_preserved=comparable(a,b),
        Q_error_comparable=average(shrunk,'Q_diag_relative_error')<=1.05*average(raw,'Q_diag_relative_error'),
        stable=all(r['stable'] for r in shrunk),no_repeated_floor=not any(r['repeated_Q_floor'] for r in shrunk))
    return dict(passed=bool(all(checks.values())),checks=checks,RAW_failures=raw_fail,selected_failures=selected_fail,
        selected_aggregate=a,RAW_aggregate=b,method_was_frozen_before_confirmation=True)

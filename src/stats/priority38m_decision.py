"""Converged-only endpoint decisions; incomplete fits never count as ties."""
import math

from src.stats.plik38_support import ID, edge_key, unit
from src.stats.priority38m_fits import fit_name, STARTS


def best(rows, alpha):
    valid = [r for r in rows if r['alpha']==alpha and r['converged']
             and math.isfinite(r['observed_loglik'])]
    return min(valid, key=lambda r:(-r['observed_loglik'],r['start_label'])) if valid else None


def endpoint_class(delta):
    if delta is None or not math.isfinite(delta):
        return 'L3_ENDPOINT_UNRELIABLE'
    if delta > 2:
        return 'L3_ENDPOINT_TRUTH_FAVORED'
    if delta < -2:
        return 'L3_ENDPOINT_ATTENUATION_FAVORED'
    return 'L3_ENDPOINT_AMBIGUOUS'


def collect(root, digest, panel):
    profiles, diagnostics, summaries = [], [], []
    for item in panel:
        rows = []
        meta = {k:item[k] for k in ID}
        meta.update(edge_kind=item['edge_kind'], priority_label=item['priority_label'])
        for alpha in (0.,1.):
            starts = {}
            for label in STARTS:
                name = fit_name(item,alpha,label)
                value = unit(root,digest,name)
                if value is None:
                    profiles.append(dict(meta,alpha=alpha,start_label=label,fit=name,
                                         status='PENDING',converged=False))
                    continue
                row = value['row']; rows.append(row); starts[label]=row
                profiles.append(dict(meta,alpha=alpha,start_label=label,fit=name,status=row['profile_status'],
                    converged=row['converged'],n_iterations=row['n_iterations'],
                    observed_loglik=row['observed_loglik'],observed_loglik_per_sample=row['observed_loglik']/1000,
                    spectral_radius=row['spectral_radius'],tested_edge_constraint_error=row['tested_edge_constraint_error'],
                    termination_reason='MAXITER_100' if row['profile_status']=='L3_MAXITER_REACHED' else row['profile_status']))
            pair = [starts.get(label) for label in STARTS]
            valid = all(r is not None and r['converged'] and math.isfinite(r['observed_loglik']) for r in pair)
            delta = pair[1]['observed_loglik']-pair[0]['observed_loglik'] if valid else None
            winner = best(list(starts.values()),alpha)
            diagnostics.append(dict(meta,alpha=alpha,both_starts_converged=valid,
                Delta_loglik_starts=delta, START_BASIN_DEPENDENCE=abs(delta)>2 if valid else None,
                winning_start=winner['start_label'] if winner else None))
        zero, one = best(rows,0.), best(rows,1.)
        delta = one['observed_loglik']-zero['observed_loglik'] if zero and one else None
        row = dict(meta,alpha0_best_loglik=zero['observed_loglik'] if zero else None,
                   alpha1_best_loglik=one['observed_loglik'] if one else None,
                   alpha0_winning_start=zero['start_label'] if zero else None,
                   alpha1_winning_start=one['start_label'] if one else None,
                   Delta_loglik_L3=delta, Delta_loglik_L3_per_sample=delta/1000 if delta is not None else None,
                   endpoint_classification=endpoint_class(delta))
        l0 = unit(root,digest,'PROFILE_'+edge_key(item)+'_T1000_PRIMARY_L0')
        row['L0_likelihood_alignment'] = l0['summary']['likelihood_alignment'] if l0 else None
        row['attenuation_reversed'] = (row['L0_likelihood_alignment']<0 and delta>0) if delta is not None and row['L0_likelihood_alignment'] is not None else None
        summaries.append(row)
    return profiles, diagnostics, summaries


def decide(gate, summaries):
    result = dict(gate, FULL_ALPHA_GRID_REQUIRED=False, L1_L2_REQUIRED=False,
                  T_SENSITIVITY_REQUIRED=False, T_SENSITIVITY_EXECUTED=False,
                  NEXT_MODE=None, NEXT_EXPERIMENT=None, decision_is_local_profile=True)
    counts = {}
    for kind in ('MISSED','RETAINED'):
        rows = [r for r in summaries if r['edge_kind']==kind]
        counts[kind] = {label:sum(r['endpoint_classification']=='L3_ENDPOINT_'+label for r in rows)
                        for label in ('TRUTH_FAVORED','ATTENUATION_FAVORED','AMBIGUOUS','UNRELIABLE')}
    result['endpoint_counts'] = counts
    if not gate['PRIORITY_L3_SCREEN_OPENED']:
        diagnosis = 'FINITE_SAMPLE_COMPLETE_DATA_LIMITATION'
        result['NEXT_EXPERIMENT'] = 'UPSTREAM_COMPLETE_DATA_FINITE_SAMPLE_DIAGNOSTIC'
    elif counts['MISSED']['TRUTH_FAVORED'] >= 2:
        diagnosis = 'OPTIMIZATION_OR_FIXED_POINT_LIMITATION'
        result['NEXT_EXPERIMENT'] = 'MULTISTART_CONTINUATION_EM_REMEDY'
    elif counts['MISSED']['ATTENUATION_FAVORED'] >= 2:
        diagnosis = 'OBSERVED_LIKELIHOOD_MISALIGNED_WITH_TRUE_EDGE'
        result.update(T_SENSITIVITY_REQUIRED=True,NEXT_MODE='t-sensitivity',provisional_diagnosis=True)
    elif counts['MISSED']['AMBIGUOUS'] >= 2:
        diagnosis = 'POSSIBLE_WEAK_IDENTIFIABILITY'
        result.update(FULL_ALPHA_GRID_REQUIRED=True,NEXT_MODE='priority-refine')
    elif counts['MISSED']['UNRELIABLE']:
        diagnosis = 'PROFILE_OPTIMIZATION_UNRELIABLE'
        result['NEXT_EXPERIMENT'] = 'DIAGNOSE_L3_CONVERGENCE_WITHOUT_WEAKENING_TOLERANCES'
    else:
        diagnosis = 'MIXED_ENDPOINT_EVIDENCE'
        result['NEXT_EXPERIMENT'] = 'REVIEW_MIXED_PRIORITY_ENDPOINT_EVIDENCE'
    result['PRIORITY_DIAGNOSIS'] = diagnosis
    return result

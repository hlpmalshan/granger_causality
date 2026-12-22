"""Truth labels are used only after profiling for diagnostic matching/reporting."""
import numpy as np


def match_nulls(rows):
    result=[]
    for row in rows:
        item=dict(row)
        if row['true_active']:
            same=[r for r in rows if not r['true_active'] and r['is_truth_free_candidate'] and
                all(r[k]==row[k] for k in ('network_seed','replicate','rho_u')) and np.isfinite(r.get('profile_delta_loglik',np.nan))]
            same_target=[r for r in same if r['target']==row['target']]
            pool=same_target or same
            if pool:
                chosen=min(pool,key=lambda r:(abs(r['NC_group_norm']-row['NC_group_norm']),r['target'],r['source']))
                item.update(matched_null_target=chosen['target'],matched_null_source=chosen['source'],
                    matched_null_same_target=bool(same_target),matched_null_delta_loglik=chosen['profile_delta_loglik'],
                    profile_exceeds_matched_null=bool(row['profile_delta_loglik']>chosen['profile_delta_loglik']))
        result.append(item)
    return result


def summarize(rows):
    primary=[r for r in rows if r['is_truth_free_candidate']]
    active=[r for r in primary if r['true_active'] and np.isfinite(r.get('profile_delta_loglik',np.nan))]
    null=[r for r in primary if not r['true_active'] and np.isfinite(r.get('profile_delta_loglik',np.nan))]
    matched=[r for r in active if np.isfinite(r.get('matched_null_delta_loglik',np.nan))]
    mean=lambda x:float(np.mean(x)) if len(x) else np.nan
    median=lambda x:float(np.median(x)) if len(x) else np.nan
    supported=bool(matched and median([r['profile_delta_loglik']-r['profile_evidence_tolerance'] for r in matched])>0 and
        median([r['profile_delta_loglik']-r['matched_null_delta_loglik'] for r in matched])>0)
    return dict(n_profiles=len(rows),n_truth_free_profiles=len(primary),n_truth_diagnostic_only=sum(not r['is_truth_free_candidate'] for r in rows),
        n_active_primary=len(active),n_null_primary=len(null),n_matched_active=len(matched),
        active_candidate_median_delta_loglik=median([r['profile_delta_loglik'] for r in active]),
        null_candidate_median_delta_loglik=median([r['profile_delta_loglik'] for r in null]),
        active_fraction_beyond_numerical_tolerance=mean([r['profile_gain_beyond_numerical_tolerance'] for r in active]),
        active_fraction_exceeds_matched_null=mean([r['profile_exceeds_matched_null'] for r in matched]),
        profile_evidence_supports_independent_candidates=supported,diagnostic_only=True,calibrated_test=False)

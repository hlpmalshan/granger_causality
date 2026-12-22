"""Descriptive basin gaps, canonical parameter distances, and frozen decisions."""
import numpy as np
from src.ssm.geom38_map import Layout
from src.ssm.plik38_likelihood import B
from src.stats.bas38_support import GRID


def distances(reference,candidate):
    norm=lambda a,b:float(np.linalg.norm(b-a)/(1+np.linalg.norm(a)))
    layout=Layout(reference,15,0)
    return dict(D_theta=norm(layout.pack(reference),layout.pack(candidate)),
        D_A=norm(reference['A'],candidate['A']),D_B=norm(B(reference),B(candidate)),
        D_Q=norm(np.diag(reference['Q']),np.diag(candidate['Q'])))


def paired(high,low,alpha,cfg):
    available=bool(high and low and high['summary']['stationary'] and low['summary']['stationary'])
    row=dict(alpha=alpha,coarse_grid=alpha in GRID,available=available,
        high_loglik=high['summary']['observed_loglik'] if high and high['summary']['stationary'] else None,
        low_loglik=low['summary']['observed_loglik'] if low and low['summary']['stationary'] else None)
    if not available:
        return dict(row,signed_gap=None,absolute_gap=None,D_theta=None,D_A=None,D_B=None,D_Q=None,
            LIKELIHOOD_DISTINCT_BASINS=None,CANDIDATE_BRANCH_MERGE=None,
            LIKELIHOOD_EQUIVALENT_BUT_PARAMETER_DISTINCT=None,ordering='UNASSESSED')
    gap=row['high_loglik']-row['low_loglik'];distance=distances(high['param'],low['param'])
    return dict(row,signed_gap=gap,absolute_gap=abs(gap),**distance,
        LIKELIHOOD_DISTINCT_BASINS=abs(gap)>cfg['basin_gap'],
        CANDIDATE_BRANCH_MERGE=abs(gap)<=cfg['merge_gap'] and distance['D_theta']<=cfg['merge_distance'],
        LIKELIHOOD_EQUIVALENT_BUT_PARAMETER_DISTINCT=abs(gap)<=cfg['basin_gap'] and distance['D_theta']>cfg['merge_distance'],
        ordering='HIGH_BRANCH_BETTER' if gap>cfg['basin_gap'] else 'LOW_BRANCH_BETTER' if gap < -cfg['basin_gap'] else 'LIKELIHOOD_EQUIVALENT')


def closure(reference,continued,label,cfg):
    available=bool(reference and continued and reference['summary']['stationary'] and continued['summary']['stationary'])
    row=dict(test=label,available=available,delta_loglik=None,D_theta=None,D_A=None,D_B=None,D_Q=None,passed=None,status='UNASSESSED')
    if not available:return row
    delta=continued['summary']['observed_loglik']-reference['summary']['observed_loglik']
    distance=distances(reference['param'],continued['param'])
    passed=abs(delta)<=cfg['closure_gap'] and distance['D_theta']<=cfg['closure_distance']
    mismatch='HIGH_BRANCH_ENDPOINT_MISMATCH' if label=='HIGH_ENDPOINT' else 'MULTIPLE_LOW_BASIN_CANDIDATES_AT_ALPHA1'
    return dict(row,delta_loglik=delta,**distance,passed=passed,status='CLOSED_CONSISTENTLY' if passed else mismatch)


def direct_summary(direct,high,cfg):
    if direct is None:return dict(stationary=False,status='NOT_RUN',observed_loglik=None,charged_evaluations=0,
        signed_gap=None,absolute_gap=None,DISTINCT_STATIONARY_BASIN_AT_ALPHA1=None,direction='UNASSESSED')
    row=dict(direct['summary']);okay=row['stationary'] and bool(high)
    gap=high['summary']['observed_loglik']-row['observed_loglik'] if okay else None
    row.update(signed_gap=gap,absolute_gap=abs(gap) if okay else None,
        DISTINCT_STATIONARY_BASIN_AT_ALPHA1=abs(gap)>cfg['basin_gap'] if okay else None,
        direction=('LOWER' if gap>0 else 'HIGHER' if gap<0 else 'EQUAL') if okay else 'UNASSESSED')
    if not row['stationary']:row['basin_check_status']='ALPHA1_DIRECT_BASIN_CHECK_INCONCLUSIVE'
    return row


def decision(rows,closures,direct,status):
    coarse={r['alpha']:r for r in rows if r['coarse_grid']}
    all_high=all(a in coarse and coarse[a]['high_loglik'] is not None for a in GRID)
    all_low=all(a in coarse and coarse[a]['low_loglik'] is not None for a in GRID)
    complete_map=all_high and all_low
    additional=any(c['available'] and not c['passed'] for c in closures)
    merge_candidates=[r['alpha'] for r in rows if r['available'] and r['CANDIDATE_BRANCH_MERGE'] and r['alpha']>0]
    merge_alpha=min(merge_candidates) if merge_candidates else None
    merge_persists=bool(complete_map and coarse[0.]['LIKELIHOOD_DISTINCT_BASINS'] and merge_alpha is not None
        and all(r['CANDIDATE_BRANCH_MERGE'] for r in rows if r['available'] and r['alpha']>=merge_alpha))
    equivalent=[r['alpha'] for r in rows if r['available'] and r['LIKELIHOOD_EQUIVALENT_BUT_PARAMETER_DISTINCT']]
    low_closed=next((c['passed'] for c in closures if c['test']=='LOW_ENDPOINT'),None)
    persistent=bool(complete_map and not merge_candidates and coarse[0.]['LIKELIHOOD_DISTINCT_BASINS']
        and coarse[1.]['LIKELIHOOD_DISTINCT_BASINS'] and low_closed is True)
    diagnosis='UNASSESSED';next_step='COMPLETE_ALIGNED_BASIN_MAPPING'
    if status=='REFERENCE_CHECKPOINT_VALIDATION_FAILURE':diagnosis=status;next_step='RESOLVE_REFERENCE_CHECKPOINT_PROVENANCE'
    elif status=='NUMERICAL_FAILURE':diagnosis='BASIN_MAPPING_INCONCLUSIVE';next_step='RESOLVE_ALIGNED_NUMERICAL_FAILURE'
    elif status=='COMPLETED':
        if additional:diagnosis='ADDITIONAL_STATIONARY_BASINS';next_step='MULTIBASIN_STRUCTURE_DIAGNOSTIC'
        elif not complete_map or not direct['stationary']:
            diagnosis='BASIN_MAPPING_INCONCLUSIVE';next_step='TARGETED_BASIN_CONTINUATION_REFINEMENT'
        elif merge_persists:
            diagnosis='BASINS_MERGE_ALONG_EDGE_PATH';next_step='HIGH_BASIN_PROFILE_GEOMETRY_WITH_MERGE_AWARE_CONTINUATION'
        elif equivalent:
            diagnosis='LIKELIHOOD_EQUIVALENT_PARAMETER_DISTINCT_BRANCHES';next_step='MULTIBASIN_STRUCTURE_DIAGNOSTIC'
        elif persistent:
            diagnosis='TWO_PERSISTENT_STATIONARY_BASIN_FAMILIES';next_step='HIGH_BASIN_ALIGNED_PROFILE_INFORMATION_GEOMETRY'
        else:diagnosis='BASIN_MAPPING_INCONCLUSIVE';next_step='TARGETED_BASIN_CONTINUATION_REFINEMENT'
    return dict(primary_diagnosis=diagnosis,NEXT_EXPERIMENT=next_step,execution_status=status,complete=status=='COMPLETED',
        all_high_coarse_points_stationary=all_high,all_low_coarse_points_stationary=all_low,
        direct_alpha1_stationary=direct['stationary'],persistent_basin_families=persistent,
        candidate_merge=bool(merge_candidates),merge_alpha=merge_alpha,merge_persists=merge_persists,
        likelihood_equivalent_parameter_distinct_alphas=equivalent,additional_stationary_basin_candidates=additional,
        high_endpoint_closure_passed=next((c['passed'] for c in closures if c['test']=='HIGH_ENDPOINT'),None),
        low_endpoint_closure_passed=low_closed,
        low_basin_disappearance='UNASSESSED_NO_DISAPPEARANCE_INFERENCE_FROM_NONCONVERGENCE',
        safe_for_high_basin_profile=diagnosis in ('TWO_PERSISTENT_STATIONARY_BASIN_FAMILIES','BASINS_MERGE_ALONG_EDGE_PATH'),
        identification_conclusion='UNASSESSED_REQUIRES_LATER_PROFILE_GEOMETRY')

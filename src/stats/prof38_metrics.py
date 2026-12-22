"""Direct local-profile curvatures, signed losses, and prescribed decisions."""
import numpy as np
from src.ssm.prof38_model import NAMES
from src.ssm.plik38_likelihood import B


def endpoint_class(delta):
    if delta is None:return 'UNASSESSED'
    return 'TRUTH_FAVORED' if delta>2 else ('ATTENUATION_FAVORED' if delta < -2 else 'ENDPOINTS_EQUIVALENT')


def curve(points,center_ll,level,cfg):
    rows=[]
    for h in cfg['curvature_steps']:
        pair=[next((r for r in points if r['level']==level and abs(r['alpha']-(1+s*h))<1e-12),None) for s in (-1,1)]
        valid=center_ll is not None and all(r is not None and r['stationary'] and np.isfinite(r['observed_loglik']) for r in pair)
        value=-(pair[1]['observed_loglik']-2*center_ll+pair[0]['observed_loglik'])/h**2 if valid else None
        rows.append(dict(level=level,name=NAMES[level],h=h,curvature=value,valid=bool(valid),
            minus_loglik=pair[0]['observed_loglik'] if pair[0] else None,plus_loglik=pair[1]['observed_loglik'] if pair[1] else None,
            center_loglik=center_ll,definition='LOCAL_PROFILE_CURVATURE'))
    return summarize_curvature(rows,level,cfg)


def summarize_curvature(rows,level,cfg):
    values=[r['curvature'] for r in rows if r['valid'] and np.isfinite(r['curvature'])]
    all_valid=len(values)==len(cfg['curvature_steps'])
    estimate=float(np.median(values)) if all_valid else None
    same_sign=all_valid and len(set(np.sign(values)))==1
    spread=(max(values)-min(values))/abs(estimate) if all_valid and estimate!=0 else (0. if all_valid and all(v==0 for v in values) else None)
    positive=all_valid and all(v>0 for v in values)
    reliable=bool(positive and spread is not None and spread<=cfg['curvature_spread'])
    nonpositive=bool(all_valid and all(v<=0 for v in values) and spread is not None and spread<=cfg['curvature_spread'])
    return dict(level=level,name=NAMES[level] if level>=0 else 'COMPLETE_DATA',estimate=estimate,CURVATURE_RELIABLE=reliable,
        all_points_stationary=all_valid,same_sign=bool(same_sign),relative_spread=spread,
        NONCONCAVE_LOCAL_PROFILE=bool(estimate is not None and estimate<=0),consistently_nonpositive=nonpositive,
        locally_concave=bool(estimate>0) if estimate is not None else None,rows=rows)


def nested_consistency(points,tolerance=.01):
    rows=[]
    for alpha in sorted({r['alpha'] for r in points}):
        levels={r['level']:r for r in points if r['alpha']==alpha}
        available=all(j in levels and levels[j]['stationary'] and levels[j].get('observed_loglik') is not None for j in range(4))
        for j in range(3):
            gap=levels[j+1]['observed_loglik']-levels[j]['observed_loglik'] if available else None
            rows.append(dict(alpha=alpha,lower_level=j,upper_level=j+1,available=available,
                upper_minus_lower=gap,tolerance=tolerance,passed=gap>=-tolerance if available else None))
    return rows


def decomposition(curves,complete,interpretable=True):
    ordered=[complete]+curves;rows=[]
    labels=('observation','same_target_recurrent','target_input_noise','network_wide')
    base=complete['estimate']
    for index,label in enumerate(labels):
        a,b=ordered[index:index+2]
        okay=bool(interpretable and a['CURVATURE_RELIABLE'] and b['CURVATURE_RELIABLE'] and complete['CURVATURE_RELIABLE'])
        loss=a['estimate']-b['estimate'] if okay else None
        fraction=loss/base if okay else None
        rows.append(dict(transition=f"{a['name']} -> {b['name']}",source=label,curvature_loss=loss,fraction_of_complete=fraction,
            valid=okay,interpretation='NESTED_PROFILE_ATTRIBUTION_NOT_INDEPENDENT_CAUSAL_EFFECT'))
    dominant='UNASSESSED'
    if all(r['valid'] for r in rows):
        largest=max(r['curvature_loss'] for r in rows)
        winners=[r['source'] for r in rows if abs(r['curvature_loss']-largest)<=1e-12*max(1,abs(largest))]
        dominant=winners[0] if largest>0 and len(winners)==1 else 'MIXED_OR_TIED'
    return rows,dominant


def compensators(minus,plus):
    delta=plus['A']-minus['A'];m=delta.shape[1];rows=[]
    for target in range(m):
        for source in range(m):
            if (target,source)==(15,0):continue
            v=delta[:,target,source]
            rows.append(dict(target=target,source=source,edge=f'{source}->{target}',lag_vector_change=float(np.linalg.norm(v)),
                same_target=target==15,self_history=target==source,**{f'lag_{k+1}_change':float(x) for k,x in enumerate(v)}))
    rows.sort(key=lambda r:(-r['lag_vector_change'],r['target'],r['source']))
    for rank,row in enumerate(rows,1):row.update(rank=rank,top_five=rank<=5,top_ten=rank<=10)
    diffB=B(plus)-B(minus);diffQ=np.diag(plus['Q'])-np.diag(minus['Q'])
    movement=dict(B_norm=float(np.linalg.norm(diffB)),B_relative_change=float(np.linalg.norm(diffB)/(1+np.linalg.norm(B(minus)))),
        Q_norm=float(np.linalg.norm(diffQ)),Q_relative_change=float(np.linalg.norm(diffQ)/(1+np.linalg.norm(np.diag(minus['Q'])))),
        target_B_norm=float(np.linalg.norm(diffB[:,15,:])),target_Q_change=float(diffQ[15]),
        row_B_norms=np.linalg.norm(diffB.transpose(1,0,2).reshape(m,-1),axis=1).tolist(),row_Q_changes=diffQ.tolist(),
        separate_B_Q_materiality='NOT_IDENTIFIABLE_FROM_JOINT_LEVEL_N2',
        broad_recurrent_change=float(np.linalg.norm(np.delete(delta,15,axis=1))))
    return rows,movement


def decision(endpoints,basins,curves,complete,consistency,finished,status):
    primary={r['alpha']:r for r in endpoints if r['start_label']=='S2_TRUTH' and r['stationary']}
    stationary=len(primary)==2
    delta=primary[1.]['observed_loglik']-primary[0.]['observed_loglik'] if stationary else None
    validated=[r for r in basins if r['validated']]
    multiple=any(r['distinct_stationary_basins'] for r in validated)
    basin_done=len(validated)==2
    inconsistent=any(r['available'] and not r['passed'] for r in consistency)
    nesting_complete=len(consistency)==21 and all(r['available'] for r in consistency)
    full=curves[-1]
    reliable=bool(full['CURVATURE_RELIABLE'] and complete['CURVATURE_RELIABLE'])
    ratio=full['estimate']/complete['estimate'] if reliable and basin_done and not multiple and nesting_complete and not inconsistent else None
    loss='UNASSESSED' if ratio is None else ('STRONG_INFORMATION_LOSS' if ratio<.1 else ('MODERATE_INFORMATION_LOSS' if ratio<.3 else 'SUBSTANTIAL_INFORMATION_RETAINED'))
    label='UNASSESSED';next_step='COMPLETE_ALIGNED_PROFILE_GEOMETRY'
    if status=='STATIONARY_CHECKPOINT_VALIDATION_FAILURE':label=status;next_step='RESOLVE_STATIONARY_CHECKPOINT_PROVENANCE'
    elif finished:
        if not stationary:label='STATIONARY_CHECKPOINT_VALIDATION_FAILURE'
        elif multiple:label='MULTIPLE_STATIONARY_BASINS';next_step='ALIGNED_STATIONARY_BASIN_DIAGNOSTIC'
        elif not basin_done:label='BASIN_CHECK_INCONCLUSIVE';next_step='RESOLVE_S0_STATIONARITY'
        elif inconsistent:label='PROFILE_OPTIMIZATION_INCONSISTENT';next_step='RESOLVE_NESTED_PROFILE_OPTIMIZATION'
        elif not complete['CURVATURE_RELIABLE']:label='CURVATURE_UNRELIABLE';next_step='RESOLVE_COMPLETE_PROFILE_CURVATURE'
        elif full['consistently_nonpositive']:label='NONCONCAVE_LOCAL_PROFILE';next_step='RESOLVE_NONCONCAVE_LOCAL_GEOMETRY'
        elif not all(c['CURVATURE_RELIABLE'] for c in curves) or ratio is None:
            label='CURVATURE_UNRELIABLE';next_step='RESOLVE_ALIGNED_PROFILE_CURVATURE_RELIABILITY'
        elif abs(delta)<=2 and ratio<.1:label='WEAK_OBSERVED_EDGE_IDENTIFICATION';next_step='INFORMATION_RESCUE_MECHANISMS'
        elif abs(delta)<=2 and ratio<.3:label='MODERATE_INFORMATION_LOSS';next_step='T_SENSITIVITY_500_1000_2000'
        elif abs(delta)<=2:label='MIXED_GLOBAL_LOCAL_GEOMETRY';next_step='RESOLVE_MIXED_GLOBAL_LOCAL_EDGE_GEOMETRY'
    return dict(primary_diagnosis=label,NEXT_EXPERIMENT=next_step,execution_status=status,complete=finished,
        primary_references_stationary=stationary,Delta_loglik=delta,endpoint_decision=endpoint_class(delta),ENDPOINTS_EQUIVALENT=abs(delta)<=2 if delta is not None else None,
        multiple_stationary_basins=multiple if validated else None,basin_check_required=True,basin_check_complete=basin_done,
        largest_same_alpha_basin_gap=max((r['absolute_gap'] for r in validated),default=None),
        full_curvature_positive_reliable=reliable,PROFILE_INFORMATION_RETENTION=ratio,INFORMATION_LOSS_CLASS=loss,
        COMPLETE_CURVATURE_RELIABLE=complete['CURVATURE_RELIABLE'],PROFILE_OPTIMIZATION_INCONSISTENT=inconsistent,
        PROFILE_NESTING_CONSISTENT=(not inconsistent) if nesting_complete else None,
        complete_curvature=complete['estimate'],observed_full_curvature=full['estimate'],one_edge_only=True,formal_hypothesis_test=False)

"""Signed finite-difference geometry; no truncation of negative curvature."""
import numpy as np
from src.stats.hb39_support import GRID,STEPS

LABELS={-1:'COMPLETE',0:'N0_FIXED',1:'N1_TARGET_RECURRENT',2:'N2_TARGET_FULL',3:'N3_FULL_MODEL'}
TRANSITIONS=('COMPLETE_TO_N0','N0_TO_N1','N1_TO_N2','N2_TO_N3')


def curvature(minus,center,plus,h):return -(plus-2*center+minus)/h**2


def summarize(rows,level,cfg):
    valid=len(rows)==3 and all(r['valid'] and r['curvature'] is not None and np.isfinite(r['curvature']) for r in rows)
    values=[r['curvature'] for r in rows] if valid else []
    median=float(np.median(values)) if valid else None
    signs=bool(valid and len(set(np.sign(values)))==1)
    spread=((max(values)-min(values))/abs(median) if median!=0 else (0. if all(v==0 for v in values) else None)) if valid else None
    reliable=bool(valid and signs and spread is not None and spread<=cfg['curvature_spread'])
    status='RELIABLE' if reliable else ('INVALID_PROFILE_POINTS' if not valid else ('CURVATURE_SIGN_UNSTABLE' if not signs else 'CURVATURE_SPREAD_UNSTABLE'))
    return dict(level=level,name=LABELS[level],median_curvature=median,sign_agreement=signs,relative_spread=spread,
        all_points_valid=valid,reliable=reliable,status=status,
        **{f'I_{r["h"]:.2f}':r['curvature'] for r in rows})


def nested(points,cfg):
    lookup={(r['level'],round(r['alpha'],4)):r for r in points};rows=[]
    for alpha in GRID:
        for level in range(3):
            a,b=[lookup.get((j,alpha)) for j in (level,level+1)]
            available=all(r is not None and r.get('valid',r['stationary']) and r['stationary'] and r.get('observed_loglik') is not None for r in (a,b))
            gap=b['observed_loglik']-a['observed_loglik'] if available else None
            rows.append(dict(alpha=alpha,lower_level=level,upper_level=level+1,available=available,upper_minus_lower=gap,
                tolerance=cfg['nesting_tolerance'],passed=gap>=-cfg['nesting_tolerance'] if available else None))
    return rows


def analyze(points,complete_rows,cfg,finished=False,status='READY_TO_RUN'):
    nesting=nested(points,cfg);bad={r['alpha'] for r in nesting if r['available'] and not r['passed']}
    lookup={(r['level'],round(r['alpha'],4)):r for r in points};curves=[];summaries=[]
    for level in range(4):
        rows=[]
        for h in STEPS:
            alphas=[round(1-h,4),1.,round(1+h,4)];triple=[lookup.get((level,a)) for a in alphas]
            valid=all(r is not None and r['stationary'] and r.get('valid',True) and r.get('observed_loglik') is not None for r in triple)
            ll=[r.get('observed_loglik') if r else None for r in triple]
            raw=curvature(*ll,h) if valid else None
            affected=any(a in bad for a in alphas)
            rows.append(dict(level=level,name=LABELS[level],h=h,curvature=raw,valid=bool(valid and not affected),
                stationary_points_available=valid,nesting_inconsistent=affected,minus_loglik=ll[0],center_loglik=ll[1],plus_loglik=ll[2]))
        curves.extend(rows);summaries.append(summarize(rows,level,cfg))
    complete=summarize(complete_rows,-1,cfg) if complete_rows else dict(level=-1,name='COMPLETE',median_curvature=None,reliable=False,all_points_valid=False)
    sequence=[complete]+summaries;breakdown=[];first='NONE';prefix=True
    for index,stage in enumerate(TRANSITIONS):
        a,b=sequence[index:index+2];available=a['reliable'] and b['reliable']
        av,bv=a['median_curvature'],b['median_curvature']
        sign=bool(available and av>0 and bv<0)
        collapse=bool(available and av>0 and 0<=bv<=cfg['collapse_ratio']*av)
        breakdown.append(dict(transition=stage,available=available,from_curvature=av,to_curvature=bv,
            positive_to_negative=sign,strong_collapse=collapse,ratio=bv/av if available and av>0 else None))
        if first=='NONE' and (sign or collapse):first=stage if prefix else 'UNASSESSED_EARLIER_TRANSITION'
        prefix=prefix and available
    if first=='NONE' and not prefix:first='UNASSESSED'
    full=summaries[-1];fv=full['median_curvature'];ratio=None;retention='UNASSESSED'
    complete_good=complete['reliable'] and complete['median_curvature']>0
    if full['reliable'] and complete_good and not bad:
        if fv<=0:retention='NOT_APPLICABLE_NONCONCAVE'
        else:
            ratio=fv/complete['median_curvature']
            retention='STRONG_INFORMATION_LOSS' if ratio<.1 else ('MODERATE_INFORMATION_LOSS' if ratio<.3 else 'SUBSTANTIAL_INFORMATION_RETAINED')
    all_points=len(points)==28 and all(r['stationary'] and r.get('valid',True) for r in points)
    diagnosis='UNASSESSED';next_phase='COMPLETE_EXPERIMENT_39B'
    if finished:
        next_phase='NEW_JOINT_STATE_PARAMETER_ESTIMATION_METHODS'
        if bad:diagnosis='PROFILE_OPTIMIZATION_INCONSISTENT';next_phase='RESOLVE_IMPLEMENTATION_OR_OPTIMIZATION_INCONSISTENCY'
        elif not all_points:diagnosis='PROFILE_STATIONARITY_FAILURE'
        elif not complete_good:diagnosis='COMPLETE_REFERENCE_INCONSISTENCY';next_phase='RESOLVE_IMPLEMENTATION_INCONSISTENCY'
        elif not all(r['reliable'] for r in summaries):diagnosis='MIXED_PROFILE_GEOMETRY'
        elif fv<0:diagnosis='LOCAL_PROFILE_NONCONCAVITY'
        elif fv==0:diagnosis='FLAT_LOCAL_PROFILE_GEOMETRY'
        elif ratio<.1:diagnosis='WEAK_OBSERVED_EDGE_IDENTIFICATION'
        elif ratio<.3:diagnosis='MODERATE_INFORMATION_LOSS'
        else:diagnosis='SUBSTANTIAL_INFORMATION_RETAINED'
    negative=next((r['name'] for r in summaries if r['reliable'] and r['median_curvature']<0),'NONE')
    decision=dict(primary_diagnosis=diagnosis,NEXT_PHASE=next_phase,execution_status=status,complete=finished,
        PROFILE_OPTIMIZATION_INCONSISTENT=bool(bad),nested_ordering_complete=all(r['available'] for r in nesting),
        all_profile_points_valid=all_points,FIRST_GEOMETRY_BREAKDOWN_STAGE=first,FIRST_NEGATIVE_NUISANCE_LEVEL=negative,
        PROFILE_INFORMATION_RETENTION=retention,retention_ratio=ratio,complete_curvature=complete['median_curvature'],
        N3_curvature=fv,N3_curvature_reliable=full['reliable'],
        N3_geometry=('POSITIVE' if fv>0 else ('NEGATIVE' if fv<0 else 'FLAT')) if full['reliable'] else 'UNASSESSED',
        conditional_on_validated_39A_local_basin=True,global_identifiability_claim=False)
    return dict(points=points,nesting=nesting,curvatures=complete_rows+curves,summaries=[complete]+summaries,breakdown=breakdown,decision=decision)

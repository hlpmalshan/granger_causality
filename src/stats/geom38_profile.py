"""Analytic complete-data curvature and guarded first-order local profiles."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from src.ssm.plik38_likelihood import features,innovations
from src.ssm.trfb38_joint_mstep import observed_moments,joint_statistics
from src.ssm.plik38_profile import complete_profile,edge_columns
from src.ssm.geom38_map import valid,stationarity


def complete_curvature(data,target,source,anchor,alpha):
    moments=observed_moments(data['x'],features(data),len(data['A']));G,H=joint_statistics(moments)
    N=moments['N_eff'];m=len(data['Q']);columns=edge_columns(source,len(data['A']),m)
    free=np.setdiff1d(np.arange(len(G)),columns);direction=data['A'][:,target,source]-anchor[:,target,source]
    beta=cho_solve(cho_factor(G,lower=True),H[:,target]);fixed=anchor[:,target,source]+alpha*direction
    schur=G[np.ix_(columns,columns)]-G[np.ix_(columns,free)]@cho_solve(cho_factor(G[np.ix_(free,free)],lower=True),G[np.ix_(free,columns)])
    offset=fixed-beta[columns]
    sse0=float(moments['S_xx'][target,target]-H[:,target]@beta)
    sse=float(sse0+offset@schur@offset);first=float(2*direction@schur@offset);second=float(2*direction@schur@direction)
    curvature=float(.5*N*(second/sse-(first/sse)**2))
    direction_information=float(direction@schur@direction)
    return dict(alpha=alpha,curvature=curvature,positive=curvature>0,N_eff=N,definition='COMPLETE_LOCAL_PROFILE_CURVATURE',
        exact_analytic=True,unconstrained_profile_alpha=float(direction@schur@(beta[columns]-anchor[:,target,source])/direction_information) if direction_information>0 else None,
        conditions_on_first_p_states=len(data['A']),observed_map_transition_count=len(data['y'])-1)


def curvature(data,param,layout,edge_anchor,edge_direction,alpha,response,evaluate,map_vector,cfg,level,stationary):
    x=layout.pack(param);baseline=evaluate(x,alpha);rows=[];checks=[]
    if not baseline['valid']:return dict(rows=[],checks=[],reliable=False,reason='INVALID_BASE')
    for delta in cfg['curvature_steps']:
        points=[evaluate(x+sign*delta*response,alpha+sign*delta) for sign in (-1,1)]
        okay=all(p['valid'] for p in points)
        value=-(points[1]['observed_loglik']-2*baseline['observed_loglik']+points[0]['observed_loglik'])/delta**2 if okay else np.nan
        rows.append(dict(level=level,alpha=alpha,delta=delta,curvature=float(value),valid=okay,
            plus_loglik=points[1].get('observed_loglik'),minus_loglik=points[0].get('observed_loglik'),base_loglik=baseline['observed_loglik'],
            definition='OBSERVED_LOCAL_PROFILE_CURVATURE',stationary_reference=stationary))
    finite=[r['curvature'] for r in rows if r['valid'] and np.isfinite(r['curvature'])]
    estimate=float(np.median(finite)) if len(finite)==len(rows) else np.nan
    consistent=len(finite)==len(rows) and max(finite)-min(finite)<=cfg['curvature_agreement']*max(abs(estimate),1e-12)
    # Central step .01, both signs. N0 has no nuisance optimization.
    delta=.01;spot_pass=True
    if level>0:
        for sign in (-1,1):
            start=x+sign*delta*response;point=evaluate(start,alpha+sign*delta);current=start.copy();ll=point.get('observed_loglik',np.nan)
            startll=ll;consecutive=0;sweeps=0
            if point['valid']:
                for i in range(cfg['spot_sweeps']):
                    new,meta=map_vector(current,alpha+sign*delta,level)
                    a=layout.unpack(current,param);b=layout.unpack(new,param)
                    for point_param in (a,b):
                        point_param['A'][:,layout.target,layout.source]=edge_anchor+(alpha+sign*delta)*edge_direction
                    stats=stationarity(a,b,layout,ll,meta['observed_loglik'])
                    current,ll=new,meta['observed_loglik'];sweeps=i+1
                    consecutive=consecutive+1 if stats['passed'] else 0
                    if consecutive>=5:break
            allowance=max(1e-8,cfg['spot_gain_fraction']*.5*abs(estimate)*delta**2) if np.isfinite(estimate) else 1e-8
            gain=ll-startll;passed=bool(point['valid'] and consecutive>=5 and np.isfinite(gain) and abs(gain)<=allowance)
            spot_pass &=passed
            checks.append(dict(level=level,alpha=alpha,sign=sign,delta=delta,additional_loglik_gain=gain,
                allowance=allowance,ordinary_sweeps=sweeps,stationary_verification=consecutive>=5,passed=passed))
    reliable=bool(stationary and consistent and estimate>0 and spot_pass)
    return dict(rows=rows,checks=checks,estimate=estimate,reliable=reliable,consistent=bool(consistent),
        reason='RELIABLE' if reliable else ('LINEAR_PROFILE_RESPONSE_INADEQUATE' if not spot_pass else 'CURVATURE_OR_REFERENCE_UNRELIABLE'))

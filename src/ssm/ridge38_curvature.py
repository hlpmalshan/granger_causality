"""Symmetric observed-likelihood probes in physical free A/B/diagonal-Q space."""
import copy
import numpy as np
from src.ssm.plik38_likelihood import B,features,innovations
from src.ssm.trfb38_basis import gaussian_basis,project_B
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.utils.qshrink38_io import unit


def mask(param,target,source):
    free=np.ones(param['A'].shape,bool); free[:,target,source]=False
    return free


def coordinates(param,target,source):
    return np.r_[param['A'][mask(param,target,source)],B(param).ravel(),np.diag(param['Q'])]


def perturb(param,direction,epsilon,target,source):
    out=copy.deepcopy(param); free=mask(param,target,source); na=int(free.sum()); b=B(param); nb=b.size
    out['A'][free]+=epsilon*direction[:na]
    delta_b=direction[na:na+nb].reshape(b.shape)
    theta,_,represented=project_B(delta_b,gaussian_basis())
    if np.linalg.norm(represented-delta_b)>1e-10*max(1.,np.linalg.norm(delta_b)):
        raise ValueError('Probe left the historical TRF basis subspace')
    out['Theta']+=epsilon*theta
    out['Q']+=np.diag(epsilon*direction[na+nb:])
    return out


def valid(param,base,target,source):
    if np.max(abs(param['A'][:,target,source]-base['A'][:,target,source]))>=1e-12:
        return False,'FIXED_EDGE_CONSTRAINT'
    if np.any(np.diag(param['Q'])<=0) or not np.array_equal(param['Q'],np.diag(np.diag(param['Q']))):
        return False,'Q_POSITIVITY_OR_STRUCTURE'
    if var_companion_spectral_radius(param['A'])>=.995:
        return False,'VAR_STABILITY'
    return True,None


def directions(state,target,source,seed=38138):
    recent=state.recent_params
    if len(recent)<11 or recent[-1][0]-recent[0][0]!=10:
        raise ValueError('Ten exact consecutive nuisance updates required for curvature')
    drift=(coordinates(recent[-1][1],target,source)-coordinates(recent[0][1],target,source))/10
    norm=float(np.linalg.norm(drift))
    if norm<=1e-15:
        return None
    rng=np.random.default_rng(seed); free=mask(state.param,target,source)
    b=B(state.param); orthogonal=np.linalg.qr(gaussian_basis(),mode='reduced')[0]
    a=rng.normal(size=int(free.sum()))
    bdir=(orthogonal@rng.normal(size=(4,b.shape[1]*b.shape[2]))).ravel()
    control=np.r_[a,bdir,rng.normal(size=len(state.param['Q']))]
    control/=np.linalg.norm(control)
    na=len(a); nb=b.size
    block=dict(A_direction_norm=float(np.linalg.norm(drift[:na])/norm),
               B_direction_norm=float(np.linalg.norm(drift[na:na+nb])/norm),
               Q_direction_norm=float(np.linalg.norm(drift[na+nb:])/norm))
    maximum=max(block.values()); winners=[k for k,v in block.items() if np.isclose(v,maximum,rtol=1e-8,atol=1e-15)]
    return dict(drift=drift/norm,control=control,average_update_norm=norm,
                dominant_direction_block=winners[0].split('_')[0] if len(winners)==1 else 'MIXED',**block)


def probe(data,state,item,cfg,root,digest,guard=None):
    target,source=item['target'],item['source']; param=state.param
    direction=directions(state,target,source,cfg['control_seed'])
    if direction is None:
        return dict(completed=True,status='ZERO_DRIFT_DIRECTION',rows=[],ridge_curvature_supported=False)
    phi=features(data)
    center=unit(root,digest,'CENTER',lambda:dict(loglik=innovations(data,param,phi,guard)))['loglik']
    if abs(center-state.observed_loglik)>1e-7:
        raise FloatingPointError('Curvature center fails saved observed-likelihood replay')
    scale=1+np.linalg.norm(coordinates(param,target,source)); rows=[]
    for index,coefficient in enumerate(cfg['curvature_steps']):
        requested=coefficient*scale; epsilon=requested; reasons=[]; candidates=None
        for halve in range(cfg['curvature_max_halvings']+1):
            proposed={(kind,sign):perturb(param,direction[kind],sign*epsilon,target,source)
                      for kind in ('drift','control') for sign in (-1,1)}
            tests=[valid(p,param,target,source) for p in proposed.values()]
            if all(ok for ok,_ in tests):
                candidates=proposed; break
            reasons.extend(reason for ok,reason in tests if not ok); epsilon*=.5
        if candidates is None:
            rows.append(dict(scale_coefficient=coefficient,requested_epsilon=requested,valid=False,
                             reason=';'.join(sorted(set(reasons)))))
            continue
        def evaluate():
            values={}
            for (kind,sign),candidate in candidates.items():
                if guard:
                    guard()
                values[kind+('_minus' if sign<0 else '_plus')]=innovations(data,candidate,phi,guard)
            return values
        values=unit(root,digest,f'SCALE_{index}',evaluate)
        kd=-(values['drift_plus']-2*center+values['drift_minus'])/epsilon**2
        kc=-(values['control_plus']-2*center+values['control_minus'])/epsilon**2
        rows.append(dict(scale_coefficient=coefficient,requested_epsilon=requested,epsilon=epsilon,
            halvings=halve,valid=True,reduction_reasons=';'.join(sorted(set(reasons))),
            curvature_kind='DIRECTIONAL_PROFILE_CURVATURE',drift_curvature=kd,control_curvature=kc,
            drift_curvature_per_sample=kd/len(data['y']),control_curvature_per_sample=kc/len(data['y']),
            curvature_ratio=abs(kd)/(abs(kc)+1e-15),center_loglik=center,**values,
            **{k:v for k,v in direction.items() if k not in ('drift','control')}))
    good=[r for r in rows if r['valid']]
    drift_k=float(np.median([abs(r['drift_curvature']) for r in good])) if good else np.nan
    control_k=float(np.median([abs(r['control_curvature']) for r in good])) if good else np.nan
    ratio=drift_k/(control_k+1e-15)
    supported=bool(len(good)==3 and control_k>1e-12 and ratio<=cfg['descriptive_ridge_ratio_max'])
    return dict(completed=True,status='PROBED',rows=rows,direction=direction,
                median_abs_drift_curvature=drift_k,median_abs_control_curvature=control_k,
                curvature_ratio=ratio,ridge_curvature_supported=supported,
                threshold_is_descriptive_not_formal=True)

"""Structure the outer FWL step while preserving the original inner solver."""
from unittest.mock import patch
import numpy as np
from src.stats.structured40h_data import engine,BLOCK,FREEZE,DYNAMIC
from src.stats.step40g_fit import surrogate
from src.ssm.pm40_iteration import stable_step
from src.ssm.pm40_moments import recurrent_statistics
from src.ssm.ov40_group import groups,solve_row
from src.ssm import pm40_moments as pm
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius as radius

METRICS={'PM-EQUAL':(1.,1.),'PM-SELF':(.5,2.),'PM-CROSS':(2.,.5)}


def masks(A):
    return np.broadcast_to(np.eye(A.shape[1],dtype=bool),A.shape)


def rates(arm,sweep):
    if arm in BLOCK:
        return BLOCK[arm]
    if arm in FREEZE:
        return (.25,.25) if sweep<=10 else FREEZE[arm]
    if arm in DYNAMIC:
        a,b=(.5,.125) if arm==DYNAMIC[0] else (.125,.5)
        value=a if sweep<=5 else b if sweep<=10 else .25
    elif arm in METRICS:
        value=.25
    else:
        value=float(arm)
    return value,value


def metric_candidate(param,moments,arm,numeric,guard,diagnostic,ratios):
    p,m,_=param['A'].shape;n=moments['N_eff']
    S,H=recurrent_statistics(moments,param['Theta'])
    old=np.hstack(param['A']);out=np.empty_like(old);ridge=np.full(p*m,numeric['ridge_A'])
    for i in range(m):
        q=param['Q'][i,i]
        gamma=numeric['gamma_fraction']*float(np.trace(S))/(p*m*q)
        per_column=np.where(np.tile(np.arange(m)==i,p),*ratios)
        for attempt in range(numeric['maximum_trust_doublings']+1):
            metric=gamma*per_column
            candidate,row=solve_row(S/n,H[i]/n,groups(p,m,i),ridge,old[i],metric,n,q,numeric,guard)
            movement=np.linalg.norm(candidate-old[i])/(1+np.linalg.norm(old[i]))
            diagnostic(dict(row,target=i,gamma=metric,trust_doublings=attempt,normalized_row_movement=movement,
                            accepted=bool(row['converged'] and movement<=numeric['trust_radius'])))
            if not row['converged']:
                raise ValueError('Metric-aware proximal solve did not converge')
            if movement<=numeric['trust_radius']:
                out[i]=candidate
                break
            gamma*=2
        else:
            raise ValueError('Metric-aware row failed the trust radius')
    return np.asarray(np.split(out,p,axis=1))


def update(observed,param,post,requested,cfg,guard=None,metric=None):
    eta_s,eta_c=requested
    mask=masks(param['A']);records=[];diag={};trace=[None];timers={}
    numeric=dict(cfg['numerical'],eta=dict(cfg['numerical']['eta'],C=eta_s))
    smoother=pm.drive_smoother
    def capture(*a,**kw):
        raw=smoother(*a,**kw)
        v=np.diagonal(raw['smoother']['P_smooth'],axis1=1,axis2=2)
        trace[0]=(float(v.sum()),float(v.mean()),float(v.max()))
        timers.update(raw.get('runtime_profile',{}))
        return raw
    def accept(old,proposal,nominal,minimum):
        objective,grad,prox=surrogate(param,post,numeric,records)
        start=objective(old);delta=proposal-old
        for x,k in ((old,'initial_objective'),(proposal,'final_objective')):
            np.testing.assert_allclose(objective(x),np.mean([r[k] for r in records if r['accepted']]),atol=1e-10,rtol=1e-10)
        if eta_s==eta_c and eta_s>0:
            candidate,info=stable_step(old,proposal,eta_s,minimum)
            multiplier=info['relative_fraction'];attempt=info['backtracks']
            reason='ACCEPTED' if info['accepted'] else 'STABILITY_REJECTION'
            if objective(candidate)>start+1e-12:
                raise ValueError('Scalar equivalence safeguard: objective increased')
        else:
            candidate=old;multiplier=1.;attempt=0;reason='NO_VALID_STEP';rejections=[]
            while multiplier>=minimum:
                trial=old.copy()
                if eta_s:
                    trial[mask]+=multiplier*eta_s*delta[mask]
                if eta_c:
                    trial[~mask]+=multiplier*eta_c*delta[~mask]
                if not np.isfinite(trial).all():
                    rejections.append('NONFINITE');attempt+=1
                elif not radius(trial)<.995:
                    rejections.append('STABILITY');attempt+=1
                elif objective(trial)>start+1e-12:
                    rejections.append('SURROGATE');attempt+=1
                else:
                    candidate=trial;reason='ACCEPTED';break
                multiplier*=.5
            diag['backtracking_reasons']='|'.join(rejections)
            if reason!='ACCEPTED':
                multiplier=0.
        actual=candidate-old
        comparator=stable_step(old,proposal,.25,minimum)[0]-old if (eta_s or eta_c) else np.zeros_like(old)
        nd=np.linalg.norm(actual);ns=np.linalg.norm(comparator)
        cosine=float(np.clip(np.sum(actual*comparator)/(nd*ns),-1,1)) if nd and ns else None
        if eta_s==0: np.testing.assert_array_equal(candidate[mask],old[mask])
        if eta_c==0: np.testing.assert_array_equal(candidate[~mask],old[~mask])
        rows=[r for r in records if r['accepted']]
        assert max(r['normalized_row_movement'] for r in rows)<=numeric['trust_radius']
        diag.update(requested_self=eta_s,requested_cross=eta_c,accepted_self=eta_s*multiplier,accepted_cross=eta_c*multiplier,
            accepted=reason=='ACCEPTED',reason=reason,backtracks=attempt,trust_doublings=max(r['trust_doublings'] for r in rows),
            spectral_radius=float(radius(candidate)),surrogate_before=start,surrogate_after=objective(candidate),
            surrogate_improvement=start-objective(candidate),gradient_norm=grad,proximal_residual_norm=prox,
            solver_residual=max(r['pg_residual'] for r in rows),proposed_A_norm=float(np.linalg.norm(delta)),
            accepted_A_norm=float(nd),self_norm=float(np.linalg.norm(actual[mask])),cross_norm=float(np.linalg.norm(actual[~mask])),
            direction_cosine=cosine,direction_angle_deg=float(np.degrees(np.arccos(cosine))) if cosine is not None else None,
            orthogonal_direction=float(np.linalg.norm(actual-np.sum(actual*comparator)/ns**2*comparator)/(nd+1e-12)) if nd and ns else None)
        return candidate,dict(accepted=reason=='ACCEPTED')
    original=engine.candidate
    if metric and metric!=(1.,1.):
        def generate(p,m,a,n,g,d):
            return metric_candidate(p,m,a,n,g,d,metric)
    else:
        generate=original
    with patch.object(engine,'stable_step',accept),patch.object(engine,'candidate',generate),patch.object(pm,'drive_smoother',capture):
        new,after,calls,_=engine.full_sweep(observed,param,post,'FWL',numeric,guard,records.append)
    if not all(np.isfinite(v).all() for v in new.values()) or np.any(np.diag(new['Q'])<=0):
        raise ValueError('Structured update produced invalid parameters')
    if any(not np.isfinite(v).all() for v in after['moments'].values()):
        raise ValueError('Structured update produced invalid posterior moments')
    return new,after,calls,diag,trace[0]

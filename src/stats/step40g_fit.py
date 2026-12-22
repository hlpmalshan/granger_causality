"""FWL recurrent trajectories, fixed-posterior step control and observable states."""
import time
from unittest.mock import patch
import numpy as np
from src.stats.step40g_data import engine,GRID,BASE,REFERENCE,archived,key,token,trials,unit
from src.stats.anchor40f_workflow import initial,start_state,commit,refit
from src.stats.trajectory40_fit import summary
from src.ssm import pm40_moments as pm, trajectory40_diagnostics as dx
from src.ssm.fwl40_moments import profile,geometry
from src.ssm.ov40_group import groups,standardized,_prox,_value
from src.ssm.ov40_innovations import features,score
from src.ssm.trfb38_basis import trf_drive
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius as radius


def surrogate(param,post,numeric,records):
    """Reconstruct the accepted row objectives in the solver's scaled coordinates."""
    moments=post['moments']; pf=profile(moments); n=moments['N_eff']
    G=pf['gram']/n; h=pf['cross'].T/n
    old=np.hstack(param['A']); p,m,_=param['A'].shape
    pieces=[]; gradients=[]; residuals=[]
    rows=[r for r in records if r['accepted']]
    if len(rows)!=m or [r['target'] for r in rows]!=list(range(m)):
        raise ValueError('Expected one accepted proximal solve per target')
    for i,row in enumerate(rows):
        gram,cross,scale=standardized(G,h[i],numeric['lambda_fraction'])
        group=np.asarray(groups(p,m,i),dtype=np.int64)
        warm=old[i]*scale
        prox=row['gamma']*param['Q'][i,i]/(n*scale**2)
        matrix=gram+np.diag(numeric['ridge_A']+prox)
        shifted=cross+prox*warm
        penalty=row['lambda_effective']; const=.5*np.dot(prox,warm**2)
        pieces.append((scale,matrix,shifted,group,penalty,const))
        gradient=matrix@warm-shifted
        L=row['certificate_lipschitz']
        gradients.append(dx.norm(gradient))
        residuals.append(dx.norm(warm-_prox(warm-gradient/L,group,penalty/L)))
    def objective(A):
        # Average over target rows; already normalized per transition by solve_row.
        return float(np.mean([_value(a*scale,M,b,g,lam,c) for a,(scale,M,b,g,lam,c) in zip(np.hstack(A),pieces)]))
    return objective,dx.norm(np.asarray(gradients)),dx.norm(np.asarray(residuals))


def update(obs,param,post,trajectory,cfg,guard):
    records=[]; meta={}; adaptive=trajectory=='LINESEARCH'
    nominal=1. if adaptive else float(trajectory)
    numeric=dict(cfg['numerical'],eta=dict(cfg['numerical']['eta'],C=nominal))
    stable=engine.stable_step
    covariance=[None]; smoother=pm.drive_smoother
    def capture(*args,**kwargs):
        raw=smoother(*args,**kwargs)
        covariance[0]=float(np.trace(raw['smoother']['P_smooth'],axis1=1,axis2=2).sum())
        return raw
    def controller(current,direction_end,eta,minimum):
        obj,gn,pn=surrogate(param,post,numeric,records)
        start=obj(current); delta=direction_end-current
        np.testing.assert_allclose(start,np.mean([r['initial_objective'] for r in records if r['accepted']]),atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(obj(direction_end),np.mean([r['final_objective'] for r in records if r['accepted']]),atol=1e-10,rtol=1e-10)
        rejected_stability=0; rejected_surrogate=0
        if adaptive:
            accepted=False;A=current;trial_eta=eta
            while trial_eta>=cfg['minimum_absolute_eta']:
                trial=current+trial_eta*delta
                sr=radius(trial)
                if not np.isfinite(sr) or sr>=.995:
                    rejected_stability+=1
                elif obj(trial)<=start-cfg['armijo']*dx.norm(trial-current)**2:
                    accepted=True;A=trial
                    break
                else:
                    rejected_surrogate+=1
                trial_eta*=cfg['beta']
            info=dict(accepted=accepted,eta=trial_eta if accepted else 0.,
                      backtracks=rejected_stability+rejected_surrogate,spectral_radius=radius(A))
        else:
            A,info=stable(current,direction_end,eta,minimum)
            rejected_stability=info['backtracks']
        meta.update(nominal_eta=eta,accepted_eta=info['eta'],accepted=info['accepted'],backtracks=info['backtracks'],
                    stability_rejections=rejected_stability,surrogate_rejections=rejected_surrogate,
                    spectral_radius=info['spectral_radius'],surrogate_improvement=start-obj(A),
                    gradient_norm=gn,proximal_residual_norm=pn,proposed_A_norm=dx.norm(delta),
                    accepted_A_norm=dx.norm(A-current),trust_radius=numeric['trust_radius'],
                    trust_doublings=max(r['trust_doublings'] for r in records),
                    max_proximal_row_movement=max(r['normalized_row_movement'] for r in records if r['accepted']))
        return A,info
    with patch.object(engine,'stable_step',controller),patch.object(pm,'drive_smoother',capture):
        p,b,calls,_=engine.full_sweep(obs,param,post,'FWL',numeric,guard,records.append)
    assert meta['max_proximal_row_movement']<=numeric['trust_radius']
    assert meta['spectral_radius']<.995
    np.testing.assert_allclose(meta['accepted_A_norm'],meta['accepted_eta']*meta['proposed_A_norm'],atol=1e-12)
    return p,b,calls,meta,covariance[0]


def readout(rows,role):
    d={k:float(np.mean([x[k] for x in rows])) for k in ('likelihood_per_time','whiteness','quadratic_prediction_error_term')}
    d.update({f'prediction_NMSE_h{h}':float(np.mean([x['prediction'][h]['prediction_NMSE'] for x in rows])) for h in dx.HORIZONS})
    return {role+'_'+k:v for k,v in d.items()}


def state_features(p,post,train,val,tf,vf,cfg,guard):
    m=post['moments'];pf=profile(m);g=geometry(m,pf)
    canonical=np.asarray(g.pop('canonical_singular_values'))
    g.update(canonical_mean=float(np.mean(canonical)),canonical_median=float(np.median(canonical)))
    for name,matrix in [('original',m['S_XX']),('residual',pf['gram'])]:
        eig=np.linalg.eigvalsh(matrix)
        for q in (0,10,25,50,75,90,100):
            g[f'{name}_eigen_q{q}']=float(np.percentile(eig,q))
    e=dx.edge_scores(p['A']);u=train['u'].ravel()
    g.update(self_AR_norm=dx.norm(np.diagonal(p['A'],axis1=1,axis2=2)),cross_edge_norm=dx.norm(e),
             spectral_radius=radius(p['A']),stimulus_power=float(np.mean(u*u)),stimulus_persistence=dx.rank(u[:-1],u[1:]))
    g.update({f'edge_norm_q{q}':float(np.percentile(e,q)) for q in (0,10,25,50,75,90,100)})
    for threshold in cfg['diagnostic_support']:
        g[f'support_count_{threshold}']=int((e>threshold).sum())
    tr=[dx.validation(train,p,tf,guard)]
    v=[dx.validation(o,p,f,guard) for o,f in zip(val,vf)]
    g.update(readout(tr,'train'),**readout(v,'validation'))
    for role in ('train','validation'):
        g[role+'_normalized_innovation_energy']=g[role+'_quadratic_prediction_error_term']/train['y'].shape[1]
    return g


def trajectory(root,cfg,digest,item,name,train,val,guard,progress,limit=50):
    prefix=f'{key(item)}_{name}'
    path=root/'checkpoints'/(prefix+'.pkl')
    tf=features(train);vf=[features(v) for v in val]
    covariance=[None]
    smoother=pm.drive_smoother
    def capture(*args,**kwargs):
        raw=smoother(*args,**kwargs)
        covariance[0]=float(np.trace(raw['smoother']['P_smooth'],axis1=1,axis2=2).sum())
        return raw
    with patch.object(pm,'drive_smoother',capture):
        state=start_state(path,digest,dict(item,trajectory=name,limit=limit),initial(root,digest,item),train,guard)
    if not hasattr(state,'calls'):
        state.calls=1;state.displacement=0.;state.last_delta=None;state.step={};state.wall=0.
        state.cov=covariance[0]
    while True:
        r=state.sweep
        value=unit(root,digest,f'STATE_{prefix}_{r:03d}',lambda:dict(param=state.param,state_mean=state.post['state_mean'],
            observable=state_features(state.param,state.post,train,val,tf,vf,cfg,guard),
            posterior_covariance_trace=state.cov,displacement=state.displacement,calls=state.calls,wall=state.wall,step=state.step))
        if r>=limit:
            return True
        guard()
        start,cpu=time.perf_counter(),time.process_time()
        old=state.param
        p,post,calls,step,cov=update(train,old,state.post,name,cfg,guard)
        delta=p['A']-old['A']
        step.update(relative_A=dx.relative(p['A'],old['A']),Theta_change=dx.relative(p['Theta'],old['Theta']),
                    Q_change=dx.relative(p['Q'],old['Q']),relative_loglik_change=(post['observed_loglik']-state.post['observed_loglik'])/(1+abs(state.post['observed_loglik'])))
        step['alignment']=float(np.sum(delta*state.last_delta)/(dx.norm(delta)*dx.norm(state.last_delta))) if (
            state.last_delta is not None and dx.norm(delta)*dx.norm(state.last_delta)>0) else None
        for threshold in cfg['diagnostic_support']:
            step[f'support_turnover_{threshold}']=int(np.sum((dx.edge_scores(p['A'])>threshold)!=(dx.edge_scores(old['A'])>threshold)))
        state.calls+=calls;state.displacement+=step['accepted_A_norm'];state.last_delta=delta;state.step=step
        state.cov=cov if cov is not None else state.cov
        state.param,state.post,state.sweep=p,post,r+1
        state.wall=time.perf_counter()-start+value['wall']
        commit(state,start,cpu,path,digest)
        progress(f'{prefix} recurrent {state.sweep}/{limit}')


def validation_likelihood(param,val,cfg,guard,blocks=False):
    ll=[];parts=[]
    for v in val:
        phi=features(v)
        if not blocks:
            ll.append(score(v,param,phi,guard)['likelihood_per_time'])
            continue
        _,_,_,ld,q,total=dx.filter_predictions(v['y'],trf_drive(param['Theta'],phi),param['A'],v['C'],param['Q'],v['R'],guard)
        term=-.5*(v['y'].shape[1]*np.log(2*np.pi)+ld+q)
        length=cfg['validation_block_length']
        if len(term)%length:
            raise ValueError('40G block sensitivity requires equal-length complete blocks')
        ll.append(total/len(term));parts.append(term.reshape(-1,length).mean(axis=1).tolist())
    return ll,parts

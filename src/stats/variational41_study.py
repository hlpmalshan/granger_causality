"""Archived and reduced-system execution for 41E."""
from time import perf_counter

from src.stats import marginal41_study as history
from src.stats import anchored41 as anchored, sparse41_geometry as geom, greedy41 as greedy
from src.stats import greedy41_study as evaluation
from src.ssm import variational41 as var
from src.ssm.ncyw38_likelihood import observed_loglikelihood
from src.utils.qshrink38_io import unit
import numpy as np
import psutil

A = history.A
ARMS = ('HYBRID-VB','QEFF-VB','FULL-VB')


def prior_for(a,config):
    out = np.full_like(a,float(config['cross_prior_precision']))
    m = len(a)
    for i in range(m):
        out[i,i::m] = config['self_prior_precision']
    return out


def state(obs,phi,b,a,q,cov,arm,scale=1.):
    inputs = (obs['y'],phi,b,a,q,obs['C'],obs['R'])
    if arm in ('HYBRID-VB','PLUGIN-RTS','ORA-A-RTS','ORACLE-RTS'):
        return var.smooth(*inputs,guard=A.resource_guard),0.
    if arm in ('QEFF-VB','QEFF-RTS'):
        base = var.smooth(*inputs,guard=A.resource_guard)
        s = base['stats']
        delta_q = np.einsum('ijk,kj->i',cov,s['S_XX']/s['N_eff'])
        fitted = var.smooth(obs['y'],phi,b,a,q+delta_q,obs['C'],obs['R'],initial_q=q,guard=A.resource_guard)
        return fitted,np.linalg.norm(delta_q)/np.linalg.norm(q)
    precision = scale*var.correction(cov,q)
    fitted = var.smooth(*inputs,delta=precision,guard=A.resource_guard)
    return fitted,np.linalg.norm(precision)/np.linalg.norm(np.hstack([np.diag(1/q)]))


def context(data,param,obs,phi,config):
    first = np.hstack(param['A'])
    nuisance = dict(b=param['Theta'].reshape(len(first),-1),q=np.diag(param['Q']),obs=obs)
    post,_ = state(obs,phi,nuisance['b'],first,nuisance['q'],None,'PLUGIN-RTS')
    prior = prior_for(first,config)
    _,cov,_ = var.update(post,nuisance['b'],nuisance['q'],prior)
    # Retain the historical point mean for the diagnostic initialization.
    return first,cov,prior,post,nuisance


def metrics(a,q,data,true_gc,config):
    m = len(q)
    off = ~np.eye(m,dtype=bool)
    active = data['mask']&off
    mask = (np.linalg.norm(a,axis=0)>0)&off
    values = evaluation.metrics(a,data['A'],mask,active,off)
    values.update(cross_relative_error=history.rel(a[:,off],data['A'][:,off]),
        self_relative_error=history.rel(a[:,~off],data['A'][:,~off]),
        active_sign_accuracy=np.mean(np.sign(a[:,active])==np.sign(data['A'][:,active])))
    actual,expected = a[:,active],data['A'][:,active]
    normalized = actual/np.maximum(np.linalg.norm(actual,axis=0),1e-30)
    values['active_lag_shape_error'] = np.mean(np.linalg.norm(normalized-expected/np.linalg.norm(expected,axis=0),axis=0))
    radius = greedy.var_companion_spectral_radius(a)
    values['spectral_radius'] = radius
    if radius<1.:
        values.update(evaluation.gc_metrics(a,np.diag(q),true_gc,active,off,config))
    return values


def sparse_refine(post,param,data,config,true_gc,identity):
    a,q = param['A'],np.diag(param['Q'])
    p,m,_ = a.shape
    off = ~np.eye(m,dtype=bool)
    active = data['mask']&off
    theta = param['Theta'].reshape(m,-1)
    raw = geom.packed(post['window'])
    g,h,_ = history.adjusted(raw,theta)
    fixed,new,score = history.screening((g,h,raw[2]),a,active,[1,2,3],identity)
    dim = p*m
    rhs = h[:,:dim]-np.hstack(a*~off)@g[:dim,:dim]
    rows,arrays = [],[]
    for support,mask in [('FIXED-MAG',fixed[2]),('GOMP-EXOG',new[2])]:
        methods = [('PRUNE',0.),('FULL-REFIT',0.),('ANCHORED-REFIT',10.)]
        fits,start,_,_,_ = anchored.path(g[:dim,:dim],rhs,a,data['A'],mask,q,post['window']['N_eff'],methods)
        for method,alpha in methods:
            candidate = fits[method,alpha]
            stable,before,after,scale = greedy.stable(candidate)
            row = dict(identity,support=support,budget=2,method=method,alpha=alpha,radius_before=before,
                radius_after=after,stability_scale=scale,status='INFEASIBLE' if stable is None else 'OK')
            if stable is not None:
                np.testing.assert_array_equal(stable[:,off&~mask],0.)
                np.testing.assert_array_equal(stable[:,~off],a[:,~off])
                values = metrics(stable,q,data,true_gc,config)
                values.update(evaluation.metrics(stable,data['A'],mask,active,off))
                direction = (stable-start)[:,mask]
                truth = (data['A']-start)[:,mask]
                norm = np.linalg.norm(direction)*np.linalg.norm(truth)
                row.update(values,update_alignment=np.sum(direction*truth)/norm if norm else np.nan,
                           update_norm=np.linalg.norm(direction))
            rows.append(row)
            arrays.append((row,mask,stable))
    return rows,arrays,score


def isolated(config,parent,item,sweep):
    name,trial,param,true_gc = history.previous.sources(config,parent,item,sweep)
    data,obs = trial['data'],trial['observed']
    phi = A.features(obs)
    a,cov,prior,base,nuisance = context(data,param,obs,phi,config)
    q,b = nuisance['q'],nuisance['b']
    p,m,_ = param['A'].shape
    true_b = data['Theta_true'].reshape(m,-1)
    oracle,_ = state(obs,phi,true_b,np.hstack(data['A']),np.diag(data['Q']),cov,'ORACLE-RTS')
    references = {'ORACLE-RTS':geom.packed(oracle['window']),
                  'ORACLE-X':geom.explicit(data['x'],phi,p)}
    saved = history.previous.load(config,A.ROOT,f'{name}_S{sweep:03d}','parent_a')
    for v,key in zip(geom.packed(base['window']),('gram','cross','response')):
        np.testing.assert_allclose(v,saved['estimate'][-1][key],rtol=2e-7,atol=2e-9)
    out = {key:[] for key in ('posterior','moments','correction','recovery','arrays','scores','calibration','runtime')}
    for label,c in [('PLUGIN-RTS',None),('QEFF-RTS',None),('VAR-RTS',0.),('VAR-RTS',.1),
                    ('VAR-RTS',.5),('VAR-RTS',1.),('VAR-RTS',2.),('ORA-A-RTS',None),('ORACLE-RTS',None)]:
        started = perf_counter()
        if label=='PLUGIN-RTS':
            post,correction = base,0.
        elif label=='ORACLE-RTS':
            post,correction = oracle,0.
        else:
            mean = np.hstack(data['A']) if label=='ORA-A-RTS' else a
            post,correction = state(obs,phi,b,mean,q,cov,label,1. if c is None else c)
        if c==0:
            np.testing.assert_allclose(post['mean'],base['mean'],atol=1e-9)
        runtime = perf_counter()-started
        rep = geom.packed(post['window'])
        midpoint = dict(item,sweep=sweep,posterior=label,c=c,kind='archived')
        true_x = data['x']
        nrmse = np.linalg.norm(post['mean']-true_x)/np.linalg.norm(true_x-true_x.mean(axis=0))
        means = geom.explicit(post['mean'],phi,p)
        d = m*p
        gram = rep[0][:d,:d]
        active = data['mask']&~np.eye(m,dtype=bool)
        normalized,_ = geom.normalized(gram,greedy.TOL)
        spectrum = np.linalg.eigvalsh(gram)
        weights = np.maximum(spectrum,0)/np.trace(gram)
        positive = weights>0
        inactive_columns = np.tile(~(active|np.eye(m,dtype=bool)),(1,p))
        active_columns = np.tile(active,(1,p))
        active_target = references['ORACLE-RTS'][1][:,:d][active_columns]
        active_lag = rep[1][:,:d][active_columns]
        denom = np.linalg.norm(active_lag)*np.linalg.norm(active_target)
        out['posterior'].append(dict(midpoint,state_NRMSE=nrmse,state_correlation=np.corrcoef(post['mean'].ravel(),true_x.ravel())[0,1],
            inactive_lag_energy=np.linalg.norm(rep[1][:,:d][inactive_columns])**2,
            active_lag_alignment=active_lag@active_target/denom if denom else np.nan,
            covariance_Szz_ratio=np.linalg.norm(gram-means[0][:d,:d])/np.linalg.norm(means[0][:d,:d]),
            covariance_Sxz_ratio=np.linalg.norm(rep[1][:,:d]-means[1][:,:d])/np.linalg.norm(means[1][:,:d]),
            gram_condition=spectrum[-1]/spectrum[0],effective_rank=np.exp(-sum(weights[positive]*np.log(weights[positive]))),
            gram_coherence=np.max(abs(normalized-np.diag(np.diag(normalized)))),smoother_seconds=runtime))
        out['moments'].extend(history.moment_errors(rep,references,p,m,active,midpoint))
        out['calibration'].extend(history.intervals(post['mean'],post['var'],true_x,dict(midpoint,parameter='state')))
        ratio = np.sum(var.correction(cov,q)*post['stats']['S_XX'])/max(np.sum(var.transition(post['stats'],a,b)/q),1e-30)
        out['correction'].append(dict(midpoint,relative_precision_or_Q_norm=correction,expected_penalty_over_transition=ratio,
                                     spectrum=spectrum))
        if c in (None,1.):
            rows,arrays,scores = sparse_refine(post,param,data,config,true_gc,midpoint)
            out['recovery'].extend(rows)
            out['arrays'].extend(arrays)
            out['scores'].extend(scores)
        out['runtime'].append(dict(midpoint,smoother_seconds=runtime,peak_rss=getattr(psutil.Process().memory_info(),'peak_wset',None)))
    return out


def alternating(root,digest,config,item,sweep,arm,nuisance_label,obs,phi,data,param,true_gc):
    a,cov,prior,post,nuisance = context(data,param,obs,phi,config)
    q,b = nuisance['q'],nuisance['b']
    if nuisance_label=='true':
        q = np.diag(data['Q'])
        b = data['Theta_true'].reshape(len(a),-1)
        obs = dict(obs,R=data['R'])
        post,_ = state(obs,phi,b,a,q,None,'PLUGIN-RTS')
    p = a.shape[1]//len(a)
    prefix = f"{A.key(item)}_s{sweep:02d}_{arm}_{nuisance_label}"
    out = []
    for it in range(1,config['sweeps']+1):
        def step():
            started = perf_counter()
            new,amount = state(obs,phi,b,a,q,cov,arm)
            current = var.elbo(new,a,cov,b,q,prior)
            next_a,next_cov,_ = var.update(new,b,q,prior)
            post_a = var.elbo(new,next_a,next_cov,b,q,prior)
            baseline = var.elbo(post,a,cov,b,q,prior)
            gain_x,gain_a = current-baseline,post_a-current
            if arm=='FULL-VB' and (gain_x < -1e-8*max(1.,abs(baseline)) or gain_a < -1e-8*max(1.,abs(current))):
                raise ArithmeticError(f'FULL-VB ELBO decreased at sweep {it}: {gain_x}, {gain_a}')
            rel = max(history.rel(next_a,a),history.rel(next_cov,cov))
            recurrent = var.unpack(next_a,p)
            likelihood = observed_loglikelihood(obs['y'],phi@b.T,recurrent,obs['C'],np.diag(q),obs['R'])
            row = dict(item,sweep=sweep,iteration=it,method=arm,nuisance=nuisance_label,ELBO_before_X=baseline,
                ELBO_after_X=current,ELBO_after_A=post_a,state_gain=gain_x,coefficient_gain=gain_a,
                observed_likelihood=likelihood,relative_change=rel,correction=amount,
                state_NRMSE=np.linalg.norm(new['mean']-data['x'])/np.linalg.norm(data['x']-data['x'].mean(axis=0)),
                converged=rel<config['convergence_tolerance'],**metrics(recurrent,q,data,true_gc,config))
            row.update(wall_seconds=perf_counter()-started)
            new.pop('lag',None)
            return dict(a=next_a,cov=next_cov,post=new,row=row)
        saved = unit(root,digest,f'{prefix}_i{it:03d}',step)
        a,cov,post = saved['a'],saved['cov'],saved['post']
        out.append(saved['row'])
        if saved['row']['converged']:
            break
    final,_ = state(obs,phi,b,a,q,cov,arm)
    final.pop('lag',None)
    return dict(rows=out,a=a,cov=cov,post=final,prior=prior)


def reduced(parent,rho,config):
    item = dict(stage='reference',kind='reduced',seed=config['reference_seed'],rho=rho)
    historical = dict(parent,generated={**parent['generated'],'reduced':[4,8,1000,5]})
    trial = A.generated(historical,item)
    data,obs = trial['data'],trial['observed']
    start = np.zeros_like(data['A'])
    start[0] = .3*np.eye(4)
    param = dict(A=start,Q=data['Q'],Theta=data['Theta_true'])
    return item,data,obs,A.features(obs),param,A.spectra(data,config)


def work(root,digest,config,parent,task):
    A.verify_threads()
    kind,item,sweep,arm,nuisance = task
    if kind=='isolated':
        return unit(root,digest,f"{A.key(item)}_s{sweep:02d}_isolated",lambda:isolated(config,parent,item,sweep))
    if kind=='reduced':
        item,data,obs,phi,param,gc = reduced(parent,item['rho'],config)
    else:
        _,trial,param,gc = history.previous.sources(config,parent,item,sweep)
        data,obs = trial['data'],trial['observed']
        phi = A.features(obs)
    name = f"{A.key(item)}_s{sweep:02d}_{arm}_{nuisance}"
    return unit(root,digest,name,lambda:alternating(root,digest,config,item,sweep,arm,nuisance,obs,phi,data,param,gc))

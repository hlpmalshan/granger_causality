"""Factorial prior scaling over the frozen 41G trial likelihood."""
import os
from time import perf_counter

from src.stats import trials41g as g
from src.ssm import variational41 as vb
from src.ssm.trajectory40_diagnostics import filter_predictions
from src.utils.qshrink38_io import unit
import numpy as np
import psutil
from scipy.stats import norm

SOURCE = g.A.native('results/experiment_41g_information_accumulation')
METHODS = ('P1-FIXED','P3-SELF','P4-CROSS','P2-JOINT')
CHECKPOINTS = {0,1,2,3,5,10,15,20,30,40,50,75,100,150,200,300,400,500,750,1000,1250,1500}


def precision(a,K,method,config):
    self_scale = K if method in ('P3-SELF','P2-JOINT') else 1
    cross_scale = K if method in ('P4-CROSS','P2-JOINT') else 1
    prior = np.full_like(a,config['cross_prior_precision']*cross_scale)
    for i in range(len(a)):
        prior[i,i::len(a)] = config['self_prior_precision']*self_scale
    return prior


def tag(item,nuisance,K,method):
    return f"{g.label(item)}_{nuisance}_K{K}_{method.split('-')[0]}"


def bundle(config,item):
    existing = unit(SOURCE,config['parent_g'],g.label(item)+'_DATA')
    if existing is None:
        raise FileNotFoundError(f'41G trial bundle missing for {g.label(item)}')
    return existing


def history(config,item,nuisance,K,method):
    if method not in ('P1-FIXED','P2-JOINT') or (method=='P2-JOINT' and not (item['seed']==370121 and nuisance=='true')):
        return None,None
    prefix = tag(item,nuisance,K,method)
    result = unit(SOURCE,config['parent_g'],prefix+'_DONE')
    if result is None:
        raise FileNotFoundError(f'41G result missing: {prefix}')
    last = result['trajectory'][-1]['iteration']
    saved = unit(SOURCE,config['parent_g'],f'{prefix}_VB_{(last+9)//10*10:04d}')
    if saved is None or saved['rows'][-1]['iteration']!=last:
        raise ValueError(f'Archived terminal optimization checkpoint mismatch: {prefix}')
    return result,saved


class Fit:
    """One independent-trial state update followed by one shared A update."""
    def __init__(self,config,data,K,nuisance,method):
        self.config,self.data = config,data
        self.trials,self.heldout = data['trials'][:K],data['trials'][6:7]
        self.nuisance,self.K,self.method = nuisance,K,method
        self.b,self.q = g.nuisance(data,nuisance)
        self.p = len(data['truth']['A'])
        self.N = sum(len(t['phi']) for t in self.trials)
        initial = np.hstack(data['param']['A'])
        self.prior = precision(initial,K,method,config)

    def initial(self):
        a = np.hstack(self.data['param']['A'])
        b0,q0 = g.nuisance(self.data,'estimated')
        post = g.state_list(self.trials[:1],b0,a,q0,None,False)[0]
        _,C,_ = vb.update(post,b0,q0,precision(a,1,'P1-FIXED',self.config))
        posts = g.state_list(self.trials,self.b,a,self.q,C,False)
        bound = vb.elbo(g.joint(posts),a,C,self.b,self.q,self.prior)
        ll = sum(post['log_partition'] for post in posts)
        overall,first = g.quality(posts,self.trials)
        row = dict(iteration=0,ELBO=bound,observed_likelihood=ll,ELBO_per_T=bound/self.N,
            likelihood_per_T=ll/self.N,state_NRMSE=overall,trial_1_NRMSE=first,**self.recovery(a))
        return dict(a=a,cov=C,posts=posts,elbo=bound,ll=ll,streak=0,converged=False,rows=[row])

    def recovery(self,a):
        values,_ = g.diagnostics(a,self.q,self.data,self.config,self.nuisance=='estimated')
        values['heldout_loglik_per_T'] = (sum(g.likelihood(self.heldout,a,self.p,self.b,self.q))/len(self.heldout[0]['phi'])
                                        if values['spectral_radius']<1. else np.nan)
        return values

    def step(self,old,i,full=False):
        started = perf_counter()
        a,cov = old['a'],old['cov']
        fresh = g.state_list(self.trials,self.b,a,self.q,cov,True)
        current = g.joint(fresh)
        before = g.joint(old['posts'])
        bound_x = vb.elbo(current,a,cov,self.b,self.q,self.prior)
        new_a,new_cov,_ = vb.update(current,self.b,self.q,self.prior)
        bound_a = vb.elbo(current,new_a,new_cov,self.b,self.q,self.prior)
        gain_x,gain_a = bound_x-old['elbo'],bound_a-bound_x
        if min(gain_x,gain_a)<-1e-8*max(abs(old['elbo']),1.):
            raise ArithmeticError(f'FULL-VB ELBO decreased at sweep {i}: {gain_x}, {gain_a}')
        new_ll = sum(g.likelihood(self.trials,new_a,self.p,self.b,self.q))
        a_change = g.previous.relative(new_a,a)
        c_change = g.previous.relative(new_cov,cov)
        s_change = np.sqrt(sum(np.sum((x['mean']-y['mean'])**2) for x,y in zip(fresh,old['posts']))/
            max(sum(np.sum(x['mean']**2) for x in old['posts']),1e-30))
        m_change = max(g.previous.relative(current['stats'][k],before['stats'][k]) for k in ('S_XX','S_Xx','S_xx'))
        e_change,l_change = abs(bound_a-old['elbo'])/self.N,abs(new_ll-old['ll'])/self.N
        ready = max(a_change,c_change,s_change,m_change)<1e-4 and max(e_change,l_change)<1e-5
        streak = old['streak']+1 if ready else 0
        done = i>=100 and streak>=10
        overall,first = g.quality(fresh,self.trials)
        row = dict(iteration=i,ELBO=bound_a,observed_likelihood=new_ll,ELBO_per_T=bound_a/self.N,
            likelihood_per_T=new_ll/self.N,state_gain=gain_x,coefficient_gain=gain_a,mean_change=a_change,
            covariance_change=c_change,state_change=s_change,moment_change=m_change,elbo_change_per_T=e_change,
            likelihood_change_per_T=l_change,convergence_streak=streak,state_NRMSE=overall,trial_1_NRMSE=first,
            sweep_seconds=perf_counter()-started)
        if full or done:
            row.update(self.recovery(new_a))
        return dict(a=new_a,cov=new_cov,posts=fresh,elbo=bound_a,ll=new_ll,streak=streak,converged=done,rows=[row])


def supplemental(root,digest,config,item,nuisance,K,method,model,rows,last):
    """Backfill added checkpoints from their nearest archived parameter state."""
    name = tag(item,nuisance,K,method)
    latest = (-1,None)
    for moment in sorted(CHECKPOINTS&set(range(last+1))):
        row = rows[moment]
        if 'heldout_loglik_per_T' in row:
            continue
        # Records exist only at ten-sweep block boundaries. Reconstruct the
        # interior states while keeping the 41G scientific archive read-only.
        def evaluate():
            nonlocal latest
            anchor = moment//10*10
            if anchor<=latest[0]<=moment:
                anchor,state = latest
            else:
                state = unit(SOURCE,config['parent_g'],f'{name}_VB_{anchor:04d}') if anchor else model.initial()
            if anchor and state is None:
                raise ValueError(f'Missing archived block {name} at {anchor}')
            for step in range(anchor+1,moment+1):
                state = model.step(state,step)
            latest = (moment,state)
            bound = state['rows'][-1]['ELBO']
            np.testing.assert_allclose(bound,row['ELBO'],rtol=1e-9,atol=1e-6)
            return model.recovery(state['a'])
        # 41G already saved recovery at most of these sweeps. Backfill the
        # required additional 3/15/40, plus checkpoint-level held-out scores.
        if moment%10 and moment not in (1,2,3,5,15,75) and moment!=last:
            continue
        values = unit(root,digest,f'{name}_AUDIT_{moment:04d}',evaluate)
        if 'GC_AUPRC' in row:
            for field in ('GC_AUPRC','GC_NRMSE','RelErr_A','active_A_RMSE','inactive_A_RMSE'):
                np.testing.assert_allclose(values[field],row[field],rtol=1e-8,atol=1e-9)
        row.update(values)


def fit(root,digest,config,item,nuisance,K,method,budget,heartbeat,smoke=False):
    began = perf_counter()
    data = bundle(config,item)
    model = Fit(config,data,K,nuisance,method)
    key = tag(item,nuisance,K,method)
    archived,old = (None,None) if smoke else history(config,item,nuisance,K,method)
    if archived is None:
        state = model.initial()
        rows = state['rows'].copy()
        start = 1
    else:
        state = old
        rows = [dict(row) for row in archived['trajectory']]
        last = rows[-1]['iteration']
        np.testing.assert_allclose(state['a'],archived['arrays']['FULL-VB']['a'],atol=1e-10)
        np.testing.assert_allclose(state['cov'],archived['arrays']['FULL-VB']['cov'],atol=1e-10)
        if bool(state['converged']) != (next(r['termination'] for r in archived['recovery'] if r['method']=='FULL-VB')=='CONVERGED'):
            raise ValueError('Archived convergence flag mismatch')
        heartbeat('checking archived checkpoints')
        supplemental(root,digest,config,item,nuisance,K,method,model,rows,last)
        start = last+1
    if not state['converged']:
        for first in range(start,budget+1,config['block']):
            stop = min(first+config['block']-1,budget)
            def advance():
                current = state
                series = []
                for i in range(first,stop+1):
                    heartbeat(i)
                    current = model.step(current,i,i in CHECKPOINTS or i==budget)
                    series.extend(current['rows'])
                    if current['converged']:
                        break
                return dict(current,rows=series)
            suffix = '_smoke' if smoke else ''
            state = unit(root,digest,f'{key}_VB_{stop:04d}{suffix}',advance)
            rows.extend(state['rows'])
            if state['converged']:
                break
    heartbeat('evaluation')
    a,cov = state['a'],state['cov']
    posts = g.state_list(model.trials,model.b,a,model.q,cov,True)
    result = terminal(model,item,a,cov,posts,rows,state['converged'])
    result['runtime'][0].update(wall_seconds=perf_counter()-began,archived_start=0 if archived is None else archived['trajectory'][-1]['iteration'],
        peak_rss=getattr(psutil.Process().memory_info(),'peak_wset',None))
    result['terminal_state'] = state
    return result


def terminal(model,item,a,cov,posts,rows,converged):
    data,truth = model.data,model.data['truth']
    p,m,_ = truth['A'].shape
    off = ~np.eye(m,dtype=bool)
    active = truth['mask']&off
    inactive = off&~active
    labels = np.tile(np.where(active,'active',np.where(inactive,'inactive','self')),(1,p))
    reference = np.hstack(truth['A'])
    c = data['trials'][0]['manifest']['y_sha256']
    meta = dict(item,nuisance=model.nuisance,K=model.K,method=model.method,initialization='40H-sweep10',
        dataset=f'{g.label(item)}:{c[:12]}',self_precision=model.prior[0,0],cross_precision=model.prior[0,1],
        termination='CONVERGED' if converged else 'BUDGET_LIMIT')
    sweep = rows[-1]['iteration']
    tag = dict(meta,iteration=sweep)
    values = model.recovery(a)
    _,curve = g.diagnostics(a,model.q,data,model.config,model.nuisance=='estimated')
    mat = vb.unpack(a,p)
    total_cross = np.sum(mat[:,off]**2)
    energy = np.sum(mat[:,inactive]**2)
    overall,first = g.quality(posts,model.trials)
    out = {k:[] for k in ('recovery','trajectory','uncertainty','geometry','state','spectral','lag','predictive','runtime')}
    out['trajectory'] = [dict(meta,**{k:v for k,v in r.items() if k not in meta}) for r in rows]
    best = {}
    for metric,maximize in [('GC_AUPRC',True),('A_AUPRC',True),('RelErr_A',False),('active_A_RMSE',False),
                            ('inactive_A_RMSE',False),('GC_NRMSE',False)]:
        eligible = [r for r in rows if metric in r and np.isfinite(r[metric])]
        if eligible:
            chosen = (max if maximize else min)(eligible,key=lambda r:r[metric])
            best.update({f'best_{metric}':chosen[metric],f'best_{metric}_sweep':chosen['iteration'],
                         f'degradation_{metric}':(chosen[metric]-values.get(metric,np.nan))*(1 if maximize else -1)})
    for k in ('mean_change','covariance_change','state_change','moment_change',
              'elbo_change_per_T','likelihood_change_per_T','convergence_streak'):
        if k in rows[-1]:
            best[k] = rows[-1][k]
    out['recovery'].append(dict(tag,**values,**best,state_NRMSE=overall,trial_1_NRMSE=first,
        median_state_NRMSE=np.median([g.quality([post],[trial])[0] for post,trial in zip(posts,model.trials)]),
        inactive_cross_energy_fraction=energy/max(total_cross,1e-30),A_correlation=np.corrcoef(a.ravel(),reference.ravel())[0,1],
        active_group_error=np.mean(np.linalg.norm((mat-truth['A'])[:,active],axis=0)),
        stability_interventions=0,unstable_mean=values['spectral_radius']>=1.))
    out['runtime'].append(dict(tag,total_sweeps=sweep,numerical_stability_interventions=0,
        average_sweep_seconds=np.mean([r['sweep_seconds'] for r in rows if 'sweep_seconds' in r])))
    sigma = np.diagonal(cov,axis1=1,axis2=2)
    for group in ('self','active','inactive'):
        mask = labels==group
        error,sd = (a-reference)[mask],np.sqrt(sigma[mask])
        for nominal in (.50,.80,.90,.95):
            half = norm.ppf((1+nominal)/2)*sd
            out['uncertainty'].append(dict(tag,group=group,nominal=nominal,coverage=np.mean(np.abs(error)<=half),
                mean_width=2*half.mean(),trace=np.sum(sd**2),mean_SD=sd.mean(),standardized_bias=np.mean(error/sd),
                standardized_RMSE=np.sqrt(np.mean((error/sd)**2)),SSE_over_posterior_variance=np.sum(error**2)/np.sum(sd**2)))
        for i in range(p):
            ix = mask[:,i*m:(i+1)*m]
            v = (a-reference)[:,i*m:(i+1)*m][ix]
            out['lag'].append(dict(tag,group=group,lag=i+1,RMSE=np.sqrt(np.mean(v*v)),bias=v.mean()))
    summaries = g.pools(posts)
    S = summaries['S_XX']
    h = S/summaries['N_eff']
    standard,_ = g.previous.prior_study.geom.normalized(h,g.previous.greedy.TOL)
    coherence = np.max(abs(standard-np.diag(np.diag(standard))))
    _,_,oracle,count = g.known(model.trials,model.b,model.q,model.prior,p,m)
    win = g.pools(posts,'window')
    for i in range(m):
        info = S/model.q[i]
        eig,U = np.linalg.eigh(info)
        penalized = np.linalg.eigvalsh(info+np.diag(model.prior[i]))
        inv = 1/np.sqrt(model.prior[i])
        whitened = np.linalg.eigvalsh(info*inv[:,None]*inv[None,:])
        projected_prior = np.sum(U**2*model.prior[i,:,None],axis=0)
        share = projected_prior/(eig+projected_prior)
        coord = U.T@(a[i]-reference[i])
        frac = np.maximum(eig,0)/eig.sum()
        for j in range(len(eig)):
            out['geometry'].append(dict(tag,target=i,direction=j,likelihood_eigenvalue=eig[j],
                regularized_precision_eigenvalue=penalized[j],prior_whitened_eigenvalue=whitened[j],
                normalized_likelihood_eigenvalue=eig[j]/summaries['N_eff'],prior_share=share[j],
                projected_error_squared=coord[j]**2,weak_direction=j<len(eig)//4,
                likelihood_condition=eig[-1]/eig[0],posterior_condition=penalized[-1]/penalized[0],
                effective_rank=np.exp(-sum(frac[frac>0]*np.log(frac[frac>0]))),mutual_coherence=coherence,
                weak_error_fraction=np.sum(coord[:len(eig)//4]**2)/max(np.sum(coord**2),1e-30)))
    for j,(trial,post) in enumerate(zip(model.trials,posts),1):
        x = trial['data']['x']
        z = g.previous.prior_study.geom.explicit(x,trial['phi'],p)
        estimated = g.previous.prior_study.geom.packed(post['window'])
        out['state'].append(dict(tag,trial=j,NRMSE=g.quality([post],[trial])[0],
            Szz_error=g.previous.relative(estimated[0][:p*m,:p*m],z[0][:p*m,:p*m]),
            Sxz_error=g.previous.relative(estimated[1][:,:p*m],z[1][:,:p*m])))
    out['state'].append(dict(tag,trial=0,NRMSE=overall,
        Szz_error=g.previous.relative(win['S_XX']/count,oracle[0][:p*m,:p*m]/count),
        Sxz_error=g.previous.relative(win['S_Xx'].T/count,oracle[1][:,:p*m]/count)))
    held = g.state_list(model.heldout,model.b,a,model.q,None,False)[0]
    test = model.heldout[0]
    observed = test['observed']
    _,residuals,white,logdet,quadratic,ll = filter_predictions(observed['y'],test['phi']@model.b.T,
        mat,observed['C'],np.diag(model.q),observed['R'],g.A.resource_guard)
    if np.isfinite(values['heldout_loglik_per_T']):
        np.testing.assert_allclose(ll/len(residuals),values['heldout_loglik_per_T'],rtol=1e-8)
    out['predictive'].append(dict(tag,heldout_loglik_per_T=values['heldout_loglik_per_T'],
        heldout_observation_RMSE=np.sqrt(np.mean(residuals**2)),
        innovation_variance_ratio=np.mean(white**2),mean_innovation_logdet=np.mean(logdet),
        heldout_state_NRMSE=g.quality([held],model.heldout)[0]))
    if curve is not None:
        for frequency,value in enumerate(np.linalg.norm((curve-data['true_gc'])[:,off],axis=1)):
            out['spectral'].append(dict(tag,frequency_index=frequency,error=value))
    out['arrays'] = dict(a=a,cov=cov,GC=curve,truth_A=truth['A'],truth_GC=data['true_gc'],mask=active)
    return out


def execute(root,digest,config,task,queue,token):
    g.A.verify_threads()
    item,nuisance,K,method,budget,smoke = task
    pid = os.getpid()
    key = tag(item,nuisance,K,method)
    def heartbeat(progress):
        queue.put((token,pid,key,progress))
    heartbeat('starting')
    try:
        suffix = '_smoke' if smoke else '_DONE'
        result = unit(root,digest,key+suffix,lambda:fit(root,digest,config,item,nuisance,K,method,budget,heartbeat,smoke))
        return dict(result['runtime'][0],status='COMPLETED')
    except Exception as error:
        from traceback import format_exc
        return dict(item,nuisance=nuisance,K=K,method=method,status='FAILED',error=repr(error),traceback=format_exc())
    finally:
        queue.put((token,pid,None,None))


def audit(config,item,K,method):
    g.A.verify_threads()
    model = Fit(config,bundle(config,item),K,'true',method)
    archive,saved = history(config,item,'true',K,method)
    initial = model.initial()
    one = model.step(initial,1,True)
    last = archive['trajectory'][-1]
    endpoint = next(r for r in archive['recovery'] if r['method']=='FULL-VB')
    regenerated = model.recovery(saved['a'])
    checked = []
    def test(name,value,expected):
        np.testing.assert_allclose(value,expected,rtol=2e-8,atol=1e-8,err_msg=name)
        checked.append(dict(item,K=K,method=method,check=name,max_error=np.max(abs(np.asarray(value)-np.asarray(expected))),
                            atol=1e-8,rtol=2e-8,status='PASS'))
    for field in ('ELBO','observed_likelihood','state_gain','coefficient_gain','mean_change','covariance_change',
                  'state_change','moment_change','elbo_change_per_T','likelihood_change_per_T'):
        test('first-sweep '+field,one['rows'][0][field],archive['trajectory'][1][field])
    test('terminal coefficient mean',saved['a'],archive['arrays']['FULL-VB']['a'])
    test('terminal coefficient covariance',saved['cov'],archive['arrays']['FULL-VB']['cov'])
    test('terminal sweep ELBO',saved['elbo'],last['ELBO'])
    for field in ('GC_AUPRC','GC_NRMSE','RelErr_A','active_A_RMSE','inactive_A_RMSE','heldout_loglik_per_T'):
        test('terminal '+field,regenerated[field],endpoint[field])
    return checked

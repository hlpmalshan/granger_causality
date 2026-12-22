"""Independent-trial Full-VB with the frozen 41F state and row updates."""
from time import perf_counter
import os

from src.stats import joint41f_study as previous, joint41f_report as reports
from src.ssm import variational41 as vb
from src.ssm.ncyw38_likelihood import observed_loglikelihood
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.ssm.hybrid_gp_refit import array_hash
from src.utils.qshrink38_io import unit
import numpy as np
import psutil
from scipy.stats import spearmanr, norm


A = previous.A
SOURCE = A.native('results/experiment_41f_joint_bayesian_identifiability')
SCALARS = ('initial','measurement','entropy')
MOMENTS = ('S_XX','S_Xx','S_xx','S_XU','S_Ux','S_UU','N_eff')


def label(item):
    return f"{item['seed']}_r{round(item['rho']*100):03d}"


def pools(posts,field='stats'):
    return {k:sum(p[field][k] for p in posts) for k in MOMENTS}


def joint(posts):
    return dict(stats=pools(posts),**{k:sum(p[k] for p in posts) for k in SCALARS})


def sim_trial(truth,parent,item,index,seed):
    t = len(truth['x'])
    burn = parent['burn_in']
    entropy = [seed,item['seed'],round(item['rho']*100),index]
    si,sp,sy = map(int,np.random.SeedSequence(entropy).generate_state(3,dtype=np.uint64))
    u = A.paired_input(t+burn,item['rho'],parent['stimulus_variance'],si)
    latent = generate_ssm_varx_p_data(truth['A'],truth['B'],u,truth['Q'],truth['R'],C=truth['C'],
                                    burn_in=0,random_seed=sp)['x']
    mean = latent[burn:]@truth['C'].T
    noise = np.random.default_rng(sy).multivariate_normal(np.zeros(mean.shape[1]),truth['R'],size=t)
    data = dict(x=latent[burn:],y=mean+noise,u=u[burn:],input_prehistory=u[burn-20:burn],
                latent_prehistory=latent[burn-len(truth['A']):burn],C=truth['C'],R=truth['R'])
    return dict(data=data,manifest=dict(trial=index,role='heldout' if index==7 else 'training',
                                     stimulus_seed=si,process_seed=sp,measurement_seed=sy,origin='INDEPENDENT_BURN_IN'))


def data_bundle(root,digest,config,parent,item):
    def calculate():
        _,archive,param,gc = previous.prior_study.history.previous.sources(config,parent,item,10)
        truth = archive['data']
        active = truth['mask']&~np.eye(len(truth['Q']),dtype=bool)
        assert active.sum()==19 and truth['x'].shape==(1000,20) and archive['observed']['y'].shape==(1000,40)
        expected = tuple(array_hash(truth[k]) for k in ('A','B','C','Q','R'))
        original = dict(data={k:truth[k] for k in ('x','y','u','input_prehistory','C','R')},
            manifest=dict(trial=1,role='training',origin='41F_ARCHIVE'))
        trials = [original]+[sim_trial(truth,parent,item,index,config['trial_seed']) for index in range(2,8)]
        for trial in trials:
            d = trial['data']
            obs = A.observed_inputs(d)
            trial.update(observed=obs,phi=A.features(obs))
            trial['manifest'].update(item,**{k+'_sha256':array_hash(d[k]) for k in
                ('x','y','u','input_prehistory')},A_sha256=expected[0],B_sha256=expected[1],
                C_sha256=expected[2],Q_sha256=expected[3],R_sha256=expected[4])
            assert (array_hash(d['C']),array_hash(d['R']))==expected[2::2]
        assert len({entry['manifest']['x_sha256'] for entry in trials})==7
        assert len({entry['manifest']['u_sha256'] for entry in trials})==7
        assert len({entry['manifest']['y_sha256'] for entry in trials})==7
        np.testing.assert_array_equal(trials[0]['observed']['y'],archive['observed']['y'])
        return dict(trials=trials,truth=truth,param=param,true_gc=gc)
    return unit(root,digest,label(item)+'_DATA',calculate)


def state_list(trials,b,a,q,cov,variational):
    delta = vb.correction(cov,q) if variational else None
    posts = []
    for trial in trials:
        obs = trial['observed']
        post = vb.smooth(obs['y'],trial['phi'],b,a,q,obs['C'],obs['R'],delta=delta,guard=A.resource_guard)
        post.pop('lag',None)
        posts.append(post)
    return posts


def nuisance(bundle,condition):
    data,param = bundle['truth'],bundle['param']
    m = len(data['Q'])
    b = data['Theta_true'] if condition=='true' else param['Theta']
    q = data['Q'] if condition=='true' else param['Q']
    if not np.array_equal(q,np.diag(np.diag(q))) or np.min(np.diag(q))<=0:
        raise ValueError('The fixed Q must have a positive diagonal')
    return b.reshape(m,-1),np.diag(q)


def likelihood(trials,a,p,b,q):
    for trial in trials:
        obs = trial['observed']
        yield observed_loglikelihood(obs['y'],trial['phi']@b.T,vb.unpack(a,p),obs['C'],np.diag(q),obs['R'],A.resource_guard)


def quality(posts,trials):
    error = sum(np.sum((post['mean']-trial['data']['x'])**2) for post,trial in zip(posts,trials))
    energy = sum(np.sum((trial['data']['x']-trial['data']['x'].mean(axis=0))**2) for trial in trials)
    x = trials[0]['data']['x']
    return np.sqrt(error/energy),np.linalg.norm(posts[0]['mean']-x)/np.linalg.norm(x-x.mean(axis=0))


def diagnostics(a,q,bundle,config,paired_q=False):
    data,truth_gc = bundle['truth'],bundle['true_gc']
    p,m,_ = data['A'].shape
    coefficients = vb.unpack(a,p)
    values = previous.prior_study.metrics(coefficients,q,data,truth_gc,config)
    off = ~np.eye(m,dtype=bool)
    active = data['mask']&off
    inactive = ~data['mask']&off
    values.update(active_error_energy=np.sum((coefficients[:,active]-data['A'][:,active])**2),
                  inactive_error_energy=np.sum(coefficients[:,inactive]**2),
                  signed_active_bias=np.mean((coefficients-data['A'])[:,active]),
                  self_RMSE=np.sqrt(np.mean((coefficients-data['A'])[:,~off]**2)))
    if values['spectral_radius']>=1.:
        return values,None
    gc = A.spectra(dict(A=coefficients,Q=np.diag(q)),config)
    integrated = np.trapezoid(gc[:,off],axis=0)
    labels = active[off]
    order = np.argsort(-integrated,kind='stable')
    # Thresholds include complete ties so the empirical FPR remains valid.
    boundary = np.r_[integrated[order][1:]!=integrated[order][:-1],True]
    tp = np.cumsum(labels[order])
    fp = np.cumsum(~labels[order])
    allowed = np.flatnonzero(boundary&(fp<=.05*(~labels).sum()))
    idx = allowed[-1] if len(allowed) else -1
    values.update(GC_rank_spearman=spearmanr(integrated,np.trapezoid(truth_gc[:,off],axis=0)).statistic,
        GC_TPR_FPR05=tp[idx]/labels.sum() if idx>=0 else 0.,
        GC_precision_FPR05=tp[idx]/(idx+1) if idx>=0 else np.nan,
        GC_FPR_at_operating_point=fp[idx]/(~labels).sum() if idx>=0 else 0.,
        inactive_GC_energy=np.sum(gc[:,inactive]**2))
    if paired_q:
        paired = A.spectra(dict(A=coefficients,Q=data['Q']),config)
        ap,auc = previous.greedy.ranking(labels,np.trapezoid(paired[:,off],axis=0))
        values.update(A_only_GC_AUPRC=ap,A_only_GC_AUROC=auc,A_only_GC_NRMSE=previous.relative(paired[:,off],truth_gc[:,off]))
    return values,gc


def known(trials,b,q,prior,p,m):
    rows = [previous.prior_study.geom.explicit(trial['data']['x'],trial['phi'],p) for trial in trials]
    counts = [len(trial['phi'])-p for trial in trials]
    g,h,k = (sum(n*row[i] for n,row in zip(counts,rows)) for i in range(3))
    z = p*m
    mean,cov,_ = vb.coefficient(g[:z,:z],h[:,:z]-b@g[z:,:z],q,prior)
    return mean,cov,(g,h,k),sum(counts)


def e_steps(root,digest,config,item,bundle,trials,condition,prior_mult,budget,heartbeat):
    b,q = nuisance(bundle,condition)
    p,m,_ = bundle['truth']['A'].shape
    a = np.hstack(bundle['param']['A'])
    prior = previous.prior_study.prior_for(a,config)*prior_mult
    # The 41F initialization obtains covariance from trial 1 with estimated Q.
    b0,q0 = nuisance(bundle,'estimated')
    init_post = state_list(trials[:1],b0,a,q0,None,False)[0]
    init_prior = previous.prior_study.prior_for(a,config)
    _,cov,_ = vb.update(init_post,b0,q0,init_prior)
    posts = state_list(trials,b,a,q,cov,False)
    agg = joint(posts)
    n = sum(len(t['phi']) for t in trials)
    elbo = vb.elbo(agg,a,cov,b,q,prior)
    ll = sum(post['log_partition'] for post in posts)
    overall,first_trial = quality(posts,trials)
    initial,gc = diagnostics(a,q,bundle,config,condition=='estimated')
    rows = [dict(iteration=0,ELBO=elbo,observed_likelihood=ll,ELBO_per_T=elbo/n,likelihood_per_T=ll/n,
                 state_NRMSE=overall,trial_1_NRMSE=first_trial,**initial)]
    streak = 0
    p1 = 1 if prior_mult==1 else 2
    prefix = f'{label(item)}_{condition}_K{len(trials)}_P{p1}'
    converged = False
    for first in range(1,budget+1,config['block']):
        stop = min(first+config['block']-1,budget)
        def calculate():
            nonlocal a,cov,posts,agg,elbo,ll,streak
            iterations = []
            for step in range(first,stop+1):
                heartbeat(step)
                started = perf_counter()
                fresh = state_list(trials,b,a,q,cov,True)
                new = joint(fresh)
                bound_x = vb.elbo(new,a,cov,b,q,prior)
                new_a,new_cov,_ = vb.update(new,b,q,prior)
                bound_a = vb.elbo(new,new_a,new_cov,b,q,prior)
                if min(bound_x-elbo,bound_a-bound_x)<-1e-8*max(abs(elbo),1.):
                    raise ArithmeticError(f'FULL-VB coordinate ELBO decreased at {prefix} sweep {step}')
                new_ll = sum(likelihood(trials,new_a,p,b,q))
                a_change = previous.relative(new_a,a)
                c_change = previous.relative(new_cov,cov)
                s_change = np.sqrt(sum(np.sum((u['mean']-v['mean'])**2) for u,v in zip(fresh,posts))/
                                   max(sum(np.sum(v['mean']**2) for v in posts),1e-30))
                m_change = max(previous.relative(new['stats'][key],agg['stats'][key]) for key in ('S_XX','S_Xx','S_xx'))
                e_change,l_change = abs(bound_a-elbo)/n,abs(new_ll-ll)/n
                ready = max(a_change,c_change,s_change,m_change)<1e-4 and max(e_change,l_change)<1e-5
                streak = streak+1 if ready else 0
                done = step>=100 and streak>=10
                overall,first_trial = quality(fresh,trials)
                row = dict(iteration=step,ELBO=bound_a,observed_likelihood=new_ll,ELBO_per_T=bound_a/n,
                    likelihood_per_T=new_ll/n,state_gain=bound_x-elbo,coefficient_gain=bound_a-bound_x,
                    mean_change=a_change,covariance_change=c_change,state_change=s_change,moment_change=m_change,
                    elbo_change_per_T=e_change,likelihood_change_per_T=l_change,convergence_streak=streak,
                    state_NRMSE=overall,trial_1_NRMSE=first_trial,sweep_seconds=perf_counter()-started)
                if step in previous.SWEPS or done or step==budget:
                    row.update(diagnostics(new_a,q,bundle,config,condition=='estimated')[0])
                iterations.append(row)
                a,cov,posts,agg,elbo,ll = new_a,new_cov,fresh,new,bound_a,new_ll
                if done:
                    break
            return dict(a=a,cov=cov,posts=posts,elbo=elbo,ll=ll,streak=streak,rows=iterations,converged=done)
        suffix = '_smoke' if budget<100 else ''
        saved = unit(root,digest,f'{prefix}_VB_{stop:04d}{suffix}',calculate)
        a,cov,posts,elbo,ll,streak = (saved[key] for key in ('a','cov','posts','elbo','ll','streak'))
        agg = joint(posts)
        rows.extend(saved['rows'])
        if saved['converged']:
            converged = True
            break
    return a,cov,rows,state_list(trials,b,a,q,cov,True),'CONVERGED' if converged else 'BUDGET_LIMIT'


def archived(config,item,condition):
    key = f"end_{previous.name(item,condition)}_FULL-VB_archive"
    saved = unit(SOURCE,config['parent_f'],key)
    if saved is None:
        raise FileNotFoundError(f'41F Full-VB endpoint missing: {key}')
    return saved


def output(root,digest,config,parent,item,condition,K,control,budget,heartbeat):
    began = perf_counter()
    bundle = data_bundle(root,digest,config,parent,item)
    trials = bundle['trials'][:K]
    holdout = bundle['trials'][6:]
    data,param = bundle['truth'],bundle['param']
    b,q = nuisance(bundle,condition)
    p,m,_ = data['A'].shape
    prior = previous.prior_study.prior_for(np.hstack(param['A']),config)*(K if control else 1)
    if K==1:
        saved = archived(config,item,condition)
        mean,cov,rows,posts,status = (saved[k] for k in ('a','cov','rows','post','termination'))
        posts = [posts]
    else:
        mean,cov,rows,posts,status = e_steps(root,digest,config,item,bundle,trials,condition,K if control else 1,budget,heartbeat)
    oracle,oracle_cov,mom,nk = known(trials,b,q,prior,p,m)
    estimated = joint(posts)
    n = estimated['stats']['N_eff']
    observed_count = sum(len(trial['phi']) for trial in trials)
    meta = dict(item,nuisance=condition,K=K,prior='P2' if control else 'P1',T=len(trials[0]['phi']),
                vb_transitions=n,oracle_transitions=nk,observations=observed_count,
                relative_B_error=previous.relative(b,data['Theta_true'].reshape(m,-1)),
                relative_Q_error=previous.relative(np.diag(q),data['Q']),relative_R_error=0.)
    result = dict(meta=meta,trajectory=[dict(meta,**{k:v for k,v in row.items() if k not in meta}) for row in rows],
                  recovery=[],calibration=[],geometry=[],direction=[],state=[],spectral=[],arrays={})
    off = ~np.eye(m,dtype=bool)
    active = data['mask']&off
    truth = np.hstack(data['A'])
    classes = np.tile(np.where(active,'active',np.where(off,'inactive','self')),(1,p))
    for method,a,V,gram in [('ARCHIVED-INITIAL',np.hstack(param['A']),None,None),
        ('FULL-VB',mean,cov,pools(posts,'window')['S_XX']/nk),
        ('ORACLE-STATE',oracle,oracle_cov,mom[0][:m*p,:m*p]/nk)]:
        heartbeat(method)
        values,gc = diagnostics(a,q,bundle,config,condition=='estimated')
        pred = sum(likelihood(holdout,a,p,b,q))/len(holdout[0]['phi']) if values['spectral_radius']<1. else np.nan
        final = dict(meta,method=method,**values,heldout_loglik_per_T=pred,
                     termination=status if method=='FULL-VB' else 'ANALYTIC' if V is not None else 'ARCHIVED')
        if method=='FULL-VB':
            overall,first = quality(posts,trials)
            final.update(state_NRMSE=overall,trial_1_NRMSE=first,iteration=rows[-1]['iteration'],
                delta_GC_AUPRC=values.get('GC_AUPRC',np.nan)-rows[0].get('GC_AUPRC',np.nan),
                delta_GC_NRMSE=values.get('GC_NRMSE',np.nan)-rows[0].get('GC_NRMSE',np.nan),
                delta_active_RMSE=values['active_A_RMSE']-rows[0]['active_A_RMSE'],
                delta_inactive_RMSE=values['inactive_A_RMSE']-rows[0]['inactive_A_RMSE'],
                delta_ELBO_per_T=(rows[-1]['ELBO']-rows[0]['ELBO'])/observed_count,
                delta_likelihood_per_T=(rows[-1]['observed_likelihood']-rows[0]['observed_likelihood'])/observed_count,
                best_GC_checkpoint_diagnostic=max(rows,key=lambda r:r.get('GC_AUPRC',-np.inf))['iteration'])
        result['recovery'].append(final)
        result['arrays'][method] = dict(a=a,cov=V,gram=gram,GC=gc)
        if gc is not None:
            for i,error in enumerate(np.linalg.norm((gc-bundle['true_gc'])[:,off],axis=1)):
                result['spectral'].append(dict(meta,method=method,frequency_index=i,error=error))
        if V is None:
            continue
        values,U = np.linalg.eigh(gram)
        gram_norm,_ = previous.prior_study.geom.normalized(gram,previous.greedy.TOL)
        mass = np.maximum(values,0)/values.sum()
        result['geometry'].append(dict(meta,method=method,condition=np.linalg.cond(gram),
            effective_rank=np.exp(-np.sum(mass[mass>0]*np.log(mass[mass>0]))),absolute_min_information=values[0]*nk,
            normalized_min_information=values[0],mutual_coherence=np.max(abs(gram_norm-np.diag(np.diag(gram_norm)))),
            Szz_oracle_error=previous.relative(gram,mom[0][:m*p,:m*p]/nk)))
        low = U[:,:max(1,len(values)//4)]
        for i in range(m):
            error = a[i]-truth[i]
            ids = np.flatnonzero(classes[i]=='active')
            result['direction'].append(dict(meta,method=method,target=i,weak_fraction=np.linalg.norm(low.T@error)**2/max(error@error,1e-30),
                weak_active_error=np.linalg.norm(low.T@(error*(classes[i]=='active')))**2,
                weak_inactive_error=np.linalg.norm(low.T@(error*(classes[i]=='inactive')))**2,
                active_restricted_condition=np.linalg.cond(gram[np.ix_(ids,ids)]) if len(ids) else np.nan))
        sd = np.sqrt(np.diagonal(V,axis1=1,axis2=2))
        for kind in ('active','inactive','self'):
            subset = classes==kind
            for level in (.5,.9,.95):
                half = norm.ppf((1+level)/2)*sd[subset]
                result['calibration'].append(dict(meta,method=method,edge_class=kind,nominal=level,
                    coverage=np.mean(abs((a-truth)[subset])<=half),mean_width=np.mean(2*half),
                    variance_trace=np.sum(sd[subset]**2),median_sd=np.median(sd[subset]),ideal_sd_ratio=1/np.sqrt(K)))
    for i,(post,trial) in enumerate(zip(posts,trials),start=1):
        truth_x = trial['data']['x']
        guess = previous.prior_study.geom.packed(post['window'])
        exact = previous.prior_study.geom.explicit(truth_x,trial['phi'],p)
        for j in range(m):
            result['state'].append(dict(meta,trial=i,source=j,NRMSE=np.linalg.norm(post['mean'][:,j]-truth_x[:,j])/
                np.linalg.norm(truth_x[:,j]-truth_x[:,j].mean()),mean_variance=post['var'][:,j].mean(),
                Sxz_error=previous.relative(guess[1][j,:m*p],exact[1][j,:m*p])))
    result['runtime'] = [dict(meta,wall_seconds=perf_counter()-began,termination=status,
        iterations=rows[-1]['iteration'],peak_rss=getattr(psutil.Process().memory_info(),'peak_wset',None))]
    result['manifests'] = [t['manifest'] for t in bundle['trials']]
    return result


def execute(root,digest,config,parent,task,budget,queue,token):
    A.verify_threads()
    item,condition,K,control = task
    prefix = f'{label(item)}_{condition}_K{K}_P{2 if control else 1}'
    pid = os.getpid()
    def heartbeat(progress):
        queue.put((token,pid,prefix,progress))
    heartbeat('starting')
    try:
        tag = '_smoke' if budget<100 else '_DONE'
        value = unit(root,digest,prefix+tag,lambda:output(root,digest,config,parent,item,condition,K,control,budget,heartbeat))
        return value['runtime'][0]
    finally:
        queue.put((token,pid,None,None))

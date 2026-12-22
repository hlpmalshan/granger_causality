"""Paired nuisance and Bayesian posterior comparisons on frozen 41C cases."""
from time import perf_counter

from src.stats import anchored41_study as previous
from src.stats import anchored41 as anchor, greedy41 as greedy, greedy41_study as evaluation
from src.stats import sparse41_geometry as geometry
from src.ssm import marginal41 as bayes
from src.ssm.qshrink38_covariance import diagonal_shrinkage
from src.utils.qshrink38_io import unit
import numpy as np
import psutil
from scipy.stats import norm

A = previous.previous
SOURCE = A.native('results/experiment_41c_anchored_sparse_refinement')
METHODS = [('PRUNE',0.),('FULL-REFIT',0.),('ANCHORED-REFIT',10.)]
LEVELS = (.5,.8,.95)


def rel(value,reference):
    return np.linalg.norm(value-reference)/max(np.linalg.norm(reference),1e-30)


def intervals(estimate,variance,truth,meta):
    sd = np.sqrt(np.maximum(variance,np.finfo(float).tiny))
    z = np.ravel((estimate-truth)/sd)
    for level in LEVELS:
        radius = norm.ppf((1+level)/2)
        yield dict(meta,nominal=level,coverage=np.mean(np.abs(z)<=radius),
                   width=2*radius*np.mean(sd),standardized_mean=z.mean(),
                   standardized_RMSE=np.sqrt(np.mean(z**2)),count=z.size)


def adjusted(rep,theta):
    G,H,K = rep
    W = np.column_stack([np.zeros((len(H),len(G)-theta.shape[1])),theta])
    return G,H-W@G,geometry.sym(K-W@H.T-H@W.T+W@G@W.T)


def moment_errors(rep,references,p,m,active,meta):
    blocks = {'xx':(2,np.s_[:,:]), 'xz':(1,np.s_[:,:p*m]), 'zz':(0,np.s_[:p*m,:p*m]),
              'xv':(1,np.s_[:,p*m:]), 'zv':(0,np.s_[:p*m,p*m:])}
    for key,reference in references.items():
        for name,(index,sl) in blocks.items():
            yield dict(meta,reference=key,moment=name,lag=None,edge_class='all',
                       error=rel(rep[index][sl],reference[index][sl]))
        for lag in range(p):
            sl = np.s_[:,lag*m:(lag+1)*m]
            left,right = rep[1][sl],reference[1][sl]
            sx = np.maximum(np.diag(reference[2]),1e-30)
            sz = np.maximum(np.diag(reference[0])[lag*m:(lag+1)*m],1e-30)
            scaling = np.sqrt(sx[:,None]*sz)
            for kind,mask in [('self',np.eye(m,dtype=bool)),('active',active),('inactive',~(active|np.eye(m,dtype=bool)))]:
                yield dict(meta,reference=key,moment='xz',lag=lag+1,edge_class=kind,
                    error=rel(left[mask],right[mask]),normalized_error=rel((left/scaling)[mask],(right/scaling)[mask]))


def screening(rep,a,active,budgets,meta):
    G,H,_ = rep
    p,m,_ = a.shape
    z = p*m
    groups = greedy.columns(p,m)
    fitted = np.hstack(a)
    rows = []
    fixed,new = {},{}
    off = ~np.eye(m,dtype=bool)
    for mode in ('MAG','RAW','EXOG','BOTH','GOMP-EXOG'):
        scores = np.zeros((m,m))
        ranking = []
        for i in range(m):
            sites = np.flatnonzero(off[i])
            ids = groups[sites]
            current = fitted[i,ids.ravel()]
            if mode=='MAG':
                score = np.linalg.norm(a[:,i,sites],axis=0)
            else:
                nuisance = {'RAW':[], 'EXOG':np.arange(z,len(G)), 'BOTH':np.r_[groups[i],np.arange(z,len(G))],
                            'GOMP-EXOG':np.arange(z,len(G))}[mode]
                fixed_coef = np.zeros(len(G))
                fixed_coef[groups[i]] = fitted[i,groups[i]]
                g,h = greedy.screening(G,H[i],fixed_coef,ids,nuisance)
                if mode=='GOMP-EXOG':
                    order,_ = greedy.pursuit(g,h,p,max(budgets))
                    ranking.append(sites[order])
                    continue
                score = greedy.score(g,h-g@current,np.arange(len(h)).reshape(-1,p))
            scores[i,sites] = score
            ranking.append(sites[np.argsort(-score,kind='stable')])
        ap,auc = (None,None) if mode=='GOMP-EXOG' else greedy.ranking(active[off],scores[off])
        for budget in budgets:
            selected = np.zeros((m,m),bool)
            for i,order in enumerate(ranking):
                selected[i,order[:budget]] = True
            tp = (selected&active).sum()
            prevalence = active[off].mean()
            precision = tp/max(selected.sum(),1)
            rows.append(dict(meta,selector=mode,budget=budget,score_AUPRC=ap,score_AUROC=auc,
                precision=precision,recall=tp/max(active.sum(),1),prevalence=prevalence,
                enrichment=precision/prevalence,active_score=np.mean(scores[active]) if ap is not None else None,
                inactive_score=np.mean(scores[off&~active]) if ap is not None else None,
                active_scores=scores[active] if budget==budgets[1] and ap is not None else None,
                inactive_scores=scores[off&~active] if budget==budgets[1] and ap is not None else None))
            if mode=='MAG':
                fixed[budget] = selected
            elif mode=='GOMP-EXOG':
                new[budget] = selected
    return fixed,new,rows


def case(root,digest,config,parent,item,sweep):
    started = perf_counter()
    A.verify_threads()
    initial_sweep = min(sweep,3) if item['kind']=='large' else sweep
    name,trial,checkpoint,true_gc = previous.sources(config,parent,item,initial_sweep)
    if item['kind']=='large' and sweep==20:
        checkpoint = previous.load(config,SOURCE,name+'_BASE_020','parent_c')['param']
    data,obs = trial['data'],trial['observed']
    phi = A.features(obs)
    x,A0,Q = data['x'],checkpoint['A'],checkpoint['Q']
    p,m,_ = A0.shape
    n = len(x)-p
    if not np.array_equal(Q,np.diag(np.diag(Q))) or np.min(np.diag(Q))<=0:
        raise ValueError('41D requires the archived positive diagonal Q')
    diagonal = np.eye(m,dtype=bool)
    active = data['mask']&~diagonal
    true_A = data['A']
    self_oracle = A0*(~diagonal)+true_A*diagonal
    true_theta = data['Theta_true'].reshape(m,-1)
    theta = checkpoint['Theta'].reshape(m,-1)
    budgets = config['budgets'][item['kind']]
    meta = dict(item,sweep=sweep,Mx=m,My=len(obs['C']),T=len(x),p=p,N_eff=n)
    outputs = {k:[] for k in ('recovery','moments','B','information','calibration','support','arrays','failures')}
    guard = A.resource_guard
    base = bayes.conditional(obs,checkpoint,phi,guard)
    oracle_param = dict(A=true_A,Theta=data['Theta_true'],Q=data['Q'])
    oracle = bayes.conditional(dict(obs,R=data['R']),oracle_param,phi,guard)
    truth = dict(rep=geometry.explicit(x,phi,p),mean=x,theta=true_theta,variance=None,likelihood=None)
    refs = {'ORACLE-POST':oracle['rep'],'ORACLE-X':truth['rep']}
    if sweep!=20:
        saved = previous.load(config,A.ROOT,f'{name}_S{sweep:03d}','parent_a')
        for value,key in zip(base['rep'],('gram','cross','response')):
            np.testing.assert_allclose(value,saved['estimate'][-1][key],atol=2e-9,rtol=2e-7)
        np.testing.assert_allclose(base['likelihood'],saved['recovery']['observed_loglik'],atol=2e-6)
    else:
        saved = previous.load(config,SOURCE,name+'_MAT_020','parent_c')
        np.testing.assert_allclose(base['likelihood'],saved['trajectory'][0]['observed_loglik'],atol=2e-6)
    gc_cache = {}
    checkpoint_q = np.diag(Q)

    def score_gc(a,q):
        key = (a.tobytes(),q.tobytes())
        if key not in gc_cache:
            gc_cache[key] = evaluation.gc_metrics(a,q,true_gc,active,~diagonal,config)
        return gc_cache[key]
    if sweep!=20:
        check = score_gc(A0,Q)
        for key in ('GC_AUPRC','GC_NRMSE'):
            np.testing.assert_allclose(check[key],saved['recovery'][key],atol=1e-10)

    def experiment(label,post,a_self,b_ref,component,correction='none',variant='direct'):
        start = perf_counter()
        identity = dict(meta,posterior=label,component=component,correction=correction,posterior_timing=variant,
            prior_alpha=config['alpha'] if component=='II' and label in ('EM-B-POST','BAYES-B-MEAN','BAYES-B-MARG') else None)
        nuisance = b_ref
        if 'adjusted' in post:
            rep = post['adjusted']
        else:
            rep = adjusted(post['rep'],nuisance)
        G,H,K = rep
        p_dim = p*m
        A_ref = A0*(~diagonal)+a_self*diagonal
        fixed,new,support_rows = screening(rep,A_ref,active,budgets,identity)
        outputs['support'].extend(support_rows)
        outputs['moments'].extend(moment_errors(post['rep'],refs,p,m,active,identity))
        for target in refs:
            target_theta = true_theta
            target_rep = adjusted(refs[target],target_theta)
            outputs['moments'].append(dict(identity,reference=target,moment='adjusted_xz',edge_class='all',
                error=rel(H[:,:p_dim],target_rep[1][:,:p_dim])))
        if post['variance'] is not None:
            outputs['calibration'].extend(intervals(post['mean'],post['variance'],x,dict(identity,parameter='state',coefficient_class='all')))
        outputs['B'].append(dict(identity,B_relative_error=rel(nuisance,true_theta),
            state_NRMSE=np.linalg.norm(post['mean']-x)/np.linalg.norm(x-x.mean(axis=0)),
            conditional_likelihood=post['likelihood'],state_B_cross_norm=post.get('state_b_norm',0.),
            marginalized_likelihood=post.get('marginal_likelihood')))
        middle = budgets[1]
        options = [('FIXED-MAG',middle,fixed[middle]),('REFRESHED-GOMP-EXOG',middle,new[middle]),
                   ('ORACLE-SUPPORT',None,active)]
        for support_label,budget,mask in options:
            packed_self = np.hstack(A_ref*diagonal)
            rhs = H[:,:p_dim]-packed_self@G[:p_dim,:p_dim]
            estimates,pruned,_,penalty,_ = anchor.path(G[:p_dim,:p_dim],rhs,A_ref,true_A,mask,checkpoint_q,n,METHODS)
            for method,alpha in METHODS:
                candidate = estimates[(method,alpha)]
                for self_mode in (('arm','checkpoint') if np.any(A_ref[:,diagonal]!=A0[:,diagonal]) else ('arm',)):
                    model = candidate if self_mode=='arm' else candidate*(~diagonal)+A0*diagonal
                    corrected,pre,after,factor = greedy.stable(model)
                    setting = dict(identity,support=support_label,budget=budget,
                        method=method,alpha=alpha,self_mode=self_mode,radius_before=pre,radius_after=after,
                        stability_scale=factor,status='INFEASIBLE' if corrected is None else 'CORRECTED' if factor<1 else 'OK')
                    if corrected is None:
                        outputs['failures'].append(setting)
                        continue
                    A_stack = np.hstack(corrected)
                    cov = geometry.sym(K-A_stack@H[:,:p_dim].T-H[:,:p_dim]@A_stack.T+
                                       A_stack@G[:p_dim,:p_dim]@A_stack.T)
                    loss = .5*n*np.sum(np.diag(cov)/checkpoint_q)
                    q_updates = [('A-ONLY',Q)]
                    if component=='II':
                        updated = diagonal_shrinkage(cov,n,'Q_FIX_010')['Q']
                        assert np.min(np.diag(updated))>0
                        q_updates.append(('A-PLUS-Q',updated))
                    delta = (corrected-pruned)[:,mask]
                    desired = (true_A-pruned)[:,mask]
                    denominator = np.linalg.norm(delta)*np.linalg.norm(desired)
                    metrics = evaluation.metrics(corrected,true_A,mask,active,~diagonal)
                    for q_mode,q_value in q_updates:
                        outputs['recovery'].append(dict(setting,**metrics,**score_gc(corrected,q_value),
                            Q_condition=q_mode,Q_relative_error=rel(q_value,data['Q']),B_relative_error=rel(nuisance,true_theta),
                            cross_relative_error=rel(corrected[:,~diagonal],true_A[:,~diagonal]),
                            active_sign_accuracy=np.mean(np.sign(corrected[:,active])==np.sign(true_A[:,active])),
                            expected_transition_loss=loss,update_norm=np.linalg.norm(delta),
                            update_alignment=np.sum(delta*desired)/denominator if denominator else None,
                            regularization_penalty=penalty[(method,alpha)]))
                    outputs['arrays'].append((setting,mask,corrected))
        outputs['B'][-1]['downstream_seconds'] = perf_counter()-start

    experiment('BASE-POST',base,A0,theta,'I')
    b_only = bayes.conditional(obs,dict(checkpoint,Theta=data['Theta_true']),phi,guard)
    for code,a_case,b_case in [('B',A0,true_theta),('SELF',self_oracle,theta),('NUIS',self_oracle,true_theta)]:
        experiment('BASE-POST',base,a_case,b_case,'I',code,'frozen')
        rho = greedy.var_companion_spectral_radius(a_case)
        if rho>=.995:
            outputs['failures'].append(dict(meta,correction=code,posterior_timing='refreshed',status='UNSTABLE_POSTERIOR',
                                           radius_before=rho))
            continue
        post = b_only if code=='B' else bayes.conditional(obs,dict(checkpoint,A=a_case,Theta=b_case),phi,guard)
        experiment(f'ORA-{code}-POST',post,a_case,b_case,'I',code,'refreshed')
    oracle_a = bayes.conditional(obs,dict(checkpoint,A=true_A,Theta=true_theta),phi,guard)
    experiment('ORA-A-POST',oracle_a,true_A,true_theta,'I')
    experiment('ORACLE-POST',oracle,true_A,true_theta,'I')
    experiment('ORACLE-X',truth,true_A,true_theta,'I')
    affine = bayes.affine_rts(obs['y'],phi,A0,obs['C'],Q,obs['R'],guard)
    check = bayes.evaluate(affine,phi,theta.ravel(),p,m)
    for exact,original in zip(check['rep'],base['rep']):
        np.testing.assert_allclose(exact,original,rtol=2e-7,atol=2e-9)
    experiment('BASE-POST',base,A0,theta,'II')
    experiment('ORA-B-POST',b_only,A0,true_theta,'II')
    eigenvalues = np.linalg.eigvalsh(affine['J'])
    positive = eigenvalues[eigenvalues>1e-10*eigenvalues.max()]
    for alpha in config['prior_grid']:
        center,root_b,precision,ll,mll = bayes.b_posterior(affine,alpha)
        variances = np.sum(root_b**2,axis=1)
        outputs['information'].append(dict(meta,prior_alpha=alpha,prior_precision=precision,
            rank=len(positive),condition=positive[-1]/positive[0],effective_rank=np.sum(eigenvalues/(eigenvalues+precision)),
            conditional_likelihood=ll,marginal_likelihood=mll,B_relative_error=rel(center,true_theta.ravel()),
            mean_B_variance=variances.mean(),information_trace=eigenvalues.sum(),eigenvalues=eigenvalues))
        for label,mask in [('nonzero',true_theta.ravel()!=0),('zero',true_theta.ravel()==0)]:
            if mask.any():
                outputs['calibration'].extend(intervals(center[mask],variances[mask],true_theta.ravel()[mask],
                    dict(meta,parameter='B',posterior='BAYES-B-MARG',prior_alpha=alpha,coefficient_class=label)))
        if alpha!=config['alpha']:
            continue
        em,iterations,score = bayes.conditional_em(affine,phi,A0,Q,theta.ravel(),precision)
        for label,b,cov in [('EM-B-POST',em,None),('BAYES-B-MEAN',center,None),('BAYES-B-MARG',center,root_b)]:
            post = bayes.evaluate(affine,phi,b,p,m,cov)
            if label=='BAYES-B-MARG':
                post['marginal_likelihood'] = mll
            experiment(label,post,A0,post['theta'],'II')
        outputs['information'][-1].update(EM_iterations=iterations,EM_score=score,EM_converged=score<1e-7,
            EM_relative_gap=rel(em,center),EM_penalized_objective_gap=.5*((em-center)@(affine['J']+precision*np.eye(len(em)))@(em-center)))
    resource = psutil.Process().memory_info()
    outputs['cost'] = [dict(meta,wall_seconds=perf_counter()-started,peak_rss=getattr(resource,'peak_wset',resource.rss))]
    return outputs


def execute(root,digest,config,parent,item,sweep):
    name = f'{A.key(item)}_S{sweep:03d}'
    return unit(root,digest,name,lambda:case(root,digest,config,parent,item,sweep))['cost'][0]['wall_seconds']

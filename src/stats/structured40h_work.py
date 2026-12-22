"""Resumable screening, refinements, and counterfactuals for 40H."""
import time
from unittest.mock import patch
import numpy as np
from scipy.stats import rankdata
from src.stats.structured40h_data import (FIXED,NEW,FREEZE,GRID,ACTIONS,BASE,RESTRICTED,
    archived,key,trials,unit)
from src.ssm.structured40h_update import update,masks,rates,METRICS
from src.stats.anchor40f_workflow import initial,start_state,commit,refit,score_anchor
from src.stats import step40g_fit as scalar
from src.stats.step40g_workflow import best,c_baseline
from src.stats.reduced40g_work import one_se
from src.stats.trajectory40_fit import spectra
from src.stats.trajectory40_workflow import evaluate
from src.ssm.pm40_moments import smooth
from src.ssm.ov40_innovations import features
from src.ssm import trajectory40_diagnostics as dx
from src.ssm.fwl40_moments import profile


def obs(root,cfg,digest,item,guard):
    tr,va=[trials(root,cfg,digest,item,role,guard) for role in ('train','validation')]
    return tr[0]['observed'],[r['observed'] for r in va]


def read(root,cfg,digest,item,arm,r):
    name=f'STATE_{key(item)}_{arm}_{r:03d}'
    st=archived(cfg,name) if item['scope']=='DEV' and arm in FIXED+('LINESEARCH',) else unit(root,digest,name)
    if st is None: raise ValueError(f'Missing trajectory state {name}')
    return st


def trajectory(root,cfg,digest,item,arm,limit,train,val,guard,progress):
    prefix=f'{key(item)}_{arm}'
    tf=features(train);vf=[features(v) for v in val]
    init=initial(root,digest,item)
    state=start_state(root/'checkpoints'/(prefix+'.pkl'),digest,dict(item,arm=arm,limit=limit),init,train,guard)
    path=root/'checkpoints'/(prefix+'.pkl')
    if not hasattr(state,'calls'):
        state.calls=1;state.D=np.zeros(3);state.step={};state.cov=None;state.delta=None
        if arm in FREEZE:
            prior=read(root,cfg,digest,item,BASE,0)['param']['A']
            for r in range(1,11):
                old=read(root,cfg,digest,item,BASE,r);a=old['param']['A'];mask=masks(a);d=a-prior
                state.D+=np.array([dx.norm(d),dx.norm(d[mask]),dx.norm(d[~mask])]);prior=a
            state.sweep=10;state.param=old['param'];state.post=smooth(train,state.param,guard)
            # 40G stores this at the top level. New 40H scalar states store
            # the same observable under the feature dictionary.
            state.cov=(old['posterior_covariance_trace'] if 'posterior_covariance_trace' in old
                       else old['observable']['posterior_covariance_trace'])
            state.calls=old['calls']+1;state.delta=d
            state.fit_wall_seconds_=old['wall']
    while True:
        r=state.sweep
        def capture():
            p=state.param;post=state.post
            scored=[];fn=dx.validation
            def collect(*args,**kwargs):
                value=fn(*args,**kwargs);scored.append(value)
                return value
            with patch.object(dx,'validation',collect):
                row=scalar.state_features(p,post,train,val,tf,vf,cfg,guard)
            self_mask=masks(p['A'])
            g=profile(post['moments'])['gram']; m=len(p['Q'])
            ds,dc=state.D[1:]
            row.update(cumulative_self=float(ds),cumulative_cross=float(dc),
                self_to_cross_displacement=float(ds/(dc+dx.EPS)),
                self_norm_RMS=dx.norm(p['A'][self_mask])/np.sqrt(self_mask.sum()),
                cross_norm_RMS=dx.norm(p['A'][~self_mask])/np.sqrt((~self_mask).sum()),
                self_displacement_RMS=float(ds/np.sqrt(self_mask.sum())),
                cross_displacement_RMS=float(dc/np.sqrt((~self_mask).sum())),
                distance_from_initial=dx.relative(p['A'],init['A']),
                residual_self_curvature=float(np.trace(g)/(len(g)*post['moments']['N_eff'])),
                residual_cross_curvature=float(np.trace(g)/(len(g)*post['moments']['N_eff'])))
            for role,scores in [('train',scored[:1]),('validation',scored[1:])]:
                for h in dx.HORIZONS:
                    row[f'{role}_prediction_NLL_h{h}']=float(np.mean([x['prediction'][h]['prediction_NLL'] for x in scores]))
            trace=state.cov[0] if isinstance(state.cov,tuple) else state.cov
            row.update(posterior_covariance_trace=trace,
                       posterior_uncertainty_to_state_energy=trace/(dx.norm(post['state_mean'])**2+dx.EPS) if trace is not None else None)
            if isinstance(state.cov,tuple):
                row.update(posterior_variance_mean=state.cov[1],posterior_variance_max=state.cov[2])
            return dict(param=p,state_mean=post['state_mean'],observable=row,displacement=state.D[0],
                        self_D=ds,cross_D=dc,calls=state.calls,wall=state.fit_wall_seconds_,step=state.step)
        unit(root,digest,f'STATE_{prefix}_{r:03d}',capture)
        if r>=limit: return True
        guard();t,cpu=time.perf_counter(),time.process_time()
        old=state.param
        new,post,calls,step,cov=update(train,old,state.post,rates(arm,r+1),cfg,guard,METRICS.get(arm))
        d=new['A']-old['A']
        den=dx.norm(d)*dx.norm(state.delta) if state.delta is not None else 0.
        step['successive_alignment']=float(np.sum(d*state.delta)/den) if den else None
        step.update(Theta_change=dx.relative(new['Theta'],old['Theta']),Q_change=dx.relative(new['Q'],old['Q']),
                    likelihood_change=post['observed_loglik']-state.post['observed_loglik'])
        for threshold in cfg['diagnostic_support']:
            step[f'support_turnover_{threshold}']=int(np.sum((dx.edge_scores(old['A'])>threshold)!=(dx.edge_scores(new['A'])>threshold)))
        state.delta=d;state.D+=np.array([step['accepted_A_norm'],step['self_norm'],step['cross_norm']])
        state.param,state.post,state.calls,state.step,state.sweep=new,post,state.calls+calls,step,r+1
        if cov is not None: state.cov=cov
        commit(state,t,cpu,path,digest);progress(f'{prefix} sweep {r+1}/{limit}')


def auroc(labels,scores):
    n=int(labels.sum());m=len(labels)-n
    return float((rankdata(scores)[labels].sum()-n*(n+1)/2)/(n*m)) if n and m else None


def recovery(cfg,p,mean,truth,true_gc,spectral):
    m=masks(p['A']);off=~m[0];active=truth['mask'][off];scores=dx.edge_scores(p['A'])
    if spectral:
        g=spectra(p,cfg)
        out=evaluate(p,mean,g,truth,true_gc)
        out['GC_AUROC']=auroc(active,np.trapezoid(g[:,off],axis=0))
    else:
        err=p['A']-truth['A'];order=active[np.argsort(-scores,kind='stable')]
        x=truth['x']
        out=dict(A_AUPRC=float(np.sum(np.cumsum(order)*order/np.arange(1,len(order)+1))/max(1,order.sum())),
            RelErr_A=dx.relative(p['A'],truth['A'],dx.EPS),active_A_RMSE=float(np.sqrt(np.mean(err[:,off][:,active]**2))),
            inactive_A_RMSE=float(np.sqrt(np.mean(err[:,off][:,~active]**2))),
            state_NMSE=dx.norm(mean-x)**2/max(dx.norm(x-x.mean(axis=0))**2,dx.EPS),
            Theta_relative_error=dx.relative(p['Theta'],truth['Theta_true'],dx.EPS),
            Q_relative_error=dx.relative(p['Q'],truth['Q'],dx.EPS),GC_AUPRC=None,GC_NRMSE=None,GC_AUROC=None)
    out.update(A_AUROC=auroc(active,scores),RelErr_cross_A=dx.relative(p['A'][~m],truth['A'][~m],dx.EPS),
               self_AR_RMSE=float(np.sqrt(np.mean((p['A'][m]-truth['A'][m])**2))))
    edges=dx.edge_scores(truth['A']);source=np.flatnonzero(active)
    for label,idx in zip(('weak','medium','strong'),np.array_split(source[np.argsort(edges[source],kind='stable')],3)):
        out[label+'_edge_RMSE']=float(np.sqrt(np.mean((p['A'][:,off][:,idx]-truth['A'][:,off][:,idx])**2))) if len(idx) else None
    for t in cfg['diagnostic_support']:
        out[f'false_support_{t}']=int(((scores>t)&~active).sum())
        out[f'missed_support_{t}']=int(((scores<=t)&active).sum())
    return out


def screen(root,cfg,digest,item,guard,progress,arms=None):
    train,val=obs(root,cfg,digest,item,guard)
    confirm=item['scope']=='CONF'
    if arms is None:
        arms=tuple(unit(root,digest,'DESIGN_FREEZE')['anchors']) if confirm else NEW
    paths=FIXED+tuple(arms)
    for arm in paths:
        limit=50 if arm in FIXED else 15 if arm in METRICS else 30
        if arm not in FIXED or confirm:
            unit(root,digest,f'FIT_{key(item)}_{arm}',lambda:trajectory(root,cfg,digest,item,arm,limit,train,val,guard,progress))
    return dict(paths=paths)


def trajectory_rows(root,cfg,digest,item,paths,guard):
    truth=trials(root,cfg,digest,item,'train',guard)[0]['data'];tg=spectra(truth,cfg)
    rows=[];obs_rows=[];steps=[];states={}
    for arm in paths:
        previous=None;ds=dc=0.
        limit=50 if arm in FIXED else 15 if arm in METRICS else 30
        for r in range(limit+1):
            guard()
            source=BASE if arm in FREEZE and r<10 else arm
            st=read(root,cfg,digest,item,source,r)
            a=st['param']['A'];m=masks(a)
            if previous is not None:
                ds+=dx.norm((a-previous)[m]);dc+=dx.norm((a-previous)[~m])
            previous=a
            ident=dict(item,arm=arm,sweep=r)
            available=r in cfg['spectral_steps']
            metrics=recovery(cfg,st['param'],st['state_mean'],truth,tg,available)
            rows.append(dict(ident,**metrics,displacement=st['displacement'],self_D=ds,cross_D=dc,
                             E_calls=st['calls'],wall_seconds=st['wall'],spectral_available=available))
            obs_rows.append(dict(ident,feature_time='post_update_before_next_action',**st['observable'],
                                 **{'previous_'+k:v for k,v in st['step'].items()}))
            if st['step']: steps.append(dict(ident,**st['step']))
            if available: states[arm,r]=(rows[-1],st)
    pairs=[]
    for (arm,r),(a,left) in states.items():
        if arm in FIXED or r==0: continue
        for scalar_arm in FIXED:
            opts=[(s,b,right) for (p,s),(b,right) in states.items() if p==scalar_arm]
            for metric in ('sweep','E_calls','wall_seconds','displacement','self_D','cross_D','joint'):
                cols=('self_D','cross_D') if metric=='joint' else (metric,)
                wanted=np.array([a[k] for k in cols]);levels=np.array([[o[1][k] for k in cols] for o in opts])
                inside=bool(np.all(wanted>=levels.min(axis=0)) and np.all(wanted<=levels.max(axis=0)))
                gaps=np.linalg.norm((levels-wanted)/np.maximum(abs(wanted),1e-12),axis=1)
                j=int(np.argmin(gaps));s,b,right=opts[j]
                covered=inside and gaps[j]<=cfg['matching_relative_tolerance']
                row=dict(item,arm=arm,sweep=r,scalar_arm=scalar_arm,scalar_sweep=s,match=metric,
                         matched=covered,relative_budget_gap=float(gaps[j]))
                if covered:
                    pa,pb=left['param'],right['param']
                    row.update(A_distance=dx.relative(pa['A'],pb['A']),edge_rank=dx.rank(dx.edge_scores(pa['A']),dx.edge_scores(pb['A'])),
                        GC_distance=dx.relative(spectra(pa,cfg),spectra(pb,cfg),dx.EPS),
                        GC_AUPRC_difference=a['GC_AUPRC']-b['GC_AUPRC'])
                pairs.append(row)
    return dict(trajectory=rows,features=obs_rows,steps=steps,matching=pairs)


def candidates(root,cfg,digest,item,guard,progress):
    train,val=obs(root,cfg,digest,item,guard);phi=[features(o) for o in val]
    freeze=unit(root,digest,'DESIGN_FREEZE');anchors=freeze['anchors']
    wanted=dict(anchors,**RESTRICTED)
    pool={};nuisance=[]
    for arm,steps in wanted.items():
        for r in steps:
            tag=f'{arm}_{r:03d}';name=f'R_{key(item)}_{tag}'
            st=read(root,cfg,digest,item,arm,r)
            def refine():
                if item['scope']=='DEV' and arm in FIXED:
                    old=archived(cfg,f'NUISANCE_{key(item)}_{tag}')
                    if old and np.array_equal(st['param']['A'],old['param']['A']):
                        return dict(old,lineage='40G')
                return dict(refit(root,cfg,digest,name,dict(param=st['param'],anchor=r),train,val,phi,guard,progress),lineage='40H')
            out=unit(root,digest,name,refine)
            np.testing.assert_array_equal(out['param']['A'],st['param']['A'])
            ll,blocks=scalar.validation_likelihood(out['param'],val,cfg,guard,blocks=True)
            np.testing.assert_allclose(np.mean(ll),out['score']['likelihood_mean'],atol=1e-12,rtol=1e-12)
            pool[tag]=dict(arm=arm,anchor=r,param=out['param'],trial_post=ll,blocks_post=blocks,
                displacement=st['displacement'],calls=st['calls'],total_calls=st['calls']+out['refit_sweeps']+1,
                wall=st['wall'],refit_wall=out['runtime'],lineage=out['lineage'])
            nuisance.append(dict(item,arm=arm,anchor=r,selected_nuisance_sweep=out['score']['sweep'],
                            final_nuisance_sweep=out['refit_sweeps'],converged=out['converged'],A_unchanged=True,lineage=out['lineage']))
    if sum(v['lineage']=='40H' for v in pool.values())>(8 if item['scope']=='DEV' else 18):
        raise ValueError('40H new-refit budget exceeded')
    return dict(pool=pool,nuisance=nuisance)


def family(arm):
    return 'FIXED_SCALAR' if arm in FIXED else 'DYNAMIC_SCALAR' if arm.startswith('SCALAR-') else (
        'FREEZE' if arm.startswith('FREEZE') else 'STRUCTURED')


def select(pool):
    families={family(v['arm']) for v in pool.values()}
    options={'FWL-10':'0.25_010'}
    for f in sorted(families|{'ALL','STRUCTURED_UNION'}):
        group={k:v for k,v in pool.items() if f=='ALL' or family(v['arm'])==f or
               f=='STRUCTURED_UNION' and family(v['arm']) in ('STRUCTURED','FREEZE')}
        if group:
            options[f+'_VAL']=best(group)
            options[f+'_1SE']=one_se(group,across=True)
            options[f+'_EARLY']=min(group,key=lambda k:(group[k]['displacement'],group[k]['total_calls'],group[k]['anchor'],k))
    return options


def score_case(root,cfg,digest,item,guard,progress):
    generated=unit(root,digest,'CAND_'+key(item))
    pool=generated['pool']
    choices=unit(root,digest,item['scope']+'_SCORE_FREEZE')['choices'][key(item)]
    if choices!=select(pool): raise ValueError('Frozen selection changed')
    train=trials(root,cfg,digest,item,'train',guard)[0]
    val,test=[trials(root,cfg,digest,item,r,guard) for r in ('validation','test')]
    truth=train['data'];tg=spectra(truth,cfg)
    anchors=[];new={};pre={}
    for tag,v in pool.items():
        st=read(root,cfg,digest,item,v['arm'],v['anchor'])
        m=st['param'];p=v['param']
        pre[tag]=m
        rows=[]
        for phase,param in [('PRE',m),('POST',p)]:
            name=f'AS_{key(item)}_{tag}_{phase}'
            def evaluate_anchor():
                mean=st['state_mean'] if phase=='PRE' else smooth(train['observed'],param,guard)['state_mean']
                val_values,_=scalar.validation_likelihood(param,[z['observed'] for z in val],cfg,guard)
                exact=v['trial_post'] if phase=='POST' else val_values
                np.testing.assert_allclose(exact,val_values,atol=1e-12,rtol=1e-12)
                return dict(recovery(cfg,param,mean,truth,tg,True),
                    validation_likelihood=float(np.mean(exact)),eligible=True,**dict(
                    anchor=v['anchor'],arm=v['arm'],phase=phase,tag=tag,candidate_family=family(v['arm'])))
            progress(f'{key(item)} {tag} {phase}')
            rows.append(dict(item,**unit(root,digest,name,evaluate_anchor)))
        anchors.extend(rows);new[tag]=rows[1]
    methods=[];oracles=[]
    metrics={'A_AUPRC':1,'GC_AUPRC':1,'RelErr_A':-1,'active_A_RMSE':-1,'GC_NRMSE':-1}
    for f in sorted({r['candidate_family'] for r in new.values()}|{'ALL','STRUCTURED_UNION'}):
        group={k:v for k,v in new.items() if f=='ALL' or v['candidate_family']==f or
               f=='STRUCTURED_UNION' and v['candidate_family'] in ('STRUCTURED','FREEZE')}
        if group:
            for m,sign in metrics.items():
                w=max(group,key=lambda k:(sign*group[k][m],-group[k]['anchor'],k))
                oracles.append(dict(item,family=f,metric=m,value=group[w][m],winner=w,restricted_refit_grid=True))
    def held(tag,param):
        return unit(root,digest,f'HO_{key(item)}_{tag}',lambda:score_anchor(cfg,dict(param=param),train,val,test,guard))
    for method,tag in choices.items():
        v=pool[tag]
        methods.append(dict(item,method=method,tag=tag,arm=v['arm'],anchor=v['anchor'],E_calls=v['total_calls'],
                            runtime_seconds=v['wall']+v['refit_wall'],**held(tag,v['param'])))
    tag=choices['ALL_VAL']
    methods.append(dict(item,method='ALL_VAL_PRE',**held(tag+'_PRE',pre[tag])))
    if item['scope']=='DEV':
        base=archived(cfg,'GENERATE_'+key(item))['c_param']
    else:
        base=c_baseline(root,cfg,digest,item,[train['observed']],[v['observed'] for v in val],guard,progress)
    methods.append(dict(item,method='C-VAL',**held('CVAL',base)))
    historical=[]
    if item['scope']=='DEV':
        old=archived(cfg,'EVAL_'+key(item))
        all_scalar=[v for v in old['anchors'] if v['phase']=='POST' and v['path'] in FIXED]
        for label,sub in [('HISTORICAL_40G_FIXED',all_scalar),('HISTORICAL_40G_BASE',[v for v in all_scalar if v['path']==BASE])]:
            for m,sign in metrics.items():
                if sub:
                    win=max(sub,key=lambda v:sign*v[m])
                    historical.append(dict(item,family=label,metric=m,value=win[m],winner=win['tag'],eligible_count=len(sub)))
    return dict(anchors=anchors,methods=methods,oracles=oracles,nuisance=generated['nuisance'],historical=historical)


def branches(root,cfg,digest,item,guard,progress):
    train,_=obs(root,cfg,digest,item,guard)
    truth=trials(root,cfg,digest,item,'train',guard)[0]['data'];tg=spectra(truth,cfg)
    parents=[];rows=[];regrets=[];pareto=[]
    sign={'GC_AUPRC':1,'A_AUPRC':1,'RelErr_A':-1,'active_A_RMSE':-1,'inactive_A_RMSE':-1,'GC_NRMSE':-1}
    for r in (5,10,15):
        parent=read(root,cfg,digest,item,BASE,r)
        p=parent['param'];initial_post=smooth(train,p,guard)
        ids=dict(item,parent=r)
        unit(root,digest,f'PARENT_{key(item)}_{r:03d}',lambda:dict(param=p,posterior=initial_post,
             history=[read(root,cfg,digest,item,BASE,k)['step'] for k in range(1,r+1)],
             solver_state='Deterministic row solves warm start at current A; no optimizer momentum between sweeps'))
        parents.append(dict(ids,**parent['observable']))
        base=recovery(cfg,p,initial_post['state_mean'],truth,tg,True)
        for action in (*ACTIONS,'STOP'):
            def branch():
                model,post=p,initial_post
                result=[];diagnostics=[];cost=0;t=time.perf_counter()
                for h in range(1,6):
                    if action!='STOP':
                        model,post,count,d,_=update(train,model,post,ACTIONS[action],cfg,guard)
                        diagnostics.append(d);cost+=count
                    if h in (1,3,5):
                        m=recovery(cfg,model,post['state_mean'],truth,tg,True)
                        result.append(dict(ids,action=action,horizon=h,accepted=all(d['accepted'] for d in diagnostics),
                          E_calls=cost,wall_seconds=time.perf_counter()-t,stability_failures=sum(not d['accepted'] for d in diagnostics),
                          likelihood_gain=post['observed_loglik']-initial_post['observed_loglik'],
                          accepted_self=[d['accepted_self'] for d in diagnostics],accepted_cross=[d['accepted_cross'] for d in diagnostics],
                          **m,**{'gain_'+k:s*(m[k]-base[k]) for k,s in sign.items()}))
                        unit(root,digest,f'BRANCH_STATE_{key(item)}_{r}_{action}_{h}',lambda:dict(param=model,post=post))
                return result
            progress(f'{key(item)} parent {r} {action}')
            rows.extend(unit(root,digest,f'BRANCH_{key(item)}_{r}_{action}',branch))
        for h in (1,3,5):
            group=[x for x in rows if x['parent']==r and x['horizon']==h and x['accepted']]
            ref=next((x for x in group if x['action']=='BASE'),None)
            for x in group:
                scores=np.array([s*x[k] for k,s in sign.items()])
                dominated=any(np.all(y>=scores) and np.any(y>scores) for y in
                              (np.array([s*z[k] for k,s in sign.items()]) for z in group))
                pareto.append(dict(ids,horizon=h,action=x['action'],nondominated=not dominated))
                for k,s in sign.items():
                    v=max(s*z[k] for z in group)
                    regrets.append(dict(ids,horizon=h,action=x['action'],metric=k,regret=v-s*x[k],
                         advantage_vs_base=s*(x[k]-ref[k]) if ref else None))
    return dict(parents=parents,targets=rows,regrets=regrets,pareto=pareto)

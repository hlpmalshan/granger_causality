"""Reduced 40G workload using the frozen original trajectory and refit routines."""
import hashlib
from functools import partial
from itertools import combinations
from unittest.mock import patch
import numpy as np
from src.stats import step40g_fit as fit,step40g_workflow as work
from src.stats.reduced40g_data import SOURCE,PROPOSED,old_unit,reusable,migrate_model,datasets,unit,original
from src.stats.anchor40f_workflow import refit,score_anchor,initial
from src.stats.trajectory40_workflow import evaluate
from src.stats.trajectory40_fit import spectra
from src.ssm.pm40_moments import smooth
from src.ssm.ov40_innovations import features
from src.ssm import trajectory40_diagnostics as dx
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius

BASE=original.BASE
GRID=original.GRID
PATHS=original.TRAJECTORIES
key=original.key
POST=work.ORACLES
PRE={'A_AUPRC':1,'RelErr_A':-1,'active_A_RMSE':-1,'inactive_A_RMSE':-1,'self_AR_RMSE':-1}


def eligible(pool,grid):
    return {tag:v for tag,v in pool.items() if v['anchor'] in grid[v['path']]}


def one_se(pool,across=False):
    winner=work.best(pool)
    choices=[]
    for tag,v in pool.items():
        difference=np.asarray(pool[winner]['blocks_post'])-np.asarray(v['blocks_post'])
        if difference.ndim!=2 or difference.shape[0]<2 or difference.shape[1]<2 or not np.isfinite(difference).all():
            raise ValueError('Paired SE requires multiple finite paired trials and blocks')
        n,b=difference.shape
        se=np.sqrt(difference.mean(axis=1).var(ddof=1)/n+difference.var(axis=1,ddof=1).sum()/(n*n*b))
        if difference.mean()<=se+1e-14:
            choices.append(tag)
    def order(tag):
        v=pool[tag]
        cost=v.get('total_calls',v['calls'])
        return (v['displacement'],cost,v['anchor'],tag) if across else (v['anchor'],cost,v['displacement'],tag)
    return min(choices,key=order)


def selectors(pool):
    fixed={k:v for k,v in pool.items() if v['path']!='LINESEARCH'}
    b={k:v for k,v in fixed.items() if v['path']==BASE}
    a={k:v for k,v in pool.items() if v['path']=='LINESEARCH'}
    return {'FWL-10-REFIT':f'{BASE}_010','FWL-REFIT-VAL':work.best(b),'FWL-ONE-SE':one_se(b),
            'FWL-ETA-VAL':work.best(fixed),'FWL-ETA-ONE-SE':one_se(fixed,True),
            'FWL-LINESEARCH-VAL':work.best(a),'FWL-LINESEARCH-ONE-SE':one_se(a),
            'FWL-EXPANDED-VAL':work.best(pool),'FWL-EXPANDED-ONE-SE':one_se(pool,True),
            'FWL-BASE-PRE-VAL':work.best(b,'trial_pre')}


def state(root,cfg,digest,item,path,r):
    return reusable(root,cfg,digest,f'STATE_{key(item)}_{path}_{r:03d}')


def check_recurrent(saved,item,path):
    if saved.identity!=dict(item,trajectory=path,limit=50):
        raise ValueError('Original recurrent checkpoint identity mismatch')


def check_refit(saved,name,base):
    if saved.identity!=dict(name=name,anchor=base['anchor']):
        raise ValueError('Original nuisance checkpoint identity mismatch')
    np.testing.assert_array_equal(saved.param['A'],base['param']['A'])


def generation(root,cfg,digest,item,guard,progress):
    ident=key(item)
    train,val=[[v['observed'] for v in datasets(root,cfg,digest,item,r,guard)] for r in ('train','validation')]
    phi=[features(v) for v in val]
    reuse=lambda name,calculate=None:reusable(root,cfg,digest,name,calculate)
    old=old_unit(cfg,'GENERATE_'+ident)
    archive=original.archived(cfg,'SELECT_'+ident) if item['scope']=='DEV' else None
    if old is not None:
        c=old['c_param']
    elif archive is not None:
        c=archive['base'][f'C-{archive["C_VAL"]}']['param']
    else:
        with patch.object(work,'unit',lambda _root,_digest,name,calculate=None:reuse(name,calculate)):
            c=work.c_baseline(root,cfg,digest,item,train,val,guard,progress)
    pool={}
    for path in PATHS:
        prefix=f'{ident}_{path}'
        run=f'FIT_{prefix}'
        if reuse(run) is None:
            migrate_model(root,cfg,digest,prefix,partial(check_recurrent,item=item,path=path))
            with patch.object(fit,'unit',lambda _root,_digest,name,calculate=None:
                              unit(root,digest,name,calculate) if name=='STARTS' else reuse(name,calculate)):
                unit(root,digest,run,lambda:fit.trajectory(root,cfg,digest,item,path,train[0],val,guard,progress))
        for r in cfg['reduced_grid'][path]:
            tag=f'{path}_{r:03d}';st=state(root,cfg,digest,item,path,r)
            base=dict(param=st['param'],anchor=r)
            def nuisance():
                if archive and path==BASE:
                    restored=archive['base'][f'FWL-{r}']['param']
                    if all(np.array_equal(restored[k],base['param'][k]) for k in restored):
                        return dict(archive['refit'][f'FWL-{r}'],source='VERIFIED_40F')
                name=f'REFIT_{ident}_{tag}'
                migrate_model(root,cfg,digest,name,partial(check_refit,name=name,base=base))
                return dict(refit(root,cfg,digest,name,base,train[0],val,phi,guard,progress),source='40G_REDUCED')
            result=reuse(f'NUISANCE_{ident}_{tag}',nuisance)
            np.testing.assert_array_equal(result['param']['A'],base['param']['A'])
            if not all(np.isfinite(v).all() for v in result['param'].values()) or var_companion_spectral_radius(result['param']['A'])>=.995:
                raise ValueError('Nonfinite or unstable refit')
            def score():
                pre,_=fit.validation_likelihood(base['param'],val,cfg,guard)
                post,blocks=fit.validation_likelihood(result['param'],val,cfg,guard,blocks=True)
                np.testing.assert_allclose(np.mean(post),result['score']['likelihood_mean'],rtol=1e-12,atol=1e-12)
                return dict(path=path,anchor=r,trial_pre=pre,trial_post=post,blocks_post=blocks,
                            displacement=st['displacement'],calls=st['calls'],wall=st['wall'],refit_wall=result['runtime'])
            v=reuse(f'SCORES_{ident}_{tag}',score)
            pool[tag]=dict(v,total_calls=v['calls']+result['refit_sweeps']+1)
    return dict(pool=pool,c_param=c)


def gc_row(cfg,param,latent,truth,true_gc):
    gc=spectra(param,cfg); result=evaluate(param,latent,gc,truth,true_gc)
    err=param['A']-truth['A']
    result['self_AR_RMSE']=float(np.sqrt(np.mean(np.diagonal(err,axis1=1,axis2=2)**2)))
    return result,gc


def audit_case(root,cfg,digest,item,guard,progress):
    ident=key(item);gen=old_unit(cfg,'GENERATE_'+ident)
    train=datasets(root,cfg,digest,item,'train',guard)[0]['data'];tg=spectra(train,cfg)
    metrics=[]
    for tag,v in gen['pool'].items():
        guard()
        initial_state=old_unit(cfg,f'STATE_{ident}_{v["path"]}_{v["anchor"]:03d}')
        ref=old_unit(cfg,f'NUISANCE_{ident}_{tag}')
        # Only the GC quantities are used in this audit. They depend on A and Q.
        result,_=gc_row(cfg,ref['param'],initial_state['state_mean'],train,tg)
        metrics.append(dict(item,tag=tag,path=v['path'],anchor=v['anchor'],GC_AUPRC=result['GC_AUPRC'],
                            GC_NRMSE=result['GC_NRMSE'],validation_likelihood=float(np.mean(v['trial_post']))))
    return metrics


def evaluation(root,cfg,digest,item,guard,progress):
    ident=key(item);gen=unit(root,digest,'GENERATE_'+ident)
    frozen=unit(root,digest,item['scope']+'_FREEZE')
    if not frozen or ident not in frozen['choices']:
        raise ValueError('Held-out evaluation requires stage-wide observable freeze')
    actions=frozen['choices'][ident]
    if actions!=selectors(gen['pool']):
        raise ValueError('Frozen selector replay changed')
    train=datasets(root,cfg,digest,item,'train',guard)[0]
    val=datasets(root,cfg,digest,item,'validation',guard)
    truth=train['data']; true_gc=spectra(truth,cfg)
    obs=[];targets=[];steps=[];details={};pre_models={};post_models={};refine=[];post_features=[]
    trajectory={}
    for path in PATHS:
        previous=None
        for r in range(51):
            guard()
            st=state(root,cfg,digest,item,path,r)
            meta=dict(item,path=path,sweep=r)
            obs.append(dict(meta,feature_time='post_update_before_next_action',**st['observable'],
                posterior_covariance_trace=st['posterior_covariance_trace'],
                cumulative_A=st['displacement'],E_calls=st['calls'],wall_seconds=st['wall'],
                **{'previous_'+k:v for k,v in st['step'].items()}))
            if r:
                steps.append(dict(meta,from_sweep=r-1,to_sweep=r,**st['step']))
            row,gc=gc_row(cfg,st['param'],st['state_mean'],truth,true_gc)
            if previous is not None:
                targets[-1]['next_GC_AUPRC_gain']=row['GC_AUPRC']-previous
            previous=row['GC_AUPRC']
            targets.append(dict(meta,**row))
            if r==0 or r in GRID:
                tag=f'{path}_{r:03d}';e=tag in gen['pool']
                details[tag,'PRE']=dict(dict(st['observable'],**row),**item,tag=tag,path=path,anchor=r,phase='PRE',
                    validation_likelihood=st['observable']['validation_likelihood_per_time'],
                    eligible=e,post_refit_available=e,cumulative_A=st['displacement'],E_calls=st['calls'],
                    runtime_seconds=st['wall'])
                pre_models[tag]=st['param']
                trajectory[path,r]=(st,gc,row)
                if e:
                    details[tag,'PRE']['validation_likelihood']=float(np.mean(gen['pool'][tag]['trial_pre']))
    for tag,v in gen['pool'].items():
        progress(f'{ident} scoring eligible anchor {tag}')
        ref=reusable(root,cfg,digest,f'NUISANCE_{ident}_{tag}')
        p=ref['param'];post_models[tag]=p
        def measure():
            post=smooth(train['observed'],p,guard)
            row,_=gc_row(cfg,p,post['state_mean'],truth,true_gc)
            from src.ssm.fwl40_moments import geometry,profile
            stats=post['moments'];row.update(geometry(stats,profile(stats)))
            return dict(row,train_likelihood=post['observed_loglik']/len(train['observed']['y']))
        row=unit(root,digest,f'POST_METRICS_{ident}_{tag}',measure)
        details[tag,'POST']=dict(item,tag=tag,path=v['path'],anchor=v['anchor'],phase='POST',eligible=True,
            post_refit_available=True,**row,cumulative_A=v['displacement'],E_calls=v['total_calls'],
            runtime_seconds=v['wall']+v['refit_wall'],validation_likelihood=float(np.mean(v['trial_post'])),
            validation_likelihood_trials=v['trial_post'],validation_whiteness=ref['score']['whiteness_mean'],
            converged=ref['converged'],A_unchanged=True)
        post_features.append(dict(item,path=v['path'],sweep=v['anchor'],feature_time='post_refinement',
            validation_likelihood=details[tag,'POST']['validation_likelihood'],
            validation_whiteness=ref['score']['whiteness_mean']))
        refine.extend(dict(item,tag=tag,selected=s['sweep']==ref['score']['sweep'],source=ref['source'],
                           final_sweep=ref['refit_sweeps'],converged=ref['converged'],**s) for s in ref['scores'])
    oracles=[]
    for phase,metrics,family_name in [('PRE',PRE,'COMPLETE_RECURRENT'),('POST',POST,'REDUCED_REFITTED')]:
        for path in (*PATHS,'FIXED_GRID','EXPANDED'):
            candidates=[v for (_,p),v in details.items() if p==phase and v['anchor']>0 and
                        (path=='EXPANDED' or v['path']==path or path=='FIXED_GRID' and v['path']!='LINESEARCH')]
            for metric,sign in metrics.items():
                win=max(candidates,key=lambda x:(sign*x[metric],-x['anchor'],x['path']))
                oracles.append(dict(item,phase=phase,candidate_family=family_name,family=path,metric=metric,
                                     winner=win['tag'],value=win[metric]))
    from src.ssm.hybrid_gp_refit import array_hash
    test=datasets(root,cfg,digest,item,'test',guard)
    identity=''.join(s['manifest'][k] for s in [train]+val+test for k in ('y_SHA256','u_SHA256','x_SHA256','A_SHA256','C_SHA256','R_SHA256','Q_SHA256'))
    def heldout(param):
        hashes=''.join(array_hash(param[k]) for k in ('A','Theta','Q'))
        h=hashlib.sha256((identity+hashes).encode()).hexdigest()
        return unit(root,digest,'HELDOUT_'+h,lambda:score_anchor(cfg,dict(param=param),train,val,test,guard))
    arms=[dict(item,method='C-VAL',**heldout(gen['c_param']))]
    lookups={m:(t,'PRE' if m=='FWL-BASE-PRE-VAL' else 'POST') for m,t in actions.items()}
    lookups['FWL-EXPANDED-VAL-PRE']=(actions['FWL-EXPANDED-VAL'],'PRE')
    for path,method in [(BASE,'FWL-FIXED-ETA-ORACLE'),('EXPANDED','FWL-ETA-ORACLE')]:
        tag=next(r['winner'] for r in oracles if r['phase']=='POST' and r['family']==path and r['metric']=='GC_AUPRC')
        lookups[method]=(tag,'POST')
    for method,(tag,phase) in lookups.items():
        model=(pre_models if phase=='PRE' else post_models)[tag]
        readout=heldout(model)
        details[tag,phase].update(readout)
        arms.append(dict(details[tag,phase],method=method))
    similarity=[]
    for a,b in combinations(PATHS,2):
        for r in GRID:
            left,g,x=trajectory[a,r]
            for match,field in [('sweep',None),('displacement','displacement'),('E_calls','calls'),('runtime','wall')]:
                if field and not trajectory[b,0][0][field]<=left[field]<=trajectory[b,50][0][field]:
                    continue
                s=r if not field else min((0,)+GRID,key=lambda t:abs(trajectory[b,t][0][field]-left[field]))
                right,h,y=trajectory[b,s];pa,pb=left['param']['A'],right['param']['A']
                similarity.append(dict(item,left=a,right=b,left_sweep=r,right_sweep=s,match=match,
                    A_distance=dx.relative(pa,pb),edge_rank=dx.rank(dx.edge_scores(pa),dx.edge_scores(pb)),
                    GC_distance=dx.relative(g,h,dx.EPS),GC_AUPRC_difference=x['GC_AUPRC']-y['GC_AUPRC']))
    return dict(item=item,anchors=list(details.values()),arms=arms,features=obs,refit_features=post_features,
                steps=steps,targets=targets,oracles=oracles,similarity=similarity,refinement=refine)

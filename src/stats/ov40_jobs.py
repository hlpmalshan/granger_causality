"""40C fits and selection run before any held-out test evaluation."""
import copy
import json
import time
from types import SimpleNamespace
import numpy as np
from src.stats.ov40_support import name, unit, FAILED, LEGACY_DIGEST, legacy_inventory, file_hash
from src.utils.ov40_environment import configure
configure()
from src.ssm.em_varx_p_known_c_group_lasso_posterior_moments import _group_proximal_gradient_core
from src.ssm.pm40_group import candidate as historical_candidate
from src.ssm.ov40_group import candidate
from src.ssm.pm40_iteration import stable_step
from src.ssm.pm40_initialization import for_stage
from src.ssm.pm40_moments import smooth,nuisance_update
from src.ssm.ov40_innovations import score
from src.ssm.plik38_likelihood import features
from src.stats.ov40_data import trials
from src.stats.ov40_selection import choose,extend
from src.stats.pm40_metrics import reference,evaluate
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model
configure()

def full_sweep(observed,param,posterior,arm,numeric,guard=None,diagnostic=None):
    if 'inner_rescue' in numeric:
        proposal=candidate(param,posterior['moments'],arm,numeric,guard,diagnostic)
    else:
        proposal,_=historical_candidate(param,posterior['moments'],None,arm,numeric,guard)
    A,update=stable_step(param['A'],proposal,numeric['eta'][arm],numeric['minimum_relative_step'])
    if not update['accepted']:
        return param,posterior,0,1
    moved=dict(param,A=A)
    refreshed=smooth(observed,moved,guard)
    new,_=nuisance_update(refreshed['moments'],moved)
    return new,smooth(observed,new,guard),2,0

def fit(root,digest,cfg,item,guard=None,progress=None):
    key=name(item); seed,rho=item['seed'],item['rho']
    train=trials(root,cfg,digest,seed,rho,'train',guard)[0]['observed']
    val=[t['observed'] for t in trials(root,cfg,digest,seed,rho,'validation',guard)]
    val_features=[features(t) for t in val]
    numeric=copy.deepcopy(cfg['numerical']);numeric['lambda_fraction']=item['penalty']
    legacy=legacy_inventory(root)
    path=root/'checkpoints'/(key+('_rescue' if key==FAILED and legacy else '')+'.pkl')
    pointer=path.with_suffix('.pkl.model.json')
    if pointer.exists():
        state=load_model(path,digest)
        if state.item!=item:
            raise ValueError('40C fit identity changed')
    elif key==FAILED and legacy:
        old=root/'checkpoints'/(key+'.pkl')
        if file_hash(old.with_suffix('.pkl.model.json'))!=legacy['checkpoint_pointer_hash']:
            raise ValueError('Original sweep-0 checkpoint pointer changed')
        state=load_model(old,LEGACY_DIGEST)
        if state.item!=item or state.sweep!=0:
            raise ValueError('Original failed checkpoint identity changed')
        save_model(state,path,digest)
    else:
        param=for_stage(unit(root,digest,'STARTS')['starts'],'II',item['start'])
        state=SimpleNamespace(item=item,param=param,post=smooth(train,param,guard),sweep=0,history_=[],calls=1,rejections=0,
                              fit_wall_seconds_=0.,fit_CPU_seconds_=0.)
        save_model(state,path,digest)
    def save_validation():
        def calculate():
            raw=[score(t,state.param,f,guard) for t,f in zip(val,val_features)]
            likelihood=[r['likelihood_per_time'] for r in raw]
            summary=dict(sweep=state.sweep,likelihood_mean=float(np.mean(likelihood)),likelihood_se=float(np.std(likelihood,ddof=1)/np.sqrt(len(raw))),
                         whiteness_mean=float(np.mean([r['whiteness'] for r in raw])))
            return dict(param=state.param,summary=summary,validation=raw,train_loglik=state.post['observed_loglik'],
                state_mean=state.post['state_mean'],calls=state.calls,rejections=state.rejections,runtime=state.fit_wall_seconds_)
        return unit(root,digest,f'{key}_S{state.sweep:04d}',calculate)
    def lookup(sweep):
        return unit(root,digest,f'{key}_S{sweep:04d}')
    stride=cfg['stride']
    def diagnostic(row):
        path=root/'logs'/f'{key}_inner_solves.jsonl'
        finite={k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in row.items()}
        payload=json.dumps(dict(sweep_from=state.sweep,arm=item['arm'],**finite),allow_nan=False)
        with path.open('a',encoding='utf8') as stream:
            stream.write(payload+'\n')
        if row['soft_iteration_warning'] and progress:
            progress(f"{key} sweep {state.sweep}: row {row['target']} took {row['iterations']} inner iterations")
    def advance(limit):
        while True:
            if state.sweep%stride==0:
                save_validation()
            if state.sweep>=limit:
                break
            if guard:
                guard()
            start,cpu=time.perf_counter(),time.process_time()
            state.param,state.post,calls,rejections=full_sweep(train,state.param,state.post,item['arm'],numeric,guard,diagnostic)
            state.calls+=calls;state.rejections+=rejections;state.sweep+=1
            state.history_.append(state.sweep)
            state.fit_wall_seconds_+=time.perf_counter()-start
            state.fit_CPU_seconds_+=time.process_time()-cpu
            save_model(state,path,digest)
            if progress:
                progress(f'{key} sweep {state.sweep}/{limit}')
    limit=cfg['sweeps']
    if state.sweep<=limit:
        advance(limit)
    summaries=[lookup(s)['summary'] for s in range(0,limit+1,stride)]
    selected,best=choose(summaries,cfg['whiteness_tie'])
    extended=extend(summaries,best,limit)
    if extended:
        limit=cfg['extension'];advance(limit)
        summaries=[lookup(s)['summary'] for s in range(0,limit+1,stride)]
        selected,best=choose(summaries,cfg['whiteness_tie'])
    return dict(item=item,selected=selected,best=best,final=limit,extended=extended,summaries=summaries,
        runtime=dict(smoother_calls=state.calls,stability_failures=state.rejections,fit_wall_seconds=state.fit_wall_seconds_,
                     fit_CPU_seconds=state.fit_CPU_seconds_))

def evaluate_fit(root,digest,cfg,item,guard=None,progress=None):
    key=name(item)
    frozen=unit(root,digest,'CONFIRMATION_FREEZE')
    if frozen is None:
        raise ValueError('Recovery evaluation requires frozen choices')
    result=unit(root,digest,key)
    selected=result['selected']['sweep']
    if item['scope']=='CONF':
        if frozen['selections'].get(key)!=selected:
            raise ValueError('Frozen confirmation selection mismatch')
        test=trials(root,cfg,digest,item['seed'],item['rho'],'test',guard)
        baseline_item=dict(item,arm='A',penalty=.003)
    else:
        test=[]
        baseline_item=dict(item,penalty=.003)
    test_features=[features(t['observed']) for t in test]
    train=trials(root,cfg,digest,item['seed'],item['rho'],'train',guard)[0]['data']
    baseline_key=name(baseline_item)
    endpoint=unit(root,digest,baseline_key)['final']
    anchor=unit(root,digest,f'{baseline_key}_S{endpoint:04d}')['param']
    ref=reference(train,anchor,cfg)
    points=[];test_rows=[];reads={}
    for row in result['summaries']:
        sweep=row['sweep']
        if progress:
            progress(f'{key} held-out scoring sweep {sweep}')
        def assess():
            cp=unit(root,digest,f'{key}_S{sweep:04d}')
            param=cp['param']
            raw=[score(t['observed'],param,f,guard) for t,f in zip(test,test_features)]
            fit_value=dict(param=param,posterior=dict(state_mean=cp['state_mean'],observed_loglik=cp['train_loglik']),
                           summary=dict(smoother_calls=cp['calls'],runtime_seconds=cp['runtime']),history=[],updates=[])
            value=evaluate(fit_value,train,ref,dict(item,run=key,sweep=sweep))
            value['row']['stability_rejections']=cp['rejections']
            value['row']['train_state_NMSE']=value['row'].pop('state_NMSE')
            if raw:
                value['row'].update(test_likelihood=float(np.mean([r['likelihood_per_time'] for r in raw])),
                    test_whiteness=float(np.mean([r['whiteness'] for r in raw])))
                if sweep in (selected,result['final']):
                    errors=[]
                    for trial in test:
                        latent=smooth(trial['observed'],param,guard)['state_mean']
                        true=trial['data']['x']
                        errors.append(float(np.sum((latent-true)**2)/np.sum((true-true.mean(axis=0))**2)))
                    value['row']['state_NMSE']=float(np.mean(errors))
            value['row'].update(row)
            if sweep not in (selected,result['final']):
                value={'row':value['row']}
            return dict(value=value,test=raw)
        point=unit(root,digest,f'{key}_EVAL_S{sweep:04d}',assess)
        value=point['value'];points.append(value['row'])
        test_rows.extend(dict(item,run=key,sweep=sweep,trial=i,**r) for i,r in enumerate(point['test']))
        if sweep==selected:
            reads['VAL']=value
        if sweep==result['final']:
            reads['FINAL']=value
    return dict(item=item,run=key,points=points,test=test_rows,readouts=reads)

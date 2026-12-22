"""Fixed precision-relief allocation for the existing 41J Full VB solver."""
from itertools import product
from pathlib import Path
import hashlib
import os
import pickle
from time import perf_counter
from traceback import format_exc
import zlib

import numpy as np
from scipy.optimize import brentq

from src.stats import selective41j as j
from src.utils.gp_nonvar_io import checkpoint_save, checkpoint_load
from src.utils.qshrink38_io import unit

SOURCE = j.g.A.native('results/experiment_41j_selective_structural_regularization')
BUDGETS = (10, 20, 40)
ARCHITECTURES = ('BINARY', 'TAPER', 'PROPORTIONAL')
CORRUPTION = (4, 8, 12, 16, 19)
REGISTERED = ('ORACLE-300-600', 'ORACLE-100-600', *(f'{score}-{low}-600' for score in j.SCORES for low in j.LOWS))


def normalize(weights, total, cap):
    weights = np.asarray(weights, dtype=float)
    if np.any(~np.isfinite(weights)) or np.any(weights < 0) or not np.isfinite(total) or total < 0 or cap <= 0:
        raise ValueError('Expected finite nonnegative weights and budget, and a positive cap.')
    positive = weights > 0
    capacity = cap*int(positive.sum())
    if total > capacity:
        raise ValueError(f'Precision relief {total:g} exceeds positive-weight capacity {capacity:g}.')
    if total == 0:
        return np.zeros_like(weights)
    if total == capacity:
        return positive.astype(float)*cap
    weights = weights / weights.max()
    hi = cap/weights[positive].min()
    multiplier = brentq(lambda c:np.minimum(cap,c*weights).sum()-total, 0., hi, xtol=1e-12)
    relief = np.minimum(cap, multiplier*weights)
    np.testing.assert_allclose(relief.sum(), total, atol=1e-7, rtol=0)
    return relief


def off_diagonal(m):
    return ~np.eye(m, dtype=bool)


def allocation(score, budget, low, architecture):
    """Use score arrays alone. Tied edges retain target-major/source-minor order."""
    off = off_diagonal(len(score))
    points = np.asarray(score)[off]
    if (np.any(~np.isfinite(points)) or np.any(points < 0) or
            not isinstance(budget, (int, np.integer)) or budget < 0 or budget > len(points)):
        raise ValueError('Invalid score or group budget.')
    ranked = np.argsort(-points, kind='stable')
    cap = 600.-low
    if architecture == 'PROPORTIONAL':
        relief = normalize(points, budget*cap, cap)
    else:
        relief = np.zeros_like(points)
        if architecture == 'BINARY':
            relief[ranked[:budget]] = cap
        elif architecture == 'TAPER':
            count = 2*budget
            if count > len(points):
                raise ValueError('The taper needs twice the budget in candidate groups.')
            relief[ranked[:count]] = normalize(np.arange(count,0,-1), budget*cap, cap)
        else:
            raise ValueError(f'Unknown allocation {architecture}')
    result = j.uniform(len(score), 600)
    result[off] -= relief
    return result


def registered_spec(name, array, family, low, **metadata):
    base = j.specification(name, array, family, metadata.pop('reference', None), metadata.pop('shuffle_seed', None))
    off = off_diagonal(len(array))
    cap = 600.-low
    total = np.sum(600.-array[off])
    budget = metadata.pop('budget', None)
    if np.any(~np.isfinite(array)) or np.any(array[off] < low-1e-10) or np.any(array[off] > 600.) or np.any(array[~off]!=1.):
        raise ValueError(f'Precision map outside the registered range: {name}')
    if budget is not None:
        np.testing.assert_allclose(total, budget*cap, atol=1e-7, rtol=0, err_msg=name)
    return dict(base, low=low, D=total, b=total/cap, **metadata)


def intervention(mask, dropped, added, low):
    selected = mask.copy()
    if len(dropped):
        selected[tuple(np.asarray(dropped).T)] = False
    if len(added):
        selected[tuple(np.asarray(added).T)] = True
    return j.edge_precision(selected, low)


def nested(mask, seed):
    rng = np.random.default_rng(seed)
    drop = rng.permutation(np.argwhere(mask))
    available = off_diagonal(len(mask)) & ~mask
    add = []
    for target, _ in drop:
        row = np.flatnonzero(available[target])
        if len(row):
            edge = (target, rng.choice(row))
        else:
            options = np.argwhere(available)
            edge = tuple(options[rng.integers(len(options))])
        available[edge] = False
        add.append(edge)
    return drop, np.asarray(add)


def oracle_maps(bundle, seed, nuisance, scores, initial_moments):
    truth = bundle['truth']
    support = truth['mask'] & off_diagonal(len(truth['mask']))
    if support.sum() != 19:
        raise ValueError('The frozen 41K design requires the verified 19-edge cohorts.')
    maps = []
    for rep in (1, 2, 3):
        sh_seed = int(np.random.SeedSequence([411001, seed, rep]).generate_state(1)[0])
        drop, add = nested(support, sh_seed)
        for m in CORRUPTION:
            name = f'CORRUPT-{19-m:02d}-R{rep}-L300'
            maps.append(registered_spec(name, intervention(support, drop[:m], add[:m], 300), 'corruption', 300,
                                        budget=19, misses=m, false=m, overlap=19-m, replicate=rep,
                                        paired_rows=bool(np.array_equal(drop[:m,0],add[:m,0])),
                                        random_seed=sh_seed, fit=nuisance=='estimated'))
            if rep == 1 and m in (4,8,12):
                maps.append(registered_spec(name.replace('L300','L100'),
                                            intervention(support,drop[:m],add[:m],100),'corruption',100,
                                            budget=19, misses=m, false=m, overlap=19-m, replicate=rep,
                                            paired_rows=bool(np.array_equal(drop[:m,0],add[:m,0])),
                                            random_seed=sh_seed, fit=nuisance=='estimated'))
            if m in (4,8,12) and (rep==1 or (rep==2 and m==8)):
                for mode, a, b in (('DROP',drop[:m],[]),('ADD',[],add[:m])):
                    fit = nuisance=='estimated' and m in (4,8)
                    array = intervention(support, a, b, 300)
                    maps.append(registered_spec(f'{mode}-{m:02d}-R{rep}',array,mode.lower(),300,
                                                budget=19-len(a)+len(b), misses=len(a), false=len(b),
                                                overlap=19-len(a), replicate=rep, random_seed=sh_seed, fit=fit))
    drop, rand = nested(support, int(np.random.SeedSequence([411002,seed]).generate_state(1)[0]))
    drop = drop[:8]
    available = off_diagonal(len(support)) & ~support
    groups = np.arange(len(support)*5).reshape(5,len(support)).T
    geom = j.g.previous.prior_study.geom
    mu, _ = geom.block_pairs(initial_moments['stats']['S_XX'], groups, j.g.previous.greedy.TOL)
    for branch in ('RANDOM','HIGH-COHERENCE','LOW-COHERENCE','HIGH-MAG'):
        chosen = []
        remaining = available.copy()
        for target, _ in drop:
            if not remaining[target].any():
                raise ValueError('Targeted coherence control cannot preserve rows.')
            options = np.flatnonzero(remaining[target])
            within = mu[np.ix_(options,np.flatnonzero(support[target]))].max(axis=1)
            if branch == 'RANDOM':
                source = rand[len(chosen),1]
            else:
                value = within if branch=='HIGH-COHERENCE' else -within if branch=='LOW-COHERENCE' else scores['MAG'][target,options]
                source = options[np.argmax(value)]
            remaining[target,source] = False
            chosen.append((target,source))
        maps.append(registered_spec(branch+'-SWAP-08',intervention(support,drop,chosen,300),'coherence',300,budget=19,
                                    misses=8,false=8,overlap=11,paired_rows=True,fit=nuisance=='estimated'))
    a = np.argwhere(support)
    order = np.argsort(np.linalg.norm(truth['A'][:,support],axis=0),kind='stable')
    for label, subset in (('WEAK',a[order[:8]]),('STRONG',a[order[-8:]])):
        maps.append(registered_spec(f'DROP-{label}-08',intervention(support,subset,[],300),'strength',300,
                                    budget=11,misses=8,false=0,overlap=11,fit=False))
    return maps


def practical_maps(scores):
    maps, infeasible = [], []
    for score, low, b, architecture in product(j.SCORES, (300,100), BUDGETS, ARCHITECTURES):
        name = f'{score}-{architecture}-B{b}-L{low}'
        primary = ((score=='MAG' and (low==300 or architecture!='PROPORTIONAL'))
                   or (score in ('PATH','REPRO') and low==300 and b==20))
        try:
            array = allocation(scores[score], b, low, architecture)
        except (ValueError, KeyError) as exc:
            infeasible.append(dict(method=name,score=score,architecture=architecture,b=b,low=low,
                                   execution='INFEASIBLE', reason=str(exc), registered_fit=primary))
            continue
        maps.append(registered_spec(name,array,'budgeted',low,budget=b,score=score,architecture=architecture,
                                    fit=primary,reference=f'{score}-{low}-600'))
    return maps,infeasible


def control_maps(maps, item):
    result = {}
    for spec in maps:
        if spec['family'] not in ('budgeted','drop','add'):
            continue
        delta = int(round(spec['D']))
        name = f'MEAN-D{delta}'
        found = result.get(name)
        if found is None or spec['fit']:
            result[name] = registered_spec(name,j.uniform(20,600.-delta/380),'mean',spec['low'],
                                          budget=spec['b'],fit=bool(spec['fit'] or (found and found['fit'])))
        if spec['family']!='budgeted' or spec['score']!='MAG' or spec['low']!=300 or round(spec['b'])!=20:
            continue
        row = spec['map'].copy()
        off = off_diagonal(20)
        for i, cols in enumerate(off):
            row[i,cols] = row[i,cols].mean()
        if spec['architecture'] in ('BINARY','TAPER'):
            name = 'ROW-MEAN-'+spec['method']
            result[name] = registered_spec(name,row,'row_mean',300,budget=20,fit=True,reference=spec['method'])
        seed = [411003,item['seed'],round(100*item['rho']),ARCHITECTURES.index(spec['architecture'])]
        for control in j.controls_for(spec,seed,3 if item['seed']==370121 else 1):
            if control['family']=='shuffle':
                name = control['method']
                result[name] = registered_spec(name,control['map'],'shuffle',300,budget=20,fit=True,
                                               reference=spec['method'],shuffle_seed=control['shuffle_seed'])
    return list(result.values())


def relief_audit(data, spec, meta, relevance=None):
    truth = data['truth']
    off = off_diagonal(len(truth['mask']))
    active = off & truth['mask']
    inactive = off & ~active
    quartile = j.strength_quartiles(truth['A'],active)
    delta = np.where(off,600.-spec['map'],0.)
    total, allocated = delta.sum(), delta[active].sum()
    cap = 600.-spec['low']
    row = dict(meta, D=total, D_A=allocated, D_I=delta[inactive].sum(), b=total/cap,
               eta_D=allocated/total if total else np.nan, kappa_A=allocated/(active.sum()*cap),
               relief_effective_count=total**2/np.sum(delta**2) if total else np.nan,
               mean_active_precision=spec['map'][active].mean(), mean_inactive_precision=spec['map'][inactive].mean(),
               median_active_precision=np.median(spec['map'][active]), median_inactive_precision=np.median(spec['map'][inactive]),
               no_active_relief=np.mean(delta[active]<=1e-10),
               substantial_inactive_relief=np.mean(delta[inactive]>=.5*cap),
               weak_relief=delta[quartile==1].sum(), strong_relief=delta[quartile==4].sum(),
               per_target_relief='|'.join(f'{d:.10g}' for d in delta.sum(axis=1)),
               precision_q05=np.quantile(spec['map'][off],.05),
               precision_q50=np.quantile(spec['map'][off],.50),precision_q95=np.quantile(spec['map'][off],.95))
    for p in (25,50,75):
        protected = off & (delta>=p*cap/100)
        count = (protected & active).sum()
        row.update({f'precision_{p}':count/protected.sum() if protected.any() else np.nan,
                    f'recall_{p}':count/active.sum()})
    if relevance is not None:
        row['relevance_AUPRC']=j.g.previous.greedy.ranking(active[off],relevance[off])[0]
    edges = [dict(meta,target=i,source=k,precision=spec['map'][i,k],relief=delta[i,k],
                  active=active[i,k],strength_quartile=quartile[i,k]) for i,k in np.argwhere(off)]
    return row,edges


def saved_scores(config,item,nuisance):
    return j.i41.required(SOURCE,config['parent_j'],j.tag(item,nuisance)+'_SCORES')['scores']


def historical(config,item,nuisance,name):
    if name.startswith('UNIFORM-'):
        cross=int(name.split('-')[-1])
        output=j.i41.required(j.SOURCE,config['parent_i'],j.i41.key(item,nuisance,1,cross)+'_DONE')
        spec=registered_spec(name,j.uniform(20,cross),'uniform',min(cross,300))
    else:
        output=j.i41.required(SOURCE,config['parent_j'],j.tag(item,nuisance)+'_'+name+'_DONE')
        spec=registered_spec(name,output['spec']['map'],'reference',int(name.split('-')[-2]))
    output['spec']=spec
    return output


def rolling_fit(root,digest,model,name,budget,heartbeat,cadence):
    path=root/'restart'/(name+'.pkl')
    began=perf_counter()
    identity=dict(map=model.spec['precision_sha256'],nuisance=model.nuisance,budget=budget)
    if path.exists():
        saved=checkpoint_load(path,digest)
        raw=zlib.decompress(saved['data'])
        if saved['identity']!=identity or hashlib.sha256(raw).hexdigest()!=saved['sha256']:
            raise ValueError(f'Rolling checkpoint integrity or configuration mismatch: {path}')
        state, history, elapsed=pickle.loads(raw)
    else:
        state=model.initial()
        history=list(state['rows'])
        elapsed=0.
    for sweep in range(history[-1]['iteration']+1,budget+1):
        if state['converged']:
            break
        heartbeat(f'sweep {sweep}/{budget}')
        state=model.step(state,sweep,sweep in j.h.CHECKPOINTS or sweep==budget)
        history.extend(state['rows'])
        if sweep%cadence==0 or state['converged'] or sweep==budget:
            raw=pickle.dumps((state,history,elapsed+perf_counter()-began),protocol=pickle.HIGHEST_PROTOCOL)
            checkpoint_save(dict(identity=identity,sha256=hashlib.sha256(raw).hexdigest(),
                                 data=zlib.compress(raw,1)),path,digest)
    return state,history,elapsed+perf_counter()-began


def run_key(item,nuisance,spec):
    return j.tag(item,nuisance)+'_'+spec['precision_sha256'][:24]


def execute(root,digest,config,task,queue):
    item,nuisance,spec,budget=task
    key=run_key(item,nuisance,spec)
    pid=os.getpid()
    def heartbeat(progress):
        queue.put((pid,j.tag(item,nuisance)+'_'+spec['method'],progress))
    heartbeat('starting')
    try:
        j.g.A.verify_threads()
        saved=unit(root,digest,key+'_DONE')
        cached=saved is not None
        if not cached:
            def calculate():
                data=j.load_data(root,digest,config,item)
                model=j.Fit(config,data,nuisance,spec)
                state,rows,seconds=rolling_fit(root,digest,model,key,budget,heartbeat,config['block'])
                heartbeat('terminal evaluation')
                output=j.finish(model,item,state,rows,seconds)
                return output
            saved=unit(root,digest,key+'_DONE',calculate)
        if saved['spec']['precision_sha256']!=spec['precision_sha256']:
            raise ValueError('The cached posterior has a different map.')
        import psutil
        memory=psutil.Process().memory_info()
        return dict(saved['runtime'][0],status='COMPLETED',cached=cached,artifact=key+'_DONE',
                    worker_peak_rss=getattr(memory,'peak_wset',memory.rss))
    except Exception as exc:
        return dict(item,nuisance=nuisance,method=spec['method'],status='FAILED',artifact=key+'_DONE',
                    error=repr(exc),traceback=format_exc())
    finally:
        queue.put((pid,None,None))


def validate_run(config,item,nuisance,names):
    j.g.A.verify_threads()
    data=j.h.bundle(config,item)
    checks=[]
    for name in names:
        archive=historical(config,item,nuisance,name)
        prior=archive['spec']
        model=j.Fit(config,data,nuisance,prior)
        for target in range(20):
            for source in range(20):
                np.testing.assert_array_equal(model.prior[target,source::20],np.repeat(prior['map'][target,source],5))
        state=model.initial()
        for sweep in range(1,11):
            state=model.step(state,sweep,sweep in j.h.CHECKPOINTS)
            old=archive['trajectory'][sweep]
            for key in ('ELBO','observed_likelihood','mean_change','covariance_change',
                        'state_change','moment_change','spectral_radius','GC_AUPRC','GC_NRMSE'):
                if key in old and key in state['rows'][0]:
                    np.testing.assert_allclose(state['rows'][0][key],old[key],rtol=2e-8,atol=1e-8,err_msg=f'{name} {key}')
        if name.startswith('UNIFORM'):
            saved=unit(j.SOURCE,config['parent_i'],j.i41.key(item,nuisance,1,600)+'_VB_0010')
        else:
            saved=unit(SOURCE,config['parent_j'],j.tag(item,nuisance)+'_'+name+'_VB_0010')
        if saved is not None:
            for key in ('a','cov'):
                np.testing.assert_allclose(state[key],saved[key],rtol=2e-8,atol=1e-8)
            for lhs,rhs in zip(state['posts'],saved['posts']):
                np.testing.assert_allclose(lhs['mean'],rhs['mean'],atol=1e-8,rtol=2e-8)
                for moment in j.g.MOMENTS:
                    np.testing.assert_allclose(lhs['stats'][moment],rhs['stats'][moment],rtol=2e-8,atol=1e-8)
        end=archive['recovery'][0]
        if end['termination']!='CONVERGED':
            raise ValueError(f'Historical baseline did not converge: {name}')
        a,cov=archive['arrays']['a'],archive['arrays']['cov']
        if 'posterior' in archive:
            before=j.g.joint(archive['posterior'])
            again,variance,_=j.vb.update(before,model.b,model.q,model.prior)
            np.testing.assert_allclose(again,a,rtol=2e-8,atol=1e-8)
            np.testing.assert_allclose(variance,cov,rtol=2e-8,atol=1e-8)
            np.testing.assert_allclose(j.vb.elbo(before,a,cov,model.b,model.q,model.prior),
                                       archive['trajectory'][-1]['ELBO'],rtol=2e-8,atol=1e-8)
        final=j.g.state_list(model.trials,model.b,a,model.q,cov,True)
        for key in j.g.MOMENTS:
            np.testing.assert_allclose(j.g.joint(final)['stats'][key],archive['moments']['stats'][key],rtol=2e-8,atol=1e-8)
        np.testing.assert_allclose(j.g.quality(final,model.trials)[0],end['state_NRMSE'],rtol=2e-8,atol=1e-8)
        j.i41.check_recovery(model.recovery(a),end)
        checks.append(dict(item,nuisance=nuisance,method=name,status='PASS',
                           check='Historical sweep-10 trajectory and converged endpoint recovery',
                           sweep10_arrays_available=saved is not None,rtol=2e-8,atol=1e-8))
    return checks


def validate_allocations():
    result=[]
    for w,total,cap in (([0,0,0],0,3),([1,1,1],3,3),([0,1,100],5,3),([0,1,2],6,3)):
        assigned=normalize(w,total,cap)
        np.testing.assert_allclose(assigned.sum(),total,rtol=0,atol=1e-7)
        assert np.all((assigned>=0)&(assigned<=cap)) and np.all(assigned[np.asarray(w)==0]==0)
        assert np.all(np.diff(assigned[np.argsort(w,kind='stable')])>=0)
        result.append(dict(check='normalization',weights=str(w),D=total,cap=cap,assigned=str(assigned),status='PASS'))
    try:
        normalize([0,0],1,1)
    except ValueError:
        result.append(dict(check='infeasible positive-score capacity',status='PASS'))
    else:
        raise AssertionError('Zero scores accepted positive relief.')
    constant=np.ones((20,20))
    off=off_diagonal(20)
    binary=allocation(constant,20,300,'BINARY')
    np.testing.assert_array_equal(np.flatnonzero(binary[off]==300),np.arange(20))
    spec=registered_spec('TIE',allocation(constant,20,300,'TAPER'),'budgeted',300,budget=20)
    shuffled=list(j.controls_for(spec,[1],1))[1]['map']
    np.testing.assert_array_equal(np.sort(shuffled,axis=1),np.sort(spec['map'],axis=1))
    result.append(dict(check='deterministic ties and exact row-wise shuffled histogram',status='PASS'))
    return result


def verify_scores(config,item,nuisance,data):
    frozen=saved_scores(config,item,nuisance)
    path={cross:historical(config,item,nuisance,f'UNIFORM-{cross}')['arrays']['a'] for cross in j.UNIFORMS}
    blocks=[j.i41.required(SOURCE,config['parent_j'],j.tag(item,nuisance)+f'_BLOCK-PRIMARY-{i}_DONE') for i in (1,2)]
    means=[block['a'] for block in blocks] if all(b['runtime'][0]['termination']=='CONVERGED' for b in blocks) else None
    latest,_=j.relevance(np.hstack(data['param']['A']),path,means)
    for score in ('MAG','PATH','REPRO','REPRO-STANDALONE'):
        if score not in frozen:
            raise ValueError(f'41J archive lacks {score} for {j.tag(item,nuisance)}')
        np.testing.assert_array_equal(frozen[score][4],latest[score][4])
    return dict(item,nuisance=nuisance,check='Frozen training-only relevance arrays and archived block fits',status='PASS')


def spec_metadata(spec):
    return {key:value for key,value in spec.items() if key!='map' and key!='fit'}


def matched_diagnostics(root,digest,config,item,nuisance,data,maps,fit_outputs):
    uniform600=historical(config,item,nuisance,'UNIFORM-600')
    uniform300=historical(config,item,nuisance,'UNIFORM-300')
    start=j.Fit(config,data,nuisance,uniform600['spec']).initial()
    contexts={'initial':j.g.joint(start['posts']),'UNIFORM-600':uniform600['moments'],
              'UNIFORM-300':uniform300['moments']}
    fixed,known,posterior=[],[],{}
    for spec in maps:
        model=j.Fit(config,data,nuisance,spec)
        meta=dict(item,nuisance=nuisance,**spec_metadata(spec))
        for name,post in contexts.items():
            a,cov,_=j.vb.update(post,model.b,model.q,model.prior)
            row=dict(meta,posterior=name,termination='CONVERGED',**model.recovery(a),
                     posterior_trace=np.trace(cov,axis1=1,axis2=2).sum())
            fixed.append(row)
            if name=='initial' and (spec['family'] in ('uniform','reference') or spec['method']=='MAG-BINARY-B20-L300'):
                posterior[(model.method,name)]=(a,cov)
        chosen=spec['family'] in ('uniform','reference','drop','add') or (
            spec['family']=='corruption' and spec.get('replicate')==1 and spec['low']==300
            and spec['misses'] in (4,8,12,19)) or (
            spec['family']=='budgeted' and (spec['score']=='MAG' or round(spec['b'])==20))
        if chosen:
            a,_,_,n=j.g.known(model.trials,model.b,model.q,model.prior,model.p,len(model.q))
            assert n==995
            known.append(dict(meta,inference='Known state',transitions=n,**model.recovery(a)))
            matched=fit_outputs.get(model.method)
            if matched is not None:
                window=matched['window_moments']
                np.testing.assert_equal(window['N_eff'],n)
                a,_,_=j.vb.update({'stats':window},model.b,model.q,model.prior)
                known.append(dict(meta,inference='Latent common window',transitions=n,**model.recovery(a)))
    return dict(fixed=fixed,known=known,posteriors=posterior)

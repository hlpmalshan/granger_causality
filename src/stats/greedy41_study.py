"""Run and score 41B comparisons using the saved 41A sufficient statistics."""
from time import perf_counter

from src.stats import sparse41_study as previous
from src.stats import greedy41 as fit
from src.stats import sparse41_geometry as geometry
from src.utils.qshrink38_io import unit
import numpy as np

REPRESENTATIONS = ('ORACLE-X','ORACLE-POST','EST-MEAN','EST-POST')
MODES = ('RAW','EXOG','BOTH')


def read(config, root, name):
    result = unit(root,config['parent'],name)
    if result is None:
        raise FileNotFoundError(f'Missing frozen source {name}')
    return result


def gc_metrics(a, q, truth_gc, active, off, config):
    gc = previous.spectra(dict(A=a,Q=q),config)
    integrated = np.trapezoid(gc[:,off],axis=0)
    ap,auc = fit.ranking(active[off],integrated)
    predicted = np.zeros(len(integrated),bool)
    predicted[np.argsort(-integrated,kind='stable')[:active.sum()]] = True
    tp = (predicted & active[off]).sum()
    ratio = tp/max(active.sum(),1)
    return dict(GC_AUPRC=ap,GC_AUROC=auc,
        GC_NRMSE=np.linalg.norm(gc[:,off]-truth_gc[:,off])/max(np.linalg.norm(truth_gc[:,off]),1e-12),
        true_GC_RMSE=np.sqrt(np.mean((gc[:,active]-truth_gc[:,active])**2)),
        false_GC_strength=integrated[~active[off]].mean(),
        GC_diagnostic_top_true_count_precision=ratio,GC_diagnostic_top_true_count_recall=ratio,
        GC_diagnostic_top_true_count_F1=ratio)


def metrics(a, truth, chosen, active, off):
    actual = np.linalg.norm(a,axis=0)
    error = (a-truth)**2
    good, missed, wrong = active&chosen,active&~chosen,off&chosen&~active
    parts = [error[:,k].sum() for k in (good,missed,wrong)]
    total = error[:,off].sum()
    np.testing.assert_allclose(sum(parts),total,atol=1e-11)
    tp,fp,fn = map(np.count_nonzero,(good,wrong,missed))
    ap,auc = fit.ranking(active[off],actual[off])
    return dict(A_AUPRC=ap,A_AUROC=auc,RelErr_A=np.sqrt(error.sum())/np.linalg.norm(truth),
        active_A_RMSE=np.sqrt(error[:,active].mean()),inactive_A_RMSE=np.sqrt(error[:,off&~active].mean()),
        active_group_RMSE=np.sqrt(error[:,active].sum(axis=0).mean()),
        correct_group_RMSE=np.sqrt(error[:,good].mean()) if tp else None,
        self_RMSE=np.sqrt(error[:,~off].mean()),tp=tp,fp=fp,fn=fn,
        precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),F1=2*tp/max(2*tp+fp+fn,1),
        FDR=fp/max(tp+fp,1),selected=tp+fp,true_edges=tp+fn,AUPRC_prevalence=active[off].mean(),
        exact_rows=np.mean(np.all(chosen==active,axis=1)),cross_SSE=total,
        **{name:value for name,value in zip(('correct_SSE','missed_SSE','false_SSE'),parts)},
        **{name:value/max(total,1e-30) for name,value in zip(('correct_fraction','missed_fraction','false_fraction'),parts)})


def evaluate(root, digest, config, parent, item, sweep):
    previous.verify_threads()
    start = perf_counter()
    name = previous.key(item)
    source = previous.ROOT
    trial = (previous.data_for(source,config['parent'],parent,item) if item['kind']=='archived'
             else read(config,source,name+'_DATA'))
    data = trial['data']
    if item['kind']=='archived':
        state = previous.historical(parent,previous.archive_name(item,sweep))
    else:
        state = read(config,source,f'{name}_FIT_{sweep:03d}')
    estimates = read(config,source,f'{name}_S{sweep:03d}')
    reps = read(config,source,name+'_ORACLE')+estimates['estimate']
    truth_gc = read(config,source,name+'_TRUE_GC')
    param = state['param']
    a,q = param['A'],param['Q']
    if not np.array_equal(q,np.diag(np.diag(q))) or np.min(np.diag(q))<=0:
        raise ValueError('41B row-wise objective requires the frozen positive diagonal Q')
    p,m,_ = a.shape
    off = ~np.eye(m,dtype=bool)
    active = data['mask']&off
    groups = fit.columns(p,m)
    packed = np.hstack(a)
    theta = param['Theta'].reshape(m,-1)
    degree = active.sum(axis=1)
    budgets = config['budgets'][item['kind']]
    magnitude = np.linalg.norm(a,axis=0)
    cache = {}
    rows, paths, arrays, diagnostics = [],[],[],[]
    meta = dict(**item,sweep=sweep,Mx=m,My=len(data['C']),T=len(data['x']),p=p)
    for label,rep in zip(REPRESENTATIONS,reps):
        g,h,k = (rep[field] for field in ('gram','cross','response'))
        z = p*m
        if label=='ORACLE-X':
            oracle = geometry.explicit(data['x'],previous.features(trial['observed']),p)
            for saved,reconstructed in zip((g,h,k),oracle):
                np.testing.assert_allclose(saved,reconstructed,rtol=1e-10,atol=1e-10)
        exog = np.arange(z,len(g))
        G = g[:z,:z]
        fixed = np.column_stack([packed*np.tile(np.eye(m),(1,p)),theta])
        conditional = h[:,:z]-fixed@g[:,:z]
        ranks, greedy, summaries, initial = {},{},{},{}
        for mode in MODES:
            ranks[mode],greedy[mode],summaries[mode] = [],[],[]
            initial[mode] = np.zeros((m,m))
            for i in range(m):
                sources = np.flatnonzero(off[i])
                cols = groups[sources]
                nuisance = {'RAW':[], 'EXOG':exog, 'BOTH':np.r_[exog,groups[i]]}[mode]
                gram,rhs = fit.screening(g,h[i],fixed[i],cols,nuisance)
                local = np.arange(len(rhs)).reshape(-1,p)
                current = packed[i,cols.ravel()]
                scores = fit.score(gram,rhs-gram@current,local)
                initial[mode][i,sources] = scores
                ranks[mode].append(sources[np.argsort(-scores,kind='stable')])
                limit = max(degree[i],max(budgets))
                order,path = fit.pursuit(gram,rhs,p,limit)
                greedy[mode].append(sources[order])
                paths.extend(dict(meta,representation=label,screening=mode,target=i,
                    **dict(step,source=int(sources[step['group']]))) for step in path)
                normalized,valid = geometry.normalized(gram,fit.TOL)
                np.fill_diagonal(normalized,0.)
                links,_ = geometry.block_pairs(gram,list(local),fit.TOL)
                ac = active[i,sources]
                raw_diagonal = np.diag(G)[cols.ravel()]
                energy = np.diag(gram)
                summaries[mode].append((gram,cols,sources))
                diagnostics.append(dict(meta,representation=label,screening=mode,target=i,
                    scalar_coherence=np.max(np.abs(normalized)),group_coherence=np.nanmax(links),
                    active_inactive_coherence=np.nanmax(links[np.ix_(ac,~ac)]) if ac.any() and (~ac).any() else np.nan,
                    cross_energy=energy.sum(),retained_cross_energy=energy.sum()/raw_diagonal.sum(),
                    active_energy=energy[np.repeat(ac,p)].sum(),
                    retained_active_energy=energy[np.repeat(ac,p)].sum()/raw_diagonal[np.repeat(ac,p)].sum() if ac.any() else np.nan,
                    excluded_diagonal=int((~valid).sum())))
                if item['stage']=='pilot' and item['kind']=='archived' and sweep==10 and label=='EST-POST' and mode=='EXOG':
                    norm_order,norm_path = fit.pursuit(gram,rhs,p,degree[i],True)
                    greedy.setdefault('EXOG-NORM',[]).append(sources[norm_order])
                    paths.extend(dict(meta,representation=label,screening='EXOG-NORM',target=i,
                        **dict(step,source=int(sources[step['group']]))) for step in norm_path)

        def objective(model):
            full = np.column_stack([np.hstack(model),theta])
            residual = np.diag(k)-2*np.sum(full*h,axis=1)+np.sum((full@g)*full,axis=1)
            return float(.5*np.sum(residual/np.diag(q))*(len(data['x'])-p))
        before = objective(a)
        if label=='ORACLE-X':
            x = geometry.design(data['x'],previous.features(trial['observed']),p)
            residual = data['x'][p:]-x@np.column_stack([packed,theta]).T
            np.testing.assert_allclose(before,.5*np.sum(residual**2/np.diag(q)),rtol=1e-10)
        mag = [np.flatnonzero(off[i])[np.argsort(-magnitude[i,off[i]],kind='stable')] for i in range(m)]
        oracle = [np.flatnonzero(active[i]) for i in range(m)]
        arms = [('CHECKPOINT','RAW',None,None,0),
                ('ORACLE-SUPPORT','RAW',oracle,'oracle-support',0),
                ('ORACLE-SUPPORT','RAW',oracle,'oracle-support',fit.RIDGE)]
        for budget_name,budget in [('oracle-cardinality',degree)]+[(str(b),np.full(m,b)) for b in budgets]:
            options = [('MAG-PRUNE','RAW',mag),('MAG-REFIT','RAW',mag)]
            options += [('SCORE-REFIT',v,r) for v,r in ranks.items()]
            options += [('GOMP',v,r) for v,r in greedy.items() if v!='EXOG-NORM' or budget_name=='oracle-cardinality']
            for method,mode,orders in options:
                arms.append((method,mode,[r[:n] for r,n in zip(orders,budget)],budget_name,0))
                if budget_name=='oracle-cardinality' and method not in ('MAG-PRUNE',) and mode!='EXOG-NORM':
                    arms.append((method,mode,[r[:n] for r,n in zip(orders,budget)],budget_name,fit.RIDGE))
        for method,mode,orders,budget,ridge in arms:
            started = perf_counter()
            identifier = dict(meta,representation=label,method=method,screening=mode,
                budget_mode=budget if budget in ('oracle-support','oracle-cardinality') else ('fixed' if budget else 'checkpoint'),
                budget=budget,reference='41A checkpoint',refit_objective='Q-weighted fixed B and self',
                ridge_fraction=ridge)
            if orders is None:
                chosen = (magnitude>0)&off
                candidate = a.copy()
            else:
                chosen = np.zeros((m,m),bool)
                beta = fixed[:,:z].copy()
                for i, selected in enumerate(orders):
                    chosen[i,selected] = True
                    ids = groups[selected].ravel()
                    if method=='MAG-PRUNE':
                        beta[i,ids] = packed[i,ids]
                    else:
                        beta[i,ids],diagnostic = fit.refit(G,conditional[i],ids,ridge)
                        variant = mode.replace('-NORM','')
                        screening_gram,_,sources = summaries[variant][i]
                        selected_local = np.flatnonzero(np.isin(sources,selected))
                        local_ids = (selected_local[:,None]*p+np.arange(p)).ravel()
                        if len(ids):
                            restricted = fit.submatrix(screening_gram,local_ids)
                            norm,_ = geometry.normalized(restricted,fit.TOL)
                            diagnostic.update(screen_min=np.linalg.eigvalsh(restricted)[0],
                                screen_normalized_min=np.linalg.eigvalsh(norm)[0],
                                screen_condition=np.linalg.cond(restricted))
                        diagnostics.append(dict(identifier,target=i,**diagnostic))
                candidate = beta.reshape(m,p,m).transpose(1,0,2).copy()
            token = candidate.tobytes()
            if token not in cache:
                corrected,pre,post,factor = fit.stable(candidate)
                gc_result = (gc_metrics(corrected,q,truth_gc,active,off,config) if corrected is not None else {})
                cache[token] = corrected,pre,post,factor,gc_result
            corrected,pre,post,factor,gc_result = cache[token]
            premetrics = metrics(candidate,data['A'],chosen,active,off)
            values = premetrics if corrected is None else metrics(corrected,data['A'],chosen,active,off)
            if corrected is not None:
                np.testing.assert_array_equal(corrected[:,off&~chosen],0.)
                np.testing.assert_array_equal(corrected[:,~off],a[:,~off])
            if method=='CHECKPOINT':
                for field in ('A_AUPRC','GC_AUPRC','RelErr_A','GC_NRMSE','active_A_RMSE','inactive_A_RMSE'):
                    np.testing.assert_allclose((values|gc_result)[field],estimates['recovery'][field],rtol=1e-10,atol=1e-10)
            score_matrix = initial[mode.replace('-NORM','')] if method in ('GOMP','SCORE-REFIT') else magnitude
            ap,auc = fit.ranking(active[off],score_matrix[off])
            rows.append(dict(identifier,**values,**gc_result,score_AUPRC=ap,score_AUROC=auc,
                status='INFEASIBLE' if corrected is None else 'CORRECTED' if factor<1 else 'OK',
                negligible_groups=int(np.sum((np.linalg.norm(candidate,axis=0)<1e-12)&chosen)),
                raw_A_AUPRC=premetrics['A_AUPRC'],raw_relative_A_error=premetrics['RelErr_A'],
                objective_before=before,objective_raw=objective(candidate),
                objective_after=objective(corrected) if corrected is not None else np.nan,
                radius_before=pre,radius_after=post,cross_scale=factor,
                correction_norm=np.linalg.norm(candidate-corrected) if corrected is not None else np.nan,
                Q_relative_error=estimates['recovery']['Q_relative_error'],runtime=perf_counter()-started))
            arrays.append((identifier,chosen,corrected))
    return dict(rows=rows,paths=paths,arrays=arrays,diagnostics=diagnostics,wall=perf_counter()-start)


def execute(root,digest,config,parent,item,sweep):
    name = f'{previous.key(item)}_S{sweep:03d}'
    return unit(root,digest,name,lambda:evaluate(root,digest,config,parent,item,sweep))['wall']

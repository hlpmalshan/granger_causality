"""Frozen-posterior edge relevance and budget-preserving replacements."""
from itertools import combinations
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata, spearmanr

from src.stats import budgeted41k as k
from src.stats import greedy41 as greedy, sparse41_geometry as geom
from src.varx.dntk38_profile import profile
from src.utils.qshrink38_io import unit

j = k.j
REFERENCE = ('MAG', 'PATH', 'REPRO')
NEW = ('DANTZIG', 'GOMP', 'COND-RESIDUAL', 'UQ-NORM')
SUPPORT_BUDGETS = (5, 10, 15, 20, 25, 30, 40, 60)
POOL_BUDGETS = (2, 4, 6, 10, 20, 40)
DANTZIG_FRACTIONS = (.5, .25, .125)
DANTZIG_PRIMARY = .125


def order(score, *, positive=False):
    indices = np.flatnonzero(np.isfinite(score) & ((score > 0) if positive else True))
    return indices[np.argsort(-score[indices], kind='stable')]


def percentile(score):
    return (rankdata(score, method='average') - 1) / max(len(score)-1, 1)


def joint_quadratic(post):
    s = post['stats']
    G = np.block([[s['S_XX'], s['S_XU']], [s['S_XU'].T, s['S_UU']]])
    rhs = np.vstack((s['S_Xx'], s['S_Ux']))
    return G, rhs


def dantzig(G, rhs, n, fractions=DANTZIG_FRACTIONS):
    """38K nuisance profile and SOCP. Map standardized norms to physical A."""
    from src.varx import dntk38_solvers as solver

    m = rhs.shape[1]
    magnitudes = np.zeros((m, m))
    records, groups = [], []
    options = dict(feasibility_relative_tolerance=1e-6, SOCP_max_iterations=400, SOCP_tolerance=1e-9)
    valid = True
    for i in range(m):
        problem = profile(G/n, rhs[:, i]/n, i, 5, m)
        maximum = solver.maximum(problem['hs'], problem['groups'], solver.GDANTZIG)
        entry = np.zeros(m-1)
        count = np.zeros(m-1, dtype=int)
        for fraction in fractions:
            meta = dict(target=i, fraction=fraction, radius=maximum*fraction)
            try:
                solution = solver.solve(problem['Gs'], problem['hs'], problem['groups'], solver.GDANTZIG,
                                        maximum*fraction, options)
            except solver.SolverFailure as exc:
                records.append(dict(meta, status='FAILED', error=str(exc)))
                valid &= fraction != DANTZIG_PRIMARY
                continue
            standardized = solution['theta']
            selected, cutoff = solver.support(standardized, problem['groups'])
            physical = solver.norms(standardized/problem['scales'], problem['groups'])
            physical[~selected] = 0.
            entry = np.maximum(entry, selected*fraction)
            count += selected
            records.append(dict(meta, status='PASS', nonzero_groups=int(selected.sum()),
                                ties=int(len(physical)-len(set(physical))), support_cutoff=cutoff, **solution['row']))
            if fraction == DANTZIG_PRIMARY:
                magnitudes[i, problem['sources']] = physical
        groups.extend(dict(target=i, source=int(source), dantzig_entry=entry[z], dantzig_path_count=count[z])
                      for z, source in enumerate(problem['sources']))
    if not valid:
        magnitudes[:] = np.nan
    return magnitudes, records, groups


def gomp(G, rhs, a, b, q, limit=40):
    """Use 41B BOTH and merge row paths by the next Q-weighted objective gain."""
    m = len(a)
    columns = greedy.columns(5, m)
    fixed_self = a * np.tile(np.eye(m), (1, 5))
    fixed = np.column_stack((fixed_self, b))
    paths, sources = [], []
    for i in range(m):
        allowed = np.flatnonzero(np.arange(m) != i)
        nuisance = np.r_[np.arange(5*m, len(G)), columns[i]]
        gram, cross = greedy.screening(G, rhs[:, i], fixed[i], columns[allowed], nuisance)
        _, path = greedy.pursuit(gram, cross, 5, min(limit, m-1))
        paths.append(path)
        sources.append(allowed)
    cursors = np.zeros(m, dtype=int)
    score = np.full((m, m), np.nan)
    history = []
    for step in range(1, limit+1):
        gains = np.full(m, -np.inf)
        for i, path in enumerate(paths):
            pos = cursors[i]
            if pos < len(path):
                previous = path[pos-1]['screening_objective_reduction'] if pos else 0.
                gains[i] = (path[pos]['screening_objective_reduction']-previous)/q[i]
        target = int(np.argmax(gains))
        if not np.isfinite(gains[target]) or gains[target] <= 1e-12:
            break
        point = paths[target][cursors[target]]
        source = int(sources[target][point['group']])
        score[target, source] = limit+1-step
        history.append(dict(point, target=target, source=source, global_step=step, q_weighted_gain=gains[target]))
        cursors[target] += 1
    return score, history


def conditional(H, rhs, mag, q, cross_core):
    """Regularized Schur improvement with one core factorization per target."""
    m = len(q)
    off = k.off_diagonal(m)
    edges = np.argwhere(off)
    core = edges[order(mag)[:cross_core]]
    group = greedy.columns(5, m)
    values = np.full((m, m), np.nan)
    detail = np.full((m, m), np.nan)
    validation = []
    for i in range(m):
        sources = core[core[:, 0] == i, 1]
        coreidx = np.r_[group[i], group[sources].ravel()]
        precision = np.r_[np.ones(5), np.full(5*len(sources), 300.)]
        gram, h = H/q[i], rhs[i]/q[i]
        K = gram[np.ix_(coreidx, coreidx)] + np.diag(precision)
        factor = cho_factor(K, lower=True)
        mean = cho_solve(factor, h[coreidx])
        tested = False
        for l in range(m):
            if l == i or l in sources:
                continue
            ids = group[l]
            cross = gram[np.ix_(ids, coreidx)]
            u = h[ids] - cross@mean
            info = geom.sym(gram[np.ix_(ids, ids)] - cross@cho_solve(factor, cross.T))
            adjusted = info + 300.*np.eye(5)
            values[i, l] = .5*u@np.linalg.solve(adjusted, u)
            detail[i, l] = np.linalg.eigvalsh(info)[0]
            if not tested:
                joined = np.block([[K, cross.T], [cross, gram[np.ix_(ids,ids)]+300.*np.eye(5)]])
                pressure = h[np.r_[coreidx, ids]]
                coefficient = np.linalg.solve(joined, pressure)
                before = .5*mean@K@mean-h[coreidx]@mean
                after = .5*coefficient@joined@coefficient-pressure@coefficient
                np.testing.assert_allclose(values[i,l], before-after, atol=1e-8, rtol=1e-8)
                validation.append(dict(core=cross_core,target=i,source=l,score=values[i,l],
                                       direct_gain=before-after,absolute_error=abs(values[i,l]-(before-after)),status='PASS'))
                tested = True
    return values, detail, validation


def uncertainty_norm(a, cov):
    m = len(a)
    score, condition, jitter = [np.full((m, m), np.nan) for _ in range(3)]
    for i, l in np.argwhere(k.off_diagonal(m)):
        ids = np.arange(5)*m+l
        block = cov[i][np.ix_(ids,ids)]
        eig = np.linalg.eigvalsh(block)
        floor = greedy.TOL*eig[-1]
        if not np.all(np.isfinite(eig)) or eig[-1] <= 0:
            continue
        eps = max(0., floor-eig[0])
        adjusted = block+eps*np.eye(5)
        score[i,l] = a[i,ids]@cho_solve(cho_factor(adjusted,lower=True),a[i,ids])
        condition[i,l] = eig[-1]/max(eig[0],floor)
        jitter[i,l] = eps
    return score, condition, jitter


def channels(post, a, cov, b, q, references):
    """Only posterior information and training-derived reference arrays enter scoring."""
    began = perf_counter()
    off = k.off_diagonal(len(a))
    stat = post['stats']
    G, rhs = joint_quadratic(post)
    scores = dict(references)
    scores['POST-MAG'] = np.linalg.norm(j.groups(a),axis=-1)[off]
    mag = scores['MAG']
    dm, d_rows, d_group = dantzig(G,rhs,stat['N_eff'])
    scores['DANTZIG'] = dm[off]
    omp, path = gomp(G/stat['N_eff'],rhs/stat['N_eff'],a,b,q)
    scores['GOMP'] = omp[off]
    G_ar = stat['S_XX']
    adjusted_rhs = stat['S_Xx'].T - b @ stat['S_XU'].T
    cond, info, checked = conditional(G_ar, adjusted_rhs, mag, q, 10)
    self_result, _, self_checks = conditional(G_ar, adjusted_rhs, mag, q, 0)
    scores.update({'COND-RESIDUAL':cond[off], 'COND-SELF':self_result[off]})
    uq, condition, jitter = uncertainty_norm(a,cov)
    scores['UQ-NORM'] = uq[off]
    geometry = dict(conditional_min=info[off], uq_condition=condition[off], uq_jitter=jitter[off],
                    group_magnitude=scores['POST-MAG'])
    cov_diag = np.diagonal(cov,axis1=1,axis2=2)
    geometry['posterior_group_mean_SD'] = j.groups(np.sqrt(cov_diag))[off].mean(axis=1)
    columns=greedy.columns(5,len(a))
    similarity,_=geom.block_pairs(G_ar,columns,greedy.TOL)
    return dict(scores=scores,dantzig=d_rows,dantzig_groups=d_group,gomp=path,validation=checked+self_checks,
                geometry=geometry,group_coherence=similarity,seconds=perf_counter()-began)


def references(root, config, item, nuisance, data, *, prospective=None):
    if prospective is None:
        old = k.saved_scores(config,item,nuisance)
        refs = {name:old[name][4][k.off_diagonal(20)] for name in REFERENCE if name in old}
        terminal = k.historical(config,item,nuisance,'UNIFORM-600')
    else:
        refs,terminal = prospective
    spec = k.registered_spec('UNIFORM-600',j.uniform(20,600),'uniform',300)
    model = j.Fit(config,data,nuisance,spec)
    initial = model.initial()
    moments = j.g.joint(initial['posts'])
    mag_reference,_ = j.relevance(initial['a'],None,None)
    np.testing.assert_array_equal(refs['MAG'],mag_reference['MAG'][4][k.off_diagonal(20)])
    if prospective is None:
        history=j.i41.required(k.SOURCE,config['parent_j'],j.tag(item,nuisance)+'_ANALYTIC')
        want=history['posteriors'][('UNIFORM-600','initial')]
        actual=j.vb.update(moments,model.b,model.q,model.prior)[:2]
        for left,right in zip(actual,want):
            np.testing.assert_allclose(left,right,rtol=2e-8,atol=1e-8)
        j.i41.check_recovery(model.recovery(terminal['arrays']['a']),terminal['recovery'][0])
    return model,refs,{'P-INIT':(moments,initial['a'],initial['cov']),
                       'P-U600':(terminal['moments'],terminal['arrays']['a'],terminal['arrays']['cov'])}


def evidence_job(root,digest,config,item,nuisance,prospective=None,init_only=False):
    j.g.A.verify_threads()
    data=j.load_data(root,digest,config,item)
    model,refs,posteriors=references(root,config,item,nuisance,data,prospective=prospective)
    outputs={}
    for name,(moments,a,cov) in posteriors.items():
        if init_only and name!='P-INIT':
            continue
        print(f'41L evidence {j.tag(item,nuisance)} {name}',flush=True)
        outputs[name]=unit(root,digest,j.tag(item,nuisance)+'_'+name+'_EVIDENCE',
                           lambda:channels(moments,a,cov,model.b,model.q,refs))
    return outputs


def eligible_order(name, values):
    return order(values,positive=name in ('DANTZIG','GOMP'))


def alternate_rankings(scores):
    channels = {name:eligible_order(name,scores[name]) for name in (*NEW,'PATH','REPRO') if name in scores}
    full = [percentile(scores[name]) for name in ('DANTZIG','UQ-NORM','PATH','REPRO')
            if name in scores and np.isfinite(scores[name]).all() and len(channels[name])]
    if full:
        channels['CONSENSUS'] = order(np.mean(full,axis=0))
    return channels


def rescue_candidates(scores, budget, replacements, *, compact=False):
    """Return practical recipes, matched random controls, and valid candidate pools."""
    mag = order(scores['MAG'])
    chosen = mag[:budget]
    excluded = set(chosen)
    orders = alternate_rankings(scores)
    pools = {name:np.asarray([i for i in rank if i not in excluded],dtype=int) for name,rank in orders.items()}
    rotation = [iter(pools[name]) for name in NEW if name in pools]
    interleaved = []
    while rotation:
        following = []
        for entries in rotation:
            value = next((i for i in entries if i not in interleaved),None)
            if value is not None:
                interleaved.append(value)
                following.append(entries)
        rotation = following
    pools['ROUND-ROBIN'] = np.asarray(interleaved,dtype=int)
    for name,pool in pools.items():
        for r in replacements:
            if name in ('PATH','REPRO') and r!=4:
                continue
            label = f'{name}-TAIL-R{r}'
            yield label,name,r,'TAIL',chosen[-r:],pool
            if compact or budget<=10 or name not in ('UQ-NORM','PATH','REPRO'):
                continue
            candidate = scores[name]
            if not np.isfinite(candidate).all():
                continue
            joint = (percentile(scores['MAG'])+percentile(candidate))/2
            mutable = chosen[10:]
            removed = mutable[np.argsort(joint[mutable],kind='stable')[:r]]
            yield f'{name}-GUARD-R{r}',name,r,'GUARD',removed,pool


def precision_map(mag, removed, rescued, budget, architecture):
    ranking = order(mag)
    if len(removed) != len(rescued) or len(set(removed)) != len(removed) or len(set(rescued)) != len(rescued):
        raise ValueError('Replacement groups must be unique and budget preserving.')
    if not set(removed)<=set(ranking[:budget]) or set(rescued)&set(ranking[:budget]):
        raise ValueError('Rescue must add candidates outside the MAG protected set.')
    vacancies = [i for i in ranking[:budget] if i in removed]
    replacement = dict(zip(vacancies,rescued))
    prefix = [replacement.get(i,i) for i in ranking[:budget]]
    tail = [i for i in ranking[budget:] if i not in rescued]+vacancies
    ordered = np.asarray(prefix+tail,dtype=int)
    np.testing.assert_array_equal(np.sort(ordered),np.arange(len(mag)))
    encoded = np.zeros(len(mag))
    encoded[ordered] = np.arange(len(mag),0,-1,dtype=float)
    matrix = np.zeros((20,20))
    matrix[k.off_diagonal(20)] = encoded
    array = k.allocation(matrix,budget,300,architecture)
    np.testing.assert_allclose(np.sum(600.-array[k.off_diagonal(20)]),budget*300,atol=1e-7,rtol=0)
    return array


def precision_recall(labels,score):
    """Use complete tie blocks for precision-recall and average ranks for ROC."""
    indices=np.argsort(-score,kind='stable')
    sorted_values=score[indices]
    endpoints=np.flatnonzero(np.r_[sorted_values[1:]!=sorted_values[:-1],True])
    positives=int(labels.sum())
    counts=np.cumsum(labels[indices])[endpoints]
    recall=np.r_[0.,counts/positives]
    precision=np.r_[1.,counts/(endpoints+1)]
    ap=np.diff(recall)@precision[1:]
    auc=(rankdata(score,method='average')[labels].sum()-positives*(positives+1)/2)/(positives*(len(labels)-positives))
    return ap,auc,precision,recall


def structural_audit(data, item, nuisance, posterior, evidence):
    """Truth is used here for evaluation and for separately labeled oracle controls."""
    off = k.off_diagonal(20)
    truth = data['truth']['mask'] & off
    active = truth[off]
    quartile = j.strength_quartiles(data['truth']['A'],truth)[off]
    pairs = np.argwhere(off)
    scores = evidence['scores']
    mag = order(scores['MAG'])
    base = dict(item,nuisance=nuisance,posterior=posterior)
    began=perf_counter()
    pool_seconds=0.
    allocation_seconds=0.
    tables={name:[] for name in ('scores','rank','curve','budget','overlap','rescue_curve','union','strength',
                                 'geometry','rescue','pool','relief','assignment')}
    matrices={}
    rankings={method:eligible_order(method,value) for method,value in scores.items()}
    for method,values in scores.items():
        meta=dict(base,evidence=method)
        ranked=rankings[method]
        valid=np.isfinite(values)
        universe=valid if method.startswith('COND') else np.ones(len(active),dtype=bool)
        full=bool(valid.all())
        assess=bool((full or method.startswith('COND')) and 0<active[valid].sum()<valid.sum())
        ap,auc,precision,recall=(precision_recall(active[valid],values[valid]) if assess else
                                 (np.nan,np.nan,[],[]))
        tables['rank'].append(dict(meta,AUPRC=ap,AUROC=auc,eligible=len(ranked),universe=int(universe.sum()),
                                   rank_scope='conditional pool' if method.startswith('COND') else 'full' if full else 'partial',
                                   zero_ties=int(np.sum(values==0)),active_count=int(active[valid].sum())))
        if assess:
            tables['curve'].extend(dict(meta,recall=r,precision=p) for p,r in zip(precision,recall))
        rank=np.full(len(values),np.nan)
        rank[ranked]=np.arange(1,len(ranked)+1)
        tables['scores'].extend(dict(meta,target=int(i),source=int(l),score=values[g],
                                     rank=rank[g],available=np.isfinite(values[g]),active=bool(active[g]))
                                for g,(i,l) in enumerate(pairs))
        for b in SUPPORT_BUDGETS:
            if b<=len(ranked):
                found=int(active[ranked[:b]].sum())
                total=int(active[universe].sum())
                tables['budget'].append(dict(meta,b=b,TP=found,FP=b-found,FN=total-found,
                                              precision=found/b,recall=found/total,F1=2*found/(b+total)))
    for left,right in combinations(scores,2):
        a,b=rankings[left],rankings[right]
        common=np.isfinite(scores[left])&np.isfinite(scores[right])
        correlation=(spearmanr(scores[left][common],scores[right][common]).statistic
                     if common.sum()>2 and min(len(np.unique(scores[left][common])),len(np.unique(scores[right][common])))>1
                     else np.nan)
        for size in (10,20,40):
            if min(len(a),len(b))<size:
                continue
            p,q=set(a[:size]),set(b[:size])
            genuine=set(np.flatnonzero(active))
            tables['overlap'].append(dict(base,left=left,right=right,b=size,top_overlap=len(p&q),
                                          jaccard=len(p&q)/len(p|q),rank_correlation=correlation,
                                          genuine_shared=len(p&q&genuine),left_only=len((p-q)&genuine),
                                          right_only=len((q-p)&genuine),genuine_missed_both=len(genuine-(p|q))))
    similarity=evidence['group_coherence']
    for q,(i,l) in enumerate(pairs):
        same=np.flatnonzero(truth[i] & (np.arange(20)!=l))
        true_norm=np.linalg.norm(data['truth']['A'][:,i,l])
        tables['geometry'].append(dict(base,target=i,source=l,active=active[q],strength_quartile=quartile[q],
                                       true_norm=true_norm,max_active_coherence=similarity[l,same].max() if len(same) else np.nan,
                                       attenuation=evidence['geometry']['group_magnitude'][q]/true_norm if true_norm else np.nan,
                                       **{key:value[q] for key,value in evidence['geometry'].items()}))
    for b in (10,20,40):
        pool_started=perf_counter()
        initial=mag[:b]
        outside=mag[b:]
        keep=set(initial)
        missing=int(active.sum()-active[initial].sum())
        pools={name:np.array([idx for idx in ranks if idx not in keep],dtype=int) for name,ranks in rankings.items()}
        for num in range(20):
            seed=int(np.random.SeedSequence([411101,item['seed'],b,num]).generate_state(1)[0])
            pools[f'RANDOM-{num+1:02d}']=np.random.default_rng(seed).permutation(outside)
        pool_seconds+=perf_counter()-pool_started
        for method,candidates in pools.items():
            for size in POOL_BUDGETS:
                if size>len(candidates):
                    continue
                top=candidates[:size]
                hit=int(active[top].sum())
                random_seed=(int(np.random.SeedSequence([411101,item['seed'],b,int(method.split('-')[1])-1])
                                 .generate_state(1)[0]) if method.startswith('RANDOM-') else None)
                tables['rescue_curve'].append(dict(base,evidence=method,b=b,k=size,random_seed=random_seed,
                                                   false_negatives=missing,rescued=hit,rescue_precision=hit/size,
                                                   rescue_recall=hit/missing if missing else np.nan))
                if method.startswith('RANDOM-'):
                    continue
                for q in (1,2,3,4):
                    tables['strength'].append(dict(base,evidence=method,b=b,k=size,quartile=q,
                                                   rescued=int(np.sum(quartile[top]==q)),
                                                   eligible=int(np.sum(quartile[outside]==q))))
        for size in POOL_BUDGETS:
            subsets={name:set(candidates[:size]) for name,candidates in pools.items()
                     if not name.startswith('RANDOM-') and name!='MAG'}
            subsets['ALL']=set().union(*subsets.values())
            for name,extra in subsets.items():
                union=keep|extra
                tables['union'].append(dict(base,evidence=name,b=b,k=size,candidates=len(union),
                                            genuine=int(active[list(union)].sum()),false_negatives=int(active[list(extra)].sum()),
                                            attainable=min(b,int(active[list(union)].sum()))))
        replacements=(2,4,6) if b==20 else (4,)
        allocated=perf_counter()
        before_maps={arch:precision_map(scores['MAG'],[],[],b,arch) for arch in ('BINARY','TAPER')}
        allocation_seconds+=perf_counter()-allocated
        for arch,array in before_maps.items():
            meta=dict(base,method='NO-RESCUE',recipe='NO-RESCUE',evidence='MAG',b=b,r=0,
                      removal='NONE',architecture=arch,control='no_rescue')
            spec=k.registered_spec('NO-RESCUE',array,'baseline',300,budget=b)
            relief,edges=k.relief_audit(data,spec,meta)
            tables['relief'].append(relief)
            tables['assignment'].extend(edges)
            tp=int(active[initial].sum())
            tables['rescue'].append(dict(meta,status='PASS',TP_ADD=0,TP_LOST=0,gain=0,before=tp,after=tp,
                                         D=spec['D'],kappa_A=relief['kappa_A'],kappa_gain=0.,
                                         precision_sha256=spec['precision_sha256'],seconds=0.))
        for label,method,r,removal,removed,pool in rescue_candidates(scores,b,replacements,compact=b!=20):
            meta=dict(base,recipe=label,evidence=method,b=b,r=r,removal=removal)
            if len(pool)<r:
                tables['rescue'].append(dict(meta,method=label,architecture='BINARY',control='practical',status='INSUFFICIENT_POOL'))
                continue
            started=perf_counter()
            candidates=[(label,'practical',removed,pool[:r],None),
                        ('MAG-TAIL-EXTENSION','mag_tail',removed,outside[:r],None)]
            for draw in range(20):
                seed=int(np.random.SeedSequence([411102,item['seed'],b,r,draw]).generate_state(1)[0])
                random=np.random.default_rng(seed).choice(outside,r,replace=False)
                candidates.append(('RANDOM-RESCUE','random',removed,random,seed))
            for name,channel in (('ORACLE-RESCUE',outside),('ORACLE-CANDIDATE-POOL-RESCUE',pool[:2*b])):
                false=initial[~active[initial]][::-1]
                oracle_add=channel[active[channel]]
                n=min(r,len(false),len(oracle_add))
                candidates.append((name,'oracle' if name=='ORACLE-RESCUE' else 'oracle_pool',
                                   false[:n],oracle_add[:n],None))
                tables['pool'].append(dict(meta,method=name,pool_size=len(channel),feasible_swaps=n,
                                            attainable=int(active[initial].sum())+n))
            for name,control,drop,add,seed in candidates:
                tp,lost=int(active[add].sum()),int(active[drop].sum())
                initial_tp=int(active[initial].sum())
                for arch in ('BINARY','TAPER'):
                    allocated=perf_counter()
                    array=precision_map(scores['MAG'],drop,add,b,arch)
                    allocation_seconds+=perf_counter()-allocated
                    key=(posterior,b,label,arch)
                    if control=='practical':
                        matrices[key]=dict(map=array,removed=drop,added=add,evidence=method,removal=removal,r=r)
                    spec=k.registered_spec(name,array,'rescue',300,budget=b)
                    rel=dict(meta,method=name,architecture=arch,control=control,precision_sha256=spec['precision_sha256'])
                    old=np.where(off,600.-before_maps[arch],0.)
                    new=np.where(off,600.-array,0.)
                    retained=np.array([idx for idx in initial if idx not in drop and active[idx]],dtype=int)
                    retained_change=np.sum((new[off]-old[off])[retained])
                    tables['rescue'].append(dict(rel,status='PASS',random_seed=seed,actual_swaps=len(add),TP_ADD=tp,TP_LOST=lost,
                                                 inactive_added=len(add)-tp,inactive_removed=len(drop)-lost,gain=tp-lost,
                                                 before=initial_tp,after=initial_tp+tp-lost,before_precision=initial_tp/b,
                                                 after_precision=(initial_tp+tp-lost)/b,before_recall=initial_tp/active.sum(),
                                                 after_recall=(initial_tp+tp-lost)/active.sum(),
                                                 weak_added=int(np.sum(quartile[add]==1)),D=spec['D'],
                                                 kappa_A=new[truth].sum()/(active.sum()*300.),
                                                 kappa_gain=(new[truth]-old[truth]).sum()/(active.sum()*300.),
                                                 retained_active_relief_change=retained_change,
                                                 drop_indices='|'.join(map(str,drop)),add_indices='|'.join(map(str,add)),
                                                 seconds=perf_counter()-started))
                    if control in ('practical','mag_tail','oracle','oracle_pool'):
                        relief,edges=k.relief_audit(data,spec,rel)
                        tables['relief'].append(relief)
                        if control=='practical':
                            tables['assignment'].extend(edges)
    evidence_rows={name:[dict(base,**row) for row in evidence[name]]
                   for name in ('dantzig','dantzig_groups','gomp','validation')}
    return dict(**tables,**evidence_rows,matrices=matrices,evidence_seconds=evidence['seconds'],
                timing=dict(base,candidate_pool_seconds=pool_seconds,precision_allocation_seconds=allocation_seconds,
                            support_audit_seconds=perf_counter()-began))

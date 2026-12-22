"""41C case execution from the frozen 41A and 41B archives."""
from time import perf_counter

from src.stats import sparse41_study as previous
from src.stats import anchored41 as model, greedy41 as greedy, greedy41_study as baseline
from src.utils.qshrink38_io import unit
import numpy as np

SOURCE = previous.native('results/experiment_41b_posterior_aware_greedy')
CORE = [('PRUNE',0.),('FULL-REFIT',0.)]+[('DAMPED-REFIT',v) for v in model.ETAS]
CORE += [(method,v) for method in ('RIDGE-REFIT','ANCHORED-REFIT') for v in model.ALPHAS]


def load(config,root,name,which):
    return baseline.read({'parent':config[which]},root,name)


def sources(config,parent,item,sweep):
    name = previous.key(item)
    if item['kind']=='archived':
        trial = previous.data_for(previous.ROOT,config['parent_a'],parent,item)
        state = previous.historical(parent,previous.archive_name(item,sweep))
    else:
        trial = load(config,previous.ROOT,name+'_DATA','parent_a')
        state = load(config,previous.ROOT,f'{name}_FIT_{sweep:03d}','parent_a')
    gc = load(config,previous.ROOT,name+'_TRUE_GC','parent_a')
    return name,trial,state['param'],gc


class Comparison:
    def __init__(self,config,item,sweep,param,truth,true_gc):
        self.config,self.param,self.truth,self.true_gc = config,param,truth,true_gc
        self.a,self.q = param['A'],param['Q']
        p,m,_ = self.a.shape
        self.theta = param['Theta'].reshape(m,-1)
        self.true_theta = truth['Theta_true'].reshape(m,-1)
        if not np.array_equal(self.q,np.diag(np.diag(self.q))) or np.min(np.diag(self.q))<=0:
            raise ValueError('41C restricted row solves require positive diagonal checkpoint Q')
        self.off = ~np.eye(m,dtype=bool)
        self.active = truth['mask']&self.off
        self.n = len(truth['x'])-p
        self.meta = dict(item,sweep=sweep,Mx=m,My=len(truth['C']),T=len(truth['x']),p=p,N_eff=self.n)
        self.cache,self.rows,self.arrays,self.diagnostics = {},[],[],[]

    def objective(self,rep,a,theta):
        g,h,k = rep
        w = np.column_stack([np.hstack(a),theta])
        loss = np.diag(k)-2*np.sum(w*h,axis=1)+np.sum((w@g)*w,axis=1)
        return .5*self.n*np.sum(loss/np.diag(self.q))

    def record(self,rep,meta,a,theta,support,start,ls,penalty=0.,expected=None):
        began = perf_counter()
        token = a.tobytes()
        if token not in self.cache:
            corrected,pre,post,factor = greedy.stable(a)
            gc = {} if corrected is None else baseline.gc_metrics(corrected,self.q,self.true_gc,self.active,self.off,self.config)
            self.cache[token] = corrected,pre,post,factor,gc
        corrected,pre,post,factor,gc = self.cache[token]
        if expected is not None:
            old,old_row = expected
            if old is None or corrected is None:
                assert old is None and corrected is None
            else:
                np.testing.assert_allclose(corrected,old,rtol=2e-9,atol=2e-10)
                for field in ('GC_AUPRC','GC_NRMSE'):
                    np.testing.assert_allclose(gc[field],old_row[field],atol=2e-9,rtol=2e-9)
            np.testing.assert_allclose(self.objective(rep,a,theta),old_row['objective_raw'],rtol=2e-9,atol=2e-9)
        if corrected is not None:
            np.testing.assert_array_equal(corrected[:,self.off&~support],0.)
            np.testing.assert_array_equal(corrected[:,~self.off],a[:,~self.off])
        assessed = a if corrected is None else corrected
        values = baseline.metrics(assessed,self.truth['A'],support,self.active,self.off)
        delta = (assessed-start)[:,support]
        raw = (a-start)[:,support]
        unrestricted = (ls-start)[:,support]
        true_update = (self.truth['A']-start)[:,support]
        def cosine(u,v):
            denom = np.linalg.norm(u)*np.linalg.norm(v)
            return np.sum(u*v)/denom if denom else None
        objective = self.objective(rep,a,theta)
        info = dict(self.meta,**meta,**values,**gc,objective_original=self.objective(rep,self.a,self.theta),
            objective_raw=objective,objective_final=self.objective(rep,assessed,theta),
            penalty=penalty,regularized_objective_raw=objective+penalty,
            radius_before=pre,radius_after=post,cross_scale=factor,
            correction_steps=int(-np.log2(factor)) if factor else None,
            correction_norm=np.linalg.norm(a-corrected) if corrected is not None else None,
            status='INFEASIBLE' if corrected is None else 'CORRECTED' if factor<1 else 'OK',
            raw_update_norm=np.linalg.norm(raw),realized_update_norm=np.linalg.norm(delta),
            relative_update_norm=np.linalg.norm(delta)/max(np.linalg.norm(start[:,support]),1e-30),
            unrestricted_update_norm=np.linalg.norm(unrestricted),alignment_LS=cosine(delta,unrestricted),
            alignment_true=cosine(delta,true_update),cross_relative_error=np.sqrt(values['cross_SSE'])/np.linalg.norm(self.truth['A'][:,self.off]),
            Q_relative_error=np.linalg.norm(self.q-self.truth['Q'])/np.linalg.norm(self.truth['Q']),
            B_relative_error=np.linalg.norm(theta-self.true_theta)/max(np.linalg.norm(self.true_theta),1e-30),
            negligible_groups=int(np.sum(support & (np.linalg.norm(assessed,axis=0)<1e-12))),
            runtime=perf_counter()-began)
        self.rows.append(info)
        self.arrays.append((meta,support,corrected))

    def fit(self,rep,meta,support,methods,expected=None):
        g,h,_ = rep
        p,m,_ = self.a.shape
        z = p*m
        fixed = np.column_stack([np.hstack(self.a)*np.tile(np.eye(m),(1,p)),self.theta])
        cross = h[:,:z]-fixed@g[:,:z]
        estimates,start,etas,penalties,directions = model.path(g[:z,:z],cross,self.a,self.truth['A'],
            support,np.diag(self.q),self.n,methods)
        ls = estimates.get(('FULL-REFIT',0.),start)
        for (method,value),candidate in estimates.items():
            alpha = value if method in ('ANCHORED-REFIT','RIDGE-REFIT','DENSE-ANCHORED','MATCHED-DAMPED') else None
            eta = etas[value] if method=='MATCHED-DAMPED' else value if method=='DAMPED-REFIT' else None
            params = dict(meta,method=method,alpha=alpha,eta=eta,
                          nuisance='FIXED-ESTIMATED',refit_objective='Q-weighted fixed nuisance')
            self.record(rep,params,candidate,self.theta,support,start,ls,penalties.get((method,value),0.),
                        expected if method=='FULL-REFIT' else None)
        self.diagnostics.extend(dict(self.meta,**meta,**r) for r in directions)

    def result(self):
        return dict(rows=self.rows,arrays=self.arrays,diagnostics=self.diagnostics)


def primary(config,parent,item,sweep):
    name,trial,param,gc = sources(config,parent,item,sweep)
    saved = load(config,previous.ROOT,f'{name}_S{sweep:03d}','parent_a')
    historical = load(config,SOURCE,f'{name}_S{sweep:03d}','parent_b')
    compare = Comparison(config,item,sweep,param,trial['data'],gc)
    arrays = historical['arrays']
    old_rows = historical['rows']
    assert len(arrays)==len(old_rows)
    artifact = saved['estimate'][-1]
    rep = tuple(artifact[k] for k in ('gram','cross','response'))
    for (identifier,mask,old),row in zip(arrays,old_rows):
        method,screen = identifier['method'],identifier['screening']
        if identifier['representation']!='EST-POST' or identifier['ridge_fraction']!=0:
            continue
        np.testing.assert_equal(mask.shape,compare.off.shape)
        assert not (mask&~compare.off).any()
        if method=='CHECKPOINT':
            compare.record(rep,dict(representation='EST-POST',support_method='CHECKPOINT',budget_mode='checkpoint',
                budget=None,method='CHECKPOINT',alpha=None,eta=None,nuisance='FIXED-ESTIMATED',refit_objective='checkpoint'),
                compare.a,compare.theta,mask,compare.a,compare.a,expected=(old,row))
            continue
        if (method,screen) not in (('MAG-REFIT','RAW'),('GOMP','EXOG'),('GOMP','BOTH'),('ORACLE-SUPPORT','RAW')):
            continue
        selection = 'MAG' if method=='MAG-REFIT' else 'GOMP-'+screen if method=='GOMP' else method
        meta = dict(representation='EST-POST',support_method=selection,
                    budget_mode=identifier['budget_mode'],budget=identifier['budget'])
        middle = str(config['budgets'][item['kind']][1])
        methods = CORE
        if identifier['budget_mode']=='fixed' and identifier['budget']!=middle and selection!='MAG':
            methods = [('PRUNE',0.),('FULL-REFIT',0.)]+[('ANCHORED-REFIT',alpha) for alpha in model.ALPHAS]
        compare.fit(rep,meta,mask,methods,expected=(old,row))
    if item['kind']=='archived' and sweep==10:
        compare.fit(rep,dict(representation='EST-POST',support_method='DENSE',budget_mode='dense',budget=None),
                    compare.off,[('DENSE-ANCHORED',alpha) for alpha in model.MATCH])
    return compare.result()


def mismatch(config,parent,item,sweep):
    name,trial,param,gc = sources(config,parent,item,sweep)
    compare = Comparison(config,item,sweep,param,trial['data'],gc)
    oracle = load(config,previous.ROOT,name+'_ORACLE','parent_a')
    post = load(config,previous.ROOT,f'{name}_S{sweep:03d}','parent_a')['estimate'][-1]
    for rep_name,artifact in zip(('ORACLE-X','ORACLE-POST','EST-POST'),[*oracle,post]):
        rep = tuple(artifact[k] for k in ('gram','cross','response'))
        start = compare.a * (compare.active|~compare.off)
        for treatment in ('FIXED-ESTIMATED','PROFILE-EXOG','PROFILE-BOTH','FIXED-TRUE-NUISANCE'):
            full = None
            for alpha in (0.,.1,1.,10.):
                a,theta,diag = model.nuisance_fit(*rep[:2],compare.a,compare.theta,compare.truth['A'],
                    compare.true_theta,compare.active,np.diag(compare.q),compare.n,treatment,alpha)
                if full is None:
                    full = a
                meta = dict(representation=rep_name,support_method='ORACLE-SUPPORT',budget_mode='oracle-support',
                    budget=None,method='FULL-REFIT' if not alpha else 'ANCHORED-REFIT',alpha=alpha,
                    eta=None,nuisance=treatment,refit_objective='Q-weighted restricted nuisance diagnostic')
                penalty = .5*sum(row['lambda_actual']*np.linalg.norm((a-start)[:,i,compare.active[i]])**2
                                  for i,row in enumerate(diag))
                compare.record(rep,meta,a,theta,compare.active,start,full,penalty)
                compare.diagnostics.extend(dict(compare.meta,**meta,**row) for row in diag)
    return compare.result()


def maturation(root,digest,config,parent,item):
    name,trial,param,gc = sources(config,parent,item,3)
    obs,data = trial['observed'],trial['data']
    post = None
    trajectory, rows, arrays, diagnostics = [],[],[],[]
    for step in range(3,21):
        if step>3:
            def advance():
                nonlocal post
                if post is None:
                    post = previous.smooth(obs,param,previous.resource_guard)
                updated,post,_,rejected = previous.full_sweep(obs,param,post,'FWL',parent['numerical'],previous.resource_guard)
                return dict(param=updated,rejected=rejected)
            new = unit(root,digest,f'{name}_BASE_{step:03d}',advance)
            param = new['param']
        if step not in (3,5,10,20):
            continue
        def diagnose():
            mean,_,rep,_,likelihood,_ = previous.post_representations(obs,param,previous.features(obs),previous.resource_guard)
            if step==3:
                saved = load(config,previous.ROOT,f'{name}_S003','parent_a')['estimate'][-1]
                for value,key in zip(rep,('gram','cross','response')):
                    np.testing.assert_allclose(value,saved[key],rtol=2e-7,atol=2e-9)
            compare = Comparison(config,item,step,param,data,gc)
            return maturation_diagnostics(compare,rep,mean,likelihood,step)
        result = unit(root,digest,f'{name}_MAT_{step:03d}',diagnose)
        trajectory.extend(result['trajectory'])
        rows.extend(result['rows'])
        arrays.extend(result['arrays'])
        diagnostics.extend(result['diagnostics'])
    return dict(trajectory=trajectory,rows=rows,arrays=arrays,diagnostics=diagnostics)


def maturation_diagnostics(compare,rep,mean,likelihood,step):
    g,h,_ = rep
    p,m,_ = compare.a.shape
    z = p*m
    groups = greedy.columns(p,m)
    exog = np.arange(z,len(g))
    a = np.hstack(compare.a)
    fixed = np.column_stack([a*np.tile(np.eye(m),(1,p)),compare.theta])
    degrees = compare.active.sum(axis=1)
    score_rows = []
    for mode in ('RAW','EXOG','BOTH'):
        score = np.zeros((m,m))
        retention = []
        selected = np.zeros((m,m),bool)
        selections = {budget:np.zeros((m,m),bool) for budget in ('oracle-cardinality','4')}
        for i in range(m):
            sources = np.flatnonzero(compare.off[i])
            ids = groups[sources]
            nuisance = {'RAW':[],'EXOG':exog,'BOTH':np.r_[groups[i],exog]}[mode]
            gram,rhs = greedy.screening(g,h[i],fixed[i],ids,nuisance)
            local = np.arange(len(rhs)).reshape(-1,p)
            score[i,sources] = greedy.score(gram,rhs-gram@a[i,ids.ravel()],local)
            retention.append(np.trace(gram)/np.diag(g)[ids.ravel()].sum())
            selected[i,sources[np.argsort(-score[i,sources],kind='stable')[:degrees[i]]]] = True
            if step in (10,20) and mode!='RAW':
                order,_ = greedy.pursuit(gram,rhs,p,max(degrees[i],4))
                for budget,mask in selections.items():
                    mask[i,sources[order[:degrees[i] if budget=='oracle-cardinality' else 4]]] = True
        ap,auc = greedy.ranking(compare.active[compare.off],score[compare.off])
        target_auc = [greedy.ranking(compare.active[i,compare.off[i]],score[i,compare.off[i]])[1]
                      for i in range(m) if degrees[i]]
        # Baseline GC is calculated once and reused across screening views.
        if not score_rows:
            checkpoint = baseline.metrics(compare.a,compare.truth['A'],(np.linalg.norm(compare.a,axis=0)>0)&compare.off,
                                      compare.active,compare.off)
            checkpoint.update(baseline.gc_metrics(compare.a,compare.q,compare.true_gc,compare.active,compare.off,compare.config))
        tp = (selected&compare.active).sum()
        score_rows.append(dict(compare.meta,screening=mode,score_AUPRC=ap,score_AUROC=auc,
            target_AUROC=np.nanmean(target_auc),retained_cross_energy=np.mean(retention),
            score_precision=tp/max(selected.sum(),1),score_recall=tp/max(compare.active.sum(),1),
            state_NRMSE=np.linalg.norm(mean-compare.truth['x'])/np.linalg.norm(compare.truth['x']-compare.truth['x'].mean(axis=0)),
            Q_relative_error=np.linalg.norm(compare.q-compare.truth['Q'])/np.linalg.norm(compare.truth['Q']),
            observed_loglik=likelihood,**checkpoint))
        if step in (10,20):
            if mode=='RAW':
                mask = (np.linalg.norm(compare.a,axis=0)>0)&compare.off
                compare.record(rep,dict(representation='EST-POST',support_method='CHECKPOINT',budget_mode='checkpoint',
                    budget=None,method='CHECKPOINT',alpha=None,eta=None,nuisance='FIXED-ESTIMATED',refit_objective='checkpoint'),
                    compare.a,compare.theta,mask,compare.a,compare.a)
                for budget,selection in selections.items():
                    for i in range(m):
                        axis = np.flatnonzero(compare.off[i])
                        coeff = np.linalg.norm(compare.a[:,i,axis],axis=0)
                        selection[i,axis[np.argsort(-coeff,kind='stable')[:degrees[i] if budget=='oracle-cardinality' else 4]]] = True
                selections['oracle-support'] = compare.active
            for budget,selection in selections.items():
                selector = ('ORACLE-SUPPORT' if budget=='oracle-support' else 'MAG') if mode=='RAW' else 'GOMP-'+mode
                methods = [('FULL-REFIT',0.)] if selector=='ORACLE-SUPPORT' else [('PRUNE',0.)]
                methods += [('ANCHORED-REFIT',alpha) for alpha in model.MATCH]
                compare.fit(rep,dict(representation='EST-POST',support_method=selector,budget_mode=budget if budget!='4' else 'fixed',
                    budget=budget),selection,methods)
    return dict(compare.result(),trajectory=score_rows)


def execute(root,digest,config,parent,item,sweep,component):
    previous.verify_threads()
    previous.resource_guard()
    key = f'{previous.key(item)}_{component}_S{sweep:03d}'
    def calculate():
        start = perf_counter()
        if component=='primary':
            result = primary(config,parent,item,sweep)
        elif component=='nuisance':
            result = mismatch(config,parent,item,sweep)
        else:
            result = maturation(root,digest,config,parent,item)
        return dict(result,wall=perf_counter()-start)
    return unit(root,digest,key,calculate)['wall']

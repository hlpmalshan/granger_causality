"""Recency weights in the 41M shared-A variational objective."""
from time import perf_counter

import numpy as np

from src.stats import adaptive41n as n

m, j, k = n.m, n.j, n.k
g, vb = j.g, j.vb
OFF = n.OFF
W = n.W
FACTORS = (50, 80, 95)
POOL = ('POOL-ROLLING-K5', 'POOL-EWMA-050', 'POOL-EWMA-080')
BASELINES = {'LOCAL-MAG': 'LOCAL-MAG', 'RANK-FIXED-K5': 'CONTEXT-FIXED-K5',
             'RANK-ROLLING-K5': 'CONTEXT-ROLLING-K5',
             **{f'RANK-EWMA-{i:03d}': f'EWMA-{i:03d}' for i in FACTORS}}


def weight_schedule(count):
    """The first five entries are completed history, index five is the first target."""
    if count < 5:
        raise ValueError('Five completed context windows are required')
    fixed = np.r_[np.ones(5), np.zeros(count-5)]
    ewma = {}
    for i in FACTORS:
        decay = i / 100
        weights = fixed.copy()
        for t in range(5, count):
            weights *= decay
            weights[t] = 5*(1-decay)
        ewma[f'{i:03d}'] = weights
    return dict(fixed=fixed, rolling=np.r_[np.zeros(max(0,count-6)), np.ones(5), 0.] if count>5 else fixed,
                ewma=ewma)


def weighted_joint(posts, weights):
    """Power weights multiply complete window contributions, including entropy."""
    return dict(stats={key:sum(w*p['stats'][key] for w,p in zip(weights,posts))
                       for key in g.MOMENTS},
                **{key:sum(w*p[key] for w,p in zip(weights,posts)) for key in g.SCALARS})


def fixed_moment_ewma(posts, factor):
    keys = g.MOMENTS
    average = g.pools(posts[:5])
    for post in posts[5:]:
        average = {key:factor*average[key]+5*(1-factor)*post['stats'][key] for key in keys}
    return average


def rank_baselines(magnitudes):
    ranks = np.stack([m.rank(values) for values in magnitudes])
    fixed = ranks[:min(5,len(ranks)-1)].mean(axis=0)
    scores = {'LOCAL-MAG':ranks[-1], 'RANK-FIXED-K5':fixed,
              'RANK-ROLLING-K5':ranks[max(0,len(ranks)-6):-1].mean(axis=0)}
    for i in FACTORS:
        decay = i/100
        score = fixed.copy()
        for rank in ranks[min(5,len(ranks)-1):]:
            score = decay*score+(1-decay)*rank
        scores[f'RANK-EWMA-{i:03d}']=score
    return scores


class WeightedFit:
    """The shared 41M optimizer with one power weight per trial and one A prior."""

    def __init__(self, trials, param, weights, config, warm=None):
        weights = np.asarray(weights,dtype=float)
        if weights.shape!=(len(trials),) or not np.all(np.isfinite(weights)) or np.any(weights<0) or not weights.sum()>0:
            raise ValueError('Invalid temporal weights')
        self.trials = [trial for trial,w in zip(trials,weights) if w>0]
        self.weights = weights[weights>0]
        self.param, self.config, self.warm = param, config, warm
        self.b = param['Theta'].reshape(20,-1)
        process = param['Q']
        self.q = np.diag(process)
        if not np.array_equal(process,np.diag(self.q)) or self.q.min()<=0:
            raise ValueError('Invalid frozen process covariance')
        self.N = sum(w*len(t['phi']) for w,t in zip(self.weights,self.trials))
        self.prior = np.tile(j.uniform(20,600),(1,5))
        self.nuisance = 'estimated'
        self.spec = {'precision_sha256': j.array_hash(self.prior)}

    def initial(self):
        if self.warm is None:
            a = np.hstack(self.param['A'])
            first = g.state_list(self.trials[:1],self.b,a,self.q,None,False)
            prior = np.tile(j.uniform(20,100),(1,5))
            _,cov,_ = vb.update(first[0],self.b,self.q,prior)
            posts = g.state_list(self.trials,self.b,a,self.q,cov,False)
        else:
            a,cov = self.warm
            posts = g.state_list(self.trials,self.b,a,self.q,cov,True)
        objective = vb.elbo(weighted_joint(posts,self.weights),a,cov,self.b,self.q,self.prior)
        ll = self.likelihood(a) if self.warm is not None else self.weights@[p['log_partition'] for p in posts]
        return dict(a=a,cov=cov,posts=posts,elbo=objective,ll=ll,streak=0,converged=False,
                    rows=[dict(iteration=0,ELBO=objective,observed_likelihood=ll)])

    def likelihood(self,a):
        return self.weights@list(g.likelihood(self.trials,a,5,self.b,self.q))

    def step(self, old, iteration, full=False):
        start = perf_counter()
        a,cov = old['a'],old['cov']
        posts = g.state_list(self.trials,self.b,a,self.q,cov,True)
        current = weighted_joint(posts,self.weights)
        before = weighted_joint(old['posts'],self.weights)
        state_objective = vb.elbo(current,a,cov,self.b,self.q,self.prior)
        new_a,new_cov,_ = vb.update(current,self.b,self.q,self.prior)
        objective = vb.elbo(current,new_a,new_cov,self.b,self.q,self.prior)
        if min(state_objective-old['elbo'],objective-state_objective)<-1e-8*max(abs(old['elbo']),1.):
            raise ArithmeticError(f'Weighted Full VB objective decreased at sweep {iteration}')
        ll = self.likelihood(new_a)
        relative = g.previous.relative
        mean = relative(new_a,a)
        covariance = relative(new_cov,cov)
        moment = max(relative(current['stats'][key],before['stats'][key]) for key in ('S_XX','S_Xx','S_xx'))
        state = np.sqrt(sum(w*np.sum((x['mean']-y['mean'])**2)
                            for w,x,y in zip(self.weights,posts,old['posts']))/
                        max(sum(w*np.sum(x['mean']**2) for w,x in zip(self.weights,old['posts'])),1e-30))
        change = abs(objective-old['elbo'])/self.N
        ll_change = abs(ll-old['ll'])/self.N
        streak = old['streak']+1 if max(mean,covariance,moment,state)<1e-4 and max(change,ll_change)<1e-5 else 0
        row = dict(iteration=iteration,ELBO=objective,observed_likelihood=ll,mean_change=mean,
                   covariance_change=covariance,moment_change=moment,state_change=state,
                   elbo_change_per_T=change,likelihood_change_per_T=ll_change,sweep_seconds=perf_counter()-start)
        return dict(a=new_a,cov=new_cov,posts=posts,elbo=objective,ll=ll,streak=streak,
                    converged=iteration>=100 and streak>=10,rows=[row])


def geometry(gram, q, prior):
    gram = vb.sym(gram)
    eigenvalues = np.linalg.eigvalsh(gram)
    tolerance = 100*np.finfo(float).eps*max(1.,eigenvalues[-1])
    if eigenvalues[0] < -tolerance:
        raise ArithmeticError('Non-PSD pooled expected Gram')
    scale = np.sqrt(np.maximum(np.diag(gram),tolerance))
    correlation = gram/scale[:,None]/scale[None,:]
    np.fill_diagonal(correlation,0.)
    penalized = np.linalg.eigvalsh(gram[None]/q[:,None,None]+np.eye(len(gram))[None]*prior[:,None,:])
    inverse = np.linalg.pinv(gram,hermitian=True)
    conditional = [np.linalg.eigvalsh(np.linalg.pinv(inverse[np.ix_(ix,ix)],hermitian=True))[0]
                   for ix in m.l.greedy.columns(5,20)]
    return dict(eigenvalues=eigenvalues,rank=int(np.sum(eigenvalues>tolerance)),
                minimum_eigenvalue=eigenvalues[0],condition=eigenvalues[-1]/max(eigenvalues[0],tolerance),
                max_regularized_condition=np.max(penalized[:,-1]/penalized[:,0]),
                mutual_coherence=np.max(np.abs(correlation)),minimum_conditional_group_eigenvalue=min(conditional))


def pooled_fit(root,digest,config,name,trials,param,weights,warm=None,heartbeat=None):
    started = perf_counter()
    model = WeightedFit(trials,param,weights,config,warm)
    state,history,seconds = k.rolling_fit(root,digest,model,name,config['pool_budget'],
                                         heartbeat or (lambda _:None),config['block'])
    extraction_start = perf_counter()
    gram = weighted_joint(state['posts'],model.weights)['stats']['S_XX']
    geom = geometry(gram,model.q,model.prior)
    relevance_start = perf_counter()
    relevance = np.linalg.norm(j.groups(state['a']),axis=-1)[OFF]
    return dict(a=state['a'],cov=state['cov'],MAG=relevance,geometry=geom,seconds=seconds,
                iteration=history[-1]['iteration'],converged=state['converged'],
                extraction_seconds=relevance_start-extraction_start,
                relevance_seconds=perf_counter()-relevance_start,total_seconds=perf_counter()-started,
                final_ELBO=state['elbo'])

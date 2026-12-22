"""Independent Rank-EWMA-080 fits and frozen 41X moment inputs."""
from time import perf_counter

import numpy as np

from experiments.experiment_41o import downstream, structure
from experiments.experiment_41x import study as x
from src.stats import adaptive41n as n
from src.utils.qshrink38_io import unit

w,u,r,p,qrun=x.w,x.u,x.r,x.p,x.qrun
PARTITIONS={'TRAIN':(370122,370123,370124),'VALIDATION':(370125,), 'CONFIRMATION':(370126,370127)}
WINDOWS={'N0':(6000,), 'N2-04':(6000,8000), 'N2-08':(6000,11000)}
ARCHIVED=(370122,370123)


def jobs(partition):
    return [dict(seed=seed,rho=rho,scenario=scenario,window_end=stop,partition=partition)
            for seed in PARTITIONS[partition] for rho in (0.,.95) for scenario,stops in WINDOWS.items() for stop in stops]


def stream_inputs(root,digest,config,meta):
    seed,rho,scenario,stop=[meta[k] for k in ('seed','rho','scenario','window_end')]
    item=dict(seed=seed,rho=rho,stage=meta['partition'].lower(),kind='archived' if seed in ARCHIVED else 'fresh')
    label=f'{n.j.g.label(item)}_{scenario}'
    if seed in ARCHIVED:
        stream=structure.archive_unit(config,label+'_STREAM')
        original=structure.archive_unit(config,label+'_STRUCTURE')
        def probe(start):
            return structure.archive_unit(config,f'{label}_PROBE{start:05d}')
    else:
        truth=unit(root,digest,f'NETWORK_{seed}',lambda:n.archive_model(config,item,True))
        stream=unit(root,digest,label+'_STREAM',lambda:n.simulate(truth,item,scenario,config['initializer']))
        original=None
        def probe(start):
            return unit(root,digest,f'{label}_PROBE{start:05d}',
                        lambda:n.m.context_initial(n.window(stream,start,start+1000),config))
    if any(stream['meta'][k]!=meta[k] for k in ('seed','rho','scenario')):
        raise ValueError('Structural stream identity mismatch')
    if stream['C'].shape!=(40,20) or stream['truth']['A'].shape!=(5,20,20) or stream['prehistory'].shape[0]!=20:
        raise ValueError('Archived model geometry mismatch')
    template=structure.archive_unit(config,'370121_r000_N0_STREAM')
    for key in ('C','R'):
        np.testing.assert_array_equal(stream[key],template[key])
    ranks=[n.m.rank(probe(start)['MAG']) for start in range(0,stop,1000)]
    current=np.mean(ranks[:5],axis=0)
    history=[]
    for index in range(5,len(ranks)):
        current=.8*current+.2*ranks[index]
        spec=n.m.allocate(current,20,'BINARY','RANK-EWMA-080')
        if index<len(ranks)-1:
            history.append(spec['map']<600)
    if original is not None:
        archived=original['maps'][stop,'EWMA-080']
        np.testing.assert_array_equal(spec['map'],archived['map'])
        if spec['precision_sha256']!=archived['precision_sha256']:
            raise ValueError('Rank-EWMA-080 replay checksum mismatch')
    confidence=np.mean(history,axis=0) if history else np.full((20,20),.5)
    rank=np.zeros((20,20)); rank[n.OFF]=current
    return item,stream,spec,confidence,rank


def prepare(root,digest,config,meta,fit=True):
    item,stream,spec,confidence,rank=stream_inputs(root,digest,config,meta)
    token=qrun.token(meta)
    stop=meta['window_end']
    _,data=downstream.load_target(root,digest,config,item,meta['scenario'],stop)
    manifest=dict(meta,network_sha256=n.j.array_hash(stream['base']),stream_source=item['kind'],
                  observation_sha256=data['trials'][0]['manifest']['y_sha256'],precision_sha256=spec['precision_sha256'],
                  chronological_context_end=stop, samples=1000, transitions=995)
    if not fit:
        return manifest
    mark=unit(root,digest,token+'_fit_pointer',lambda:downstream.fit(root,digest,config,item,meta['scenario'],stop,spec))
    archived=r.s.j.i41.required(root,digest,mark)
    identity=dict(target_y_sha256=manifest['observation_sha256'],target_samples=1000,
        initial_A_sha256=n.j.array_hash(data['param']['A']),B_sha256=n.j.array_hash(data['param']['Theta'].reshape(20,-1)),
        Q_sha256=n.j.array_hash(np.diag(data['param']['Q'])))
    if archived['checks']!=identity:
        raise ValueError('Rank-EWMA-080 fit provenance mismatch')
    termination=archived['recovery'][0]['termination']
    if termination!='CONVERGED':
        return dict(manifest=manifest,termination=termination,runtime=archived['runtime'][0]['seconds'])
    def moments():
        began=perf_counter()
        trial=data['trials'][0]
        obs=trial['observed']
        A=r.s.vb.unpack(archived['arrays']['a'],5)
        protected=(spec['map']<600)&n.OFF
        a=np.hstack(A)
        dirs=x.d.directions(a,protected)
        F,_=x.n.exogenous_basis(trial['phi'][5:])
        b=data['param']['Theta'].reshape(20,-1)
        c=dict(meta=meta,data=data,fit=archived,A=A,protected=protected,a=a,dirs=dirs,F=F,b=b,
               btrue=data['truth']['Theta_true'].reshape(20,-1))
        plan,means,local,contraction,_=u.frozen(data,archived,a,F,obs['R'])
        correction=local-contraction
        posterior_res=x.n.residualize(F,w.f.lag_response(means[:,:20]))
        latent=x.n.residualize(F,w.f.lag_response(trial['data']['x']))
        gls=x.d.gls_projection(obs['y'],obs['C'],obs['R'])
        edges=w.correct(c,latent.T@latent)[1]
        hist,contrasts,changes=[],[],[]
        prev=None
        for start in range(0,stop,1000):
            tr=n.window(stream,start,start+1000)
            yy=tr['observed']['y']
            ff,_=x.n.exogenous_basis(tr['phi'][5:])
            m,_,ores=w.f.observed_scatter(yy@gls['W'].T,ff,gls['V'])
            cov=np.cov(yy,rowvar=False)
            limit=max(.20,2*np.median(contrasts)) if contrasts else .20
            if prev is not None:
                contrast=u.relative(cov,prev)
                changes.append(min(1.,limit/max(contrast,1e-30))**2)
                contrasts.append(contrast)
            hist.append((m,995))
            prev_cov,prev=prev,cov
        post=x.d.sym(posterior_res.T@posterior_res+correction)
        mem=dict(history=hist[:-1],changes=changes,previous_covariance=prev_cov,limit=limit)
        projected=x.projects(c,post,m,posterior_res,ores,mem,confidence)
        # Time classification and support changes are for retrospective evaluation only.
        base=np.linalg.norm(stream['base'],axis=0)>0
        after=np.linalg.norm(data['truth']['A'],axis=0)>0
        stage='stationary' if meta['scenario']=='N0' else ('early_post' if stop==6000 else 'later_post')
        return dict(manifest=manifest,termination=termination,c=c,post=post,obs=m,projected=projected,mem=mem,rank=rank,
                    confidence=confidence,oracle=edges,latent=latent.T@latent,
                    phase=stage,emerging=after&~base,obsolete=base&~after,
                    history_blend=stream['blend'][999:stop:1000].copy(),
                    correction=correction,gls={key:gls[key] for key in ('W','V')},
                    fit_seconds=archived['runtime'][0]['seconds'],moment_seconds=perf_counter()-began)
    return unit(root,digest,token+'_summary',moments)


def conditional(root,digest,config,bundle,draws):
    c=bundle['c']; meta=c['meta']
    token=qrun.token(meta)
    def build():
        trial=c['data']['trials'][0]
        o=trial['observed']
        rng=np.random.default_rng(np.random.SeedSequence([41056,meta['seed'],round(100*meta['rho']),meta['window_end']]))
        chol=np.linalg.cholesky(c['data']['truth']['R'])
        source=trial['data']['x']@o['C'].T
        yy=np.stack([source+rng.standard_normal(source.shape)@chol.T for _ in range(draws)],axis=2)
        q=np.diag(c['data']['param']['Q'])
        correction=u.vb.correction(c['fit']['arrays']['cov'],q)
        plan=p.covariance_plan(c['a'],q,o['C'],o['R'],correction,len(yy))
        means=p.means(plan,yy,trial['phi']@c['b'].T)
        return dict(means=means,ys=yy,hashes=[n.j.array_hash(yy[:,:,i]) for i in range(draws)],smoother_calls=1)
    archived=unit(root,digest,f'{token}_noise_{draws}',build)
    def stats(i):
        means=archived['means'][:,:,i]
        y=archived['ys'][:,:,i]
        gls=bundle['gls']; mem=bundle['mem']
        obs,_,ores=w.f.observed_scatter(y@gls['W'].T,c['F'],gls['V'])
        pres=x.n.residualize(c['F'],w.f.lag_response(means[:,:20]))
        post=x.d.sym(pres.T@pres+bundle['correction'])
        contrast=u.relative(np.cov(y,rowvar=False),mem['previous_covariance'])
        weight=min(1.,mem['limit']/max(contrast,1e-30))**2
        mem=dict(mem,changes=[*mem['changes'][:-1],weight])
        projected=x.projects(c,post,obs,pres,ores,mem,bundle['confidence'])
        return dict(draw=i,projected=projected,post=post,obs=obs,mem=mem,hash=archived['hashes'][i])
    return [unit(root,digest,f'{token}_projected_{i:02d}',lambda:stats(i)) for i in range(draws)]

"""Resumable 20-source VB and Gibbs trajectories under shared fixed nuisance."""
from time import perf_counter

from src.stats import variational41_study as prior_study, greedy41 as greedy
from src.ssm import variational41 as vb
from src.ssm.joint41f import StateDraw
from src.ssm.variational41_reference import sample_rows
from src.ssm.ncyw38_likelihood import observed_loglikelihood
from src.utils.qshrink38_io import unit
import numpy as np
import psutil


A = prior_study.A
VROOT = A.native('results/experiment_41e_variational_state_inference')
METHODS = ('HYBRID-VB','FULL-VB')
SWEPS = {0,1,2,5,10,20,30,50,75,100,150,200,300,400,500,750,1000}


def identity(item,nuisance):
    return dict(item,nuisance=nuisance)


def name(item,nuisance):
    return f"{item['seed']}_r{round(item['rho']*100):03d}_{nuisance}"


def load(config,parent,item,nuisance):
    _,trial,param,true_gc = prior_study.history.previous.sources(config,parent,item,10)
    data,obs = trial['data'],trial['observed']
    phi = A.features(obs)
    a,cov,prior,post,nuis = prior_study.context(data,param,obs,phi,config)
    q,b = nuis['q'],nuis['b']
    if nuisance=='true':
        q = np.diag(data['Q'])
        b = data['Theta_true'].reshape(len(q),-1)
        obs = dict(obs,R=data['R'])
        post,_ = prior_study.state(obs,phi,b,a,q,None,'PLUGIN-RTS')
    return data,obs,phi,param,true_gc,a,cov,prior,post,q,b


def relative(a,b):
    return np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)


def vb_case(root,digest,config,parent,item,nuisance,method,alternate=False,end=None):
    A.verify_threads()
    data,obs,phi,param,gc,a,cov,prior,post,q,b = load(config,parent,item,nuisance)
    p,m,_ = data['A'].shape
    meta = dict(identity(item,nuisance),method=method,initialization='HALF-CROSS' if alternate else 'ARCHIVED')
    prefix = f"{name(item,nuisance)}_{method}_{'half' if alternate else 'archive'}"
    budget = end or (config['vb_extension'] if item['seed']==370121 and item['rho']==0 and nuisance=='true' and not alternate
                     else config['vb_max'])
    if alternate:
        keep = np.tile(np.eye(m,dtype=bool),(1,p))
        a = np.where(keep,a,.5*a)
        if greedy.var_companion_spectral_radius(vb.unpack(a,p))>=.995:
            raise ValueError('The prespecified alternate starting mean is unstable')
        post,_ = prior_study.state(obs,phi,b,a,q,None,'PLUGIN-RTS')
        _,cov,_ = vb.update(post,b,q,prior)
    previous_elbo = vb.elbo(post,a,cov,b,q,prior)
    previous_ll = post['log_partition']
    rows = [dict(meta,iteration=0,ELBO=previous_elbo,observed_likelihood=previous_ll,
        state_NRMSE=np.linalg.norm(post['mean']-data['x'])/np.linalg.norm(data['x']-data['x'].mean(axis=0)),
        **prior_study.metrics(vb.unpack(a,p),q,data,gc,config))]
    streak = 0
    imported = 0
    if not alternate:
        source = f"{A.key(item)}_s10_{method}_{nuisance}"
        for step in range(1,min(10,budget)+1):
            record = unit(VROOT,config['parent_e'],f'{source}_i{step:03d}')
            if record is None:
                raise FileNotFoundError(f'41E archived sweep missing: {source} {step}')
            new = record['post']
            if step==1:
                test,_ = prior_study.state(obs,phi,b,a,q,cov,method)
                test_a,test_cov,_ = vb.update(test,b,q,prior)
                np.testing.assert_allclose(test_a,record['a'],atol=2e-9,rtol=2e-7)
                np.testing.assert_allclose(test_cov,record['cov'],atol=2e-9,rtol=2e-7)
                np.testing.assert_allclose(vb.elbo(test,test_a,test_cov,b,q,prior),record['row']['ELBO_after_A'],atol=2e-6)
            entry = record['row']
            rows.append(dict(meta,iteration=step,ELBO=entry['ELBO_after_A'],observed_likelihood=entry['observed_likelihood'],
                mean_change=relative(record['a'],a),covariance_change=relative(record['cov'],cov),
                state_change=relative(new['mean'],post['mean']),moment_change=relative(new['stats']['S_XX'],post['stats']['S_XX']),
                likelihood_change_per_T=abs(entry['observed_likelihood']-previous_ll)/len(phi),
                elbo_change_per_T=abs(entry['ELBO_after_A']-previous_elbo)/len(phi),source='41E',
                **{k:entry[k] for k in ('state_NRMSE','RelErr_A','active_A_RMSE','inactive_A_RMSE','cross_relative_error',
                                        'spectral_radius','GC_AUPRC','GC_AUROC','GC_NRMSE') if k in entry}))
            a,cov,post = record['a'],record['cov'],new
            previous_elbo,previous_ll = entry['ELBO_after_A'],entry['observed_likelihood']
            imported = step
    convergence = False
    for first in range(imported+1,budget+1,config['vb_block']):
        last = min(budget,first+config['vb_block']-1)
        def run():
            nonlocal a,cov,post,streak,previous_elbo,previous_ll
            history = []
            for step in range(first,last+1):
                started = perf_counter()
                new,amount = prior_study.state(obs,phi,b,a,q,cov,method)
                state_bound = vb.elbo(new,a,cov,b,q,prior)
                next_a,next_cov,_ = vb.update(new,b,q,prior)
                bound = vb.elbo(new,next_a,next_cov,b,q,prior)
                if method=='FULL-VB' and min(state_bound-previous_elbo,bound-state_bound)<-1e-8*max(1.,abs(previous_elbo)):
                    raise ArithmeticError(f'FULL-VB ELBO decreased in {prefix} at {step}')
                a_change,c_change = relative(next_a,a),relative(next_cov,cov)
                s_change = relative(new['mean'],post['mean'])
                m_change = max(relative(new['stats'][k],post['stats'][k]) for k in ('S_XX','S_Xx','S_xx'))
                recurrent = vb.unpack(next_a,p)
                ll = observed_loglikelihood(obs['y'],phi@b.T,recurrent,obs['C'],np.diag(q),obs['R'],A.resource_guard)
                e_change = abs(bound-previous_elbo)/len(phi)
                l_change = abs(ll-previous_ll)/len(phi)
                acceptable = max(a_change,c_change,s_change,m_change)<1e-4 and l_change<1e-5
                acceptable &= method!='FULL-VB' or e_change<1e-5
                streak = streak+1 if acceptable else 0
                done = step>=100 and streak>=10
                evaluated = step in SWEPS or done or step==budget
                record = dict(meta,iteration=step,ELBO=bound,observed_likelihood=ll,ELBO_state_gain=state_bound-previous_elbo,
                    ELBO_coefficient_gain=bound-state_bound,mean_change=a_change,covariance_change=c_change,state_change=s_change,
                    moment_change=m_change,elbo_change_per_T=e_change,likelihood_change_per_T=l_change,correction=amount,
                    state_NRMSE=np.linalg.norm(new['mean']-data['x'])/np.linalg.norm(data['x']-data['x'].mean(axis=0)),
                    spectral_radius=greedy.var_companion_spectral_radius(recurrent),streak=streak,sweep_seconds=perf_counter()-started)
                if evaluated:
                    record.update(prior_study.metrics(recurrent,q,data,gc,config))
                history.append(record)
                new.pop('lag',None)
                a,cov,post = next_a,next_cov,new
                previous_elbo,previous_ll = bound,ll
                if done:
                    break
            return dict(a=a,cov=cov,post=post,streak=streak,bound=previous_elbo,ll=previous_ll,rows=history,converged=done)
        saved = unit(root,digest,f'vb_{prefix}_{last:04d}',run)
        a,cov,post,streak,previous_elbo,previous_ll = (saved[k] for k in ('a','cov','post','streak','bound','ll'))
        rows.extend(saved['rows'])
        if saved['converged']:
            convergence = True
            break
    final,_ = prior_study.state(obs,phi,b,a,q,cov,method)
    final.pop('lag',None)
    return dict(meta=meta,rows=rows,a=a,cov=cov,post=final,
                termination='CONVERGED' if convergence else 'BUDGET_LIMIT',peak_rss=getattr(psutil.Process().memory_info(),'peak_wset',None))


def start_chain(a,data,obs,phi,b,prior,q,chain,rng):
    p,m,_ = data['A'].shape
    if chain==0:
        return a.copy(),'ARCHIVED'
    if chain==3:
        x = obs['y']@np.linalg.pinv(obs['C']).T
        z = prior_study.geom.design(x,phi,p)[:,:p*m]
        fitted,_,_ = vb.coefficient(z.T@z,(x[p:]-phi[p:]@b.T).T@z,q,prior)
        origin,description = fitted,'SENSOR-PSEUDOINVERSE'
    else:
        origin,description = a+rng.normal(0,.02 if chain==1 else .05,a.shape),'PERTURBED'
    for step in range(21):
        candidate = a+(origin-a)*.5**step
        if greedy.var_companion_spectral_radius(vb.unpack(candidate,p))<.995:
            return candidate,description
    raise ArithmeticError('No stable starting point for Gibbs chain')


def fit_vb(root,digest,config,parent,item,nuisance,method,alternate,end):
    tag = '_smoke' if end else ''
    key = f"end_{name(item,nuisance)}_{method}_{'half' if alternate else 'archive'}{tag}"
    result = unit(root,digest,key,lambda:vb_case(root,digest,config,parent,item,nuisance,method,alternate,end))
    return result['termination']


def gibbs(root,digest,config,parent,item,nuisance,chain,target,burn=None):
    A.verify_threads()
    data,obs,phi,param,gc,a,cov,prior,post,q,b = load(config,parent,item,nuisance)
    p,m,_ = data['A'].shape
    d = p*m
    rng = np.random.default_rng(np.random.SeedSequence([item['seed'],round(item['rho']*100),chain,4106]))
    a,description = start_chain(a,data,obs,phi,b,prior,q,chain,rng)
    initial_a = a.copy()
    drive = phi@b.T
    sampler = StateDraw(obs['y'],drive,obs['C'],q,obs['R'],p)
    chunks = []
    burn = config['gibbs_burn'] if burn is None else burn
    n = len(phi)-p
    active = data['mask']&~np.eye(m,dtype=bool)
    flag = A.resource_guard
    for first in range(0,target,config['gibbs_chunk']):
        last = min(first+config['gibbs_chunk'],target)
        def run():
            nonlocal a
            began = perf_counter()
            coefficients,diagnostics = [],[]
            zsum,xzsum,rsum,xsum,asum,arsum = (np.zeros(shape) for shape in ((d,d),(m,d),(m,d),(m,m),(m,d),(m,)))
            x_first = np.zeros((len(phi),m))
            x_second = x_first.copy()
            state_seconds,coeff_seconds = 0.,0.
            for draw in range(first,last):
                if draw%25==0:
                    flag()
                tick = perf_counter()
                path = sampler.draw(a,rng)
                z,x = sampler.transitions(path)
                state_seconds += perf_counter()-tick
                tick = perf_counter()
                a = sample_rows(z.T@z,(x-drive[1:]).T@z,q,prior,rng.standard_normal((m,d)))
                coeff_seconds += perf_counter()-tick
                if draw<burn:
                    continue
                z,x = z[p-1:],x[p-1:]
                x_all = path[p-1:]
                zz,xz,xx = z.T@z/n,x.T@z/n,x.T@x/n
                cross = (x-drive[p:]).T@z/n
                zsum += zz
                xzsum += xz
                rsum += cross
                xsum += xx
                asum += a@zz
                arsum += np.sum(a*cross,axis=1)
                x_first += x_all
                x_second += x_all*x_all
                coefficients.append(a.copy())
                radius = greedy.var_companion_spectral_radius(vb.unpack(a,p))
                frequency_matrix = np.eye(m)-sum(block*np.exp(-1j*(k+1)*np.pi/4) for k,block in enumerate(vb.unpack(a,p)))
                transfer = np.linalg.solve(frequency_matrix,np.eye(m))
                contribution = np.abs(transfer)**2*q[None,:]
                total = contribution.sum(axis=1)
                gc_quarter = np.log(total[:,None]/np.maximum(total[:,None]-contribution,1e-12))
                diagnostics.append([radius,np.mean(x_all[:50,0]),np.mean(x_all[-50:,1]),np.trace(zz),np.trace(xx),
                    np.linalg.norm(xz),np.linalg.norm(cross),gc_quarter[active].mean(),gc_quarter[~(active|np.eye(m,dtype=bool))].mean(),
                    np.mean(x_all*x_all)])
            return dict(a=a,rng=rng.bit_generator.state,draws=np.array(coefficients),diagnostics=np.array(diagnostics),
                        sums=(zsum,xzsum,rsum,xsum,asum,arsum,x_first,x_second),
                        wall=perf_counter()-began,state_seconds=state_seconds,coefficient_seconds=coeff_seconds)
        key = f'g_{name(item,nuisance)}_c{chain}_{last:05d}'
        segment = unit(root,digest,key,run)
        a = segment['a']
        rng.bit_generator.state = segment['rng']
        chunks.append(segment)
    retained = [s for s in chunks if len(s['draws'])]
    return dict(draws=np.concatenate([s['draws'] for s in retained]),diagnostics=np.concatenate([s['diagnostics'] for s in retained]),
        sums=tuple(sum(s['sums'][i] for s in chunks) for i in range(len(chunks[0]['sums']))),
        wall=sum(s['wall'] for s in chunks),state_seconds=sum(s['state_seconds'] for s in chunks),
        coefficient_seconds=sum(s['coefficient_seconds'] for s in chunks),initialization=description,
        initial_a=initial_a,initial_radius=greedy.var_companion_spectral_radius(vb.unpack(initial_a,p)))

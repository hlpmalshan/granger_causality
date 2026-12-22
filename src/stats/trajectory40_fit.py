"""Atomic trajectory recording around the frozen 40D sweep."""
from types import SimpleNamespace
from unittest.mock import patch
import time
import numpy as np
from src.stats.trajectory40_data import DEV, ROOT, engine, historical
from src.stats.portable_40e_runtime import compare, portable_replay
from src.ssm import pm40_moments
from src.ssm.fwl40_moments import profile, theta_at
from src.ssm.bq38_moments import residual_covariance
from src.ssm.qshrink38_covariance import diagonal_shrinkage
from src.ssm.ov40_innovations import features, score
from src.ssm import trajectory40_diagnostics as dx
from src.stats.gp_ard_diagnostics import production_spectra
from src.stats.ov40_selection import choose, extend
from src.stats.trajectory40_selection import SCORE, SAVED, DENSE, select
from src.utils.gp_nonvar_model_checkpoint import load_model, save_model
from src.utils.qshrink38_io import unit


def checkpoint_grid(r):
    return r<=30 or (r<=60 and r%2==0) or (r<=100 and r%5==0) or r%10==0


def token(item):
    return engine.name(dict(item,scope='CONF'))


def label(key,r):
    return f'{key}_S{r:04d}'


def summary(r,rows):
    ll=np.array([v['likelihood_per_time'] for v in rows])
    return dict(sweep=r,likelihood_mean=float(ll.mean()),likelihood_se=float(ll.std(ddof=1)/np.sqrt(len(ll))),
                whiteness_mean=float(np.mean([v['whiteness'] for v in rows])))


def spectra(param,cfg):
    wave=np.linspace(0,np.pi,cfg['n_frequencies'])
    return production_spectra(param['A'],param['Q'],wave)


def gc_metrics(new,old):
    off=~np.eye(new.shape[1],dtype=bool)
    a,b=new[:,off],old[:,off];u,v=np.trapezoid(a,axis=0),np.trapezoid(b,axis=0)
    bands=[dx.norm(x)**2 for x in np.array_split(a,3)]
    return dict(GC_relative_change=dx.relative(a,b,dx.EPS),GC_rank_Spearman=dx.rank(u,v),
        GC_top_5_percent_Jaccard=dx.jaccard(u,v,.05),GC_top_10_percent_Jaccard=dx.jaccard(u,v,.10),
        GC_total_energy=dx.norm(a)**2,GC_frequency_band_energy=bands,
        GC_spectral_concentration=max(bands)/(sum(bands)+dx.EPS))


def fit(root,digest,cfg,item,train,val,initial,guard=None,progress=None,pilot=False):
    """The fitting entry point receives only observations and initial parameters."""
    key=token(item)
    portability=portable_replay(ROOT)
    path=root/'checkpoints'/(key+'.pkl')
    pointer=path.with_suffix('.pkl.model.json')
    state=load_model(path,digest) if pointer.exists() else None
    if state is not None and state.item!=item:
        raise ValueError('40E trajectory resume identity changed')
    val_phi=[features(v) for v in val]
    theta_scale=np.maximum(features(train)[1:].std(axis=0),dx.EPS)
    raw=None
    smoother=pm40_moments.drive_smoother
    def capture(*args,**kwargs):
        nonlocal raw
        raw=smoother(*args,**kwargs)
        return raw
    def posterior(param):
        with patch.object(pm40_moments,'drive_smoother',capture):
            return pm40_moments.smooth(train,param,guard)
    initial_post=posterior(initial) if state is None else None
    if state is None:
        pf=profile(initial_post['moments'])
        state=SimpleNamespace(item=item,sweep=0,param=initial,post=initial_post,history_=[],
            initial_basis=dx.directions(pf,initial_post['moments']['N_eff']),last_basis=None,
            fit_wall_seconds_=0.,fit_CPU_seconds_=0.,path=0.,direction_paths={})
        save_model(state,path,digest)
    previous_cp=None
    previous_raw=None
    saved=[]
    def scheduled(sweep):
        return sweep in (0,1,2,10) if pilot else checkpoint_grid(sweep)
    for r in range(state.sweep):
        cp=unit(root,digest,label(key,r)) if scheduled(r) else None
        if cp is not None:
            saved.append(cp['observable'])
            previous_cp=cp
    if previous_cp is not None:
        posterior(previous_cp['param'])
        previous_raw=raw['smoother']['P_smooth']
        raw=None

    def checkpoint():
        nonlocal raw,previous_cp,previous_raw
        r=state.sweep
        archived_readout=item['seed'] in DEV and r%10==0
        calculated=[False]
        def assess():
            nonlocal raw,previous_raw
            calculated[0]=True
            if raw is None:
                check=posterior(state.param)
                compare(check['state_mean'],state.post['state_mean'],portability)
            pf=profile(state.post['moments'])
            geom,grams=dx.gram_rows(state.post,raw,pf)
            basis=dx.directions(pf,state.post['moments']['N_eff'])
            standard=np.sqrt(np.maximum(np.diag(
                pf['gram'] if item['arm']=='FWL' else state.post['moments']['S_XX'])/state.post['moments']['N_eff'],dx.EPS))
            p=state.param
            if archived_readout:
                archived=historical(label(key,r))
                if archived is None:
                    raise ValueError(f'Missing historical replay checkpoint {key} sweep {r}')
                for k in p:
                    compare(p[k],archived['param'][k],portability)
                compare(state.post['observed_loglik'],archived['train_loglik'],portability,relative_limit=1e-10)
                p=archived['param']
            e=dx.edge_scores(p['A']);gc=spectra(p,cfg);fixed=spectra(dict(p,Q=initial['Q']),cfg)
            cov=raw['smoother']['P_smooth']
            state_mean=state.post['state_mean']
            moments={k:state.post['moments'][k] for k in ('S_XX','S_Xx')}
            moments.update(residualized_Szz=pf['gram'],residualized_Sxz=pf['cross'])
            net=dx.structure(e,previous_cp['edges'] if previous_cp else e)
            net.update(off_diagonal_A_energy=dx.norm(e)**2,self_edge_A_energy=dx.norm(np.diagonal(p['A'],axis1=1,axis2=2))**2)
            fitted=gc_metrics(gc,previous_cp['gc'] if previous_cp else gc)
            common=gc_metrics(fixed,previous_cp['fixed_gc'] if previous_cp else fixed)
            pm=dict(posterior_mean_relative_change=dx.relative(state_mean,previous_cp['state_mean']) if previous_cp else 0.,
                posterior_covariance_relative_change=dx.relative(cov,previous_raw) if previous_raw is not None else 0.,
                posterior_covariance_trace=float(np.trace(cov,axis1=1,axis2=2).sum()),
                posterior_mean_energy=dx.norm(state_mean)**2)
            colnames=dict(S_XX='posterior_moment_Szz_change',S_Xx='posterior_moment_Sxz_change',
                          residualized_Szz='residualized_Szz_change',residualized_Sxz='residualized_Sxz_change')
            pm.update({colnames[k]:dx.relative(v,previous_cp['moments'][k]) if previous_cp else 0.
                       for k,v in moments.items()})
            previous_raw=cov
            raw=None
            rows=[dx.validation(v,p,f,guard) for v,f in zip(val,val_phi)]
            legacy=[score(v,p,f,guard) for v,f in zip(val,val_phi)] if pilot else None
            if legacy is not None:
                for actual,expected in zip(rows,legacy):
                    for k in ('likelihood_per_time','whiteness'):
                        np.testing.assert_allclose(actual[k],expected[k],rtol=1e-12,atol=1e-12)
            obs=dict(summary(r,rows),edge_rank_Spearman=net['edge_rank_Spearman'],
                GC_rank_Spearman=fitted['GC_rank_Spearman'],GC_relative_change=fitted['GC_relative_change'],
                edge_energy=net['off_diagonal_A_energy'],
                prediction=[[v['prediction'][h]['prediction_NMSE'] for h in (2,5,10,20)] for v in rows])
            return dict(param=p,observable=obs,validation=rows,geometry=geom,grams=grams,
                network=net,gc=gc,fixed_gc=fixed,gc_metrics=fitted,fixed_gc_metrics=common,posterior=pm,
                state_mean=state_mean,moments=moments,basis=basis,standard=standard,edges=e,train_loglik=state.post['observed_loglik'])
        cp=unit(root,digest,label(key,r),assess)
        # Historical readouts reuse the archived parameters after a bounded
        # comparison; the active optimizer keeps its own continued state.
        for k in state.param:
            compare(cp['param'][k],state.param[k],portability and archived_readout)
        if raw is None and not calculated[0]:
            posterior(state.param)
        if raw is not None:
            previous_raw=raw['smoother']['P_smooth']
            raw=None
        if saved and saved[-1]['sweep']==r:
            return
        previous_cp=cp
        saved.append(cp['observable'])
        state.last_basis=cp['basis']; state.standard=cp['standard']

    def advance(limit):
        nonlocal raw
        while True:
            r=state.sweep
            if scheduled(r):
                checkpoint()
            elif not pilot and r<=100:
                unit(root,digest,label(key,r)+'_ANCHOR',lambda:dict(param=state.param,
                    state_mean=state.post['state_mean'],train_loglik=state.post['observed_loglik']))
            if r>=limit:
                return
            if guard:
                guard()
            started,cpu=time.perf_counter(),time.process_time()
            before=state.param;post=state.post;inner=[];accepted={}
            stable=engine.stable_step
            def record_step(current,candidate,nominal,minimum):
                A, details=stable(current,candidate,nominal,minimum)
                accepted.update(details,candidate_step_norm=dx.norm(candidate-current))
                return A,details
            # C and FWL call the same unchanged stability function.
            with patch.object(pm40_moments,'drive_smoother',capture), patch.object(engine,'stable_step',record_step), \
                    patch('src.stats.ov40_jobs.stable_step',record_step):
                after,new,calls,rejections=engine.full_sweep(train,before,post,item['arm'],cfg['numerical'],guard,inner.append)
            step=after['A']-before['A'];net=after['A']-initial['A']
            length=dx.norm(step)
            state.path+=length
            row=dict(sweep=r+1,d_A=dx.relative(after['A'],before['A']),d_Theta=dx.relative(after['Theta'],before['Theta']),
                d_Q=dx.relative(after['Q'],before['Q']),A_step_norm=length,A_accepted_step_norm=length,
                A_candidate_step_norm=accepted['candidate_step_norm'],cumulative_A_path_length=state.path,
                effective_damping=accepted['eta'],stability_rejections=accepted['backtracks']+rejections,
                spectral_radius=accepted['spectral_radius'],trust_region_doublings=max((x['trust_doublings'] for x in inner),default=0),
                train_loglik=new['observed_loglik'],training_likelihood_gain=new['observed_loglik']-post['observed_loglik'],
                training_loglik=new['observed_loglik'],A_displacement_from_initialization=dx.norm(net),
                Theta_displacement_from_initialization=dx.norm(after['Theta']-initial['Theta']),
                Q_displacement_from_initialization=dx.norm(after['Q']-initial['Q']),
                fixed_standardized_A_step_norm=dx.norm(np.hstack(step)*state.initial_basis[0]),
                standardized_A_step_norm=dx.norm(np.hstack(step)*state.standard),calls=calls)
            for name,scale in [('fixed',state.initial_basis[0]),('sweep_reference',state.standard)]:
                row[name+'_standardized_d_A']=dx.relative(np.hstack(after['A'])*scale,np.hstack(before['A'])*scale)
            a=after['Theta'].reshape(len(after['Q']),-1)*theta_scale
            b=before['Theta'].reshape(len(before['Q']),-1)*theta_scale
            row['input_standardized_d_Theta']=dx.relative(a,b)
            row['initial_variance_standardized_d_Q']=dx.relative(np.diag(after['Q'])/np.diag(initial['Q']),
                np.diag(before['Q'])/np.diag(initial['Q']))
            row['compensation']=dx.compensation(step,after['Theta']-before['Theta'],post['moments'])
            direct=[]
            for basis_name,basis in [('fixed',state.initial_basis),('latest_saved',state.last_basis)]:
                for threshold in cfg['weak_thresholds']:
                    d=dx.directional(step,net,basis,threshold)
                    path_key=(basis_name,threshold)
                    w,s=state.direction_paths.get(path_key,(0.,0.))
                    w+=d['weak_direction_movement'];s+=d['strong_direction_movement']
                    state.direction_paths[path_key]=(w,s)
                    direct.append(dict(basis=basis_name,threshold=threshold,cumulative_weak_path_length=w,
                        cumulative_strong_path_length=s,**d))
                    if basis_name=='fixed' and threshold==.01:
                        row.update({k:d[k] for k in DENSE if k in d})
            row['directional']=direct
            for width in (3,5):
                gains=[v['training_likelihood_gain'] for v in state.history_[-width+1:]]+[row['training_likelihood_gain']]
                row[f'rolling_training_likelihood_gain_{width}']=sum(gains) if len(gains)==width else np.nan
            row['likelihood_gain_per_unit_A_movement']=row['training_likelihood_gain']/length if length>dx.EPS else np.nan
            row['update_wall_seconds']=time.perf_counter()-started
            state.param,state.post,state.sweep=after,new,r+1
            state.history_.append(row)
            state.fit_wall_seconds_+=row['update_wall_seconds']
            state.fit_CPU_seconds_+=time.process_time()-cpu
            save_model(state,path,digest)
            if progress:
                progress(f'{key} sweep {state.sweep}/{limit}')

    limit=10 if pilot else cfg['sweeps']
    if state.sweep<=limit:
        advance(limit)
    scores=[{k:r[k] for k in SCORE} for r in saved if r['sweep']%10==0 and r['sweep']<=limit]
    baseline,best=choose(scores,cfg['whiteness_tie'])
    if not pilot and extend(scores,best,limit):
        limit=cfg['extension']
        advance(limit)
        scores=[{k:r[k] for k in SCORE} for r in saved if r['sweep']%10==0]
        baseline,best=choose(scores,cfg['whiteness_tie'])
    dense=[{k:r[k] for k in DENSE} for r in state.history_]
    rules,curve=select(saved,dense,cfg['whiteness_tie']) if not pilot else ({},[])
    if rules and not checkpoint_grid(rules['S4']['sweep']):
        r=rules['S4']['sweep']
        def supplemental():
            cp=unit(root,digest,label(key,r)+'_ANCHOR')
            val_rows=[dx.validation(v,cp['param'],f,guard) for v,f in zip(val,val_phi)]
            return dict(cp,validation=val_rows,observable=summary(r,val_rows),gc=spectra(cp['param'],cfg))
        unit(root,digest,label(key,r),supplemental)
    return dict(item=item,saved=saved,history=state.history_,baseline=baseline['sweep'],rules=rules,curve=curve,
                final=limit,fit_seconds=state.fit_wall_seconds_)


def fixed_A_update(train,param,post,guard=None):
    m=post['moments'];A=np.hstack(param['A'])
    theta=theta_at(A,profile(m))
    q=diagonal_shrinkage(residual_covariance(m,A,theta),m['N_eff'],'Q_FIX_010')['Q']
    new=dict(A=param['A'],Theta=theta.reshape(param['Theta'].shape),Q=q)
    return new,pm40_moments.smooth(train,new,guard)


def refine(root,digest,cfg,key,anchor,train,val,guard=None,progress=None):
    phi=[features(v) for v in val]
    rows=[];p=anchor['param'];post=None;streak=0
    for r in range(cfg['nuisance_limit']+1):
        def calculate():
            if r==0:
                return dict(param=p,post=pm40_moments.smooth(train,p,guard),streak=0)
            new,after=fixed_A_update(train,p,post,guard)
            np.testing.assert_array_equal(new['A'],anchor['param']['A'])
            done=all(dx.relative(new[k],p[k])<cfg['nuisance_tolerance'] for k in ('Theta','Q'))
            return dict(param=new,post=after,streak=streak+1 if done else 0)
        cp=unit(root,digest,f'{key}_REFINE_{r:03d}',calculate)
        p,post,streak=(cp[k] for k in ('param','post','streak'))
        if r%5==0 or streak>=3:
            row=unit(root,digest,f'{key}_REFINE_VAL_{r:03d}',
                lambda:summary(r,[score(t,p,f,guard) for t,f in zip(val,phi)]))
            rows.append(row)
        if progress:
            progress(f'{key} fixed-A refinement {r}/{cfg["nuisance_limit"]}')
        if streak>=3:
            break
    return dict(selected=choose(rows,cfg['whiteness_tie'])[0]['sweep'],rows=rows)

"""Qualified reduced-system posterior reference and fidelity measurements."""
from pathlib import Path
import sys

from src.stats import variational41_study as study
from src.ssm import variational41 as var
from src.ssm.variational41_reference import sample_chunk
from src.utils.qshrink38_io import unit
import numpy as np


def diagnostics_module():
    packages = Path('results/experiment_37b_nonvariational_gp_latent_varx/_packages').resolve()
    if str(packages) not in sys.path:
        sys.path.append(str(packages))
    from src.stats import gp_nonvar_diagnostics
    return gp_nonvar_diagnostics


def chain(root,digest,config,parent,rho,number,target):
    study.A.verify_threads()
    item,data,obs,phi,param,_ = study.reduced(parent,rho,config)
    m,p = len(param['Q']),len(param['A'])
    q = np.diag(param['Q'])
    drive = phi@param['Theta'].reshape(m,-1).T
    rng = np.random.default_rng(np.random.SeedSequence([item['seed'],number,round(rho*100),4195]))
    a = np.hstack(param['A'])+rng.normal(0,.025,size=(m,m*p))
    prior = study.prior_for(a,config)
    segments = []
    for start in range(0,target,config['gibbs_chunk']):
        stop = min(target,start+config['gibbs_chunk'])
        key = f"gibbs_{round(rho*100):03d}_chain{number}_{stop:05d}"
        def draw():
            summary = sample_chunk(obs['y'],drive,obs['C'],q,obs['R'],prior,a,p,start,stop-start,
                                   config['gibbs_burn'],rng)
            return dict(a=summary[0],draws=summary[1:],rng=rng.bit_generator.state)
        saved = unit(root,digest,key,draw)
        a = saved['a']
        rng.bit_generator.state = saved['rng']
        if len(saved['draws'][0]):
            segments.append(saved['draws'])
    return tuple(np.concatenate(blocks) for blocks in zip(*segments))


def assess(chains,data,config,rho):
    previous = diagnostics_module()
    p,m,_ = data['A'].shape
    draws = np.array([c[0] for c in chains])
    active = data['mask']&~np.eye(m,dtype=bool)
    qualification,_,_,_ = previous.mcmc_diagnostics(draws,previous.active_columns(active,p))
    # One series per moment sum and one signed projection onto the truth's
    # active lag vectors, for diagnostic qualification only.
    _,z,xz,x,alignment = (np.array([c[i] for c in chains]) for i in range(5))
    summaries = np.stack([np.trace(z,axis1=-2,axis2=-1),np.trace(x,axis1=-2,axis2=-1),
        np.einsum('ctij,ij->ct',xz,np.hstack(data['A'])),alignment],axis=-1)
    ranks = previous.array_stats.rhat(summaries,chain_axis=0,draw_axis=1,method='rank')
    ess = previous.array_stats.ess(summaries,chain_axis=0,draw_axis=1,method='bulk')
    qualification.update(rho=rho,max_moment_Rhat=max(ranks),min_moment_ESS=min(ess),
                         moments_passed=bool(max(ranks)<1.05 and min(ess)>200))
    qualification['qualified'] = bool(qualification['convergence_passed'] and qualification['moments_passed'])
    return qualification,(draws,z,xz,x)


def spectra_samples(samples,p,q,config):
    curves,keep = [],[]
    for i,a in enumerate(samples):
        matrices = var.unpack(a,p)
        valid = study.greedy.var_companion_spectral_radius(matrices)<1.
        keep.append(valid)
        if valid:
            curves.append(study.A.spectra(dict(A=matrices,Q=q),config))
    return np.array(curves),np.array(keep)


def summarize(root,digest,config,parent,rho,qualification,arrays):
    previous = diagnostics_module()
    item,data,obs,phi,param,truth_gc = study.reduced(parent,rho,config)
    p,m,_ = data['A'].shape
    off = ~np.eye(m,dtype=bool)
    active = data['mask']&off
    draws,z,xz,x = arrays
    mean,cov = previous.posterior_moments(draws)
    flat = draws.reshape(-1,m,m*p)
    truth = np.hstack(data['A'])
    a_samples = flat[::config['gc_stride']]
    curves,stable = spectra_samples(a_samples,p,data['Q'],config)
    qualification.update(previous.stability(draws,mean,p))
    # Diagnostics are evaluated for the same sampled stable subset as the curves.
    rhat_gc = np.nan
    if stable.all():
        integrated = np.trapezoid(curves[:,:,active],axis=1).reshape(len(draws),-1,active.sum())
        rhat_gc = np.max(previous.array_stats.rhat(integrated,chain_axis=0,draw_axis=1,method='rank'))
    qualification.update(active_GC_Rhat=rhat_gc,spectral_draws_attempted=len(a_samples),spectral_draws_used=len(curves))
    lag_average = (z.mean(axis=(0,1)),xz.mean(axis=(0,1)),x.mean(axis=(0,1)))
    xz_flat = xz.reshape(-1,m,m*p)
    # A^s and X^s are the matched pair from the same recorded sweep.
    dependence = np.mean((flat-mean)*(xz_flat-lag_average[1]),axis=0)
    out = dict(qualification=[qualification],fidelity=[],moments=[],gc=[],calibration=[],curves=[],dependence=dependence)
    if not qualification['qualified']:
        return out
    spec = dict(rho=rho,kind='reduced',seed=item['seed'],qualified=True)
    x_truth = np.hstack(data['A'])
    masks = np.tile(active,(1,p))
    gc_cases = [('GIBBS',mean,flat,curves,stable)]
    rng = np.random.default_rng(np.random.SeedSequence([item['seed'],round(rho*100),4152]))
    out['calibration'].extend(study.history.intervals(mean[masks],
        np.diagonal(np.array(cov),axis1=1,axis2=2)[masks],x_truth[masks],
        dict(spec,method='GIBBS',parameter='active A')))
    for arm in study.ARMS:
        fitted = unit(root,digest,f"{study.A.key(item)}_s00_{arm}_true")
        a,C = fitted['a'],fitted['cov']
        rows = previous.posterior_fidelity(a,C,mean,cov,active,p)
        for row in rows:
            i,j = row['target'],row['source']
            idx = np.arange(p)*m+j
            approx,ref = C[i][np.ix_(idx,idx)],cov[i][np.ix_(idx,idx)]
            def correlation(V):
                sd = np.sqrt(np.diag(V))
                return V/(sd[:,None]*sd)
            out['fidelity'].append(dict(spec,method=arm,**row,
                group_correlation_error=np.linalg.norm(correlation(approx)-correlation(ref)),
                joint_dependence_reference=np.linalg.norm(dependence[i,idx]),
                approximate_covariance_rank=np.linalg.matrix_rank(approx),reference_covariance_rank=np.linalg.matrix_rank(ref)))
        moment = study.geom.packed(fitted['post']['window'])
        for label,value,reference in zip(('Szz','Sxz','Sxx'),(moment[0][:p*m,:p*m],moment[1][:,:p*m],moment[2]),lag_average):
            out['moments'].append(dict(spec,method=arm,moment=label,relative_error=study.history.rel(value,reference)))
        out['calibration'].extend(study.history.intervals(a[masks],np.diagonal(C,axis1=1,axis2=2)[masks],x_truth[masks],
            dict(spec,method=arm,parameter='active A')))
        sampling = np.stack([a[i]+rng.normal(size=(len(a_samples),m*p))@np.linalg.cholesky(C[i]).T for i in range(m)],axis=1)
        predictive,valid = spectra_samples(sampling,p,data['Q'],config)
        gc_cases.append((arm,a,sampling,predictive,valid))
    for arm,center,coeff_samples,spectral,valid in gc_cases:
        values = study.metrics(var.unpack(center,p),np.diag(data['Q']),data,truth_gc,config)
        values.update(spectral_draws_attempted=len(valid),spectral_draws_used=int(valid.sum()),
            spectral_unstable_fraction=1-valid.mean(),posterior_A_interval_width=np.mean(np.quantile(coeff_samples,.975,axis=0)-np.quantile(coeff_samples,.025,axis=0)))
        out['gc'].append(dict(spec,method=arm,summary='GC_OF_POSTERIOR_MEAN',**values))
        if len(spectral):
            average = spectral.mean(axis=0)
            integrated = np.trapezoid(average[:,off],axis=0)
            ap,auc = study.greedy.ranking(active[off],integrated)
            limits = np.quantile(spectral,[.025,.975],axis=0)
            out['gc'].append(dict(spec,method=arm,summary='MEAN_GC_STABLE_DRAWS',GC_AUPRC=ap,GC_AUROC=auc,
                GC_NRMSE=study.history.rel(average[:,off],truth_gc[:,off]),spectral_draws_attempted=len(valid),
                spectral_draws_used=int(valid.sum()),spectral_unstable_fraction=1-valid.mean()))
            out['curves'].append(dict(spec,method=arm,mean=average,var=spectral.var(axis=0),lo=limits[0],hi=limits[1],
                                      truth=truth_gc,active=active))
    return out

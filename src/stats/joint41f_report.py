"""Joint reference qualification and paired recovery diagnostics."""
import numpy as np
from scipy.stats import norm, spearmanr

from src.stats import joint41f_study as study
from src.stats import variational41_joint as reference
from src.ssm import variational41 as vb

HISTORY = ['radius','initial_x0','terminal_x1','trace_Szz','trace_Sxx','norm_Sxz','norm_Szr',
           'active_GC_quarter_frequency','inactive_GC_quarter_frequency','state_energy']


def qualification(chains,data,meta,config):
    array = reference.diagnostics_module().array_stats
    p,m,_ = data['A'].shape
    draws = np.stack([c['draws'] for c in chains])
    latent = np.stack([c['diagnostics'] for c in chains])
    off = ~np.eye(m,dtype=bool)
    active = data['mask']&off
    diagnostics = []

    def evaluate(values,category,labels):
        rhat = array.rhat(values,chain_axis=0,draw_axis=1,method='rank').ravel()
        bulk = array.ess(values,chain_axis=0,draw_axis=1,method='bulk').ravel()
        tail = array.ess(values,chain_axis=0,draw_axis=1,method='tail',prob=(.05,.95)).ravel()
        flat = values.reshape(*values.shape[:2],-1)
        means = flat.mean(axis=1)
        sd = flat.std(axis=(0,1),ddof=1)
        rel_mcse = 1/np.sqrt(bulk)
        acf = []
        centered = flat-means[:,None,:]
        for lag in (1,5,10,50):
            acf.append(np.sum(centered[:,lag:]*centered[:,:-lag],axis=(0,1))/
                       np.maximum(np.sum(centered*centered,axis=(0,1)),1e-30))
        passed = (rhat<1.01)&(bulk>400)&(tail>400)&(rel_mcse<.05)
        diagnostics.extend(dict(meta,category=category,label=label,rhat=rhat[i],bulk=bulk[i],tail=tail[i],
            MCSE_over_SD=rel_mcse[i],MCSE=sd[i]*rel_mcse[i],between_chain_mean_range=np.ptp(means[:,i]),
            acf_1=acf[0][i],acf_5=acf[1][i],acf_10=acf[2][i],acf_50=acf[3][i],passed=bool(passed[i]))
            for i,label in enumerate(labels))
        return passed,rhat,bulk,tail

    groups = np.linalg.norm(draws.reshape(*draws.shape[:2],m,p,m),axis=3)
    classes = np.where(active,'active',np.where(off,'inactive','self'))
    labels = [f'{i}<-{j}:{classes[i,j]}' for i,j in zip(*np.where(off))]
    gp,gr,gb,gt = evaluate(groups[:,:,off],'edge_group',labels)
    label = [f'{i}<-{k%m}[{k//m+1}]:{classes[i,k%m]}' for i in range(m) for k in range(m*p)]
    cp,cr,cb,ct = evaluate(draws,'coefficient',label)
    lp,lr,lb,lt = evaluate(latent,'trajectory_summary',HISTORY)
    half = draws.shape[1]//2
    early,late = draws[:,:half],draws[:,half:]
    cov1 = np.stack([np.cov(early[:,:,i].reshape(-1,m*p),rowvar=False) for i in range(m)])
    cov2 = np.stack([np.cov(late[:,:,i].reshape(-1,m*p),rowvar=False) for i in range(m)])
    covariance_drift = np.linalg.norm(cov2-cov1)/np.linalg.norm(cov1)
    gc_drift = np.max(abs(latent[:,:half,7:9].mean(axis=(0,1))-latent[:,half:,7:9].mean(axis=(0,1)))/
                      np.maximum(latent[:,:,7:9].std(axis=(0,1)),1e-30))
    active_groups = active[off]
    qualified = bool(gp.all() and lp.all() and cp.mean()>=.95 and covariance_drift<=.15 and gc_drift<=.15)
    partial = bool(gp.mean()>=.90 and gp[active_groups].all() and lp.mean()>=.8)
    status = 'QUALIFIED' if qualified else 'PARTIALLY_QUALIFIED' if partial else 'UNQUALIFIED'
    row = dict(meta,status=status,chains=len(chains),retained_per_chain=draws.shape[1],unstable_fraction=np.mean(latent[:,:,0]>=1),
        coefficient_pass_fraction=cp.mean(),group_pass_fraction=gp.mean(),summary_pass_fraction=lp.mean(),
        maximum_Rhat=max(np.max(cr),np.max(gr),np.max(lr)),p95_coefficient_Rhat=np.quantile(cr,.95),
        min_bulk_ESS=min(np.min(cb),np.min(gb),np.min(lb)),min_tail_ESS=min(np.min(ct),np.min(gt),np.min(lt)),
        covariance_half_drift=covariance_drift,GC_summary_half_drift_SD=gc_drift)
    return row,diagnostics


def oracle(data,phi,b,q,prior):
    p,m,_ = data['A'].shape
    z = study.prior_study.geom.design(data['x'],phi,p)[:,:p*m]
    x = data['x'][p:]
    r = x-phi[p:]@b.T
    a,cov,_ = vb.coefficient(z.T@z,r.T@z,q,prior)
    return a,cov,(z.T@z/len(z),x.T@z/len(z),r.T@z/len(z),x.T@x/len(z))


def run_metrics(meta,data,phi,q,b,truth_gc,models,config):
    p,m,_ = data['A'].shape
    truth = np.hstack(data['A'])
    off = ~np.eye(m,dtype=bool)
    active = data['mask']&off
    labels = np.tile(np.where(active,'active',np.where(off,'inactive','self')),(1,p))
    rng = np.random.default_rng(np.random.SeedSequence([meta['seed'],round(meta['rho']*100),4156]))
    result = {k:[] for k in ('recovery','calibration','GC','GC_curves','posterior_moments','edge_scores','fidelity','factorization')}
    n_gc = config['spectral_samples']
    gibbs = models.get('GIBBS')
    oracle_moments = models['ORACLE-STATE']['moments']
    for label,model in models.items():
        ident = dict(meta,method=label,reference_status=model.get('reference_status','N/A'))
        a,cov = model['a'],model['cov']
        if label=='GIBBS':
            draws = model['draws']
        else:
            draws = np.stack([a[i]+rng.normal(size=(2048,a.shape[1]))@np.linalg.cholesky(cov[i]).T for i in range(m)],axis=1)
        gs = np.linalg.norm(draws.reshape(-1,m,p,m),axis=2)
        scores = np.linalg.norm(a.reshape(m,p,m),axis=1)
        for field,values in [('mean_norm',scores),('expected_norm',gs.mean(axis=0)),('prob_norm_gt_threshold',(gs>config['group_effect']).mean(axis=0))]:
            ap,auc = study.greedy.ranking(active[off],values[off])
            result['edge_scores'].append(dict(ident,score_type=field,AUPRC=ap,AUROC=auc,prevalence=active[off].mean()))
        base = study.prior_study.metrics(vb.unpack(a,p),q,data,truth_gc,config)
        values = dict(inactive_energy=np.sum(a[labels=='inactive']**2),Q_error=study.relative(np.diag(q),data['Q']),
            B_error=study.relative(b,data['Theta_true'].reshape(m,-1)))
        result['recovery'].append(dict(ident,**base,**values,
            inactive_error_fraction=base['false_fraction'],state_NRMSE=model.get('state_NRMSE')))
        coeff_sd = np.sqrt(np.diagonal(cov,axis1=1,axis2=2))
        for category in ('active','inactive','self'):
            mask = labels==category
            for level in (.50,.90,.95):
                if label=='GIBBS':
                    lo,hi = np.quantile(draws[:,mask],[(1-level)/2,(1+level)/2],axis=0)
                else:
                    width = norm.ppf((1+level)/2)*coeff_sd[mask]
                    lo,hi = a[mask]-width,a[mask]+width
                z = (a-truth)[mask]/coeff_sd[mask]
                result['calibration'].append(dict(ident,edge_class=category,nominal=level,
                    coverage=np.mean((truth[mask]>=lo)&(truth[mask]<=hi)),mean_width=np.mean(hi-lo),
                    standardized_bias=z.mean(),standardized_RMSE=np.sqrt(np.mean(z*z))))
        for i,j in np.ndindex(m,m):
            loc = np.arange(p)*m+j
            category = 'self' if i==j else 'active' if active[i,j] else 'inactive'
            row = dict(ident,target=i,source=j,edge_class=category,error=np.linalg.norm(a[i,loc]-truth[i,loc]),
                       signed_bias=np.mean(a[i,loc]-truth[i,loc]),mean_norm=scores[i,j])
            if gibbs is not None and label in study.METHODS:
                g_mean,g_cov = gibbs['a'][i,loc],gibbs['cov'][i][np.ix_(loc,loc)]
                v = cov[i][np.ix_(loc,loc)]
                ratio = np.diag(v)/np.diag(g_cov)
                row.update(mean_standardized_RMSE=np.sqrt(np.mean((a[i,loc]-g_mean)**2/np.diag(g_cov))),
                           mean_relative_discrepancy=study.relative(a[i,loc],g_mean),variance_ratio=np.median(ratio),
                           sd_ratio=np.median(np.sqrt(ratio)),covariance_error=study.relative(v,g_cov),
                           covariance_eigenvalue_error=study.relative(np.linalg.eigvalsh(v),np.linalg.eigvalsh(g_cov)),
                           full_row_cov_error=study.relative(cov[i],gibbs['cov'][i]),qualified=gibbs['reference_status']=='QUALIFIED')
            result['fidelity'].append(row)
        gram,xz,zr,xx = model['moments']
        gram_norm,_ = study.prior_study.geom.normalized(gram,study.greedy.TOL)
        eig = np.linalg.eigvalsh(gram)
        weights = np.maximum(eig,0)/eig.sum()
        result['posterior_moments'].append(dict(ident,Szz_error=study.relative(gram,oracle_moments[0]),
            Sxz_error=study.relative(xz,oracle_moments[1]),Szr_error=study.relative(zr,oracle_moments[2]),
            Sxx_error=study.relative(xx,oracle_moments[3]),condition=np.linalg.cond(gram),
            effective_rank=np.exp(-np.sum(weights[weights>0]*np.log(weights[weights>0]))),
            mutual_coherence=np.max(abs(gram_norm-np.diag(np.diag(gram_norm)))),
            Szz_Gibbs_error=study.relative(gram,gibbs['moments'][0]) if gibbs is not None else np.nan,
            active_Szr_oracle_error=study.relative(zr[labels=='active'],oracle_moments[2][labels=='active'])))
        sample = draws[np.linspace(0,len(draws)-1,n_gc,dtype=int)]
        gc_metrics(result,ident,sample,a,p,q,truth_gc,active,off,config)
    if gibbs is not None:
        a = gibbs['a']
        zz,xz,zr,xx = gibbs['moments']
        gap = gibbs['AZZ']-a@zz
        rgap = gibbs['Ar']-np.sum(a*zr,axis=1)
        restricted = gibbs['draws'][:,labels=='active']
        history = gibbs['diagnostics']
        for group in ('active','inactive','self'):
            ix = labels==group
            out = dict(meta,group=group,AZZ_factorization_gap=np.linalg.norm(gap[ix]),
                       AZZ_relative_gap=np.linalg.norm(gap[ix])/max(np.linalg.norm((a@zz)[ix]),1e-30),
                       A_zr_row_factorization_gap=np.linalg.norm(rgap))
            if group=='active':
                out['max_A_state_summary_correlation'] = np.nanmax(abs(np.corrcoef(restricted.T,history[:,1:3].T)[:-2,-2:]))
                out['max_A_lag_summary_correlation'] = np.nanmax(abs(np.corrcoef(restricted.T,history[:,3:7].T)[:-4,-4:]))
            result['factorization'].append(out)
    return result


def gc_metrics(result,meta,draws,a,p,q,truth,active,off,config):
    spectra = study.A.spectra
    def spectrum(beta):
        matrices = vb.unpack(beta,p)
        radius = study.greedy.var_companion_spectral_radius(matrices)
        return (spectra(dict(A=matrices,Q=np.diag(q)),config) if radius<1. else None),radius
    def record(curve,label,**values):
        integrated = np.trapezoid(curve[:,off],axis=0)
        truth_int = np.trapezoid(truth[:,off],axis=0)
        labels = active[off]
        ap,auc = study.greedy.ranking(labels,integrated)
        k = int(labels.sum())
        top = np.argsort(-integrated,kind='stable')[:k]
        result['GC'].append(dict(meta,summary=label,GC_AUPRC=ap,GC_AUROC=auc,GC_NRMSE=study.relative(curve[:,off],truth[:,off]),
            rank_spearman=spearmanr(integrated,truth_int).statistic,precision_at_true_count=labels[top].mean(),
            recall_at_true_count=labels[top].mean(),active_GC_error=np.mean(abs(curve[:,active]-truth[:,active])),
            inactive_GC_magnitude=np.mean(curve[:,off&~active]),false_positive_GC_energy=np.sum(curve[:,off&~active]**2),
            prevalence=labels.mean(),**values))
    mean,radius = spectrum(a)
    collected,radii = [],[]
    for sample in draws:
        value,r = spectrum(sample)
        radii.append(r)
        if value is not None:
            collected.append(value)
    info = dict(mean_radius=radius,attempted=len(draws),stable=len(collected),unstable_fraction=1-len(collected)/len(draws),
                radius_min=min(radii),radius_median=np.median(radii),radius_max=max(radii))
    if mean is not None:
        record(mean,'GC_OF_MEAN',**info)
    if collected:
        samples = np.array(collected)
        expected = samples.mean(axis=0)
        mcse = samples.std(axis=0,ddof=1)/np.sqrt(len(samples)) if len(samples)>1 else np.full_like(expected,np.nan)
        status = 'EXPECTED_GC' if len(samples)==len(draws) else 'EXPECTED_GC_CONDITIONAL_STABLE'
        record(expected,status,nominal_MCSE_RMS=np.sqrt(np.mean(mcse**2)),**info)
        lo,mid,hi = np.quantile(samples,[.025,.5,.975],axis=0)
        chosen = np.vstack([np.argwhere(active)[:1],np.argwhere(off&~active)[:1]])
        for i,j in chosen:
            for k,w in enumerate(np.linspace(0,.5,len(truth))):
                result['GC_curves'].append(dict(meta,summary=status,target=i,source=j,active=active[i,j],frequency=w,
                    truth=truth[k,i,j],mean=expected[k,i,j],median=mid[k,i,j],lo=lo[k,i,j],hi=hi[k,i,j],
                    exceedance=np.mean(samples[:,k,i,j]>config['GC_effect']),used=len(samples)))
    return

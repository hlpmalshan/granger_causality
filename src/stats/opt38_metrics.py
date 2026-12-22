"""Frozen point metrics, alpha-tail diagnostics and predeclared equivalence."""
from types import SimpleNamespace
import numpy as np
from scipy.stats import spearmanr
from src.stats.scale84_metrics import latent_metrics
from src.stats.gp_ard_diagnostics import coefficient_metrics,spectral_metrics
from src.stats.gp_moment_meg_metrics import point_ranking
from src.ssm.tempered_screen import frozen_screen_scores,make_support

PRIMARY_RELATIVE=('smoothed_state_MSE','active_RMSE','zero_RMSE','active_lag_shape_error',
    'active_spectral_gc_NRMSE','integrated_gc_RMSE')
PRIMARY_ABSOLUTE=('mean_curve_correlation','A_norm_AUPRC','GC_AUPRC')


def alpha_diagnostic(model,previous,truth,iteration):
    alpha=np.asarray(model.alpha_mean_)
    off=~np.eye(model.n_states,dtype=bool)
    valid=off&np.isfinite(alpha)&np.isfinite(previous)&(previous>0)
    delta=np.full_like(alpha,np.nan)
    delta[valid]=np.abs(alpha[valid]-previous[valid])/np.maximum(np.abs(previous[valid]),1e-12)
    values=delta[valid]
    if not len(values):
        return {},{}
    target,source=np.unravel_index(np.nanargmax(delta),delta.shape)
    sources=np.flatnonzero(valid[target])
    order=sources[np.lexsort((sources,alpha[target,sources]))]
    rank=int(np.flatnonzero(order==source)[0])+1
    cols=model._source_columns(source)
    mean=model._beta_means_[target,cols]
    covariance=model.A_row_covariances_[target][np.ix_(cols,cols)]
    second=float(mean@model.kernel_precision@mean+np.sum(model.kernel_precision*covariance.T))
    cutoff=float(alpha[target,order[min(7,len(order)-1)]])
    contribution=(alpha[valid]-previous[valid])**2
    fractions=np.sort(contribution)[::-1]/max(float(contribution.sum()),1e-300)
    summary=dict(iteration=iteration,alpha_change_max=float(values.max()),alpha_change_median=float(np.median(values)),
        alpha_change_q90=float(np.quantile(values,.9)),alpha_change_q95=float(np.quantile(values,.95)),
        alpha_change_q99=float(np.quantile(values,.99)),offending_group=f'{target}<-{source}',
        offending_group_alpha=float(alpha[target,source]),offending_group_A_norm=float(np.linalg.norm(mean)),
        offending_group_score_rank=rank,offending_group_top8=rank<=8,
        top1_fraction_of_squared_alpha_step=float(fractions[0]),top5_fraction_of_squared_alpha_step=float(fractions[:5].sum()),
        alpha_global_gate='relative L2, not groupwise maximum')
    group=dict(iteration=iteration,target=int(target),source=int(source),alpha=float(alpha[target,source]),
        relative_alpha_change=float(delta[target,source]),posterior_mean_lag_vector_norm=float(np.linalg.norm(mean)),
        posterior_second_moment=second,alpha_rank=rank,in_top8=rank<=8,distance_from_top8_cutoff=float(alpha[target,source]-cutoff),
        true_active=bool(truth[target,source]),diagnostic_only=True)
    return summary,group


def screen(model,data,rule,rule_sha):
    smooth=model.smooth(data['y'],data['u'],model.A_mean_matrices_)
    stats=model._compute_posterior_sufficient_statistics(smooth,data['u'])
    values=frozen_screen_scores(model.alpha_mean_,stats['S_zz'],stats['S_zx'])
    support=make_support(model.alpha_mean_,np.asarray(model.A_mean_matrices_),values,rule,rule_sha)
    return support,values


def evaluate(model,data,truth_spectra,config,rule,rule_sha,method):
    A=np.asarray(model.A_mean_matrices_)
    m=model.n_states
    retained=np.ones((m,m),bool)
    if model.active_sources is not None:
        retained[:]=False
        for target,sources in enumerate(model.active_sources):
            retained[target,sources]=True
    adapter=SimpleNamespace(A_mean_matrices_=A,n_states=m,alpha_mean_=model.alpha_mean_)
    metrics={**latent_metrics(model.smoothed_state_mean_,data['x'],{}),**coefficient_metrics(adapter,data,{})[0]}
    omega=np.linspace(0,np.pi,config['scientific_configuration']['n_frequencies'])
    spectral,_,spectra=spectral_metrics(adapter,{**data,'Q':model.Q},{},omega,truth_spectra)
    metrics.update(spectral)
    off=~np.eye(m,dtype=bool)
    norms=np.linalg.norm(A,axis=0)
    norms[~retained]=0.
    integrated=np.trapezoid(spectra,omega,axis=0)
    integrated[~retained]=0.
    metrics['A_norm_AUPRC']=point_ranking(data['mask'][off],norms[off],{},'frozen A lag norm')['AUPRC']
    metrics['GC_AUPRC']=point_ranking(data['mask'][off],integrated[off],{},'frozen integrated spectral GC')['AUPRC']
    from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
    metrics.update(objective=float(model.history_[-1]['ELBO']),
        observed_likelihood=float(model.history_[-1]['observed_log_likelihood']),
        spectral_radius=float(var_companion_spectral_radius(A)),converged=bool(model.converged_))
    support,values=(screen(model,data,rule,rule_sha) if method=='IND-DENSE' else (None,None))
    return dict(metrics=metrics,A=A,B=np.asarray(model.B_matrices),Q=model.Q.copy(),alpha=model.alpha_mean_.copy(),
        state_mean=model.smoothed_state_mean_.copy(),screen=support,screen_values=values,retained=retained)


def relative_difference(a,b):
    return float(np.linalg.norm(np.asarray(a)-b)/max(np.linalg.norm(b),1e-12))


def compare(candidate,reference,data,estimate_B,estimate_Q,method):
    a,b=candidate['metrics'],reference['metrics']
    row=dict(D_A=relative_difference(candidate['A'],reference['A']),
        D_B=relative_difference(candidate['B'],reference['B']) if estimate_B else 0.,
        D_Q=relative_difference(candidate['Q'],reference['Q']) if estimate_Q else 0.,
        latent_correlation_difference=float(a['global_correlation']-b['global_correlation']),
        alpha_relative_difference=relative_difference(np.nan_to_num(candidate['alpha']),np.nan_to_num(reference['alpha'])),
        objective_difference=float(a['objective']-b['objective']),likelihood_difference=float(a['observed_likelihood']-b['observed_likelihood']))
    metric_checks=[]
    for key in PRIMARY_RELATIVE:
        if key not in a or key not in b:
            raise ValueError('Missing required scientific metric: '+key)
        value=float((a[key]-b[key])/max(abs(b[key]),1e-12))
        row[key+'_relative_difference']=value
        metric_checks.append(bool(np.isfinite(value) and abs(value)<=.01))
    for key in PRIMARY_ABSOLUTE:
        value=float(a[key]-b[key])
        row[key+'_difference']=value
        # Bounded correlation/ranking scores are audited on their native scale.
        # The 1% rule is also checked relative to the reference magnitude.
        relative=value/max(abs(b[key]),1e-12)
        row[key+'_relative_difference']=float(relative)
        metric_checks.append(bool(np.isfinite(relative) and abs(relative)<=.01))
    screen_ok=True
    ranks=[]
    if method=='IND-DENSE':
        left,right=candidate['screen']['retained'],reference['screen']['retained']
        off=~np.eye(len(left),dtype=bool)
        union=np.sum((left|right)&off)
        jaccard=float(np.sum((left&right)&off)/max(union,1))
        exact=bool(np.array_equal(left,right))
        same_retention=bool(np.array_equal((left&data['mask']).sum(axis=1),(right&data['mask']).sum(axis=1)))
        row.update(screen_exact=exact,screen_Jaccard=jaccard,true_active_retention_unchanged=same_retention)
        screen_ok=exact or (jaccard>=.99 and same_retention)
        for score in ('ALPHA','MOMENT'):
            x,y=candidate['screen_values']['scores'][score],reference['screen_values']['scores'][score]
            for target in range(len(left)):
                sources=np.flatnonzero(off[target])
                order_x=sources[np.lexsort((sources,-x[target,sources]))]
                order_y=sources[np.lexsort((sources,-y[target,sources]))]
                top_x,top_y=order_x[:8],order_y[:8]
                row[f'{score}_top8_exact']=row.get(f'{score}_top8_exact',True) and bool(set(top_x)==set(top_y))
                ranks.append(dict(target=target,score=score,Spearman=float(spearmanr(x[target,sources],y[target,sources]).statistic),
                    top8_membership_agreement=bool(set(top_x)==set(top_y)),top8_order_agreement=bool(np.array_equal(top_x,top_y)),
                    rank8_rank9_margin=float(x[target,order_x[7]]-x[target,order_x[8]])))
    else:
        # Fixed-support refits still receive the requested alpha-rank audit;
        # these descriptive ranks never change the committed support.
        x,y=candidate['alpha'],reference['alpha']
        for target in range(len(x)):
            sources=np.flatnonzero(np.isfinite(x[target])&np.isfinite(y[target])&(np.arange(len(x))!=target))
            ox=sources[np.lexsort((sources,x[target,sources]))]
            oy=sources[np.lexsort((sources,y[target,sources]))]
            ranks.append(dict(target=target,score='ALPHA',Spearman=float(spearmanr(x[target,sources],y[target,sources]).statistic),
                top8_membership_agreement=bool(set(ox[:8])==set(oy[:8])),top8_order_agreement=bool(np.array_equal(ox[:8],oy[:8])),
                rank8_rank9_margin=float(np.log(x[target,ox[8]])-np.log(x[target,ox[7]])) if len(ox)>8 else float('nan'),
                rank_scope='fixed retained groups only'))
    row['metrics_equivalent']=bool(all(metric_checks))
    row['scientifically_equivalent']=bool(row['D_A']<=1e-3 and row['D_B']<=1e-3 and row['D_Q']<=1e-3 and
        abs(row['latent_correlation_difference'])<=1e-4 and all(metric_checks) and screen_ok)
    return row,ranks

"""38A dataset-first factorial contrasts and frozen descriptive decisions."""
import numpy as np
import pandas as pd
from src.stats.bq38_support import CELLS,METHODS,NETWORKS,CELL_CODES

PRIMARY={'active_A_RMSE':('active_RMSE','lower'),'zero_A_RMSE':('zero_RMSE','lower'),
    'lag_shape_error':('active_lag_shape_error','lower'),'latent_correlation':('global_correlation','higher'),
    'latent_MSE':('smoothed_state_MSE','lower'),'screen_recall':('screen_recall','higher'),
    'A_AUPRC':('A_norm_AUPRC','higher'),'spectral_GC_NRMSE':('active_spectral_gc_NRMSE','lower'),
    'GC_AUPRC':('GC_AUPRC','higher')}
ABSOLUTE=('active_RMSE','active_lag_shape_error','active_spectral_gc_NRMSE','global_correlation')


def absolute_checks(estimated,known):
    return {**{key:estimated[key]<=1.25*known[key] for key in ABSOLUTE[:3]},
        'global_correlation':estimated['global_correlation']>=known['global_correlation']-.03}


def gp_value(group):
    means={m:group[group.method==m].select_dtypes(include=[np.number]).mean().to_dict() for m in METHODS}
    gp,hard=means['G2_TDC_025'],means['IND-HARD-REFIT']
    improvements={name:1-gp[key]/max(hard[key],1e-30) for name,key in (
        ('active_improvement','active_RMSE'),('lag_improvement','active_lag_shape_error'),('spectral_improvement','active_spectral_gc_NRMSE'))}
    null_ratio=gp['zero_RMSE']/max(hard['zero_RMSE'],1e-30)
    mse_ratio=gp['smoothed_state_MSE']/max(hard['smoothed_state_MSE'],1e-30)
    counts={m:int(group[group.method==m].unstable_raw_final_fit.sum()) for m in METHODS}
    benefit=improvements['active_improvement']>=.05 or improvements['lag_improvement']>=.10 or improvements['spectral_improvement']>=.05
    return {**improvements,'null_ratio':null_ratio,'latent_MSE_ratio':mse_ratio,
        'additional_instability':counts['G2_TDC_025']>counts['IND-HARD-REFIT'],
        'GP_INCREMENTAL_VALUE':bool(benefit and null_ratio<=1.10 and mse_ratio<=1.05 and counts['G2_TDC_025']<=counts['IND-HARD-REFIT'])}


def factorial_rows(frame):
    rows=[]
    for (method,network,rep),group in frame.groupby(['method','network','replicate']):
        if set(group.cell)!=set(CELLS) or len(group)!=4:
            raise ValueError('A factorial contrast requires all four paired cells')
        cells=group.set_index('cell')
        for metric,(key,direction) in PRIMARY.items():
            a,b,c,d=[float(cells.loc[cell,key]) for cell in CELLS]
            rows.append(dict(method=method,network=int(network),replicate=int(rep),metric=metric,direction=direction,
                C00=a,C10=b,C01=c,C11=d,B_main_effect=.5*((b-a)+(d-c)),
                Q_main_effect=.5*((c-a)+(d-b)),BQ_interaction=d-b-c+a))
    return rows


def clustered_intervals(frame,contrasts,config):
    rng=np.random.default_rng(config['bootstrap_seed'])
    selected=rng.integers(0,len(NETWORKS),size=(config['bootstrap_samples'],len(NETWORKS)))
    rows=[]
    def append(values,meta):
        means=np.asarray([np.mean(values.loc[n]) for n in NETWORKS])
        draws=means[selected].mean(axis=1)
        rows.append({**meta,'estimate':float(means.mean()),'CI_low':float(np.quantile(draws,.025)),
            'CI_high':float(np.quantile(draws,.975)),'resamples':config['bootstrap_samples'],
            'seed':config['bootstrap_seed'],'resampling_unit':'true network; all observation replicates retained','descriptive_only':True})
    for (method,metric,direction),group in contrasts.groupby(['method','metric','direction']):
        for field in ('B_main_effect','Q_main_effect','BQ_interaction'):
            append(group.set_index('network')[field],dict(comparison=field,method=method,metric=metric,direction=direction))
        append(group.set_index('network').C11-group.set_index('network').C00,
            dict(comparison='C11_minus_C00',method=method,metric=metric,direction=direction))
    c11=frame[frame.cell=='BEST_QEST']
    for metric,(key,direction) in PRIMARY.items():
        pair=c11.pivot(index=['network','replicate'],columns='method',values=key)
        values=(pair.G2_TDC_025-pair['IND-HARD-REFIT']).reset_index().set_index('network')[0]
        append(values,dict(comparison='G2_minus_IND_HARD_C11',method='G2_TDC_025',metric=metric,direction=direction))
    return rows


def decide(frame,support,contrasts):
    if len(frame)!=108 or not frame.converged.all() or frame.duplicated(['cell','method','network','replicate']).any():
        raise ValueError('Scientific decision requires all 108 primary results')
    if any(len(group)!=9 for _,group in frame.groupby(['cell','method'])):
        raise ValueError('Every method/cell requires exactly nine paired datasets')
    bycell=[]
    means={}
    for cell,group in frame.groupby('cell'):
        bycell.append(dict(cell=cell,**gp_value(group)))
        means[cell]=group[group.method=='G2_TDC_025'].select_dtypes(include=[np.number]).mean().to_dict()
    incremental={row['cell']:row for row in bycell}
    per=support[support.cell=='BEST_QEST'].groupby('network')[['active_retained','active_total']].sum()
    recall=float(per.active_retained.sum()/per.active_total.sum())
    min_recall=float((per.active_retained/per.active_total).min())
    screen=recall>=.90 and min_recall>=.85
    absolute=absolute_checks(means['BEST_QEST'],means['BKNOWN_QKNOWN'])
    unstable={cell:int(frame[(frame.cell==cell)&(frame.method=='G2_TDC_025')].unstable_raw_final_fit.sum()) for cell in CELLS}
    robust=bool(all(absolute.values()) and incremental['BEST_QEST']['GP_INCREMENTAL_VALUE'] and unstable['BEST_QEST']<=unstable['BKNOWN_QKNOWN'])
    bclose=all(absolute_checks(means['BEST_QKNOWN'],means['BKNOWN_QKNOWN']).values())
    qclose=all(absolute_checks(means['BKNOWN_QEST'],means['BKNOWN_QKNOWN']).values())
    metrics=['active_A_RMSE','lag_shape_error','spectral_GC_NRMSE','latent_correlation']
    effects=contrasts[(contrasts.method=='G2_TDC_025')&contrasts.metric.isin(metrics)].groupby('metric')[['B_main_effect','Q_main_effect','BQ_interaction']].mean()
    b,q,interaction,interaction_explains_crossing=[],[],[],[]
    for metric in metrics:
        sign=-1 if metric=='latent_correlation' else 1
        b.append(max(0.,sign*effects.loc[metric,'B_main_effect']))
        q.append(max(0.,sign*effects.loc[metric,'Q_main_effect']))
        interaction.append(sign*effects.loc[metric,'BQ_interaction'])
        key=PRIMARY[metric][0]
        additive=means['BEST_QKNOWN'][key]+means['BKNOWN_QEST'][key]-means['BKNOWN_QKNOWN'][key]
        boundary=means['BKNOWN_QKNOWN'][key]-.03 if key=='global_correlation' else 1.25*means['BKNOWN_QKNOWN'][key]
        additive_pass=additive>=boundary if key=='global_correlation' else additive<=boundary
        interaction_explains_crossing.append(not absolute[key] and additive_pass and interaction[-1]>0)
    b,q=np.asarray(b),np.asarray(q)
    bdominates=bool(np.all(b>=q)&np.any(b>q))
    qdominates=bool(np.all(q>=b)&np.any(q>b))
    if not screen:
        status='ESTIMATED_NUISANCE_DISRUPTS_A_SCREENING'
    elif not incremental['BEST_QEST']['GP_INCREMENTAL_VALUE']:
        status='GP_INCREMENTAL_VALUE_LOST_WITH_ESTIMATED_NUISANCE'
    elif robust:
        status='GP_A_ROBUST_TO_ESTIMATED_BQ'
    elif not bclose and qclose and bdominates:
        status='GP_A_DEGRADATION_PRIMARILY_FROM_B_ESTIMATION'
    elif not qclose and bclose and qdominates:
        status='GP_A_DEGRADATION_PRIMARILY_FROM_Q_ESTIMATION'
    elif bclose and qclose and any(interaction_explains_crossing):
        status='GP_A_DEGRADATION_FROM_BQ_INTERACTION'
    else:
        status='ESTIMATED_BQ_COMPLETED_WITH_MIXED_DEGRADATION'
    return status,dict(GP_A_ROBUST_TO_ESTIMATED_BQ=robust,SCREEN_ROBUST_TO_ESTIMATED_BQ=bool(screen),
        original_37G_screen_gate=bool(recall>=.95 and min_recall>=.90),screen_aggregate_recall=recall,
        screen_minimum_network_recall=min_recall,absolute_C11_checks=absolute,
        B_only_close_to_C00=bool(bclose),Q_only_close_to_C00=bool(qclose),B_effect_dominates=bdominates,
        Q_effect_dominates=qdominates,GP_incremental_by_cell=bycell,method_cell_means=means)

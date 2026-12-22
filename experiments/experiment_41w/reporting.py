"""Matched conditional analyses, stage gates and reports for Experiment 41W."""
import json

import numpy as np
import pandas as pd

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41w import study
from src.utils.qshrink38_io import atomic_csv

KEY=study.u.KEY
POST=study.u.PRIMARY
GLS='SELF-AMP-GLS-NC'
EDGE=[*KEY,'target','source']
STEPS={'raw_delta':'oracle_raw','bounded_delta':'oracle_bounded','accepted_delta':'oracle_accepted'}


def conditional(root,records):
    frame=pd.DataFrame([row for result in records for row in result['edges']])
    gc=pd.DataFrame([row for result in records for row in result['recovery']])
    atomic_csv(frame,root/'conditional_draws.csv')
    atomic_csv(gc,root/'conditional_GC.csv')
    ref=frame[frame.method.eq(POST)].set_index(EDGE+['draw'])
    obs=frame[frame.method.eq(GLS)].set_index(EDGE+['draw'])
    rows=[]
    for identity,block in frame.groupby([*EDGE,'method'],sort=False):
        indexed=block.set_index(EDGE+['draw'])
        p,o=ref.reindex(indexed.index),obs.reindex(indexed.index)
        for stage,truth in STEPS.items():
            valid=indexed[[stage,truth]].notna().all(axis=1)&p[stage].notna()&o[stage].notna()
            if not valid.any():
                continue
            b=indexed.loc[valid]
            error=b[stage]-b[truth]
            pe=p.loc[valid,stage]-b[truth]
            oe=o.loc[valid,stage]-b[truth]
            score_error=b.score-b.oracle_score
            mse=np.mean(error**2)
            variance=error.var(ddof=0)
            np.testing.assert_allclose(mse,variance+error.mean()**2,rtol=1e-9,atol=1e-10)
            amplitude=b.baseline+b[stage]-b.true_amplitude
            post_amplitude=b.baseline+p.loc[valid,stage]-b.true_amplitude
            rows.append(dict(zip([*EDGE,'method'],identity),stage=stage,draws=len(b),alpha=b.alpha.mean() if 'alpha' in b else np.nan,
                correction_bias_squared=error.mean()**2,correction_variance=variance,correction_MSE=mse,
                POST_MSE=np.mean(pe**2),GLS_MSE=np.mean(oe**2),score_bias_squared=score_error.mean()**2,
                score_variance=score_error.var(ddof=0),score_MSE=np.mean(score_error**2),
                amplitude_MSE=np.mean(amplitude**2),POST_amplitude_MSE=np.mean(post_amplitude**2),
                active=bool(b.true_amplitude.iloc[0]>0),sign_agreement=np.mean(np.sign(b.score)==np.sign(b.oracle_score)),
                acceptance=(b.eligible&b.gamma.gt(0)).mean(),
                inactive_amplification=np.mean(b.loc[b.true_amplitude.eq(0),stage]>0),
                paired_error_covariance=np.mean((pe-pe.mean())*(oe-oe.mean())),
                paired_error_correlation=(pe.corr(oe) if len(pe)>1 and pe.std()>0 and oe.std()>0 else np.nan)))
    result=pd.DataFrame(rows)
    atomic_csv(result,root/'conditional_bias_variance.csv')
    return result,gc


def feasibility(bias,gc,recovery,scores,draws):
    if bias.empty or draws!=32:
        return []
    output=[]
    for method in study.POLICIES:
        cells=[]
        for rho in (0.,.95):
            data=bias.query("method==@method and rho==@rho and stage=='accepted_delta' and draws==@draws")
            candidate=recovery.query('method==@method and rho==@rho').set_index(KEY)
            base=recovery.query('method==@POST and rho==@rho').set_index(KEY).reindex(candidate.index)
            S=scores.query('rho==@rho').groupby([*KEY,'method']).normalized_error.median().unstack()
            peer=gc.query('rho==@rho and method==@POST').set_index(KEY+['draw'])
            assess=gc.query('rho==@rho and method==@method').set_index(KEY+['draw'])
            inactive=data.loc[~data.active]
            gains=bool(len(candidate)==6 and (np.median(candidate.protected_amplitude_RMSE-base.protected_amplitude_RMSE)<0
                        or np.median(S[method]-S[POST])<0))
            ratio=data.correction_MSE.mean()/max(data.POST_MSE.mean(),1e-30)
            gls_ratio=data.correction_MSE.mean()/max(data.GLS_MSE.mean(),1e-30)
            coverage=int(candidate.covered_dimensions.sum())
            checks=dict(complete=len(data)==2*20 and len(assess)==2*draws,POST_MSE=bool(ratio<=.9),
                GLS_MSE=bool(gls_ratio<1),amplitude=bool(data.amplitude_MSE.mean()<=data.POST_amplitude_MSE.mean()),
                inactive_coefficient=bool(inactive.amplitude_MSE.mean()<=1.05*inactive.POST_amplitude_MSE.mean()),
                inactive_GC=bool((assess.inactive_direct_GC_SSE/peer.inactive_direct_GC_SSE.clip(lower=1e-30)).median()<=1.05),
                coverage=bool(coverage>=80 and assess.coverage.mean()>=80/6),
                stable=bool(len(assess)>0 and assess.spectral_radius.lt(study.d.q.RADIUS).all()),
                archived_effect=gains)
            cells.append(dict(rho=rho,conditional_edges=len(data),coverage=coverage,POST_ratio=ratio,GLS_ratio=gls_ratio,
                              checks=checks,passes=all(checks.values())))
        output.append(dict(method=method,conditions=cells,passes=all(cell['passes'] for cell in cells)))
    return output


def response_gate(frame,method):
    cells=[]
    for rho in (0.,.95):
        data=frame.query('rho==@rho and method==@method')
        zero=data.loc[data.generating_gamma.eq(0)].set_index(KEY)
        final=data.loc[data.generating_gamma.eq(.50) & data.status.eq('VALID')].set_index(KEY)
        peer=frame.query("rho==@rho and method=='POST-EXPECTED' and generating_gamma==.50").set_index(KEY)
        diff=final[['normalized_error','correction_error']]-zero[['normalized_error','correction_error']]
        scores=final.normalized_error-peer.normalized_error
        cells.append(dict(rho=rho,checked=len(final),score_change=diff.normalized_error.median(),
                          correction_change=diff.correction_error.median(),versus_POST=scores.median(),
                          passes=bool(len(final)==6 and diff.normalized_error.median()<0 and
                                      diff.correction_error.median()<0 and scores.median()<0)))
    return cells


def practical(root,recovery,feedback,bias,conditional_gc,qualified):
    metrics=[*study.r.METRICS,'spectral_radius']
    main=recovery[recovery.status.eq('VALID')].copy()
    if not feedback.empty:
        final=feedback.sort_values('step').groupby([*KEY,'method'],as_index=False).tail(1).copy()
        final=final[final.status.eq('VALID')]
        # Runtime includes all attempted sweeps, including a rejected last step.
        seconds=feedback.groupby([*KEY,'method']).seconds.sum()
        final['seconds']=seconds.reindex(pd.MultiIndex.from_frame(final[[*KEY,'method']])).to_numpy()
        main=pd.concat([main,final],ignore_index=True)
    candidates=[*study.POLICIES,'FUSE-ONE-SHOT','FUSE-POST-REFINE','FUSE-RECURRENT']
    paired=[]
    for method in candidates:
        M=main.loc[main.method.eq(method)].set_index(KEY)
        for name in ('BASE',POST,'POST-RECURRENT'):
            B=main.loc[main.method.eq(name)].set_index(KEY)
            delta=M[metrics].join(B[metrics],how='inner',rsuffix='_baseline',validate='one_to_one')
            for field in metrics:
                delta[field+'_relative']=(delta[field]-delta[field+'_baseline'])/delta[field+'_baseline'].abs().clip(lower=1e-30)
                delta[field+'_delta']=delta[field]-delta[field+'_baseline']
            paired.extend(delta.assign(method=method,baseline=name).reset_index().to_dict('records'))
    frame=pd.DataFrame(paired)
    atomic_csv(frame,root/'practical_paired_effects.csv')
    decisions=[]
    runtime_limit=.10*pd.read_csv(study.qrun.SOURCE_P/'downstream_runtime.csv').seconds.median()
    for method in candidates:
        cells=[]
        for rho in (0.,.95):
            rows=frame.query("method==@method and baseline=='BASE' and rho==@rho")
            post=frame.query('method==@method and baseline==@POST and rho==@rho')
            recur=frame.query("method==@method and baseline=='POST-RECURRENT' and rho==@rho")
            estimates=main.query('method==@method and rho==@rho')
            enough=len(rows)==6
            med=rows.median(numeric_only=True)
            # The conditional study includes one-shot policies. Recursive methods
            # require their own matched conditional study before qualification.
            checks=dict(complete=enough,GC=bool(enough and med.GC_NRMSE_relative<=-.05),
                AP=bool(enough and med.GC_AUPRC_delta>=0),protected=bool(enough and med.protected_amplitude_RMSE_relative<=-.10),
                magnitude=bool(enough and med.amplitude_RMSE_relative<=-.05),A=bool(enough and med.RelErr_A_relative<=0),
                active=bool(enough and med.active_A_RMSE_relative<=.02),inactive=bool(enough and med.inactive_direct_GC_SSE_relative<=.05),
                bands=bool(enough and med[['GC_RMSE_mid_relative','GC_RMSE_high_relative']].le(.05).all()),
                consistency=bool(enough and rows.GC_NRMSE_relative.lt(0).mean()>=2/3),
                coverage=bool(enough and estimates.covered_dimensions.sum()>=80),
                stable=bool(enough and estimates.spectral_radius.lt(study.d.q.RADIUS).all()),
                conditional=method in qualified,runtime=bool(enough and estimates.seconds.median()<=runtime_limit),
                versus_POST=bool(len(post)==6 and post.GC_NRMSE_delta.median()<=0),
                versus_recurrent=bool(len(recur)==6 and recur.GC_NRMSE_delta.median()<=0))
            cells.append(dict(rho=rho,checks=checks,passes=all(checks.values())))
        dynamic=frame.query("method==@method and baseline=='BASE' and scenario!='N0'").GC_NRMSE_delta.median()
        decisions.append(dict(method=method,conditions=cells,dynamic=bool(dynamic<0),passes=bool(dynamic<0 and all(x['passes'] for x in cells))))
    atomic_csv(main,root/'practical_recovery.csv')
    return decisions


def figures(root,tables,bias,response,feedback,change):
    moment=tables['moment']
    for rho in (0.,.95):
        grid=moment.loc[moment.rho.eq(rho)&moment.family.isin(study.KINDS)]
        plot(root,f'fused_moment_fidelity_{rho}',grid,'family',['joint_error','gram_error','cross_error'],'alpha')
        rows=tables['score'].loc[tables['score'].rho.eq(rho)&tables['score'].family.isin(study.KINDS)]
        for scalar in (True,False):
            plot(root,f'score_fidelity_{rho}_{scalar}',rows.loc[rows.scalar.eq(scalar)],'family',
                 ['normalized_error','norm_ratio','orthogonal_error'],'alpha')
    psd=tables['psd']
    plot(root,'psd_feasibility',psd.loc[psd.family.isin(study.KINDS)],'family',['minimum','regularization','alpha_used'],'alpha')
    plot(root,'observation_posterior_agreement',tables['weights'],'method',['score_cosine','score_norm_ratio','paired_covariance'])
    plot(root,'temporal_pooling',tables['temporal'],'method',['joint_error','effective_transitions','GC_NRMSE'])
    plot(root,'dynamic_change_tracking',change,'scenario',['contrast','compatibility','true_change_fraction'],'history_end')
    plot(root,'GC_recovery',tables['recovery'].loc[tables['recovery'].method.isin(['BASE',POST,*study.POLICIES])],
         'method',['GC_NRMSE','GC_AUPRC','inactive_direct_GC_SSE'])
    plot(root,'frequency_resolved_GC',tables['frequency'].loc[tables['frequency'].method.isin(['BASE',POST,*study.POLICIES])],
         'method',['GC_RMSE'],'omega')
    plot(root,'runtime_accuracy',tables['recovery'].loc[tables['recovery'].method.isin([POST,*study.POLICIES])],
         'method',['GC_NRMSE','protected_amplitude_RMSE'],'seconds')
    import matplotlib.pyplot as plt
    for label,data,x,y in [('true_state_correction',tables['edge'],'true_raw','raw_delta'),
                           ('protected_tradeoff',tables['recovery'],'false_protected_A_RMSE','protected_amplitude_RMSE')]:
        fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
        subset=data.loc[data.method.isin([POST,GLS,'FUSE-FIXED','FUSE-TEMPORAL-RELIABILITY'])]
        for name,rows in subset.groupby('method'):
            ax.scatter(rows[x],rows[y],label=name,s=10,alpha=.55)
        ax.set(xlabel=x.replace('_',' '),ylabel=y.replace('_',' '))
        ax.legend(fontsize=7)
        fig.savefig(root/'figures'/f'{label}.png',dpi=200,facecolor='white')
        plt.close(fig)
    if not bias.empty:
        subset=bias.query("stage=='accepted_delta'")
        plot(root,'conditional_bias_variance',subset.loc[subset.method.isin([POST,GLS,*study.POLICIES])],
             'method',['correction_bias_squared','correction_variance','correction_MSE'])
        grid=subset.loc[subset.method.str.startswith('FUSE-RAW-')]
        plot(root,'correction_MSE_grid',grid,'rho',['correction_MSE','amplitude_MSE'],'alpha')
    if not response.empty:
        plot(root,'posterior_response',response,'method',['normalized_error','correction_error','state_NRMSE'],'generating_gamma')
    if not feedback.empty:
        plot(root,'feedback_trajectories',feedback,'method',['protected_amplitude_RMSE','false_protected_A_RMSE',
             'GC_NRMSE','score_disagreement'],'step')


def report(root,tables,bias,decision,resource):
    lines=['# Experiment 41W','**'+decision['classification']+'**',
           'The original Rank-EWMA-080 support, lag directions and nuisance parameters were held fixed. The archived panel uses a single underlying network.',
           '## Stages','```json\n'+json.dumps(decision['stages'],indent=2)+'\n```']
    if tables:
        sels=[POST,GLS,*study.POLICIES,'OBS-CHANGE-AWARE']
        for title,key,cols in [('Moment error','moment',['joint_error','gram_error','cross_error']),
              ('Attenuation','score',['norm_ratio','normalized_error','orthogonal_error']),
              ('Recovery','recovery',['GC_NRMSE','GC_AUPRC','protected_amplitude_RMSE','false_protected_A_RMSE'])]:
            frame=tables[key].loc[tables[key].method.isin(sels)]
            groups=['rho','method']+(['scalar'] if 'scalar' in frame else [])
            lines+=['## '+title,'```text\n'+frame.groupby(groups)[cols].median().round(5).to_string()+'\n```']
        grid=tables['recovery'].loc[tables['recovery'].method.str.match(r'FUSE-(RAW|PSD-CAP|JOINT-PSD|SHRINK)-')]
        lines+=['## Sensitivity grid and geometry', 'The grid is a diagnostic. No oracle grid winner enters a weighting rule.',
                 '```text\n'+grid.groupby(['rho','family','alpha'])[['GC_NRMSE','protected_amplitude_RMSE']].median().round(5).to_string()+'\n```']
        score=tables['score'].groupby([*KEY,'method']).normalized_error.median().unstack()
        P=score[POST]
        choices=[*study.POLICIES,'OBS-CHANGE-AWARE','OBS-STATIC-POOL','OBS-EWMA-050','OBS-EWMA-080','OBS-EWMA-095']
        changes=score[choices].sub(P,axis=0).groupby('rho').median().T
        changes['record']='difference from posterior score error'
        pooled=score[[name for name in study.POOL if name!='OBS-LOCAL']].sub(score['OBS-LOCAL'],axis=0).groupby('rho').median().T
        pooled['record']='difference from local observation score error'
        psd=tables['psd'].loc[tables['psd'].family.isin(study.KINDS)]
        psd=psd.assign(indefinite=psd.negative_count.gt(0)).groupby(['family','alpha']).agg(
            fraction_indefinite=('indefinite','mean'),median_perturbation=('regularization','median'))
        lines+=['## Paired score and PSD effects',
                 'Negative differences indicate lower normalized error within the same target. The PSD table quantifies how often each blend is indefinite and how much stabilization moves the full scatter.',
                 '```text\n'+pd.concat([changes,pooled]).round(5).to_string()+'\n\n'+psd.round(5).to_string()+'\n```']
    if not bias.empty:
        values=bias.loc[bias.stage.eq('accepted_delta')].groupby(['rho','method'])[
            ['correction_bias_squared','correction_variance','correction_MSE','amplitude_MSE','paired_error_correlation']].mean()
        lines+=['## Matched conditional truth', 'Noise replicates condition on the same archived latent trajectory within each target.',
                '```text\n'+values.round(6).to_string()+'\n```']
    failures={item['method']: {str(cell['rho']):[k for k,passed in cell['checks'].items() if not passed]
                              for cell in item['conditions']} for item in decision['feasibility']}
    lines+=['## Feasibility and safeguards','```json\n'+json.dumps(decision['feasibility'],indent=2)+'\n```',
            'Failed conditional requirements by policy and condition', '```json\n'+json.dumps(failures,indent=2)+'\n```',
            'Retain Rank-EWMA-080 until a candidate passes the practical and independent-network gates.',
            '## Resource plan','```json\n'+json.dumps(resource,indent=2)+'\n```']
    study.qrun.save_text(root/'scientific_report.md','\n\n'.join(lines)+'\n')

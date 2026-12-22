"""Matched archived-network diagnostics and preregistered 41X gates."""
import json

import numpy as np
import pandas as pd

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41x import study as x
from src.utils.qshrink38_io import atomic_csv

KEY=x.u.KEY
EDGE=[*KEY,'target','source']
POST,GLS=x.POST,x.GLS


def conditional(records):
    frame=pd.DataFrame([row for result in records for row in result['edges']])
    gc=pd.DataFrame([row for result in records for row in result['recovery']])
    keys=[*EDGE,'draw']
    steps={'raw_delta':'oracle_raw','bounded_delta':'oracle_bounded','accepted_delta':'oracle_accepted'}
    ref=frame.loc[frame.method.eq(POST),[*keys,*steps]].set_index(keys)
    obs=frame.loc[frame.method.eq(GLS),[*keys,*steps]].set_index(keys)
    joint=frame.join(ref.add_suffix('_POST'),on=keys,validate='many_to_one').join(
                    obs.add_suffix('_GLS'),on=keys,validate='many_to_one')
    summary=[]
    for stage,truth in steps.items():
        a=joint.dropna(subset=[stage,truth,stage+'_POST',stage+'_GLS']).copy()
        error=a[stage]-a[truth]
        p=a[stage+'_POST']-a[truth]
        o=a[stage+'_GLS']-a[truth]
        score=a.score-a.oracle_score
        amp=a.baseline+a[stage]-a.true_amplitude
        amp_p=a.baseline+a[stage+'_POST']-a.true_amplitude
        a=a.assign(error=error,correction_MSE=error**2,post_error=p,gls_error=o,POST_MSE=p**2,GLS_MSE=o**2,
                   paired_product=p*o,score_error=score,score_MSE=score**2,amplitude_MSE=amp**2,POST_amplitude_MSE=amp_p**2,
                   acceptance=a.eligible&a.gamma.gt(0),participation=a.alpha.fillna(0).gt(0),
                   active=a.true_amplitude.gt(0),sign_agreement=np.sign(a.score)==np.sign(a.oracle_score),
                   inactive_amplification=(a[stage]>0).where(a.true_amplitude.eq(0)))
        fields=['error','correction_MSE','post_error','gls_error','POST_MSE','GLS_MSE','paired_product','score_error',
                'score_MSE','amplitude_MSE','POST_amplitude_MSE','acceptance','participation','active','sign_agreement',
                'inactive_amplification','alpha']
        groups=a.groupby([*EDGE,'method'],sort=False)
        stats=groups[fields].mean()
        stats['draws']=groups.size()
        stats['correction_bias_squared']=stats.error**2
        stats['correction_variance']=(stats.correction_MSE-stats.correction_bias_squared).clip(lower=0.)
        stats['score_bias_squared']=stats.score_error**2
        stats['score_variance']=(stats.score_MSE-stats.score_bias_squared).clip(lower=0.)
        stats['paired_error_covariance']=stats.paired_product-stats.post_error*stats.gls_error
        stats['stage']=stage
        summary.append(stats.reset_index())
    return pd.concat(summary,ignore_index=True),gc,frame


def oracle_table(bias):
    fields=['correction_MSE','POST_MSE','GLS_MSE','amplitude_MSE','POST_amplitude_MSE','correction_variance']
    held=bias.query("stage=='accepted_delta' and draws==16")
    result=held.groupby(['rho','method'],as_index=False)[fields].mean()
    result['POST_ratio']=result.correction_MSE/result.POST_MSE.clip(lower=1e-30)
    result['oracle']=result.method.isin(x.ORACLES)
    result['draw_partition']='EVALUATION_16_TO_31'
    return result


def gates(bias,gc,metrics,score):
    out=[]
    for method in x.POLICIES:
        cells=[]
        for rho in (0.,.95):
            data=bias.query("method==@method and rho==@rho and stage=='accepted_delta' and draws==32")
            M=metrics.query('rho==@rho and method==@method').set_index(KEY)
            post=metrics.query('rho==@rho and method==@POST').set_index(KEY).reindex(M.index)
            S=score.query('rho==@rho').groupby([*KEY,'method']).normalized_error.median().unstack()
            assess=gc.query('rho==@rho and method==@method').set_index(KEY+['draw'])
            control=gc.query('rho==@rho and method==@POST').set_index(KEY+['draw']).reindex(assess.index)
            ratio=data.correction_MSE.mean()/max(data.POST_MSE.mean(),1e-30)
            gls=data.correction_MSE.mean()/max(data.GLS_MSE.mean(),1e-30)
            inactive=data.loc[~data.active.astype(bool)]
            complete=len(data)==40 and len(assess)==64 and len(M)==6 and control.inactive_direct_GC_SSE.notna().all()
            tests=dict(complete=bool(complete),POST_MSE=bool(ratio<=.9),GLS_MSE=bool(gls<1.),
               amplitude=bool(data.amplitude_MSE.mean()<=data.POST_amplitude_MSE.mean()),
               inactive_A=bool(inactive.amplitude_MSE.mean()<=1.05*inactive.POST_amplitude_MSE.mean()),
               inactive_GC=bool((assess.inactive_direct_GC_SSE/control.inactive_direct_GC_SSE.clip(lower=1e-30)).median()<=1.05),
               coverage=bool(M.covered_dimensions.sum()>=80 and assess.coverage.mean()>=80/6),
               stable=bool(complete and assess.spectral_radius.lt(x.d.q.RADIUS).all()),
               archived_gain=bool(len(M)==6 and ((M.protected_amplitude_RMSE-post.protected_amplitude_RMSE).median()<0 or
                                                (S[method]-S[POST]).median()<0)))
            cells.append(dict(rho=rho,n=len(data),POST_ratio=ratio,GLS_ratio=gls,checks=tests,
                              status='PASS' if all(tests.values()) else ('FAIL' if complete else 'UNEVALUATED')))
        out.append(dict(method=method,conditions=cells,passes=all(z['status']=='PASS' for z in cells)))
    return out


def practical(root,metrics,eligible):
    fields=[*x.r.METRICS,'spectral_radius']
    base=metrics.query("method=='BASE'").set_index(KEY)
    rows=[]
    for name in ('BASE',POST,'FUSE-FIXED-41W','FUSE-JOINT-PSD-0.20'):
        comparator=metrics.loc[metrics.method.eq(name),[*KEY,*fields]]
        delta=metrics.loc[metrics.method.isin(x.POLICIES),[*KEY,'method',*fields]].merge(
            comparator,on=KEY,suffixes=('','_base'),validate='many_to_one')
        pairs={}
        for col in fields:
            pairs[col+'_delta']=delta[col]-delta[col+'_base']
            pairs[col+'_relative']=pairs[col+'_delta']/delta[col+'_base'].abs().clip(lower=1e-30)
        rows.append(pd.concat([delta,pd.DataFrame(pairs)],axis=1).assign(baseline=name))
    frame=pd.concat(rows,ignore_index=True)
    atomic_csv(frame,root/'practical_paired_effects.csv')
    atomic_csv(metrics,root/'practical_recovery.csv')
    limit=.10*pd.read_csv(x.qrun.SOURCE_P/'downstream_runtime.csv').seconds.median()
    result=[]
    for name in x.POLICIES:
        scope=frame.query("method==@name and baseline=='BASE'")
        cells=[]
        for rho in (0.,.95):
            block=scope.query('rho==@rho')
            M=metrics.query('method==@name and rho==@rho')
            peer=frame.query('method==@name and rho==@rho and baseline==@POST')
            full=len(block)==6 and len(peer)==6 and block[fields].notna().all().all()
            V=block.median(numeric_only=True)
            checks=dict(GC=bool(full and V.GC_NRMSE_relative<=-.05),AP=bool(full and V.GC_AUPRC_delta>=0),
               protected=bool(full and V.protected_amplitude_RMSE_relative<=-.10),amplitude=bool(full and V.amplitude_RMSE_relative<=-.05),
               A=bool(full and V.RelErr_A_relative<=0),active=bool(full and V.active_A_RMSE_relative<=.02),
               inactive=bool(full and V.inactive_direct_GC_SSE_relative<=.05),
               bands=bool(full and V[['GC_RMSE_mid_relative','GC_RMSE_high_relative']].le(.05).all()),
               coverage=bool(full and M.covered_dimensions.sum()>=80),stable=bool(full and M.spectral_radius.lt(x.d.q.RADIUS).all()),
               consistency=bool(full and block.GC_NRMSE_relative.lt(0).mean()>=2/3),
               versus_POST=bool(full and peer.GC_NRMSE_delta.median()<=0.),
               runtime=bool(full and M.seconds.median()<=limit))
            cells.append(dict(rho=rho,checks=checks,status='PASS' if all(checks.values()) else ('FAIL' if full else 'UNEVALUATED')))
        dynamic=scope.loc[scope.scenario.ne('N0'),'GC_NRMSE_delta'].median()
        result.append(dict(method=name,conditions=cells,dynamic=bool(dynamic<0),conditional=name in eligible,
                           passes=bool(name in eligible and dynamic<0 and all(z['status']=='PASS' for z in cells))))
    return result


def response_gate(frame):
    frame=frame[(frame.status=='VALID')&(frame.anchor=='original')]
    metrics=['normalized_error','orthogonal_error','inactive_direct_GC_SSE']
    pivot=frame.groupby([*KEY,'method'])[metrics].median().reset_index()
    def arm(name):
        return pivot.loc[pivot.method.eq(name)].set_index(KEY)[metrics]
    candidate=arm('RESPONSE-SCORE-FUSE')
    controls=arm('RESPONSE-BASE')
    equal=arm('RESPONSE-EQUAL-NORM')
    changes=candidate-controls
    rows=[]
    for rho in (0.,.95):
        ratios=(candidate/controls.clip(lower=1e-30)).xs(rho,level='rho')
        versus=(candidate-equal).xs(rho,level='rho')
        diff=changes.xs(rho,level='rho')
        success=(len(ratios)==6 and ratios.normalized_error.median()<=.98 and
                 diff.normalized_error.lt(0).mean()>=2/3 and versus.normalized_error.median()<0 and
                 ratios.inactive_direct_GC_SSE.median()<=1.05)
        rows.append(dict(rho=rho,matched=len(ratios),score_ratio=ratios.normalized_error.median(),
                         equal_norm_score_delta=versus.normalized_error.median(),passes=bool(success)))
    return rows


def figures(root,metrics,edges,bias,oracle,response,feedback,change,geometry):
    use=['BASE',POST,GLS,'FUSE-FIXED-41W','FUSE-JOINT-PSD-0.20',x.MECHANISTIC,*x.ADAPT]
    M=metrics.loc[metrics.method.isin(use)]
    plot(root,'A_and_GC_recovery',M,'method',['RelErr_A','GC_NRMSE','GC_AUPRC','inactive_direct_GC_SSE'])
    plot(root,'runtime_quality',M,'method',['GC_NRMSE','protected_amplitude_RMSE'],'seconds')
    plot(root,'weights',edges.loc[edges.method.isin(x.ADAPT)],'method',['alpha','disagreement_snr'])
    if not geometry.empty:
        plot(root,'score_curvature_PSD',geometry.loc[geometry.method.isin([f'{name}-0.20' for name in x.KINDS])],
             'method',['minimum','condition','regularization'])
    if not change.empty:
        plot(root,'temporal_alarms',change,'scenario',['contrast','compatibility'],'history_end')
    if not oracle.empty:
        plot(root,'oracle_selective_fusion',oracle,'method',['correction_MSE','POST_ratio'],'rho')
    if not bias.empty:
        cells=bias.loc[bias.stage.eq('accepted_delta')&bias.method.isin(use)]
        plot(root,'conditional_tradeoff',cells,'method',['correction_bias_squared','correction_variance','correction_MSE'])
        active=cells.assign(group=np.where(cells.active>0,'protected active','false protected'))
        for label,rows in active.groupby('group'):
            plot(root,'conditional_'+label.replace(' ','_'),rows,'method',['correction_MSE','amplitude_MSE','inactive_amplification'])
    if not response.empty:
        for anchor in ('original','updated'):
            plot(root,'response_'+anchor,response.loc[response.anchor.eq(anchor)],'method',
                 ['normalized_error','orthogonal_error','state_NRMSE','equal_norm_error'])
    if not feedback.empty:
        plot(root,'feedback_trajectory',feedback,'method',['GC_NRMSE','disagreement','loglik'],'iteration')


def report(root,decision,metrics,scores,oracle,bias,response,runtime):
    text=['# Experiment 41X',f'**{decision["classification"]}**',
          'The cohort shares one underlying network. Rho controls AR(1) stimulus persistence. Measurement assumptions are unchanged.',
          '## Stage outcomes','```json\n'+json.dumps(decision['stages'],indent=2)+'\n```']
    if not oracle.empty:
        text+=['## Held-draw oracle potential', 'Oracle weights use draws 0–15. Every result below applies a joint bounded update on draws 16–31.',
               '```text\n'+oracle.pivot(index='method',columns='rho',values='POST_ratio').round(4).to_string()+'\n```']
    if not metrics.empty:
        selected=[POST,GLS,'FUSE-FIXED-41W','FUSE-JOINT-PSD-0.20',*[f'{k}-0.20' for k in x.KINDS],*x.ADAPT,*x.TEMP]
        text+=['## Subspace, weighting and temporal comparisons',
               '```text\n'+metrics.loc[metrics.method.isin(selected)].groupby(['rho','method'])[
               ['protected_amplitude_RMSE','GC_NRMSE','inactive_direct_GC_SSE']].median().round(5).to_string()+'\n```',
               'Score attenuation and normalized errors separate scalar and multi-ray targets.',
               '```text\n'+scores.loc[scores.method.isin(selected)].groupby(['rho','method','scalar'])[
               ['norm_ratio','normalized_error','orthogonal_error']].median().round(5).to_string()+'\n```']
    if not bias.empty:
        values=bias.query("stage=='accepted_delta'").groupby(['rho','method'])[['correction_MSE','POST_MSE','score_variance',
             'paired_error_covariance','amplitude_MSE','participation']].mean()
        text+=['## Practical conditional evidence','```text\n'+values.round(6).to_string()+'\n```']
    if not response.empty:
        text+=['## Posterior response and equal-norm control',
               '```text\n'+response.loc[response.status.eq('VALID')].groupby(['anchor','rho','method'])[
               ['normalized_error','norm_ratio','curvature_error','state_NRMSE','equal_norm_error']].median().round(5).to_string()+'\n```']
    text+=['## Interpretation',decision['reason'],decision['recommendation'],
           '## Resources','```json\n'+json.dumps(runtime,indent=2)+'\n```']
    x.qrun.save_text(root/'experiment_41x_report.md','\n\n'.join(text)+'\n')

"""Checkpoint-paired feasibility and network-level reporting for 41Y."""
import json

import numpy as np
import pandas as pd

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41x import reporting as xr
from experiments.experiment_41y import study as y

KEY=xr.KEY
POST=y.x.POST
FIELDS=[*y.r.METRICS,'spectral_radius']


def paired(frame):
    pieces=[]
    for name in ('BASE',POST,'FUSE-FIXED-41W','FUSE-JOINT-PSD-0.20','SCORE-FUSE-SUPPORT-GATED','PROJECTED-41W-CHANGE-AWARE'):
        base=frame.loc[frame.method.eq(name),[*KEY,*FIELDS]]
        current=frame.merge(base,on=KEY,validate='many_to_one',suffixes=('','_base'))
        changes={}
        for field in FIELDS:
            changes[field+'_change']=current[field]-current[field+'_base']
            changes[field+'_relative']=changes[field+'_change']/current[field+'_base'].abs().clip(lower=1e-30)
        pieces.append(pd.concat([current,pd.DataFrame(changes)],axis=1).assign(baseline=name))
    return pd.concat(pieces,ignore_index=True)


def checks(bias,gc,nominal,methods,reference_seconds,nominal_count=5):
    if bias.empty or nominal.empty:
        return []
    comparisons=paired(nominal)
    summary=[]
    accepted=bias.query("draws==32 and stage=='accepted_delta'")
    for seed in sorted(nominal.seed.unique()):
        for method in methods:
            cells=[]
            for rho in (0.,.95):
                b=accepted.query('seed==@seed and rho==@rho and method==@method')
                A=gc.query('seed==@seed and rho==@rho and method==@method').set_index(KEY+['draw'])
                P=gc.query('seed==@seed and rho==@rho and method==@POST').set_index(KEY+['draw']).reindex(A.index)
                rows=comparisons.query("seed==@seed and rho==@rho and method==@method and baseline=='BASE'")
                against=comparisons.query('seed==@seed and rho==@rho and method==@method and baseline==@POST')
                n2=rows.loc[rows.scenario.eq('N2-08')]
                inactive=b.loc[b.active.eq(0)]
                full=(len(b)==40 and len(A)==64 and len(rows)==nominal_count and len(against)==nominal_count and
                      P.inactive_direct_GC_SSE.notna().all() and not inactive.empty)
                med=rows.median(numeric_only=True)
                def ratio(first,second):
                    return float(first/max(second,1e-30)) if np.isfinite(first) and np.isfinite(second) else None
                rel=ratio(b.correction_MSE.mean(),b.POST_MSE.mean())
                gls=ratio(b.correction_MSE.mean(),b.GLS_MSE.mean())
                checks=dict(complete=bool(full),conditional=bool(rel is not None and rel<=.90),
                    conditional_GLS=bool(gls is not None and gls<1),conditional_amplitude=bool(b.amplitude_MSE.mean()<=b.POST_amplitude_MSE.mean()),
                    conditional_inactive_A=bool(inactive.amplitude_MSE.mean()<=1.05*inactive.POST_amplitude_MSE.mean()),
                    conditional_inactive_GC=bool((A.inactive_direct_GC_SSE/P.inactive_direct_GC_SSE.clip(lower=1e-30)).median()<=1.05),
                    coverage=bool(full and rows.coverage.mean()>=80/6 and A.coverage.mean()>=80/6),
                    stability=bool(full and A.spectral_radius.lt(y.d.q.RADIUS).all() and rows.spectral_radius.lt(y.d.q.RADIUS).all()),
                    archived_style_gain=bool(full and against.protected_amplitude_RMSE_change.median()<0),
                    GC=bool(full and med.GC_NRMSE_relative<=-.05),AP=bool(full and med.GC_AUPRC_change>=0),
                    A=bool(full and med.RelErr_A_relative<=0),active=bool(full and med.active_A_RMSE_relative<=.02),
                    protected=bool(full and med.protected_amplitude_RMSE_relative<=-.10),
                    overall_amplitude=bool(full and med.amplitude_RMSE_relative<=-.05),
                    inactive_GC=bool(full and med.inactive_direct_GC_SSE_relative<=.05),
                    bands=bool(full and med[['GC_RMSE_mid_relative','GC_RMSE_high_relative']].le(.05).all()),
                    consistency=bool(full and rows.GC_NRMSE_relative.lt(0).mean()>=2/3),
                    dynamic=bool(full and rows.loc[rows.scenario.ne('N0'),'GC_NRMSE_change'].median()<0),
                    N2_08=bool(full and len(n2)>0 and n2.GC_AUPRC_change.median()>=0 and
                               n2.inactive_direct_GC_SSE_relative.median()<=.05 and n2.GC_RMSE_high_relative.median()<=.05),
                    versus_POST=bool(full and against.GC_NRMSE_change.median()<=0),
                    runtime=bool(full and rows.seconds.median()<=.10*reference_seconds))
                cells.append(dict(seed=int(seed),rho=rho,method=method,conditional_ratio=rel,GLS_ratio=gls,checks=checks,
                    status='PASS' if all(checks.values()) else ('FAIL' if full else 'UNEVALUATED')))
            summary.extend(cells)
    return summary


def oracle(frame):
    cells=frame.query("stage=='accepted_delta' and draws==16").groupby(['seed','rho','method'],as_index=False)[
        ['correction_MSE','POST_MSE','amplitude_MSE']].mean()
    cells['POST_ratio']=cells.correction_MSE/cells.POST_MSE.clip(lower=1e-30)
    cells['oracle']=cells.method.isin(y.x.ORACLES)
    return cells


def has_potential(cells,seeds):
    for _,method in cells.loc[cells.oracle].groupby('method'):
        per=method.pivot(index='seed',columns='rho',values='POST_ratio').reindex(seeds)
        if set(per.columns)=={0.,.95} and per.notna().all().all() and per.lt(1.).all(axis=1).sum()>=2 and per.mean().lt(1.).all():
            return True
    return False


def figures(root,recovery,bias,oracle,component,sensitivity,frequency,response,paired):
    if not recovery.empty:
        plot(root,'risk_and_reference_recovery',recovery,'method',['GC_NRMSE','protected_amplitude_RMSE','inactive_direct_GC_SSE'])
        plot(root,'dynamic_GC',recovery,'scenario',['GC_NRMSE','GC_RMSE_high'],'window_end')
        plot(root,'runtime_quality',recovery.dropna(subset=['seconds']),'method',['GC_NRMSE'],'seconds')
    if not bias.empty:
        plot(root,'conditional_bias_variance',bias.loc[bias.stage.eq('accepted_delta')],'method',
             ['correction_bias_squared','correction_variance','correction_MSE'])
    if not oracle.empty:
        plot(root,'network_oracle',oracle,'method',['POST_ratio'],'rho')
    if not component.empty:
        plot(root,'spectral_component_substitutions',component,'method',['GC_RMSE_low','GC_RMSE_mid','GC_RMSE_high'])
    if not sensitivity.empty:
        plot(root,'spectral_sensitivity',sensitivity,'scenario',['spectral_low','spectral_mid','spectral_high'])
    if not frequency.empty:
        plot(root,'frequency_resolved_GC',frequency,'method',['GC_RMSE'],'omega')
    if not paired.empty:
        plot(root,'network_paired_GC',paired.loc[paired.baseline.eq('BASE')],'method',['GC_NRMSE_change'],'seed')
    if not response.empty:
        plot(root,'posterior_response',response,'method',['absolute_score_error','normalized_error','equal_norm_error'])


def report(root,decision,resources,oracle,paired,components):
    lines=['# Experiment 41Y',f'**{decision["classification"]}**',
           'Rho is AR(1) stimulus persistence. Related conditions and windows stay together by independent recurrent network.',
           '## Stage decisions','```json\n'+json.dumps(decision,indent=2)+'\n```']
    if not oracle.empty:
        lines+=['## Held-draw oracle by network', '```text\n'+oracle.groupby(['seed','method','rho']).POST_ratio.mean().round(4).to_string()+'\n```']
    if not paired.empty:
        values=paired.loc[paired.baseline.eq('BASE')].groupby(['partition','seed','rho','method'])[
            ['GC_NRMSE_change','GC_RMSE_high_change','protected_amplitude_RMSE_change']].median()
        lines+=['## Paired baseline effects','```text\n'+values.round(5).to_string()+'\n```']
    if not components.empty:
        fields=['GC_RMSE_low','GC_RMSE_mid','GC_RMSE_high','inactive_direct_GC_SSE']
        lines+=['## Spectral component diagnostics','```text\n'+components.groupby('method')[fields].median().round(6).to_string()+'\n```']
    lines+=['## Resources','```json\n'+json.dumps(resources,indent=2)+'\n```',
            'Retain the archived support and regularized posterior curvature until a frozen policy clears the independent gates. '
            'Use the spectral and support substitutions to decide whether future changes should target amplitude, direction or support. '
            'Any subsequent closed-loop refinement requires a dedicated experiment.']
    y.qrun.save_text(root/'experiment_41y_report.md','\n\n'.join(lines)+'\n')

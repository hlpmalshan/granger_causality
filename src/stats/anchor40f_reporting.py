"""Paired inference summaries and plots for the frozen 40F design."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.utils.qshrink38_io import atomic_csv,atomic_json

IDS=['scope','rho','seed','start']
METRICS=['A_AUPRC','GC_AUPRC','RelErr_A','GC_NRMSE','test_state_NMSE','test_likelihood','validation_likelihood']
PROPOSED='FWL-REFIT-VAL'


def paired(frame,reference):
    b=frame[frame.method==reference].set_index(IDS)
    rows=[]
    for a in frame.to_dict('records'):
        base=b.loc[tuple(a[k] for k in IDS)]
        row=dict({k:a[k] for k in IDS},method=a['method'],reference=reference)
        row.update({k+'_delta':a[k]-base[k] for k in METRICS})
        row.update(A_fraction=a['RelErr_A']/base.RelErr_A-1,
                   state_fraction=a['test_state_NMSE']/base.test_state_NMSE-1,
                   allowed_test_loss=base.validation_likelihood_SE)
        diff=np.asarray(a['test_likelihood_trials'])-np.asarray(base.test_likelihood_trials)
        row['test_delta_SE']=float(diff.std(ddof=1)/np.sqrt(len(diff)))
        rows.append(row)
    return pd.DataFrame(rows)


def decisions(frame,nets,alignment,thresholds,scope):
    a=nets[(nets.scope==scope)&(nets.method==PROPOSED)]
    margin=thresholds['AP_margin']
    def group(ref,rho):
        return a[(a.reference==ref)&(a.rho==rho)]
    def median(ref,rho):
        return group(ref,rho).median(numeric_only=True)
    def causal(values):
        return ((values.A_AUPRC_delta>=margin)&(values.GC_AUPRC_delta>=margin)&
                (values.A_fraction<=-thresholds['causal_relative_A']))
    persistent=bool(causal(median('C-VAL',.95)) and
        causal(group('C-VAL',.95)).sum()>=thresholds['required_networks'])
    zero=median('C-VAL',0.)
    control=bool(zero.A_AUPRC_delta>-margin and zero.GC_AUPRC_delta>-margin and
                 zero.A_fraction<thresholds['control_relative_A'] and zero.state_fraction<thresholds['control_state'])
    fixed=median('FWL-10-REFIT',.95)
    beats_fixed=bool(fixed.A_AUPRC_delta>-margin and fixed.GC_AUPRC_delta>-margin and
                     fixed.A_fraction<thresholds['control_relative_A'] and
                     (fixed.A_AUPRC_delta>=margin or fixed.GC_AUPRC_delta>=margin or
                      fixed.A_fraction<=-thresholds['causal_relative_A']))
    refitted=frame[(frame.scope==scope)&(frame.method==PROPOSED)]
    stab=all((lambda m: m.GC_AUPRC_delta>-margin and m.state_fraction<thresholds['control_state'] and
                m.test_likelihood_delta>0)(median('FWL-SELECTED-PRE',r)) for r in (0.,.95))
    stab=bool(stab and refitted.A_unchanged.all() and (refitted.spectral_radius<.995).all() and
              all((group('FWL-SELECTED-PRE',r).A_AUPRC_delta==0).all() for r in (0.,.95)))
    reg=group('FWL-REFIT-ORACLE',.95)
    raw=nets[(nets.scope==scope)&(nets.rho==.95)&(nets.reference=='FWL-REFIT-ORACLE')&
             (nets.method=='FWL-VAL')]
    gain=alignment[(alignment.scope==scope)&(alignment.rho==.95)&(alignment.metric=='GC_AUPRC')]
    align=gain.groupby('seed').spearman_gain.median()
    regret_reduced=bool(reg.GC_AUPRC_delta.median()>raw.GC_AUPRC_delta.median())
    selection=bool(regret_reduced and align.median()>0 and (align>0).sum()>=thresholds['required_networks'])
    predictive=bool(all((lambda g:(g.test_likelihood_delta+g.allowed_test_loss).median()>=0)(group('C-VAL',r))
                        for r in (0.,.95)))
    return dict(scope=scope,causal_recovery=persistent,control_non_regression=control,
                stabilization=stab,fixed10_advantage=beats_fixed,selection_improved=selection,
                GC_regret_reduced=regret_reduced,predictive_adequacy=predictive,
                status='VALIDATED' if all((persistent,control,stab,beats_fixed,selection,predictive)) else 'CRITERIA_NOT_MET')


def save(root,results,selections,cfg):
    anchors=pd.DataFrame([r for x in results for r in x['anchors']])
    arms=pd.DataFrame([r for x in results for r in x['arms']])
    aligned=[];choices=[]
    for identity,x in anchors[anchors.arm=='FWL'].groupby(IDS):
        data=dict(zip(IDS,identity))
        pre=x[x.phase=='PRE'].sort_values('anchor')
        post=x[x.phase=='POST'].sort_values('anchor')
        for metric in ('A_AUPRC','GC_AUPRC','RelErr_A','GC_NRMSE'):
            direction=-1 if metric in ('RelErr_A','GC_NRMSE') else 1
            def correlation(v):
                if v.validation_likelihood.nunique()<2 or v[metric].nunique()<2:
                    return np.nan
                return float(spearmanr(v.validation_likelihood,direction*v[metric]).statistic)
            a,b=correlation(pre),correlation(post)
            aligned.append(dict(data,metric=metric,pre_spearman=a,post_spearman=b,spearman_gain=b-a))
        oracle=post.sort_values(['GC_AUPRC','anchor'],ascending=[False,True]).iloc[0]
        for method,v in [('FWL-VAL',pre),('FWL-REFIT-VAL',post)]:
            best=v.sort_values(['validation_likelihood','anchor'],ascending=[False,True]).iloc[0]
            chosen=next(x for x in results if all(x['arms'][0][k]==data[k] for k in IDS))
            assert int(best.anchor)==(chosen['pre_selected'] if method=='FWL-VAL' else chosen['selected'])
            choices.append(dict(data,method=method,selected_anchor=int(best.anchor),oracle_anchor=int(oracle.anchor),
                GC_AUPRC_regret=float(oracle.GC_AUPRC-best.GC_AUPRC)))
    alignment=pd.DataFrame(aligned);selected=pd.DataFrame(choices)
    frequency=selected.groupby(['scope','rho','method','selected_anchor']).size().rename('count').reset_index()
    selected=selected.merge(frequency,on=['scope','rho','method','selected_anchor'])
    pairs=pd.concat([paired(arms,m) for m in ('C-VAL','FWL-10-REFIT','FWL-REFIT-ORACLE','FWL-SELECTED-PRE')],ignore_index=True)
    nets=pairs.groupby(['scope','rho','seed','method','reference'],as_index=False).median(numeric_only=True)
    summary=arms[arms.scope=='CONF'].groupby(['rho','seed','method'],as_index=False)[METRICS].median()
    gates=[decisions(arms,nets,alignment,cfg['decisions'],scope) for scope in ('DEV','CONF')]
    refinements=[]
    for item,selection in selections:
        for name,refit in selection['refit'].items():
            for score in refit['scores']:
                refinements.append(dict(item,source=name,selected=score['sweep']==refit['score']['sweep'],
                    final_sweep=refit['refit_sweeps'],converged=refit['converged'],A_unchanged=refit['A_unchanged'],
                    runtime_seconds=refit['runtime'],**score))
    tables=dict(anchor_metrics=anchors,nuisance_refinement_summary=refinements,anchor_selection_summary=selected,
                likelihood_recovery_alignment=alignment,paired_comparison_summary=pairs,network_recovery_summary=nets,
                confirmation_summary=summary,decision_summary=gates,method_metrics=arms)
    for name,table in tables.items():
        atomic_csv(table,root/(name+'.csv'))
    details=dict(confirmation=gates[1],development=gates[0],thresholds=cfg['decisions'],
        logic=dict(selection='Under rho=.95, median GC regret drops versus FWL-VAL and alignment improves on at least two networks.',
                   causal='Both AP gains >=.02 and relative A error reduction >=10% versus C-VAL at median and on at least two networks.',
                   control='At rho=0, both AP losses <.02 and relative A error/test state NMSE increases <5% versus C-VAL.',
                   stabilization='Same A, stable VAR, median GC AP loss <.02 and test state NMSE increase <5%, test likelihood improves in each rho.',
                   fixed10='At rho=.95 at least one causal criterion improves materially, with non-regression in both APs and A error.',
                   prediction='Median paired test likelihood loss within corresponding C-VAL validation SE for each rho.'))
    atomic_json(details,root/'decision_details.json')
    plots(root,anchors,summary,frequency)
    return details


def plots(root,anchors,summary,frequency):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    f=anchors[(anchors.scope=='CONF')&(anchors.arm=='FWL')]
    for metric in ('validation_likelihood','A_AUPRC','GC_AUPRC','RelErr_A'):
        fig,ax=plt.subplots()
        for (rho,phase),g in f.groupby(['rho','phase']):
            v=g.groupby(['seed','anchor'])[metric].median().groupby('anchor').median()
            ax.plot(v.index,v,marker='o',label=f'rho={rho:g} {phase}')
        ax.set(xlabel='FWL anchor sweep',ylabel=metric);ax.legend()
        fig.tight_layout();fig.savefig(root/'plots'/f'{metric}_vs_anchor.png');plt.close(fig)
    fig,ax=plt.subplots()
    for (rho,phase),g in f.groupby(['rho','phase']):
        ax.scatter(g.validation_likelihood,g.GC_AUPRC,s=10,alpha=.45,label=f'rho={rho:g} {phase}')
    ax.set(xlabel='Validation log likelihood per time',ylabel='GC-AUPRC');ax.legend()
    fig.tight_layout();fig.savefig(root/'plots'/'likelihood_recovery.png');plt.close(fig)
    g=frequency[frequency.scope=='CONF'].pivot_table(index='selected_anchor',columns=['rho','method'],values='count',fill_value=0)
    ax=g.plot.bar();ax.set(ylabel='Number of starts',xlabel='Selected sweep')
    ax.figure.tight_layout();ax.figure.savefig(root/'plots'/'selected_anchor_frequency.png');plt.close(ax.figure)
    ax=summary[summary.rho==.95].groupby('method')[['A_AUPRC','GC_AUPRC']].median().plot.bar()
    ax.set(ylabel='Median average precision')
    ax.figure.tight_layout();ax.figure.savefig(root/'plots'/'comparator_performance.png');plt.close(ax.figure)

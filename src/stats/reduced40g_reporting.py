"""Full recurrent and reduced refit reports for the 40G continuation."""
import numpy as np
import pandas as pd
from src.stats.step40g_reporting import IDS,correlation,decision,plots
from src.stats.reduced40g_work import PRE,POST,BASE
from src.stats.reduced40g_data import original
from src.utils.qshrink38_io import atomic_csv,atomic_json


def save(root,cfg,results,complete):
    def frame(k):
        return pd.DataFrame([v for r in results for v in r[k]])
    anchors=frame('anchors');arms=frame('arms');features=frame('features');targets=frame('targets')
    oracles=frame('oracles');sim=frame('similarity')
    series=targets.merge(features[IDS+['path','sweep','cumulative_A','E_calls','wall_seconds']],on=IDS+['path','sweep'])
    pairs=[];opportunities=[]
    comparison=['GC_AUPRC','A_AUPRC','RelErr_A','GC_NRMSE','test_likelihood','test_state_NMSE','E_calls','runtime_seconds']
    methods={'FIXED_GRID':'FWL-ETA-VAL','EXPANDED':'FWL-EXPANDED-VAL',BASE:'FWL-REFIT-VAL','LINESEARCH':'FWL-LINESEARCH-VAL'}
    for ids,g in arms.groupby(IDS):
        meta=dict(zip(IDS,ids));indexed=g.set_index('method')
        for ref in ('FWL-10-REFIT','C-VAL','FWL-EXPANDED-VAL-PRE'):
            b=indexed.loc[ref]
            for method,a in indexed.iterrows():
                delta={k+'_delta':float(a[k]-b[k]) for k in comparison}
                pairs.append(dict(meta,method=method,reference=ref,**delta,E_calls=a.E_calls,
                    spectral_radius=a.spectral_radius,validation_SE=b.validation_likelihood_SE,
                    A_fraction=a.RelErr_A/b.RelErr_A-1,state_fraction=a.test_state_NMSE/b.test_state_NMSE-1,
                    spectral_fraction=a.GC_NRMSE/b.GC_NRMSE-1))
        o=oracles
        for k,v in meta.items():
            o=o[o[k]==v]
        for (phase,metric),group in o.groupby(['phase','metric']):
            signs=PRE if phase=='PRE' else POST
            by=group.set_index('family')
            base=by.loc[BASE,'value'];expanded=by.loc['EXPANDED','value']
            sign=signs[metric]
            selected=indexed.loc['FWL-EXPANDED-VAL',metric] if phase=='POST' else np.nan
            for row in group.to_dict('records'):
                method=methods.get(row['family'])
                regret=sign*(row['value']-indexed.loc[method,metric]) if phase=='POST' and method else np.nan
                opportunities.append(dict(row,oracle_anchor=row['winner'],oracle_value=row['value'],
                    generation_gain=sign*(expanded-base),remaining_selection_gain=sign*(expanded-selected),
                    within_family_regret=regret))
    opportunity=pd.DataFrame(opportunities)
    p=pd.DataFrame(pairs)
    net=p.groupby(['scope','rho','seed','method','reference'],as_index=False).median(numeric_only=True)
    alignment=[]
    for ids,g in anchors[(anchors.anchor>0)&anchors.eligible].groupby(IDS+['path','phase']):
        for metric,sign in POST.items():
            alignment.append(dict(zip(IDS+['path','phase'],ids),metric=metric,
                                  spearman=correlation(g.validation_likelihood,sign*g[metric]),anchors=len(g)))
    relations=[]
    x=features.merge(targets[IDS+['path','sweep','next_GC_AUPRC_gain']],on=IDS+['path','sweep'])
    columns=[k for k in features.select_dtypes('number') if k not in IDS+['sweep']]
    for ids,g in x.groupby(IDS+['path']):
        for k in columns:
            relations.append(dict(zip(IDS+['path'],ids),feature=k,spearman=correlation(g[k],g.next_GC_AUPRC_gain)))
    features_rel=pd.DataFrame(relations)
    selections=arms[arms.path.notna()][IDS+['path','anchor','method','phase','cumulative_A','E_calls','runtime_seconds']]
    frequency=selections.groupby(['scope','rho','method','path','anchor']).size().rename('count').reset_index()
    post=opportunity[opportunity.phase=='POST']
    # Original diagnostic gates use reduced refit oracles exclusively.
    # Include original baseline POST label for the efficiency comparison.
    base=net[net.method=='FWL-REFIT-VAL'].copy()
    base['method']=original.BASE+'_POST'
    gate_net=pd.concat([net,base],ignore_index=True)
    gates=[decision(cfg,scope,gate_net,post,sim) for scope in ('DEV','CONF') if scope=='DEV' or complete]
    for row in gates:
        row['SATURATION_SELECTION_GAIN']='DEFERRED'
    tables=dict(trajectory_metrics=series,anchor_metrics=anchors,step_size_diagnostics=frame('steps'),
        observable_optimization_features=features,observable_refit_features=frame('refit_features'),
        supervised_recovery_targets=targets,nuisance_refinement_summary=frame('refinement'),
        anchor_selection_summary=selections,anchor_selection_frequency=frequency,likelihood_recovery_alignment=alignment,
        trajectory_similarity_summary=sim,oracle_opportunity_summary=opportunity,paired_comparison_summary=p,
        network_comparison=net,confirmation_summary=net[net.scope=='CONF'],feature_recovery_relationships=features_rel,
        method_metrics=arms,decision_summary=gates)
    for name,table in tables.items():
        atomic_csv(table,root/(name+'.csv'))
    result=dict(complete=complete,decisions=gates,thresholds=cfg['decisions'],retrospective_selectors=True,
        evaluable=['causal recovery','control non-regression','fixed-A stabilization','predictive adequacy',
                   'complete recurrent-family trajectory diversity and coefficient oracles'],
        limited=['post-refit GC oracles and selection regret are conditional on the common reduced eligibility mask'],
        deferred=['saturation selection','additional one-SE sensitivities','optional NLGC feasibility'])
    atomic_json(result,root/'decision_details.json')
    plots(root,anchors,series,selections,post,features_rel)
    return result

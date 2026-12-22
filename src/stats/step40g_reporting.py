"""Development calibration and paired 40G diagnostics."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.stats.step40g_workflow import ORACLES,saturation,source_state
from src.stats.step40g_data import BASE,key,unit
from src.stats.trajectory40_fit import spectra
from src.ssm import trajectory40_diagnostics as dx
from src.utils.qshrink38_io import atomic_csv,atomic_json

IDS=['scope','rho','seed','start']
REFERENCE='FWL-10-REFIT'


def calibrate(cfg,generated,results):
    candidates=[dict(tolerance_fraction=t,patience=p) for t,p in itertools.product(
        cfg['saturation_candidates']['tolerance_fraction'],cfg['saturation_candidates']['patience'])]
    def rows(settings):
        scores=[]
        for item,result in zip(generated,results):
            pool={k:v for k,v in item['pool'].items() if v['path']==BASE}
            tag=saturation(pool,settings)
            r=next(v for v in result['anchors'] if v['tag']==tag and v['phase']=='POST')
            scores.append(dict(seed=r['seed'],rho=r['rho'],GC=r['GC_AUPRC'],anchor=r['anchor']))
        med=pd.DataFrame(scores).groupby(['seed','rho']).median()
        rho95=med.xs(.95,level='rho');rho0=med.xs(0.,level='rho')
        return dict(settings,high_GC=float(rho95.GC.median()),control_GC=float(rho0.GC.median()),
                    high_sweep=float(rho95.anchor.median()))
    evaluated=list(map(rows,candidates))
    winner=max(evaluated,key=lambda r:(r['high_GC'],r['control_GC'],-r['high_sweep'],r['tolerance_fraction'],-r['patience']))
    return dict(settings={k:winner[k] for k in ('tolerance_fraction','patience')},development=evaluated)


def correlation(a,b):
    valid=np.isfinite(a)&np.isfinite(b)
    a,b=np.asarray(a)[valid],np.asarray(b)[valid]
    return float(spearmanr(a,b).statistic) if len(a)>2 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan


def save(root,digest,cfg,results,settings,complete):
    def frame(k):
        return pd.DataFrame([v for r in results for v in r[k]])
    anchors=frame('anchors');features=frame('features');targets=frame('targets')
    series=targets.merge(features[IDS+['path','sweep','cumulative_A','E_calls','wall_seconds']],on=IDS+['path','sweep'])
    arms=frame('arms');oracles=frame('oracles');similarity=frame('similarity')
    initializations=[]
    for ids,g in anchors[(anchors.anchor.isin([10,50]))&(anchors.phase=='PRE')].groupby(
            ['scope','rho','seed','path','anchor']):
        scope,rho,seed,path,r=ids
        states=[]
        for start in sorted(g.start.unique()):
            item=dict(scope=scope,rho=rho,seed=seed,start=start)
            st=source_state(root,digest,item,path,r)
            states.append((start,st,spectra(st['param'],cfg)))
        for (i,a,ga),(j,b,gb) in itertools.combinations(states,2):
            x,y=a['param']['A'],b['param']['A']
            initializations.append(dict(scope=scope,rho=rho,seed=seed,path=path,sweep=r,start_left=i,start_right=j,
                A_distance=dx.relative(x,y),edge_rank=dx.rank(dx.edge_scores(x),dx.edge_scores(y)),
                GC_distance=dx.relative(ga,gb,dx.EPS)))
    extra=[];selections=[]
    for case in results:
        meta=case['item'];gen=unit(root,digest,'GENERATE_'+key(meta))
        if meta['scope']=='DEV':
            tag=saturation({k:v for k,v in gen['pool'].items() if v['path']==BASE},settings)
            row=next(r for r in case['anchors'] if r['tag']==tag and r['phase']=='POST')
            extra.append(dict(row,method='FWL-SATURATION'))
    arms=pd.concat([arms,pd.DataFrame(extra)],ignore_index=True)
    for row in arms.to_dict('records'):
        if pd.notna(row.get('anchor')) and pd.notna(row.get('path')):
            selections.append({k:row.get(k) for k in IDS+['path','anchor','method','phase','cumulative_A','E_calls','runtime_seconds']})
    align=[]
    for ids,g in anchors[anchors.anchor>0].groupby(IDS+['path','phase']):
        for metric,sign in ORACLES.items():
            align.append(dict(zip(IDS+['path','phase'],ids),metric=metric,
                              spearman=correlation(g.validation_likelihood,sign*g[metric])))
    pairs=[]
    comparison=['GC_AUPRC','A_AUPRC','RelErr_A','GC_NRMSE','test_likelihood','test_state_NMSE','E_calls','runtime_seconds']
    for ids,g in arms.groupby(IDS):
        indexed=g.set_index('method')
        for ref in (REFERENCE,'C-VAL','FWL-EXPANDED-VAL-PRE'):
            b=indexed.loc[ref]
            for method,a in indexed.iterrows():
                delta={metric+'_delta':float(a.get(metric,np.nan)-b.get(metric,np.nan)) for metric in comparison}
                pairs.append(dict(zip(IDS,ids),method=method,reference=ref,**delta,
                    A_fraction=a.RelErr_A/b.RelErr_A-1,state_fraction=a.test_state_NMSE/b.test_state_NMSE-1,
                    spectral_fraction=a.GC_NRMSE/b.GC_NRMSE-1,validation_SE=b.validation_likelihood_SE,
                    E_calls=a.get('E_calls',np.nan),ref_E_calls=b.get('E_calls',np.nan),
                    A_unchanged=a.get('A_unchanged',False),spectral_radius=a.spectral_radius))
    p=pd.DataFrame(pairs);net=p.groupby(['scope','rho','seed','method','reference'],as_index=False).median(numeric_only=True)
    opportunities=[]
    for ids,g in oracles.groupby(IDS+['metric']):
        meta=dict(zip(IDS+['metric'],ids));metric=meta['metric'];sign=ORACLES[metric]
        w=g.set_index('family')
        a=arms
        for k in IDS:
            a=a[a[k]==meta[k]]
        a=a.set_index('method')
        base=float(w.loc[BASE,'value']);expanded=float(w.loc['EXPANDED','value'])
        chosen=float(a.loc['FWL-EXPANDED-VAL',metric])
        for _,row in g.iterrows():
            family=row.family
            method=family+'_POST' if family not in ('FIXED_GRID','EXPANDED') else (
                'FWL-ETA-VAL' if family=='FIXED_GRID' else 'FWL-EXPANDED-VAL')
            opportunities.append(dict(meta,family=family,oracle_anchor=row.winner,oracle_value=row.value,
                within_family_regret=sign*(row.value-a.loc[method,metric]),
                generation_gain=sign*(expanded-base),remaining_selection_gain=sign*(expanded-chosen)))
    opportunity=pd.DataFrame(opportunities)
    relationships=[]
    x=features.merge(targets[IDS+['path','sweep','next_GC_AUPRC_gain']],on=IDS+['path','sweep'])
    fields=[k for k in features.select_dtypes('number') if k not in IDS+['sweep']]
    for i,g in x.groupby(IDS+['path']):
        for f in fields:
            relationships.append(dict(zip(IDS+['path'],i),feature=f,
                 spearman=correlation(g[f],g['next_GC_AUPRC_gain'])))
    rel=pd.DataFrame(relationships)
    summary=net[net.scope=='CONF']
    selected_frame=pd.DataFrame(selections)
    frequency=selected_frame.groupby(['scope','rho','method','path','anchor']).size().rename('count').reset_index()
    data=dict(trajectory_metrics=series,anchor_metrics=anchors,observable_optimization_features=features,
        observable_refit_features=frame('refit_features'),anchor_selection_frequency=frequency,
        initialization_similarity=initializations,
        supervised_recovery_targets=targets,step_size_diagnostics=frame('steps'),
        nuisance_refinement_summary=frame('refinement'),anchor_selection_summary=selections,
        likelihood_recovery_alignment=align,trajectory_similarity_summary=similarity,
        oracle_opportunity_summary=opportunities,paired_comparison_summary=p,network_comparison=net,
        confirmation_summary=summary,feature_recovery_relationships=rel,method_metrics=arms)
    gates=[decision(cfg,scope,net,opportunity,similarity) for scope in ('DEV','CONF') if scope=='DEV' or complete]
    data['decision_summary']=gates
    for k,v in data.items():
        atomic_csv(v,root/(k+'.csv'))
    details=dict(complete=complete,decisions=gates,saturation=settings,retrospective_selectors=True,
        decision_thresholds=cfg['decisions'],trajectory_distance_threshold=cfg['trajectory_materiality'],
        uncertainty='Primary paired SE uses three independent validation trials. Block sensitivity uses paired contiguous 100-sample blocks with a between-trial variance component.',
        runtime='Matched costs use cumulative recurrent update time and E-step calls. Selected-anchor costs include its separate nuisance refit.',
        nlgc='NOT_RUN_OPTIONAL',gate_logic={
            'material_recovery':'GC-AUPRC improvement >=0.02 and relative A and GC-NRMSE increases <5%, on at least two networks and at the network median.',
            'control':'Both AP losses <0.02 and relative A error and test state NMSE increases <5% versus C-VAL.',
            'efficiency':'Line search uses at least 10% fewer E-step calls than baseline POST and retains GC-AUPRC within 0.02.',
            'diversity':'Median of network medians for nonbaseline, displacement-matched A distances >=0.05.'})
    atomic_json(details,root/'decision_details.json')
    plots(root,anchors,series,pd.DataFrame(selections),opportunity,rel)
    return details


def decision(cfg,scope,net,opportunity,sim):
    n=net[net.scope==scope];t=cfg['decisions'];m=t['AP_margin'];k=t['required_networks']
    def arm(name,ref=REFERENCE,rho=.95):
        return n[(n.method==name)&(n.reference==ref)&(n.rho==rho)].set_index('seed')
    def supports(s):
        return bool(s.median()>=m and s.ge(m).sum()>=k)
    def gain(name):
        r=arm(name)
        hit=(r.GC_AUPRC_delta>=m)&(r.A_fraction<t['control_relative_A'])&(r.spectral_fraction<t['control_relative_A'])
        return bool(hit.sum()>=k and r.GC_AUPRC_delta.median()>=m and
                    r.A_fraction.median()<t['control_relative_A'] and r.spectral_fraction.median()<t['control_relative_A'])
    chosen='FWL-EXPANDED-VAL'
    zero=arm(chosen,'C-VAL',0.).median(numeric_only=True)
    hi=arm(chosen,'C-VAL')
    causal=(hi.A_AUPRC_delta>=m)&(hi.GC_AUPRC_delta>=m)&(hi.A_fraction<=-t['causal_relative_A'])
    pred=all((lambda a:(a.test_likelihood_delta+a.validation_SE).median()>=0)(arm(chosen,'C-VAL',rho)) for rho in (0.,.95))
    stabilization=True
    for rho in (0.,.95):
        r=arm(chosen,'FWL-EXPANDED-VAL-PRE',rho)
        stabilization=stabilization and bool((r.A_AUPRC_delta==0).all() and
            (r.spectral_radius<.995).all() and r.GC_AUPRC_delta.median()>-m and
            r.state_fraction.median()<t['control_state'] and r.test_likelihood_delta.median()>0)
    raw=opportunity[(opportunity.scope==scope)&(opportunity.rho==.95)&(opportunity.metric=='GC_AUPRC')&(opportunity.family=='EXPANDED')]
    op=raw.groupby('seed')[['generation_gain','remaining_selection_gain']].median()
    generation=supports(op.generation_gain);stopping=supports(op.remaining_selection_gain)
    s=sim[(sim.scope==scope)&(sim.match=='displacement')]
    diversity=bool(s.groupby('seed').A_distance.median().median()>=cfg['trajectory_materiality'])
    b,a=arm(BASE+'_POST'),arm('FWL-LINESEARCH-VAL')
    efficiency=bool((a.E_calls<=.9*b.E_calls).sum()>=k and
                    (a.GC_AUPRC_delta-b.GC_AUPRC_delta).median()>-m)
    return dict(scope=scope,STEP_SIZE_GENERATION_GAIN=generation,ONE_SE_SELECTION_GAIN=gain('FWL-ONE-SE'),
        SATURATION_SELECTION_GAIN=gain('FWL-SATURATION'),LINESEARCH_RECOVERY_GAIN=gain('FWL-LINESEARCH-VAL'),
        LINESEARCH_EFFICIENCY_GAIN=efficiency,LEARNED_STOPPING_OPPORTUNITY=stopping,
        LEARNED_STEP_SIZE_OPPORTUNITY=generation,TRAJECTORY_DIVERSITY_CONFIRMED=diversity,
        CONTROL_NON_REGRESSION=bool(zero.A_AUPRC_delta>-m and zero.GC_AUPRC_delta>-m and
            zero.A_fraction<t['control_relative_A'] and zero.state_fraction<t['control_state']),
        CAUSAL_RECOVERY=bool(causal.sum()>=k and hi.A_AUPRC_delta.median()>=m and hi.GC_AUPRC_delta.median()>=m and
            hi.A_fraction.median()<=-t['causal_relative_A']),PREDICTIVE_ADEQUACY=bool(pred),
        FROZEN_A_STABILIZATION=bool(stabilization),
        NLGC_SCALE_FEASIBILITY='NOT_RUN_OPTIONAL',
        interpretation=('JOINT_GENERATION_AND_STOPPING' if generation and stopping else
                        'STEP_SIZE_GENERATION' if generation else 'STOPPING_OPPORTUNITY' if stopping else
                        'EFFICIENCY_ONLY' if efficiency else 'NO_MATERIAL_OPPORTUNITY_ON_TESTED_GRID'))


def plots(root,anchors,series,selection,opportunity,rel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scope='CONF' if 'CONF' in anchors.scope.unique() else 'DEV'
    f=series[(series.scope==scope)&(series.rho==.95)]
    a=anchors[(anchors.scope==scope)&(anchors.rho==.95)]
    def save(ax,name):
        ax.figure.tight_layout()
        ax.figure.savefig(root/'plots'/(name+'.png'),dpi=140)
        plt.close(ax.figure)
    for axis in ('sweep','cumulative_A','E_calls','wall_seconds'):
        for metric in ('GC_AUPRC','A_AUPRC','RelErr_A'):
            fig,ax=plt.subplots()
            for path,g in f.groupby('path'):
                med=g.groupby('sweep')[[metric]+([axis] if axis!='sweep' else [])].median()
                ax.plot(med.index if axis=='sweep' else med[axis],med[metric],label=path)
            ax.set(xlabel=axis,ylabel=metric);ax.legend(fontsize=7)
            save(ax,f'{metric}_vs_{axis}')
    x=a.groupby(['path','anchor','phase']).validation_likelihood.median().unstack(['path','phase'])
    save(x.plot(), 'pre_post_validation_likelihood')
    h=a[a.phase=='POST'].pivot_table(index='path',columns='anchor',values='GC_AUPRC',aggfunc='median')
    fig,ax=plt.subplots()
    im=ax.imshow(h.to_numpy(),aspect='auto');fig.colorbar(im,ax=ax)
    ax.set_xticks(range(len(h.columns)),h.columns);ax.set_yticks(range(len(h)),h.index)
    ax.set(xlabel='Sweep',ylabel='Step size');save(ax,'step_size_sweep_heatmap')
    sel=selection[(selection.scope==scope)&(selection.method.isin(['FWL-ETA-VAL','FWL-ETA-ONE-SE','FWL-LINESEARCH-VAL']))]
    save(sel.groupby(['anchor','method']).size().unstack(fill_value=0).plot.bar(),'selected_sweep_distribution')
    save(sel.groupby(['path','method']).size().unstack(fill_value=0).plot.bar(),'selected_step_distribution')
    o=opportunity[(opportunity.scope==scope)&(opportunity.metric=='GC_AUPRC')&(opportunity.rho==.95)]
    save(o.groupby('family').within_family_regret.median().plot.bar(),'oracle_selection_regret')
    save(o[o.family=='EXPANDED'].groupby('seed')[['generation_gain','remaining_selection_gain']].median().plot.bar(),'oracle_opportunity')
    comp=a[(a.phase=='POST')&a.path.isin([BASE,'LINESEARCH'])].pivot_table(
        index='anchor',columns='path',values='GC_AUPRC',aggfunc='median')
    save(comp.plot(marker='o'),'baseline_vs_linesearch')
    z=rel[(rel.scope==scope)&(rel.rho==.95)].groupby('feature').spearman.median().dropna()
    if len(z):
        save(z.loc[z.abs().nlargest(15).index].sort_values().plot.barh(),'feature_recovery_relationships')

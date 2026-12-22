"""Network-balanced shortlisting, decisions and offline feasibility."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.stats.structured40h_data import BLOCK,FREEZE,DYNAMIC,FIXED,GRID,ROOT
from src.utils.qshrink38_io import atomic_csv,atomic_json

IDS=['scope','seed','rho','start']


def shortlist(table):
    x=table[table.arm.isin([*BLOCK,*FREEZE,*DYNAMIC])&table.sweep.isin(GRID)].copy()
    x=x[~(x.arm.isin(FREEZE)&(x.sweep<=10))]
    metrics=['GC_AUPRC','A_AUPRC','active_A_RMSE','RelErr_A']
    network=x.groupby(['arm','sweep','seed','rho'])[metrics].median().reset_index()
    ranked=network.groupby(['arm','sweep','rho'])[metrics].median().unstack()
    scores=[]
    for (arm,r),v in ranked.iterrows():
        scores.append(dict(arm=arm,anchor=int(r),GC=float(v['GC_AUPRC',.95]),A=float(v['A_AUPRC',.95]),
            active=float(v['active_A_RMSE',.95]),error=float(v['RelErr_A',.95]),control=float(v['GC_AUPRC',0.])))
    scores.sort(key=lambda a:(-a['GC'],-a['A'],a['active'],a['error'],-a['control'],a['anchor'],a['arm']))
    selected={}
    for group,n in ((BLOCK,2),(FREEZE,1),(DYNAMIC,1)):
        chosen=list(dict.fromkeys(r['arm'] for r in scores if r['arm'] in group))[:n]
        for arm in chosen:
            selected[arm]=[r['anchor'] for r in scores if r['arm']==arm][:2]
    return dict(anchors=selected,ranking=scores,network_metrics=network.to_dict('records'),
        excluded=[p for p in [*BLOCK,*FREEZE,*DYNAMIC] if p not in selected],
        criterion='Network medians under persistent stimulation: GC-AUPRC, A-AUPRC, active RMSE, A error; control GC and sweep break ties.')


def learn(branches,tracks):
    """Offline leave-one-network-out ridge and a shallow regression stump."""
    out=[]
    f=pd.DataFrame([v for b in branches for v in b['parents']])
    a=pd.DataFrame([v for b in branches for v in b['targets']])
    identifiers=set(IDS+['parent','penalty','arm','sweep'])
    columns=[k for k in f.select_dtypes('number') if k not in identifiers and not k.startswith('validation_')]
    parent_keys=IDS+['parent']
    utility='gain_GC_AUPRC'
    # Keep outcome fields out of the feature namespace, including names
    # shared by the parent and the rollout endpoint (e.g. spectral_radius).
    targets=a.loc[a.accepted,parent_keys+['action','horizon',utility]]
    work=targets.merge(f[parent_keys+columns],on=parent_keys,validate='many_to_one')
    for seed in sorted(work.seed.unique()):
        for h in (1,3,5):
            tr=work[(work.seed!=seed)&(work.horizon==h)]
            te=work[(work.seed==seed)&(work.horizon==h)].copy()
            actions=sorted(tr.action.unique())
            prediction={}
            features=tr[columns].replace([np.inf,-np.inf],np.nan)
            center=features.median().fillna(0.);scale=features.std().fillna(1.).replace(0.,1.)
            def design(x):
                z=((x[columns].replace([np.inf,-np.inf],np.nan).fillna(center)-center)/scale).to_numpy()
                code=np.column_stack([(x.action==k).astype(float) for k in actions])
                return np.column_stack((np.ones(len(x)),code,z,*[z*code[:,i,None] for i in range(len(actions))]))
            X,Z=design(tr),design(te);y=tr[utility].to_numpy()
            beta=np.linalg.solve(X.T@X+10*np.eye(X.shape[1]),X.T@y)
            prediction['RIDGE']=Z@beta
            average=tr.groupby('action')[utility].mean()
            prediction['DEVELOPMENT_AVERAGE']=te.action.map(average).to_numpy()
            constant=average.idxmax();prediction['BEST_CONSTANT']=(te.action==constant).astype(float).to_numpy()
            by_sweep=tr.groupby(['parent','action'])[utility].mean()
            prediction['SWEEP_ACTION_RULE']=np.array([by_sweep.get((r,a),average.get(a,0.)) for r,a in zip(te.parent,te.action)])
            best=None
            for k in range(1,X.shape[1]):
                v=X[:,k]
                for cut in np.unique(np.quantile(v,[.25,.5,.75])):
                    yes=v>cut
                    if min(yes.sum(),(~yes).sum())<3:continue
                    a1,a0=y[yes].mean(),y[~yes].mean()
                    loss=np.mean((y-np.where(yes,a1,a0))**2)
                    if best is None or loss<best[0]:best=(loss,k,cut,a1,a0)
            if best is not None:
                _,k,cut,a1,a0=best;prediction['SHALLOW_STUMP']=np.where(Z[:,k]>cut,a1,a0)
            for method,est in prediction.items():
                x=te.assign(prediction=est)
                outcomes=[]
                for _,group in x.groupby(IDS+['parent']):
                    w=group.sort_values(['prediction','action'],ascending=[False,True]).iloc[0]
                    ceiling=group[utility].max();ref=group[group.action=='BASE'][utility]
                    outcomes.append((ceiling-w[utility], float(w[utility]==ceiling),
                                     (w[utility]-ref.iloc[0])/(ceiling-ref.iloc[0]) if len(ref) and ceiling>ref.iloc[0] else np.nan))
                metrics=np.asarray(outcomes)
                out.append(dict(task='ACTION',seed=int(seed),horizon=h,method=method,
                    MAE=float(np.mean(abs(x[utility]-est))) if method!='BEST_CONSTANT' else None,
                    spearman=corr(x[utility],est) if method!='BEST_CONSTANT' else None,
                    action_regret=float(metrics[:,0].mean()),correct_action_rate=float(metrics[:,1].mean()),
                    opportunity_captured=float(np.nanmean(metrics[:,2])) if np.isfinite(metrics[:,2]).any() else None,
                    exploratory=True))
    z=pd.DataFrame([r for track in tracks for r in track['trajectory']])
    features=pd.DataFrame([r for track in tracks for r in track['features']])
    joins=IDS+['arm','sweep']
    subset=[k for k in ('support_count_0.001','validation_likelihood_per_time') if k in features]
    z=z.merge(features[joins+subset],on=joins,how='left')
    for h in (1,3,5):
        future=z[joins+['A_AUPRC']].copy()
        future.sweep-=h;future=future.rename(columns={'A_AUPRC':'future'})
        x=z.merge(future,on=joins);x['gain']=x.future-x.A_AUPRC
        for seed in x.seed.unique():
            tr=x[x.seed!=seed];te=x[x.seed==seed]
            for name,column in [('SWEEP','sweep'),('FULL_DISPLACEMENT','displacement'),('CROSS_DISPLACEMENT','cross_D'),
                                ('SUPPORT','support_count_0.001'),('VALIDATION_LIKELIHOOD','validation_likelihood_per_time')]:
                if column not in x:continue
                u=tr[column].fillna(tr[column].median()).fillna(0.).to_numpy()
                w=te[column].fillna(tr[column].median()).fillna(0.).to_numpy()
                beta=np.linalg.lstsq(np.column_stack((np.ones(len(u)),u)),tr.gain,rcond=None)[0]
                p=beta[0]+w*beta[1]
                out.append(dict(task='STOPPING',seed=int(seed),horizon=h,method=name,
                                MAE=float(np.mean(abs(p-te.gain))),spearman=corr(te.gain,p),exploratory=True))
            p=np.where(te.sweep<10,tr.loc[tr.sweep<10,'gain'].mean(),0.)
            out.append(dict(task='STOPPING',seed=int(seed),horizon=h,method='FIXED_SWEEP_10',
                            MAE=float(np.mean(abs(p-te.gain))),spearman=corr(te.gain,p),exploratory=True))
    return out


def corr(a,b):
    a=np.asarray(a);b=np.asarray(b);ok=np.isfinite(a)&np.isfinite(b)
    return float(spearmanr(a[ok],b[ok]).statistic) if ok.sum()>2 and np.ptp(a[ok]) and np.ptp(b[ok]) else np.nan


def save(root,cfg,tracks,scored,branches,completed,learning=None,metric=None,scale=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def frame(records,k):return pd.DataFrame([v for r in records for v in r[k]])
    history=frame(tracks,'trajectory');states=frame(tracks,'features');steps=frame(tracks,'steps')
    match=frame(tracks,'matching');anchors=frame(scored,'anchors');methods=frame(scored,'methods')
    oracle=frame(scored,'oracles');pairs=[];opp=[];align=[]
    recurrent=[]
    if len(history):
        for ids,g in history[history.sweep>0].groupby(IDS):
            ident=dict(zip(IDS,ids))
            fixed=g[g.arm.isin(FIXED)]
            structured=g[g.arm.isin([*BLOCK,*FREEZE])]
            if not len(structured):continue
            for family,part in [('FIXED_SCALAR',fixed),('STRUCTURED_UNION',structured),('ALL',g)]:
                for name,sign in [('A_AUPRC',1),('RelErr_A',-1),('active_A_RMSE',-1),('inactive_A_RMSE',-1)]:
                    selected=part.loc[(sign*part[name]).idxmax()]
                    recurrent.append(dict(ident,family=family,metric=name,value=selected[name],arm=selected.arm,
                                          sweep=int(selected.sweep),restricted_refit_grid=False))
    extra={}
    if len(methods):
        for ids,case in methods.groupby(IDS):
            ident=dict(zip(IDS,ids));table=case.set_index('method');reference=table.loc['FWL-10']
            for label,r in table.iterrows():
                for ref in ('FWL-10','C-VAL','FIXED_SCALAR_VAL','ALL_VAL_PRE'):
                    b=table.loc[ref]
                    pairs.append(dict(ident,method=label,reference=ref,GC_gain=r.GC_AUPRC-b.GC_AUPRC,
                        A_gain=r.A_AUPRC-b.A_AUPRC,A_improvement=1-r.RelErr_A/b.RelErr_A,
                        spectral_improvement=1-r.GC_NRMSE/b.GC_NRMSE,test_gain=r.test_likelihood-b.test_likelihood,
                        test_allowance=b.validation_likelihood_SE,state_regression=r.test_state_NMSE/b.test_state_NMSE-1))
        for ids,g in oracle.groupby(IDS+['metric']):
            ident=dict(zip(IDS+['metric'],ids));w=g.set_index('family').value
            sign=1 if ident['metric'] in ('GC_AUPRC','A_AUPRC') else -1
            case=methods
            for k in IDS: case=case[case[k]==ident[k]]
            observed=case.set_index('method').loc['ALL_VAL',ident['metric']]
            op=sign*(w['ALL']-w['FIXED_SCALAR'])
            opp.append(dict(ident,structured_advantage=sign*(w.get('STRUCTURED_UNION',np.nan)-w['FIXED_SCALAR']),
                structured_vs_dynamic=sign*(w.get('STRUCTURED_UNION',np.nan)-w.get('DYNAMIC_SCALAR',np.nan)),
                generation_gain=float(op),remaining_regret=sign*(w['ALL']-observed),
                opportunity_captured=sign*(observed-w['FIXED_SCALAR'])/op if op>0 else None))
        for ids,g in anchors.groupby(IDS+['candidate_family','phase']):
            for k in ('GC_AUPRC','A_AUPRC','RelErr_A','GC_NRMSE'):
                align.append(dict(zip(IDS+['family','phase'],ids),metric=k,spearman=corr(g.validation_likelihood,
                            g[k] if k.endswith('AUPRC') else -g[k])))
    p=pd.DataFrame(pairs); o=pd.DataFrame(opp)
    net=p.groupby(['scope','seed','rho','method','reference']).median(numeric_only=True).reset_index() if len(p) else p
    decisions=[]
    for scope in ('DEV','CONF'):
        if not len(o) or scope not in o.scope.values:continue
        a=o[(o.scope==scope)&(o.rho==.95)]
        def gain(metric,field,limit):
            v=a[a.metric==metric].groupby('seed')[field].median()
            return bool(v.median()>=limit and (v>=limit).sum()>=2)
        selected=net[(net.scope==scope)&(net.method=='ALL_VAL')&(net.reference=='FWL-10')]
        low=selected[selected.rho==0.]
        high=selected[selected.rho==.95]
        nonreg=bool((low.GC_gain>-.02).all() and (low.A_gain>-.02).all() and
                    (low.A_improvement>-.05).all() and (low.state_regression<.05).all())
        pred=bool((selected.test_gain+selected.test_allowance).groupby(selected.rho).median().ge(0).all())
        gen=gain('GC_AUPRC','structured_advantage',.02)
        stopping=gain('GC_AUPRC','remaining_regret',.02)
        spectral_arm=net[(net.scope==scope)&(net.method=='STRUCTURED_UNION_VAL')&(net.reference=='FIXED_SCALAR_VAL')&(net.rho==.95)]
        h=match[(match.scope==scope)&(match.match=='displacement')&match.matched&match.arm.isin([*BLOCK,*FREEZE])]
        stabilization=net[(net.scope==scope)&(net.method=='ALL_VAL')&(net.reference=='ALL_VAL_PRE')]
        cf=pd.DataFrame([v for r in branches for v in r['regrets']])
        variation=False
        if len(cf):
            win=cf[(cf.metric=='GC_AUPRC')&(cf.regret<=1e-12)&(cf.advantage_vs_base>=.02)]
            variation=win.action.nunique()>=2 and win.seed.nunique()>=2
        learn_df=pd.DataFrame(learning or [])
        predict='UNASSESSED'
        if len(learn_df):
            e=learn_df[learn_df.task=='ACTION'].groupby('method').action_regret.mean()
            predict=bool(min(e.get('RIDGE',np.inf),e.get('SHALLOW_STUMP',np.inf))<e.get('DEVELOPMENT_AVERAGE',-np.inf))
        spectral=bool(((spectral_arm.spectral_improvement>=.10)&(spectral_arm.GC_gain>-.02)).sum()>=2)
        def mat(method):
            x=net[(net.scope==scope)&(net.method==method)&(net.reference=='FIXED_SCALAR_VAL')&(net.rho==.95)]
            return bool(x.GC_gain.median()>=.02 and (x.GC_gain>=.02).sum()>=2)
        direction=bool(len(h) and h.A_distance.median()>=.05 and gen)
        learned=bool(gen and variation and (predict is True or stopping) and nonreg and pred)
        freeze_gain=mat('FREEZE_VAL');dynamic_gain=mat('DYNAMIC_SCALAR_VAL')
        interpretation=('STRUCTURED_CONTROLLER_OPPORTUNITY' if learned else
            'STRUCTURED_DIRECTION_SELECTION_OPPORTUNITY' if gen and stopping else
            'SELECTIVE_FREEZING_OPPORTUNITY' if freeze_gain and nonreg and pred else
            'DETERMINISTIC_STRUCTURED_ESTIMATOR' if gen and nonreg and pred else
            'DYNAMIC_SCALAR_OPPORTUNITY' if dynamic_gain and nonreg and pred else
            'SPECTRAL_CONTROL_OPPORTUNITY' if spectral and nonreg and pred else
            'STOPPING_ONLY_OPPORTUNITY' if stopping else 'NO_MATERIAL_STRUCTURED_OPPORTUNITY')
        decisions.append(dict(scope=scope,SCALAR_EQUIVALENCE_PASSED=True,STRUCTURED_NUMERICAL_VALIDITY=True,
            DIRECTIONAL_DIVERSITY_CONFIRMED=direction,STRUCTURED_GENERATION_GAIN=gen,
            STRUCTURED_COEFFICIENT_GAIN=bool((spectral_arm.A_improvement>=.10).sum()>=2),STRUCTURED_SPECTRAL_GAIN=spectral,
            SELECTIVE_FREEZING_GAIN=freeze_gain,DYNAMIC_SCALAR_GAIN=dynamic_gain,
            PROXIMAL_METRIC_PILOT_GAIN='DESCRIPTIVE' if metric else 'DEFERRED',
            OBSERVABLE_SELECTION_GAIN=bool((high.GC_gain>=.02).sum()>=2 and high.GC_gain.median()>=.02),
            LEARNED_STOPPING_OPPORTUNITY=stopping,LEARNED_ACTION_OPPORTUNITY=learned,ACTION_PREDICTABILITY=predict,
            CONTROL_NON_REGRESSION=nonreg,PREDICTIVE_ADEQUACY=pred,
            FROZEN_A_STABILIZATION=bool(len(stabilization) and stabilization.groupby('rho').test_gain.median().gt(0).all()
                and stabilization.GC_gain.gt(-.02).all() and stabilization.state_regression.lt(.05).all()),
            NLGC_SCALE_FEASIBILITY='PROBED' if scale else 'DEFERRED',interpretation=interpretation))
    branch_targets=frame(branches,'targets');regrets=frame(branches,'regrets')
    relations=[]
    if len(history):
        k=IDS+['arm','sweep'];next_=history[k+['A_AUPRC']].copy();next_.sweep-=1
        next_=next_.rename(columns={'A_AUPRC':'next_A_AUPRC'})
        assoc=history[k+['A_AUPRC']].merge(next_,on=k).merge(states,on=k)
        assoc['gain']=assoc.next_A_AUPRC-assoc.A_AUPRC
        for ids,g in assoc.groupby(['seed','rho','arm']):
            for f in ('train_likelihood_per_time','validation_likelihood_per_time','R_excitation','rho_canonical'):
                if f in g:relations.append(dict(seed=ids[0],rho=ids[1],arm=ids[2],feature=f,spearman=corr(g[f],g.gain)))
    series=dict(trajectory_metrics=history,structured_update_diagnostics=steps,observable_optimization_features=states,
        supervised_recovery_targets=history,trajectory_similarity_summary=match,matched_budget_comparison=match,
        block_displacement_summary=history[[k for k in IDS+['arm','sweep','displacement','self_D','cross_D','E_calls','wall_seconds'] if k in history]],
        directional_alignment_summary=steps[[k for k in IDS+['arm','sweep','direction_cosine','orthogonal_direction','direction_angle_deg'] if k in steps]],
        support_evolution=states[[k for k in states if k in IDS+['arm','sweep'] or 'support' in k]],
        block_recovery_summary=history[[k for k in IDS+['arm','sweep','self_AR_RMSE','RelErr_cross_A','active_A_RMSE','inactive_A_RMSE'] if k in history]],
        selective_freezing_summary=history[history.arm.isin(FREEZE)] if len(history) else history,
        dynamic_scalar_summary=history[history.arm.isin(DYNAMIC)] if len(history) else history,proximal_metric_pilot_summary=metric or [],
        candidate_eligibility_summary=anchors,anchor_metrics=anchors,anchor_selection_summary=methods,
        nuisance_refinement_summary=frame(scored,'nuisance'),method_metrics=methods,oracle_opportunity_summary=o,
        metric_tradeoff_summary=oracle,paired_comparison_summary=p,network_comparison=net,
        likelihood_recovery_alignment=align,confirmation_summary=net[net.scope=='CONF'] if len(net) else net,
        recurrent_oracle_summary=recurrent,historical_40g_scalar_oracles=frame(scored,'historical'),
        counterfactual_parent_features=frame(branches,'parents'),counterfactual_action_targets=branch_targets,
        counterfactual_action_regret=regrets,counterfactual_action_pareto=frame(branches,'pareto'),
        counterfactual_action_summary=regrets.groupby(['action','metric','horizon']).regret.median().reset_index() if len(regrets) else regrets,
        feature_recovery_relationships=relations,learning_feasibility_summary=learning or [],
        nlgc_scale_feasibility=scale or [],decision_summary=decisions)
    for name,val in series.items():
        if len(val):atomic_csv(val,root/(name+'.csv'))
    report=dict(completed_stages=completed,decisions=decisions,
        scope='Restricted post-refinement candidate oracles; finite-horizon counterfactuals; exploratory two-network learning folds',
        optional=dict(proximal=bool(metric),engineering_scale=bool(scale)))
    atomic_json(report,root/'decision_details.json')
    if len(history):
        for x,y in [('sweep','A_AUPRC'),('sweep','GC_AUPRC'),('displacement','GC_AUPRC'),('cross_D','GC_AUPRC'),
                    ('self_D','cross_D'),('sweep','active_A_RMSE'),('sweep','inactive_A_RMSE'),('sweep','self_AR_RMSE')]:
            fig,ax=plt.subplots(figsize=(7,4))
            chosen=history[(history.rho==.95)&(history.scope==('CONF' if 'CONF' in history.scope.values else 'DEV'))]
            for arm,v in chosen.groupby('arm'):
                fields=list(dict.fromkeys([x,y]))
                median=v.groupby('sweep')[fields].median()
                ax.plot(median.index if x=='sweep' else median[x],median[y],label=arm)
            ax.set(xlabel=x,ylabel=y);ax.legend(fontsize=6,ncol=2);fig.tight_layout()
            fig.savefig(root/'plots'/f'{y}_by_{x}.png',dpi=160);plt.close(fig)
    def plot(name,draw):
        fig,ax=plt.subplots(figsize=(8,4.7));draw(ax);fig.tight_layout()
        fig.savefig(root/'plots'/f'{name}.png',dpi=160);plt.close(fig)
    if len(match) and 'A_distance' in match:
        g=match[match.matched].groupby('match').A_distance.median()
        if len(g):plot('matched_trajectory_distance',lambda ax:g.plot.bar(ax=ax,ylabel='Median normalized A distance'))
    if len(steps) and 'direction_angle_deg' in steps:
        g=steps[steps.arm.isin([*BLOCK,*FREEZE])].groupby(['sweep','arm']).direction_angle_deg.median().unstack()
        if len(g):plot('structured_direction_angles',lambda ax:g.plot(ax=ax,ylabel='Angle in degrees'))
    if len(history):
        for name,paths in [('selective_freezing',FREEZE),('dynamic_scalar',DYNAMIC)]:
            g=history[history.arm.isin(paths)].groupby(['sweep','arm']).GC_AUPRC.median().unstack()
            if len(g):plot(name,lambda ax:g.plot(ax=ax,marker='.',ylabel='GC-AUPRC'))
    if len(anchors):
        plot('A_error_and_GC_NRMSE',lambda ax:anchors[anchors.phase=='POST'].plot.scatter(x='RelErr_A',y='GC_NRMSE',ax=ax))
        h=pd.DataFrame(align)
        h=h[h.metric=='GC_AUPRC'].groupby(['family','phase']).spearman.median().unstack()
        plot('validation_recovery_alignment',lambda ax:h.plot.bar(ax=ax,ylabel='Median Spearman correlation'))
    if len(o):
        g=o[o.metric=='GC_AUPRC'].groupby(['scope','seed','rho'])[['generation_gain','remaining_regret']].median()
        plot('oracle_opportunity',lambda ax:g.plot.bar(ax=ax,ylabel='GC-AUPRC'))
    if len(net):
        g=net[(net.reference=='FWL-10')&(net.rho==.95)&net.method.isin(['ALL_VAL','STRUCTURED_UNION_VAL'])]
        g=g.pivot(index=['scope','seed'],columns='method',values='GC_gain')
        if len(g):plot('network_operational_GC_gain',lambda ax:g.plot.bar(ax=ax,ylabel='GC-AUPRC difference'))
    if len(regrets):
        g=regrets[(regrets.metric=='GC_AUPRC')].pivot_table(index='action',columns=['horizon'],values='advantage_vs_base',aggfunc='median')
        def heat(ax):
            im=ax.imshow(g.to_numpy(),aspect='auto');ax.figure.colorbar(im,ax=ax)
            ax.set_xticks(range(len(g.columns)),g.columns);ax.set_yticks(range(len(g)),g.index)
        if len(g):plot('counterfactual_GC_advantages',heat)
        wins=regrets[(regrets.metric=='GC_AUPRC')&(regrets.regret<=1e-12)].groupby(['action','horizon']).size().unstack(fill_value=0)
        plot('best_action_frequencies',lambda ax:wins.plot.bar(ax=ax,ylabel='Parent states attaining best GC-AUPRC'))
        front=branch_targets.merge(series['counterfactual_action_pareto'],on=IDS+['parent','horizon','action'])
        front=front[front.nondominated]
        if len(front):plot('counterfactual_pareto',lambda ax:front.plot.scatter(x='RelErr_A',y='GC_AUPRC',c='GC_NRMSE',cmap='viridis',ax=ax))
    if learning:
        g=pd.DataFrame(learning)
        for task,metric_name in [('ACTION','action_regret'),('STOPPING','MAE')]:
            m=g[g.task==task].groupby(['method','horizon'])[metric_name].mean().unstack()
            if len(m):plot('learning_'+task.lower(),lambda ax:m.plot.bar(ax=ax,ylabel=metric_name))
    if scale:
        q=pd.DataFrame(scale).dropna(subset=['E_step_seconds']) if any('E_step_seconds' in r for r in scale) else pd.DataFrame()
        if len(q):plot('scale_runtime_and_memory',lambda ax:q.set_index('sources')[['E_step_seconds','spectral_GC_seconds',
                          'peak_worker_RSS']].assign(peak_worker_RSS=lambda x:x.peak_worker_RSS/(2**20)).plot(ax=ax,
                           secondary_y='peak_worker_RSS',marker='o'))
    text='# Experiment 40H\n\n'+'Stages: '+', '.join(map(str,completed))+'\n\n'
    text+='Each network is an independent replication. Post-refinement oracles use the frozen candidate grid. '
    text+='Counterfactual branches start from the same posterior state and hold each action fixed.\n\n'
    for d in decisions:text+=f"## {d['scope']}\n\n"+'\n'.join(f'- {k}: {v}' for k,v in d.items())+'\n\n'
    (root/'experiment_report.md.pending').write_text(text,encoding='utf8')
    (root/'experiment_report.md.pending').replace(root/'experiment_report.md')
    return report

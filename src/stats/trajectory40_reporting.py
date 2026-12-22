"""40E development calibration, scientific tables and confirmation gates."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from src.ssm import trajectory40_diagnostics as dx
from src.stats.trajectory40_fit import token,label
from src.stats.trajectory40_workflow import RECOVERY
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ID=['seed','rho','start']
MAIN=list(RECOVERY[:3])


def paired(frame,reference):
    base=frame[frame.method==reference].set_index(ID)
    rows=[]
    for a in frame.itertuples(index=False):
        b=base.loc[(a.seed,a.rho,a.start)]
        row=dict(seed=a.seed,rho=a.rho,start=a.start,method=a.method,sweep=a.sweep)
        for k in ('A_AUPRC','GC_AUPRC','RelErr_A','state_NMSE','validation_likelihood'):
            row[k+'_delta']=getattr(a,k)-b[k]
        row['A_error_fraction']=a.RelErr_A/max(b.RelErr_A,dx.EPS)-1
        row['state_error_fraction']=a.state_NMSE/max(b.state_NMSE,dx.EPS)-1
        if hasattr(a,'test_likelihood'):
            d=np.asarray(a.test_likelihood_trials)-np.asarray(b.test_likelihood_trials)
            row.update(test_likelihood_delta=float(d.mean()),test_paired_SE=float(d.std(ddof=1)/np.sqrt(len(d))),
                allowed_loss=float(b.validation_SE),innovation_calibration=a.test_innovation_calibration)
        rows.append(row)
    return pd.DataFrame(rows)


def network_medians(frame):
    return frame.groupby(['method','rho','seed'],as_index=False).median(numeric_only=True)


def calibration(root,cfg,digest,evaluations):
    frame=pd.DataFrame([r for e in evaluations for r in e['readouts']])
    regrets=pd.DataFrame([r for e in evaluations for r in e['regret']])
    comparison=network_medians(paired(frame,'C-VAL'))
    candidates=[f'S{i}' for i in range(8)]
    def ranking(seeds):
        score=[]
        for rule in candidates:
            subset=comparison[(comparison.method==rule)&comparison.seed.isin(seeds)]
            hi=subset[subset.rho==.95].median(numeric_only=True)
            lo=subset[subset.rho==0].median(numeric_only=True)
            oracle=regrets[(regrets.method==rule)&regrets.seed.isin(seeds)&(regrets.rho==.95)]
            mid=oracle.groupby(['seed','metric']).regret.median().groupby('metric').median()
            preserve=hi.A_AUPRC_delta>=-.02 and hi.GC_AUPRC_delta>=-.02
            control=lo.A_AUPRC_delta>-.02 and lo.GC_AUPRC_delta>-.02 and lo.A_error_fraction<.05 and lo.state_error_fraction<.05
            # Compare within predeclared materiality bands before simpler rule order.
            key=(preserve, int(np.floor(min(hi.A_AUPRC_delta,hi.GC_AUPRC_delta)/.02+1e-10)),
                 -int(np.floor(hi.A_error_fraction/.05+1e-10)),control,
                 -float(mid.mean()),-candidates.index(rule))
            score.append(dict(rule=rule,key=list(key),worst_AP_delta=min(hi.A_AUPRC_delta,hi.GC_AUPRC_delta),
                hi_A_error_fraction=hi.A_error_fraction,control_non_regression=control,
                oracle_regret=mid.to_dict(),validation_likelihood_delta=hi.validation_likelihood_delta))
        return sorted(score,key=lambda r:r['key'],reverse=True)
    seeds=sorted(frame.seed.unique())
    order=ranking(seeds);primary=order[0]['rule']
    folds=[]
    for seed in seeds:
        rule=ranking([s for s in seeds if s!=seed])[0]['rule']
        for row in comparison[(comparison.seed==seed)&(comparison.method==rule)].to_dict('records'):
            folds.append(dict(row,heldout_seed=int(seed),fold_primary=rule))
    atomic_csv(comparison,root/'selector_development_comparison.csv')
    atomic_csv(folds,root/'selector_leave_one_network_out.csv')
    freeze=dict(primary_selector=primary,configuration_digest=digest,ranking=order,
        thresholds=dict(saturation=[.90,.95],weak=.80,weak_relative_eigenvalue=.01,stability_rank=.98,stability_GC_change=.02),
        normalization='S6 cumulative physical A path / sweep-100 path; S7 trial horizon NMSE / sweep-0 mean',
        search_horizon=dict(S3=100,S4=100,S6=100,S5='original trajectory',S7='original trajectory'),
        fallback='S0 for uninformative gain or absent S4/S5 trigger',
        calibration='Paired synthetic recovery on development networks, starts aggregated within network')
    atomic_json(freeze,root/'selector_freeze.json')
    return freeze


def trajectory_tables(root,digest,fits):
    tables={k:[] for k in ('trajectory_metrics','prediction_horizon_metrics','innovation_diagnostics',
        'recurrent_geometry','posterior_geometry_decomposition','directional_drift','AB_compensation',
        'network_stability','spectral_GC_stability','posterior_stability','initialization_sensitivity','selector_tradeoff_curve',
        'observable_candidate_choices')}
    matches={}
    for result in fits:
        item=result['item']; key=token(item)
        meta=dict(item,start_seed=(0,101,202)[item['start']])
        h={r['sweep']:r for r in result['history']}
        saved={r['sweep']:r for r in result['saved']}
        ll0=None
        for r in sorted(set(h)|set(saved)):
            row=dict(meta,sweep=r)
            if r in h:
                row.update({k:v for k,v in h[r].items() if k not in ('compensation','directional')})
                tables['directional_drift'].extend(dict(meta,sweep=r,**d) for d in h[r]['directional'])
                tables['AB_compensation'].append(dict(meta,sweep=r,**h[r]['compensation']))
            if r in saved:
                cp=unit(root,digest,label(key,r));obs=cp['observable'];ll=obs['likelihood_mean']
                row.update(training_loglik=cp['train_loglik'],validation_loglik_mean=ll,
                           validation_loglik_SE=obs['likelihood_se'],validation_likelihood_gain=ll-ll0 if ll0 is not None else 0.,
                           innovation_whiteness=obs['whiteness_mean'],spectral_radius=(
                               h[r]['spectral_radius'] if r in h else np.nan))
                ll0=ll
                for width in (3,5):
                    older=saved.get(r-width)
                    row[f'rolling_validation_likelihood_gain_{width}']=ll-older['likelihood_mean'] if older else np.nan
                for i,v in enumerate(cp['validation']):
                    vm=dict(meta,sweep=r,trial=i)
                    tables['innovation_diagnostics'].append(dict(vm,**{k:x for k,x in v.items() if k!='prediction'}))
                    tables['prediction_horizon_metrics'].extend(dict(vm,horizon=h,**x) for h,x in v['prediction'].items())
                    row[f'validation_loglik_trial_{i}']=v['likelihood_per_time']
                tables['recurrent_geometry'].append(dict(meta,sweep=r,**cp['geometry']))
                tables['posterior_geometry_decomposition'].extend(dict(meta,sweep=r,**g) for g in cp['grams'])
                tables['network_stability'].append(dict(meta,sweep=r,**cp['network']))
                tables['posterior_stability'].append(dict(meta,sweep=r,**cp['posterior']))
                for variant in ('gc_metrics','fixed_gc_metrics'):
                    tables['spectral_GC_stability'].append(dict(meta,sweep=r,noise=variant,**cp[variant]))
                match=(item['scope'],item['seed'],item['rho'],item['arm'],r)
                matches.setdefault(match,[]).append((item['start'],label(key,r)))
            tables['trajectory_metrics'].append(row)
        tables['selector_tradeoff_curve'].extend(dict(meta,**r) for r in result['curve'])
        tables['observable_candidate_choices'].extend(dict(meta,rule=k,**v) for k,v in result['rules'].items())
    for (scope,seed,rho,arm,sweep),states in matches.items():
        if len(states)<2:
            continue
        states=[(i,unit(root,digest,key)) for i,key in states]
        for (i,a),(j,b) in itertools.combinations(states,2):
            x,y=a['edges'],b['edges']
            off=~np.eye(a['gc'].shape[1],dtype=bool)
            ga,gb=(v['gc'][:,off] for v in (a,b))
            active,old=x>dx.EPS,y>dx.EPS
            tables['initialization_sensitivity'].append(dict(scope=scope,seed=seed,rho=rho,arm=arm,sweep=sweep,
                start_a=i,start_b=j,pairwise_A_distance=dx.norm(a['param']['A']-b['param']['A']),
                pairwise_edge_rank_correlation=dx.rank(x,y),pairwise_support_Jaccard=(active&old).sum()/max(1,(active|old).sum()),
                pairwise_GC_distance=dx.norm(ga-gb),pairwise_GC_rank_correlation=dx.rank(
                    np.trapezoid(ga,axis=0),np.trapezoid(gb,axis=0))))
    for name,rows in tables.items():
        atomic_csv(rows,root/(name+'.csv'))
    return tables


def associations(root,tables,points):
    keys=['scope','seed','rho','start','arm','sweep']
    obs=pd.DataFrame(tables['trajectory_metrics'])
    for table in ('AB_compensation','network_stability','posterior_stability','recurrent_geometry','directional_drift',
                  'spectral_GC_stability','prediction_horizon_metrics','innovation_diagnostics'):
        x=pd.DataFrame(tables[table])
        if table=='spectral_GC_stability':
            columns=[k for k in x if k.startswith('GC_') and not k.endswith('band_energy')]
            fitted=x[x.noise=='gc_metrics'][keys+columns]
            common=x[x.noise=='fixed_gc_metrics'][keys+columns].rename(columns={k:'fixed_Q_'+k for k in columns})
            x=fitted.merge(common,on=keys,how='inner')
        if table=='directional_drift':
            x=x[(x.basis=='fixed')&(x.threshold==.01)].drop(columns='threshold')
        if table=='prediction_horizon_metrics':
            wide=x.pivot_table(index=keys,columns='horizon',values=['prediction_NMSE','prediction_NLL'])
            wide.columns=[f'{k}_h{h}' for k,h in wide.columns]
            x=wide.reset_index()
        if table=='innovation_diagnostics':
            x['innovation_mean_norm']=x.innovation_mean.map(lambda v:dx.norm(np.asarray(v)))
            x['innovation_cross_correlation_max']=x.innovation_stimulus_cross_correlation.map(max)
            x['innovation_autocorrelation_max_lagged']=x.innovation_autocorrelation.map(lambda v:max(v[1:]))
            x=x.drop(columns='trial').groupby(keys,as_index=False).mean(numeric_only=True)
        add=[k for k in x.select_dtypes(include='number').columns if k not in obs]
        obs=obs.merge(x[keys+add],on=keys,how='left')
    signals=[c for c in obs.select_dtypes(include='number').columns if c not in keys+['start_seed']]
    reality=pd.DataFrame(points)
    pairs=obs.merge(reality[keys+list(RECOVERY)],on=keys).sort_values('sweep')
    scores=[];events=[]
    def corr(x,y):
        return float(np.corrcoef(x,y)[0,1]) if len(x)>2 and np.ptp(x)>0 and np.ptp(y)>0 else np.nan
    for run,g in pairs.groupby(keys[:-1]):
        meta=dict(zip(keys,run))
        for metric in RECOVERY:
            for name,mask in [('early',g.sweep<=30),('late',g.sweep>30)]:
                part=g[mask]
                for signal in signals:
                    q=part[[signal,metric,'sweep']].replace([np.inf,-np.inf],np.nan).dropna()
                    x,y,t=q[signal].to_numpy(),q[metric].to_numpy(),q.sweep.to_numpy()
                    if len(x)<4:
                        continue
                    xr,yr,tr=map(rankdata,(x,y,t));design=np.column_stack((np.ones(len(t)),tr))
                    residual=lambda v:v-design@np.linalg.lstsq(design,v,rcond=None)[0]
                    scores.append(dict(meta,segment=name,signal=signal,metric=metric,n=len(x),pearson=corr(x,y),
                        spearman=corr(xr,yr),first_difference=corr(np.diff(x),np.diff(y)),lag1_signal_leads=corr(x[:-1],y[1:]),
                        lag1_recovery_leads=corr(x[1:],y[:-1]),partial_spearman_sweep=corr(residual(xr),residual(yr))))
            if metric in MAIN:
                v=g[metric].to_numpy()
                best=np.minimum.accumulate(v) if metric=='RelErr_A' else np.maximum.accumulate(v)
                hit=v[1:]>=1.05*best[:-1] if metric=='RelErr_A' else best[:-1]-v[1:]>=.02
                event=np.flatnonzero(hit & ~np.r_[False,hit[:-1]])+1
                for signal in signals:
                    d=g[signal].diff().abs().to_numpy()
                    valid=d[np.isfinite(d)]
                    if not len(valid):
                        continue
                    for i in event:
                        near=np.arange(max(1,i-3),min(len(d),i+4))
                        above=near[np.isfinite(d[near])&(d[near]>0)&(d[near]>=np.quantile(valid,.9))]
                        first=int(above[0]) if len(above) else None
                        events.append(dict(meta,metric=metric,signal=signal,event_sweep=int(g.sweep.iloc[i]),
                            signal_sweep=int(g.sweep.iloc[first]) if first is not None else None,
                            relative_timing='absent' if first is None else ('before' if first<i else 'after' if first>i else 'during')))
    atomic_csv(scores,root/'observable_signal_association.csv')
    atomic_csv(events,root/'deterioration_event_alignment.csv')
    return pd.DataFrame(scores),pd.DataFrame(events)


def decision(root,dev,confirm,freeze,associations):
    frame=pd.DataFrame([r for e in confirm for r in e['readouts']])
    regrets=pd.DataFrame([r for e in confirm for r in e['regret']])
    diff=paired(frame,'C-VAL'); net=network_medians(diff)
    selected='FWL-SELECTED';refit=selected+'-NUISANCE-REFIT'
    def med(method,rho):
        return net[(net.method==method)&(net.rho==rho)].median(numeric_only=True)
    def causal(x):
        return (x.A_AUPRC_delta>=.02)&(x.GC_AUPRC_delta>=.02)&(x.A_error_fraction<=-.10)
    high=net[(net.method==selected)&(net.rho==.95)]
    vs_fwl=network_medians(paired(frame[frame.method!='C-VAL'],'FWL-VAL'))
    hi_fwl=vs_fwl[(vs_fwl.method==selected)&(vs_fwl.rho==.95)].median(numeric_only=True)
    hi_regret=regrets[regrets.rho==.95].groupby(['method','metric','seed']).regret.median().groupby(['method','metric']).median()
    improved_regret=bool((hi_regret.loc[selected]<hi_regret.loc['FWL-VAL']).all())
    improved_fwl=bool(hi_fwl.A_AUPRC_delta>=.02 and hi_fwl.GC_AUPRC_delta>=.02 and hi_fwl.A_error_fraction<=-.10)
    causal_gate=bool(causal(med(selected,.95)) and causal(high).sum()>=2 and improved_regret and improved_fwl)
    def control(low):
        return low.A_AUPRC_delta>-.02 and low.GC_AUPRC_delta>-.02 and low.A_error_fraction<.05 and low.state_error_fraction<.05
    control_gate=bool(control(med(selected,0.)))
    predictive=bool(all(np.median((net[(net.method==selected)&(net.rho==r)].test_likelihood_delta+
        net[(net.method==selected)&(net.rho==r)].allowed_loss))>=0 for r in (0.,.95)))
    anchored=network_medians(paired(frame[frame.method!='C-VAL'],selected))
    stable=bool((frame.loc[frame.method==refit,'spectral_radius']<.995).all())
    unchanged=bool(frame.loc[frame.method==refit,'A_unchanged'].all())
    refit_delta=anchored[anchored.method==refit].groupby('rho').median(numeric_only=True)
    stabilization=bool(stable and unchanged and (refit_delta.GC_AUPRC_delta>-.02).all() and
        (refit_delta.state_error_fraction<.05).all() and (refit_delta.test_likelihood_delta>0).all())
    fixed=med('FWL-FIXED10',.95);chosen=med(selected,.95)
    fixed_ok=bool(fixed.A_AUPRC_delta>=chosen.A_AUPRC_delta-.02 and fixed.GC_AUPRC_delta>=chosen.GC_AUPRC_delta-.02 and
        fixed.A_error_fraction<=chosen.A_error_fraction+.05 and control(med('FWL-FIXED10',0.)) and
        fixed.test_likelihood_delta>=chosen.test_likelihood_delta-max(chosen.allowed_loss,0.))
    dev_frame=pd.DataFrame([r for e in dev for r in e['readouts']])
    dev_net=network_medians(paired(dev_frame,'C-VAL'))
    dev_hi=dev_net[(dev_net.method==freeze['primary_selector'])&(dev_net.rho==.95)].median(numeric_only=True)
    development_only=bool(causal(dev_hi) and not (causal_gate and control_gate and predictive))
    associations=associations.copy()
    weak=associations[(associations.signal=='weak_movement_fraction')&(associations.arm=='FWL')&
                      (associations.rho==.95)&(associations.metric.isin(MAIN))].copy() if len(associations) else pd.DataFrame()
    supported=False
    if len(weak):
        weak['signed']=weak.partial_spearman_sweep*np.where(weak.metric=='RelErr_A',1,-1)
        supports=weak.groupby(['seed','metric']).signed.median().unstack()
        supported=bool(((supports>=.30).sum(axis=1)>=2).sum()>=2)
    primary=('CONTROL_REGRESSION' if not control_gate else 'FIXED_EARLY_STOPPING_SUFFICIENT' if fixed_ok and bool(causal(fixed))
        else 'OBSERVABLE_STOPPING_SUCCESS' if causal_gate and predictive else 'CAUSAL_RECOVERY_PREDICTION_TRADEOFF' if causal_gate
        else 'DEVELOPMENT_ONLY_SUCCESS' if development_only else 'OBSERVABLE_SIGNALS_INSUFFICIENT')
    details=dict(primary_decision=primary,selector=freeze['primary_selector'],causal_gate=causal_gate,control_gate=control_gate,
        predictive_adequacy=predictive,improvement_over_FWL_VAL=improved_fwl,oracle_regret_lower=improved_regret,
        networks_meeting_causal_thresholds=int(causal(high).sum()),fixed10_comparable=fixed_ok,development_only=development_only,
        FROZEN_A_STABILIZATION_SUCCESS=stabilization,WEAK_DIRECTION_DRIFT_SUPPORTED=supported)
    for filename,value in [('confirmation_run_metrics',frame),('method_comparison',net),('validation_oracle_regret',regrets),
                           ('predictive_causal_tradeoff',diff),('decision_summary',[details])]:
        atomic_csv(value,root/(filename+'.csv'))
    atomic_json(details,root/'decision_details.json')
    return details,frame,regrets,diff


def plots(root,tables,dev_points,dev_regrets,frame,regrets,diff,scores,events,refinement,freeze):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=root/'plots'
    choices=pd.DataFrame(tables['observable_candidate_choices'])
    choices=choices[(choices.scope=='DEV')&(choices.arm=='FWL')&(choices.rho==.95)]
    marks={k:float(choices[choices.rule==v].sweep.median()) for k,v in
           [('Original validation','S0'),('Primary selector',freeze['primary_selector'])]}
    old=pd.DataFrame(dev_regrets)
    old=old[(old.rho==.95)&(old.method=='S0')]
    marks.update({f'{metric} oracle':float(g.oracle_sweep.median()) for metric,g in old.groupby('metric')})
    def save(fig,ax,name,y,x='Sweep',mark=False):
        if mark:
            for (label,value),color in zip(marks.items(),('black','tab:red','tab:green','tab:purple','tab:orange')):
                ax.axvline(value,color=color,linestyle=':',linewidth=1,label=label+' (median)')
        ax.set(xlabel=x,ylabel=y)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder/(name+'.png'),dpi=150)
        plt.close(fig)
    def curve(data,fields,name,split=None,mark=True):
        f=pd.DataFrame(data)
        if mark and 'scope' in f:
            f=f[(f.scope=='DEV')&(f.arm=='FWL')&(f.rho==.95)]
        fig,ax=plt.subplots(figsize=(8,4.5))
        groups=f.groupby(split) if split else [('',f)]
        for t,g in groups:
            v=g.groupby('sweep')[fields].median()
            for k in fields:
                ax.plot(v.index,v[k],label=f'{k} {t}'.strip())
        save(fig,ax,name,fields[0] if len(fields)==1 else 'Median across development runs',mark=mark)
    curve(dev_points,['A_AUPRC','GC_AUPRC','RelErr_A'],'A_GC_recovery_vs_sweep')
    curve(tables['trajectory_metrics'],['validation_loglik_mean'],'likelihood_vs_sweep')
    curve(tables['prediction_horizon_metrics'],['prediction_NMSE'],'prediction_horizons_vs_sweep','horizon')
    curve(tables['trajectory_metrics'],['d_A','d_Theta','d_Q'],'parameter_movement_vs_sweep')
    curve(tables['recurrent_geometry'],['R_excitation','rho_canonical'],'residual_excitation_vs_sweep')
    curve([r for r in tables['directional_drift'] if r['basis']=='fixed' and r['threshold']==.01],
          ['weak_direction_movement','strong_direction_movement'],'weak_strong_direction_drift')
    curve(tables['AB_compensation'],['AB_compensation_alignment','AB_cancellation_ratio'],'AB_compensation_vs_sweep')
    curve(tables['network_stability'],['edge_rank_Spearman','top_10_percent_Jaccard'],'network_stability_vs_sweep')
    curve(tables['spectral_GC_stability'],['GC_relative_change'],'GC_stability_vs_sweep','noise')
    fig,ax=plt.subplots(figsize=(8,6))
    if len(scores):
        table=scores[(scores.rho==.95)&(scores.arm=='FWL')].pivot_table(index='signal',columns='metric',
            values='partial_spearman_sweep',aggfunc='median').dropna(how='all').iloc[:25]
        if not table.empty:
            im=ax.imshow(table,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
            ax.set_xticks(range(len(table.columns)),table.columns,rotation=45,ha='right')
            ax.set_yticks(range(len(table)),table.index,fontsize=6)
            fig.colorbar(im,ax=ax)
    save(fig,ax,'observable_signal_correlation_heatmap','Observable signal','Recovery metric')
    fig,ax=plt.subplots()
    if len(events):
        events.relative_timing.value_counts().plot.bar(ax=ax)
    save(fig,ax,'deterioration_event_alignment','Count','Relative timing')
    fig,ax=plt.subplots()
    development=pd.read_csv(root/'selector_development_comparison.csv')
    f=development[development.rho==.95].groupby('method')[['A_AUPRC_delta','GC_AUPRC_delta']].median()
    f.plot.bar(ax=ax)
    save(fig,ax,'selector_comparison','Average precision difference from C-VAL','Development rule')
    fig,ax=plt.subplots()
    for k,g in regrets[(regrets.method=='FWL-SELECTED')&(regrets.rho==.95)].groupby('metric'):
        ax.scatter(g.oracle_sweep,g.selected_sweep,label=k)
    save(fig,ax,'selected_vs_oracle_sweep','Selected sweep','Oracle sweep')
    fig,ax=plt.subplots()
    for k,g in diff[diff.rho==.95].groupby('method'):
        ax.scatter(g.test_likelihood_delta,g.GC_AUPRC_delta,label=k,s=12)
    save(fig,ax,'predictive_causal_tradeoff','GC AUPRC difference','Test likelihood difference per time')
    curve(refinement,['likelihood_mean'],'frozen_A_refinement','rho',mark=False)


def final_report(root,details,freeze,pilot,frame):
    med=frame.groupby(['rho','method'])[['A_AUPRC','GC_AUPRC','RelErr_A','state_NMSE','test_likelihood']].median()
    with (root/'scientific_report.md.pending').open('w',encoding='utf8') as f:
        f.write('# Experiment 40E\n\n')
        f.write(f"Primary decision: {details['primary_decision']}\n\n")
        f.write(f"Frozen rule: {freeze['primary_selector']}. Development used synthetic truth to calibrate rules; confirmation selected checkpoints from the observable schema.\n\n")
        f.write('Fixed-reference directions come from a posterior recurrent curvature surrogate. Posterior covariance contributes uncertainty, not directly observed excitation. Effective rank is an entropy summary.\n\n')
        f.write('S0/S2 use the original ten-sweep validation grid. S4/S5 record an online detection sweep and a prior anchor. The full retrospective trajectory continues. Stability agreement is a reproducibility measure.\n\n')
        f.write('The paired decisions take medians across starts within each network before aggregating networks.\n\n')
        f.write('Diagnostics compare saved checkpoints on their recorded grid. Validation rolling gains use exact sweep lags when both values were measured. For weak-direction sensitivity between checkpoints, the latest saved posterior basis is used.\n\n')
        f.write('Numerical activity is defined by edge norm above 1e-12, top fractions round up, and rank ties in fixed-size sets use source/target order. Deterioration alignment uses the first signal change exceeding its within-run 90th percentile within three saved transitions of an event.\n\n')
        f.write('```\n'+med.to_string()+'\n```\n\n')
        f.write(f'Preflight pilot: {pilot["pilot"]}\n\n')
        f.write(str(details)+'\n')
    (root/'scientific_report.md.pending').replace(root/'scientific_report.md')

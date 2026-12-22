"""Matched scientific comparisons and outcome reports for 41K."""
import json

import numpy as np
import pandas as pd

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41i.report import text_file
from experiments.experiment_41j import reporting as jreport
from src.stats import budgeted41k as s
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ID=['seed','rho','nuisance']
FITTED={'corruption','drop','add','coherence','budgeted','mean','row_mean','shuffle'}
FIELDS=(*s.j.FIELDS,'coverage95_active')
EXPORTS=dict(recovery='terminal_recovery',checkpoint='checkpoint_recovery',trajectory='optimization_trajectories',
             uncertainty='posterior_uncertainty',edge='edge_recovery',predictive='heldout_predictive_evaluation',
             spectral='spectral_error',runtime='runtime_convergence',geometry='information_geometry_summary',
             lag='lag_recovery',state='trial_state_diagnostics')


def specs_for(plan):
    return {x['method']:x for x in plan['archives']+plan['maps']}


def terminal_table(cases):
    rows=[]
    for plan,results in cases:
        specs=specs_for(plan)
        for method,case in results.items():
            meta=s.spec_metadata(specs[method])
            rows.append(dict(case['recovery'][0],**meta))
    return pd.DataFrame(rows)


def paired(table,by=()):
    rows=[]
    for _,group in table.groupby(ID+list(by)):
        lookup=group.set_index('method',drop=False).to_dict('index')
        for method,after in lookup.items():
            controls={'UNIFORM-600','UNIFORM-300','UNIFORM-100'}
            if after['family'] in FITTED:
                controls.add(f'MEAN-D{round(after["D"])}')
                if after['family'] in ('corruption','drop','add','coherence','strength'):
                    controls.add(f'ORACLE-{after["low"]}-600')
                if isinstance(after.get('reference'),str):
                    controls.add(after['reference'])
                controls.update(name for name,other in lookup.items() if other.get('reference')==method and
                                other['family'] in ('shuffle','row_mean'))
            for name in sorted(controls & lookup.keys() - {method}):
                before=lookup[name]
                for metric in FIELDS:
                    a,b=before.get(metric,np.nan),after.get(metric,np.nan)
                    if not (np.isfinite(a) and np.isfinite(b)):
                        continue
                    delta=b-a
                    benefit=(delta if metric in jreport.HIGH else abs(a-1)-abs(b-1) if metric in ('g_active','r_active')
                             else abs(a-.95)-abs(b-.95) if metric=='coverage95_active'
                             else abs(a)-abs(b) if metric=='signed_active_bias' else -delta)
                    rows.append(dict({k:after[k] for k in ID+list(by)},method=method,family=after['family'],
                                     control=name,metric=metric,before=a,after=b,absolute=delta,
                                     percent=100*delta/abs(a) if a else np.nan,signed_improvement=benefit,
                                     valid_pair=before['termination']==after['termination']=='CONVERGED'))
    return pd.DataFrame(rows)


def outcomes(pairs,method,comparison,noninferiority=False):
    table=pairs[(pairs.method==method)&(pairs.control==comparison)&(pairs.nuisance=='estimated')&pairs.valid_pair]
    needed=[*jreport.GATE,'GC_AUPRC']
    select=table[table.metric.isin(needed)]
    values=select.pivot(index=['seed','rho'],columns='metric',values='absolute').reindex(columns=needed).dropna()
    use=select.set_index(['seed','rho']).loc[values.index]
    changes=use.groupby('metric').percent.median()
    medians=values.median()
    tests={metric:bool(changes.get(metric,np.inf)<=limit) for metric,limit in jreport.GATE.items()}
    tests['GC_AUPRC']=bool(medians.get('GC_AUPRC',-np.inf)>=-.02)
    joint=int((values[['active_A_RMSE','true_GC_RMSE']]<0).all(axis=1).sum())
    tests['joint_active_wins']=joint>=4
    if noninferiority:
        tests.update(active_A_RMSE=bool(changes.get('active_A_RMSE',np.inf)<=2),
                     true_GC_RMSE=bool(changes.get('true_GC_RMSE',np.inf)<=2),
                     inactive_A_RMSE=bool(changes.get('inactive_A_RMSE',np.inf)<0),
                     inactive_GC_energy=bool(changes.get('inactive_GC_energy',np.inf)<0))
        tests.pop('joint_active_wins')
    return dict(method=method,control=comparison,noninferiority=noninferiority,qualified_pairs=len(values),
                joint_active_wins=joint,passes=len(values)==6 and all(tests.values()),
                **{key+'_pass':value for key,value in tests.items()},
                **{key+'_percent':changes.get(key,np.nan) for key in jreport.GATE},
                GC_AUPRC_delta=medians.get('GC_AUPRC',np.nan))


def select(table,require_controls=True):
    comparisons=paired(table)
    methods=table.query("family=='budgeted'").drop_duplicates('method').set_index('method')
    candidates,details=[],[]
    for method,row in methods.iterrows():
        primary,strict,supplement=(outcomes(comparisons,method,'UNIFORM-600'),
                                   outcomes(comparisons,method,'UNIFORM-300'),
                                   outcomes(comparisons,method,'UNIFORM-300',True))
        pairs=comparisons[(comparisons.method==method)&(comparisons.nuisance=='estimated')&comparisons.valid_pair]
        controls={}
        for kind in ('mean','shuffle','reference'):
            orig=row.get('reference')
            prefix='MEAN-D' if kind=='mean' else 'SHUFFLED-' if kind=='shuffle' else orig
            candidates_for_reference=pairs[pairs.control.str.startswith(prefix)] if isinstance(prefix,str) else pairs.iloc[:0]
            by_case=candidates_for_reference.groupby(ID+['metric']).absolute.median().unstack()
            eligible=by_case.reindex(columns=['active_A_RMSE','true_GC_RMSE','inactive_A_RMSE',
                                             'inactive_GC_energy','GC_AUPRC']).dropna()
            # A useful selectivity gain jointly improves both active errors while retaining ranking.
            controls[kind]=bool(len(eligible)==6 and eligible.active_A_RMSE.median()<0
                                and eligible.true_GC_RMSE.median()<0 and eligible.GC_AUPRC.median()>=-.02)
        details.extend((primary,strict,dict(supplement,**{f'{k}_useful':v for k,v in controls.items()})))
        if primary['passes'] and supplement['passes'] and (not require_controls or
                                                            (controls['mean'] and controls['shuffle'])):
            candidates.append(dict(method=method,score=row.score,architecture=row.architecture,
                                   low=int(row.low),b=int(round(row.b))))
    order=lambda row:(s.j.SCORES.index(row['score']),s.ARCHITECTURES.index(row['architecture']),row['b']!=20,
                      row['low']!=300,row['b'],row['method'])
    candidates.sort(key=order)
    # NaN comparisons are converted to null so freeze equality is deterministic on resume.
    normalized=[{key:(None if isinstance(value,(float,np.floating)) and not np.isfinite(value) else value)
                 for key,value in row.items()} for row in details]
    return dict(selected=candidates[:2] if require_controls else candidates,criteria=normalized)


def export_design(root,config,plans,terminal):
    groups,edges,infeasible,manifest=[],[],[],[]
    for p in plans:
        item,nuisance=p['item'],p['nuisance']
        data=s.j.h.bundle(config,item)
        for spec in p['archives']+p['maps']:
            meta=dict(item,nuisance=nuisance,**s.spec_metadata(spec))
            summary,assignment=s.relief_audit(data,spec,meta,p['scores'].get(spec.get('score')))
            manifest.append(dict(summary,execution='ARCHIVED' if spec['family'] in ('uniform','reference') else
                                 'CONVERGED_GRID' if spec['fit'] else 'FIXED_ONLY'))
            groups.append(summary)
            edges.extend(assignment)
        infeasible.extend(dict(item,nuisance=nuisance,**row) for row in p['infeasible'])
    design=pd.DataFrame(manifest+infeasible)
    relief=pd.DataFrame(groups)
    atomic_csv(design,root/'precision_budget_manifest.csv')
    atomic_csv(design.query("family in ['corruption','drop','add','strength','coherence']"),root/'support_corruption_manifest.csv')
    atomic_csv(edges,root/'precision_assignment_table.csv')
    atomic_csv(relief,root/'precision_relief_decomposition.csv')
    atomic_csv(relief.groupby(['nuisance','rho','method','family'],dropna=False).agg(
        networks=('seed','nunique'),eta_median=('eta_D','median'),kappa_median=('kappa_A','median'),
        inactive_relief_median=('D_I','median'),participation_median=('relief_effective_count','median')).reset_index(),
        root/'relief_allocation_summary.csv')
    informative=terminal.merge(relief[ID+['method','eta_D','kappa_A','D_A','D_I','relief_effective_count','relevance_AUPRC']],
                               on=ID+['method'],how='left',validate='one_to_one')
    audit=[]
    predictors=('relevance_AUPRC','eta_D','kappa_A','D','D_I','relief_effective_count')
    for seed,rows in informative.query("family=='budgeted' and termination=='CONVERGED'").groupby('seed'):
        for predictor in predictors:
            for target in ('GC_AUPRC','true_GC_RMSE','active_A_RMSE','inactive_GC_energy'):
                use=rows[[predictor,target]].dropna()
                value=(use[predictor].corr(use[target],method='spearman')
                       if len(use)>2 and min(use[predictor].nunique(),use[target].nunique())>1 else np.nan)
                audit.append(dict(seed=seed,predictor=predictor,metric=target,spearman=value,n_pairs=len(use)))
    atomic_csv(audit,root/'allocation_associations.csv')
    return informative


def interactions(table):
    rows=[]
    for _,group in table.groupby(ID+(['posterior'] if 'posterior' in table else [])):
        lookup=group.set_index('method',drop=False).to_dict('index')
        for m,r in ((4,1),(8,1),(8,2),(12,1)):
            names=('ORACLE-300-600',f'DROP-{m:02d}-R{r}',f'ADD-{m:02d}-R{r}',f'CORRUPT-{19-m:02d}-R{r}-L300')
            if any(name not in lookup for name in names):
                continue
            oracle,drop,add,swap=[lookup[name] for name in names]
            for metric in s.j.FIELDS:
                values=[row.get(metric,np.nan) for row in (oracle,drop,add,swap)]
                if np.all(np.isfinite(values)):
                    base,a,b,c=values
                    rows.append(dict({k:oracle[k] for k in ID+(['posterior'] if 'posterior' in table else [])},
                                     misses=m,replicate=r,metric=metric,drop_effect=a-base,add_effect=b-base,
                                     swap_effect=c-base,interaction=c-a-b+base,
                                     all_converged=all(lookup[name]['termination']=='CONVERGED' for name in names)))
    return rows


def write(root,digest,config,plans,cases,deferred):
    data={key:[] for key in EXPORTS}
    seen=set()
    representative={}
    for plan,outputs in cases:
        specs=specs_for(plan)
        for name,case in outputs.items():
            spec=specs[name]
            metadata=s.spec_metadata(spec)
            artifact=(plan['item']['seed'],plan['item']['rho'],plan['nuisance'],spec['precision_sha256'])
            duplicate=artifact in seen
            seen.add(artifact)
            if (plan['item']['seed']==370121 and plan['item']['rho']==.95 and plan['nuisance']=='estimated'
                    and name in ('UNIFORM-600','ORACLE-300-600','CORRUPT-11-R1-L300','MAG-BINARY-B20-L300',
                                 'MAG-TAPER-B20-L300','REPRO-PROPORTIONAL-B20-L300')):
                representative[name]=(spec,case['arrays'])
            for key in EXPORTS:
                for row in case.get(key,[]):
                    current=dict(row,**metadata)
                    if key=='runtime':
                        archived=spec['family'] in ('uniform','reference')
                        current.update(reused=archived or duplicate,
                                       newly_computed_sweeps=0 if archived or duplicate else row['iteration'],
                                       seconds=0. if archived or duplicate else row.get('seconds',np.nan))
                    data[key].append(current)
    frames={key:pd.DataFrame(value) for key,value in data.items()}
    for key,name in EXPORTS.items():
        atomic_csv(frames[key],root/f'{name}.csv')
    table=jreport.coverage_for(frames['recovery'],frames['uncertainty'])
    comparison=paired(table)
    table=export_design(root,config,plans,table)
    atomic_csv(comparison,root/'paired_recovery_comparisons.csv')
    atomic_csv(jreport.aggregate(comparison),root/'network_cluster_summary.csv')
    atomic_csv(jreport.frontier(table),root/'recovery_pareto_tradeoffs.csv')
    atomic_csv(frames['edge'].query('strength_quartile == 1'),root/'weak_active_edge_recovery.csv')
    atomic_csv(table[ID+['method','family','g_active','r_active','active_A_RMSE','signed_active_bias']],root/'active_attenuation.csv')
    for family,file in (('corruption','support_corruption_results'),('drop','missed_protection_results'),
                        ('add','false_protection_results'),('coherence','coherence_protection_sensitivity'),
                        ('mean','mean_matched_control_results'),('shuffle','shuffled_control_results'),
                        ('row_mean','row_mean_matched_control_results'),('budgeted','budget_sensitivity')):
        atomic_csv(table[table.family.eq(family)],root/f'{file}.csv')
    budgeted=table[table.family.eq('budgeted')]
    atomic_csv(budgeted,root/'allocation_architecture_comparison.csv')
    atomic_csv(budgeted[budgeted.b.round().eq(20)],root/'relevance_ranking_comparison.csv')
    diagnostics=[]
    for plan in plans:
        prefix=s.j.tag(plan['item'],plan['nuisance'])
        diagnostics.extend(s.j.i41.required(root,digest,prefix+suffix) for suffix in ('_FIXED','_MATCHED'))
    fixed=pd.DataFrame([row for result in diagnostics for row in result.get('fixed',[])])
    atomic_csv(fixed,root/'fixed_posterior_diagnostics.csv')
    known=pd.DataFrame([row for result in diagnostics for row in result.get('known',[])])
    atomic_csv(known,root/'known_state_regularization.csv')
    atomic_csv(fixed[fixed.family.eq('strength')],root/'strength_sensitivity.csv')
    atomic_csv(interactions(table)+interactions(fixed),root/'protection_interaction_results.csv')
    cond=paired(fixed,('posterior',))
    joined=cond.merge(comparison,on=ID+['method','control','metric','family'],suffixes=('_fixed','_iterative'),
                      validate='many_to_one')
    joined=joined.assign(feedback=joined.absolute_iterative-joined.absolute_fixed)
    atomic_csv(joined,root/'fixed_vs_iterative_comparison.csv')
    manifests=[pd.read_csv(path).assign(stage=path.parent.name) for path in root.rglob('run_manifest.csv')
               if path.parent!=root and root/'smoke' not in path.parents]
    atomic_csv(pd.concat(manifests,ignore_index=True) if manifests else [],root/'run_manifest.csv')
    decision(root,table,comparison,joined,deferred)
    figures(root,table,frames,joined,fixed,representative)


def decision(root,table,pairs,feedback,deferred):
    corrupt=sorted(table.loc[table.family.eq('corruption'),'method'].unique())
    criteria=[outcomes(pairs,name,'UNIFORM-600') for name in ('ORACLE-300-600','ORACLE-100-600',*corrupt)]
    lookup=table.drop_duplicates('method').set_index('method')
    for row in criteria:
        source=lookup.loc[row['method']]
        row.update(low=source.low,replicate=source.get('replicate',1),correct=source.get('overlap',19),
                   protected_precision=source.get('overlap',19)/19)
        if row['method'].startswith('ORACLE'):
            row.update(replicate=0,correct=19,protected_precision=1.)
        group=table[(table.method==row['method'])&(table.nuisance=='estimated')]
        row.update(kappa_median=group.kappa_A.median(),inactive_relief_median=group.D_I.median())
    tally=pd.DataFrame(criteria)
    atomic_csv(tally,root/'support_error_sensitivity_summary.csv')
    tol=[]
    for low,group in tally.groupby('low'):
        group=group.groupby('correct').agg(passing=('passes','sum'),replicates=('passes','size')).sort_index(ascending=False)
        all_pass=group.passing.eq(group.replicates)
        best=group.index[all_pass].min() if all_pass.any() else np.nan
        reversal=bool((~all_pass).cummax().where(all_pass,False).any())
        tol.append(dict(low=low,lowest_correct_all_realizations=best,lowest_tested_precision=best/19,
                        nonmonotonic_all_realizations=reversal,
                        passing_levels='|'.join(map(str,group.index[all_pass]))))
    atomic_csv(tol,root/'support_tolerance_summary.csv')
    practical=select(table)
    selected=practical['selected']
    diagnoses=[]
    if selected:
        diagnoses.append('BUDGETED-SELECTIVITY-SUPPORTED')
    candidates=table.query("family=='budgeted' and nuisance=='estimated'").drop_duplicates('method')
    for _,method in candidates.iterrows():
        original=method.get('reference')
        if not isinstance(original,str):
            continue
        contrast=outcomes(pairs,method.method,original,True)
        if (contrast['passes'] and contrast['inactive_GC_energy_percent']<=-10
                and contrast['inactive_A_RMSE_percent']<0):
            diagnoses.append('PRECISION-ALLOCATION-BOTTLENECK')
            break
    if not selected and any(r['passes'] for r in criteria if r['method'].startswith('ORACLE')):
        diagnoses.append('PARTIAL-PARETO-IMPROVEMENT')
    if any(t['nonmonotonic_all_realizations'] or t['lowest_correct_all_realizations']>=15 for t in tol
           if np.isfinite(t['lowest_correct_all_realizations'])) and not selected:
        diagnoses.append('RELEVANCE-QUALITY-BOTTLENECK')
    effects=table.query("nuisance=='estimated' and termination=='CONVERGED'")
    support=effects[effects.method.isin(('DROP-08-R1','ADD-08-R1','ORACLE-300-600'))]
    values=support.pivot(index=ID,columns='method',values='RelErr_A')
    if {'DROP-08-R1','ADD-08-R1','ORACLE-300-600'}<=set(values) and len(values.dropna())==6:
        drop=(values['DROP-08-R1']-values['ORACLE-300-600']).median()
        add=(values['ADD-08-R1']-values['ORACLE-300-600']).median()
        if max(drop,add)>0 and max(drop,add)>1.25*max(0,min(drop,add)):
            diagnoses.append('MISSED-PROTECTION-DOMINANT' if drop>add else 'FALSE-PROTECTION-DOMINANT')
    high=effects[effects.method.isin(('HIGH-COHERENCE-SWAP-08','LOW-COHERENCE-SWAP-08'))].pivot(
        index=ID,columns='method',values='active_A_RMSE')
    if high.shape==(6,2) and ((high.iloc[:,0]-high.iloc[:,1])/high.iloc[:,1]).median()>.05:
        diagnoses.append('COHERENCE-SENSITIVE-SELECTIVITY')
    support_feedback=feedback.query("nuisance=='estimated' and family=='corruption' and control=='ORACLE-300-600' "
                                    "and posterior=='initial' and metric=='active_A_RMSE' and valid_pair_iterative")
    if any(len(group)==6 and group.feedback.median()>.05*group.before_iterative.median()
           for _,group in support_feedback.groupby('method')):
        diagnoses.append('RECURRENT-FEEDBACK-AMPLIFIES-SUPPORT-ERRORS')
    attenuation=pairs.query("family=='budgeted' and metric=='g_active' and control=='UNIFORM-600' and valid_pair "
                            "and nuisance=='estimated'")
    if any(len(group)==6 and group.after.median()<.90 for _,group in attenuation.groupby('method')):
        diagnoses.append('POSTERIOR-ATTENUATION-PERSISTS')
    if not diagnoses or (table.termination!='CONVERGED').any() or (selected and not (root/'confirmation_results.csv').is_file()):
        diagnoses.append('INSUFFICIENT-EVIDENCE')
    independent=[]
    if (root/'confirmation_results.csv').is_file():
        confirm=paired(pd.read_csv(root/'confirmation_results.csv'))
        independent=[outcomes(confirm,entry['method'],baseline,baseline=='UNIFORM-300')
                     for entry in selected for baseline in ('UNIFORM-600','UNIFORM-300')]
    atomic_json(dict(**practical,diagnoses=diagnoses,support_tolerance=tol,independent=independent,
                     confirmation_deferred=deferred),root/'decision_details.json')
    atomic_csv([dict(diagnosis=label) for label in diagnoses],root/'decision_summary.csv')
    lines=['# Experiment 41K scientific report','',', '.join(diagnoses)+'.','',
           '## Structural information and support errors','',
           'The table reports the lowest tested overlap passing for every registered realization. '
           'Reversals refer to the tested levels.','',
           '| Weak precision | Lowest passing overlap | Lowest tested protection precision | Reversal |','|---:|---:|---:|---|']
    for row in tol:
        lines.append(f'| {row["low"]} | {row["lowest_correct_all_realizations"]} | '
                     f'{row["lowest_tested_precision"]:.3g} | {row["nonmonotonic_all_realizations"]} |')
    lines+=['','DROP and ADD effects and their SWAP interaction are recorded separately for fixed-posterior and converged models. '
            'The strength and coherence tables expose errors with equal counts and different locations.','',
            '## Practical budget allocation, recovery and attenuation','',
            '| Method | Baseline | Gate | Eligible | Active A % | Active GC % | Inactive A % | Inactive GC % |',
            '|---|---|---|---:|---:|---:|---:|---:|']
    for row in practical['criteria']:
        vals=[row[key+'_percent'] for key in jreport.GATE]
        lines.append('| '+f'{row["method"]} | {row["control"]} | '
                     f'{("noninferiority " if row["noninferiority"] else "historical ")+str(row["passes"])} | '
                     f'{row["qualified_pairs"]} | '+' | '.join('—' if x is None else f'{x:+.2f}' for x in vals)+' |')
    lines+=['','Each allocation is paired with a mean-matched control where registered. Shuffles preserve each target histogram. '
            'The allocation tables separate relief efficiency, total active protection, rank quality, and participation.','',
            '## Full VB feedback and native uncertainty','',
            'Fixed-posterior differences and converged differences are shown side by side. Their difference is descriptive evidence about recurrent feedback. '
            'Native posterior coverage conditions on the frozen precision map. The optimizer uses within-fit convergence and the full 1,500-sweep budget.','',
            '## Independent confirmation','']
    if selected:
        for row in independent:
            lines.append(f'{row["method"]} vs {row["control"]} had {row["qualified_pairs"]} qualified pairs. Gate passed {row["passes"]}.')
        if not independent:
            lines.append('Independent confirmation is pending. The historical-cohort findings are provisional.')
    else:
        lines.append('The joint recovery and matched-control requirements kept the confirmation gate closed.')
    text_file(root/'scientific_report.md',lines)
    text_file(root/'methodology.md',[
        '# Experiment 41K methodology','',
        '41J data, initial A, B/Q conditioning, state updates, and Full VB stopping rules are inherited. '
        'Precision relief is allocated among 380 directed groups with fixed self precision one and no excluded groups.',
        'Average 41J rank-score ties are broken by target/source order for the frozen practical budget. '
        'The capped normalization leaves zero-weight groups at zero and treats insufficient positive capacity as infeasible.',
        'The three corruption draws are nested within each network. Replacement edges preserve target rows when feasible. '
        'The same missing and false groups form paired DROP, ADD and SWAP controls.',
        'Primary and secondary fixed-only maps, controls and infeasible maps appear in the task manifest. '
        'Mean-matched controls share one fit per data set and total relief. Full latent fits use 999 transitions and the matched window uses 995.',
        'All decisions use converged matched estimated-nuisance results. The historical gate and supplementary noninferiority rule '
        'are recorded separately. A matched-control gain requires median improvement in both active errors, GC-AUPRC loss at most 0.02, and six paired cases.',
        'Preference among qualified options follows MAG, PATH, REPRO, then binary, taper, proportional, then the central budget and the primary precision range. '
        'Optional one-per-target allocation is deferred. The weak/strong targeted diagnostic is fixed-posterior only.',
        'A dominant support-error label requires at least a 25% larger adverse relative-A effect at eight errors. '
        'The coherence and recurrent-feedback diagnoses use 5% active-error differences. Attenuation flags median gain below 0.90.',
        'Each map has one atomic rolling restart file containing its trajectory to that sweep. Completed fit artifacts and historical archives remain available.'])


def figures(root,table,frames,feedback,fixed,representative):
    stable=table.query("termination=='CONVERGED' and nuisance=='estimated'")
    for kind in ('corruption','drop','add','coherence','budgeted','mean','shuffle'):
        rows=stable[stable.family==kind]
        if not rows.empty:
            axis='overlap' if kind=='corruption' else 'b' if kind=='budgeted' else None
            label='low' if kind=='corruption' else ['score','architecture'] if kind=='budgeted' else 'method'
            plot(root,kind,rows,label,['active_A_RMSE','inactive_A_RMSE','true_GC_RMSE','GC_AUPRC'],axis)
    plot(root,'allocation_efficiency',stable.query("family=='budgeted'"),'architecture',
         ['eta_D','kappa_A','relief_effective_count','inactive_GC_energy'],'b')
    plot(root,'optimization',frames['checkpoint'].query("nuisance=='estimated'"),'family',
         ['active_A_RMSE','inactive_A_RMSE','g_active','GC_AUPRC','ELBO','state_NRMSE'],'iteration')
    plot(root,'feedback',feedback.query("nuisance=='estimated' and metric=='active_A_RMSE' and control=='UNIFORM-600'"),
         'family',['absolute_fixed','absolute_iterative','feedback'])
    plot(root,'strength_sensitivity',fixed.query("family=='strength'"),'method',['active_A_RMSE','true_GC_RMSE'])
    plot(root,'coverage',frames['uncertainty'].query("nominal==.95 and nuisance=='estimated'"),['family','group'],
         ['coverage','mean_SD','standardized_bias'])
    plot(root,'cost',frames['runtime'],'family',['newly_computed_sweeps','seconds','average_sweep_seconds'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for family,rows in stable.groupby('family'):
        axes[0].scatter(rows.inactive_A_RMSE,rows.active_A_RMSE,label=family,s=12,alpha=.6)
        axes[1].scatter(rows.heldout_loglik_per_T,rows.GC_AUPRC,s=12,alpha=.6)
    axes[0].set(xlabel='Inactive A RMSE',ylabel='Active A RMSE')
    axes[1].set(xlabel='Held-out log likelihood per time step',ylabel='GC-AUPRC')
    if len(stable):
        axes[0].legend(fontsize=7)
    (root/'figures').mkdir(exist_ok=True)
    fig.savefig(root/'figures'/'pareto_and_prediction.png',dpi=160,facecolor='white')
    plt.close(fig)
    edge=frames['edge']
    strength=edge.query("nuisance=='estimated' and strength_quartile > 0")
    plot(root,'weak_and_strong_edges',strength,'family',['error_RMSE','GC_RMSE','coefficient_coverage95'],'strength_quartile')
    if not representative:
        return
    sample=next(iter(representative.values()))[1]
    max_a=max(np.max(np.linalg.norm(s.j.vb.unpack(a['a'],5),axis=0)) for _,a in representative.values())
    max_gc=max(np.max(np.trapezoid(a['GC'],axis=0)) for _,a in representative.values() if a['GC'] is not None)
    fig,axes=plt.subplots(len(representative),4,figsize=(12,2.65*len(representative)),squeeze=False,layout='constrained')
    for row,(name,(spec,arrays)) in zip(axes,representative.items()):
        matrices=(('True adjacency',sample['mask'],1),('Group precision',spec['map'],600),
                  ('A lag norm',np.linalg.norm(s.j.vb.unpack(arrays['a'],5),axis=0),max_a),
                  ('Integrated GC',np.trapezoid(arrays['GC'],axis=0) if arrays['GC'] is not None else None,max_gc))
        for ax,(label,image,limit) in zip(row,matrices):
            if image is not None:
                im=ax.imshow(image,vmin=0,vmax=limit,cmap='viridis')
                fig.colorbar(im,ax=ax,shrink=.66)
            ax.set(title=f'{name}\n{label}',xlabel='Source',ylabel='Target')
    fig.savefig(root/'figures'/'representative_precision_and_networks.png',dpi=160,facecolor='white')
    plt.close(fig)

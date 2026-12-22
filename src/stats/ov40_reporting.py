"""Post-freeze evaluation, paired comparisons, and scientific outputs."""
import re
import numpy as np
from src.stats.ov40_support import atomic_csv,atomic_json,unit

METHODS=('A-FINAL','A-VAL','C-FINAL','C-VAL')
METRICS=('A_AUPRC','GC_AUPRC','RelErr_A','state_NMSE','likelihood_mean','test_likelihood','test_whiteness')

def correlation(a,b):
    return float(np.corrcoef(a,b)[0,1]) if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0 else None

def assess(readouts,development,conflicts,cfg,status):
    comparisons=[];gates=[]
    for rho in ('ALL',0.,.95):
        rows=[r for r in readouts if rho=='ALL' or r['rho']==rho]
        medians={}
        for method in METHODS:
            group=[r for r in rows if r['method']==method]
            summary=dict(rho=rho,method=method,n=len(group))
            for metric in METRICS:
                summary[metric]=float(np.median([r[metric] for r in group])) if group else None
            comparisons.append(summary);medians[method]=summary
        expected=18 if rho=='ALL' else 9
        if any(r['n']!=expected for r in medians.values()):
            continue
        a,av,c,cv=[medians[m] for m in METHODS]
        def gains(left,right):
            return dict(A_AP=right['A_AUPRC']-left['A_AUPRC'],GC_AP=right['GC_AUPRC']-left['GC_AUPRC'],
                        A_relative=(left['RelErr_A']-right['RelErr_A'])/left['RelErr_A'],
                        NMSE_relative=(right['state_NMSE']-left['state_NMSE'])/left['state_NMSE'])
        a_stop,c_stop,structure=gains(a,av),gains(c,cv),gains(av,cv)
        material=lambda g:g['A_AP']>=cfg['material_AP'] and g['GC_AP']>=cfg['material_AP']
        c_pairs={(r['seed'],r['rho'],r['start']):r for r in rows if r['method']=='C-FINAL'}
        margins=[r['test_likelihood']-c_pairs[r['seed'],r['rho'],r['start']]['test_likelihood']+
                 c_pairs[r['seed'],r['rho'],r['start']]['likelihood_se'] for r in rows if r['method']=='C-VAL']
        generalizes=bool(np.median(margins)>=0)
        success=(cv['A_AUPRC']>max(a['A_AUPRC'],av['A_AUPRC']) and cv['GC_AUPRC']>max(a['GC_AUPRC'],av['GC_AUPRC'])
                 and cv['RelErr_A']<min(a['RelErr_A'],av['RelErr_A'])
                 and cv['state_NMSE']<=(1+cfg['state_tolerance'])*min(a['state_NMSE'],av['state_NMSE']) and generalizes)
        gates.append(dict(rho=rho,success=success,heldout_generalization=generalizes,median_test_margin=float(np.median(margins)),
            A_stopping=a_stop,C_stopping=c_stop,structure=structure,structural_material=material(structure),
            stopping_only=material(a_stop) and material(c_stop) and max(abs(structure[k]) for k in ('A_AP','GC_AP'))<cfg['material_AP']
               and abs(structure['A_relative'])<cfg['material_A']))
    label='UNASSESSED'
    dev_success=False
    frozen_groups={}
    for r in development:
        frozen_groups.setdefault((r['seed'],r['rho']),{})[r['penalty']]=r
    chosen=cfg.get('selected_penalty')
    if len(frozen_groups)==6 and chosen is not None and chosen!=.003:
        pairs=[(g[.003],g[chosen]) for g in frozen_groups.values()]
        dev_success=bool(np.median([b['likelihood_mean']-a['likelihood_mean'] for a,b in pairs])>0
            and np.median([b['A_AUPRC']-a['A_AUPRC'] for a,b in pairs])>=0
            and np.median([b['GC_AUPRC']-a['GC_AUPRC'] for a,b in pairs])>=0)
    if status=='COMPLETED' and len(gates)==3:
        primary=gates[0]
        relevant=[r for r in conflicts if r['scope']=='CONF' and r['arm']=='C']
        systematic=sum(r['late_poor_recovery'] for r in relevant)>len(relevant)/2
        if all(g['success'] for g in gates):label='OBSERVATION_VALIDATED_ESTIMATOR_SUCCESS'
        elif primary['structural_material']:label='STRUCTURAL_REGULARIZATION_ADDS_VALUE'
        elif primary['stopping_only']:label='VALIDATION_STOPPING_ONLY'
        elif systematic:label='VALIDATION_DOES_NOT_TRACK_CAUSAL_RECOVERY'
        elif dev_success:label='DEVELOPMENT_ONLY_SUCCESS'
        else:label='INCONCLUSIVE'
    return comparisons,dict(execution_status=status,primary_diagnosis=label,selected_lambda=chosen,
        confirmation_gates=gates,development_prediction_and_recovery_improved=dev_success)

def save(root,cfg,digest,status,error=None):
    freeze=unit(root,digest,'LAMBDA_FREEZE')
    cfg=dict(cfg,selected_penalty=freeze['penalty'] if freeze else None)
    def artifacts(pattern,exact=None):
        return [unit(root,digest,p.stem) for p in sorted((root/'artifacts').glob(pattern))
                if exact is None or re.fullmatch(exact,p.stem)]
    fit_pattern=r'(?:DEV|CONF)_\d+_r\d+_[AC]_s\d+_l\d+'
    fitted=artifacts('[DC]*.pkl',fit_pattern)
    validation=[]
    for result in fitted:
        key=result['item']
        from src.stats.ov40_support import name
        run=name(key)
        for row in result['summaries']:
            cp=unit(root,digest,f"{run}_S{row['sweep']:04d}")
            for trial,metrics in enumerate(cp['validation']):
                validation.append(dict(key,run=run,trial=trial,**row,**metrics,selected=row==result['selected'],
                    final=row['sweep']==result['final'],train_loglik=cp['train_loglik']))
    evaluated=[r for r in artifacts('EVAL_*.pkl') if 'readouts' in r]
    trajectory=[];tests=[];readouts=[];development=[];regrets=[];conflicts=[];by_method={}
    for value in evaluated:
        points=value['points']; item=value['item']; tests.extend(value['test'])
        trajectory.extend(points)
        selected=value['readouts']['VAL']['row']
        if item['scope']=='DEV':
            development.append(selected)
        else:
            for kind,readout in value['readouts'].items():
                method=item['arm']+'-'+kind
                readouts.append(dict(readout['row'],method=method))
                by_method[item['seed'],item['rho'],method,item['start']]=readout
        row=dict(item,run=value['run'],selected_sweep=selected['sweep'])
        for metric,best in [('A_AUPRC',max),('GC_AUPRC',max),('RelErr_A',min)]:
            oracle=best(points,key=lambda p:p[metric])
            row.update({metric+'_oracle_sweep':oracle['sweep'],metric+'_oracle':oracle[metric],
                        metric+'_regret':abs(oracle[metric]-selected[metric])})
        regrets.append(row)
        c=dict(item,run=value['run'])
        for key in ('observed_loglik','likelihood_mean','test_likelihood'):
            sample=[p for p in points if key in p]
            if not sample:
                continue
            ll=[p[key] for p in sample]
            for metric,direction in [('RelErr_A',1),('GC_AUPRC',-1)]:
                recovery=[p[metric] for p in sample]
                c[key+'_'+metric+'_correlation']=correlation(ll,recovery)
                c[key+'_'+metric+'_conflict']=any(b>a and direction*(d-e)>0 for a,b,e,d in zip(ll,ll[1:],recovery,recovery[1:]))
        c['LIKELIHOOD_RECOVERY_CONFLICT']=any(v for k,v in c.items() if k.endswith('_conflict'))
        c['late_poor_recovery']=bool(selected['sweep']>=points[-1]['sweep']/2 and
            row['A_AUPRC_regret']>=cfg['material_AP'] and row['GC_AUPRC_regret']>=cfg['material_AP'])
        conflicts.append(c)
    sensitivity=[]
    for seed,rho,method,start in by_method:
        for other in range(start+1,3):
            peer=by_method.get((seed,rho,method,other))
            if peer is None:continue
            current=by_method[seed,rho,method,start];a,b=current['param']['A'],peer['param']['A']
            s,t=current['top_K_support'],peer['top_K_support']
            sensitivity.append(dict(seed=seed,rho=rho,method=method,start_a=start,start_b=other,
                D_A=float(np.linalg.norm(a-b)/(1+np.linalg.norm(a))),
                support_Jaccard=float(1-(s&t).sum()/max(1,(s|t).sum())),
                GC_distance=float(np.linalg.norm(current['spectra']-peer['spectra'])/(1+np.linalg.norm(current['spectra'])))))
    comparisons,decision=assess(readouts,development,conflicts,cfg,status)
    decision.update(reason=error,completed_fits=len(fitted),evaluated_fits=len(evaluated),
        validation_test_likelihood_correlation=correlation([r['likelihood_mean'] for r in readouts],[r['test_likelihood'] for r in readouts]),
        conflict_count=sum(r['LIKELIHOOD_RECOVERY_CONFLICT'] for r in conflicts))
    manifest=[t['manifest'] for group in artifacts('TRIAL_*.pkl') for t in group]
    tables=dict(dataset_manifest=manifest,development_validation_scores=[r for r in validation if r['scope']=='DEV'],
        lambda_selection=freeze['scores'] if freeze else [],checkpoint_validation_metrics=validation,checkpoint_test_metrics=tests,
        checkpoint_oracle_metrics=trajectory,confirmation_run_metrics=readouts,method_comparison=comparisons,
        validation_oracle_regret=regrets,likelihood_recovery_conflict=conflicts,initialization_sensitivity=sensitivity,
        decision_summary=[decision],runtime_summary=[dict(v['item'],**v['runtime']) for v in fitted])
    for label,rows in tables.items():
        atomic_csv(rows,root/(label+'.csv'))
    atomic_json(decision,root/'decision_details.json')
    lines=['# Experiment 40C',f"Status is {status}. Primary diagnosis is {decision['primary_diagnosis']}.",
           f"Frozen lambda is {cfg['selected_penalty']}. Development test trials are excluded.",
           'Only independent observable likelihood and innovation whiteness enter selection. Recovery metrics and oracle sweeps are computed after the confirmation freeze.',
           'For missed-edge rank the reference is A-FINAL on the same confirmation start, or the lambda 0.003 C endpoint in development. K is the true number of off-diagonal edges and is used only in evaluation.',
           f"Validation and test likelihood correlation across confirmation readouts is {decision['validation_test_likelihood_correlation']}. The trajectory audit flagged {decision['conflict_count']} runs with at least one likelihood increase paired with worsening recovery.",
           'Stage comparisons and generalization gates are listed below. Validation-oracle gaps and selected sweeps are recorded per start in validation_oracle_regret.csv.',
           *[str(g) for g in decision['confirmation_gates']]]
    if decision['primary_diagnosis']=='VALIDATION_DOES_NOT_TRACK_CAUSAL_RECOVERY':
        lines.append('Next direction is stronger structural or Bayesian priors, anatomical or support constraints, and constrained identification.')
    (root/'scientific_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    figures(root,validation,trajectory,regrets,comparisons,readouts)
    return decision

def figures(root,validation,trajectory,regrets,comparisons,readouts):
    from src.utils.ov40_environment import configure
    configure()
    import matplotlib.pyplot as plt
    unique=[r for r in validation if r['trial']==0]
    for filename,metric,rows in [('validation_likelihood_vs_sweep','likelihood_mean',unique),
        ('validation_whiteness_vs_sweep','whiteness_mean',unique),('A_AUPRC_vs_sweep','A_AUPRC',trajectory),
        ('GC_AUPRC_vs_sweep','GC_AUPRC',trajectory)]:
        fig,ax=plt.subplots()
        for run in sorted({r['run'] for r in rows}):
            values=sorted([r for r in rows if r['run']==run],key=lambda r:r['sweep'])
            ax.plot([r['sweep'] for r in values],[r[metric] for r in values],alpha=.32,color='tab:blue' if values[0]['arm']=='A' else 'tab:orange')
        ax.set(xlabel='Sweep',ylabel=metric);fig.tight_layout()
        fig.savefig(root/'plots'/(filename+'.png'),dpi=140);plt.close(fig)
    for file,rows,x,y in [('validation_vs_oracle_checkpoint',regrets,'selected_sweep','GC_AUPRC_oracle_sweep'),
                           ('test_likelihood_vs_GC_AUPRC',readouts,'test_likelihood','GC_AUPRC')]:
        fig,ax=plt.subplots()
        if rows:ax.scatter([r[x] for r in rows],[r[y] for r in rows],s=11)
        ax.set(xlabel=x,ylabel=y);fig.tight_layout();fig.savefig(root/'plots'/(file+'.png'),dpi=140);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,metric in zip(axes,('A_AUPRC','GC_AUPRC','RelErr_A')):
        rows=[r for r in comparisons if r['rho']=='ALL' and r['n']]
        if rows:ax.bar([r['method'] for r in rows],[r[metric] for r in rows])
        ax.set_title(metric)
    fig.tight_layout();fig.savefig(root/'plots/confirmation_method_comparison.png',dpi=140);plt.close(fig)

def console(root,result):
    print('40C '+result['execution_status'])
    if result['execution_status']=='READY_TO_RUN':
        print(r'.\.venv-gpu\Scripts\python.exe -u -m experiments.experiment_40c_observation_validated_structured_recurrent --workers 1')

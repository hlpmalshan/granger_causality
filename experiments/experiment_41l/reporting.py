"""Matched support-rescue decisions and stage-aware reporting."""
import json

import numpy as np
import pandas as pd

from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41i.report import text_file
from experiments.experiment_41k import reporting as kr
from src.utils.qshrink38_io import atomic_csv, atomic_json

ID=['seed','rho','nuisance']
EXPORTS=dict(scores='relevance_scores',rank='relevance_ranking_summary',curve='relevance_precision_recall',
             budget='relevance_budget_sensitivity',overlap='cross_evidence_overlap',rescue_curve='false_negative_rescue_curves',
             union='oracle_union_analysis',strength='edge_strength_rescue_analysis',geometry='relevance_geometry_diagnostics',
             rescue='support_replacement_results',pool='candidate_pool_oracle_results',relief='precision_relief_decomposition',
             assignment='precision_assignment_table',dantzig='dantzig_diagnostics',dantzig_groups='dantzig_group_paths',
             gomp='gomp_selection_trajectory',validation='conditional_residual_validation')


def support_gate(rescue):
    eligible=rescue.query("b==20 and nuisance=='estimated' and posterior=='P-INIT' and status=='PASS'")
    gates=[]
    fingerprints={}
    for (recipe,arch),group in eligible.groupby(['recipe','architecture']):
        practice=group[group.control=='practical'].set_index(ID)
        if practice.empty:
            continue
        fingerprints[recipe,arch]=tuple(practice.sort_index().precision_sha256)
        mag=group[group.control=='mag_tail'].set_index(ID).gain
        random=group[group.control=='random'].groupby(ID).gain.mean()
        outcomes=practice.join(mag.rename('mag'),validate='one_to_one').join(random.rename('random'),validate='one_to_one')
        gain=outcomes.gain
        over_mag=(gain-outcomes.mag).median()
        over_random=(gain-outcomes.random).median()
        kappa=outcomes.kappa_gain.median()
        gates.append(dict(recipe=recipe,architecture=arch,evidence=practice.evidence.iloc[0],
                          replacement_count=int(practice.r.iloc[0]),removal=practice.removal.iloc[0],
                          n=len(gain),median_gain=gain.median(),positive=int((gain>0).sum()),minimum=gain.min(),
                          over_mag=over_mag,over_random=over_random,median_kappa_gain=kappa,
                          median_gain_pass=bool(gain.median()>=2),coverage_pass=len(gain)==6,
                          positive_pass=bool((gain>0).sum()>=4),no_large_loss_pass=bool(gain.min()>=-1),
                          controls_pass=bool(over_mag>0 and over_random>0),
                          budget_pass=bool(np.allclose(outcomes.D,6000,atol=1e-7,rtol=0)),
                          taper_pass=arch=='BINARY' or bool(kappa>=.10 and (outcomes.kappa_gain>0).sum()>=4
                                                            and outcomes.retained_active_relief_change.median()>=0)))
    for row in gates:
        row['passes']=all(value for key,value in row.items() if key.endswith('_pass'))
    winners=[row for row in gates if row['passes']]
    winners.sort(key=lambda row:(-row['median_gain'],-row['median_kappa_gain'],-row['positive'],
                                 row['minimum']*-1,row['replacement_count'],row['removal']!='TAIL',
                                 row['architecture']!='BINARY',row['recipe']))
    selected=[]
    used=set()
    for row in winners:
        fingerprint=fingerprints[row['recipe'],row['architecture']]
        if fingerprint not in used and all(row['recipe']!=chosen['recipe'] for chosen in selected):
            selected.append({k:row[k] for k in ('recipe','architecture','evidence','removal','replacement_count')})
            used.add(fingerprint)
        if len(selected)==2:
            break
    return gates,selected


def write_structure(root, audits):
    frames={key:pd.DataFrame([row for a in audits for row in a[key]]) for key in EXPORTS}
    for key,name in EXPORTS.items():
        atomic_csv(frames[key],root/f'{name}.csv')
    rescue=frames['rescue']
    gates,chosen=support_gate(rescue)
    atomic_csv(gates,root/'structural_gate_results.csv')
    atomic_json(chosen,root/'structural_selection.json')
    valid=rescue.query("status=='PASS'")
    atomic_csv(valid.groupby(['nuisance','rho','posterior','recipe','architecture','b','control']).agg(
        networks=('seed','nunique'),median_gain=('gain','median'),minimum_gain=('gain','min'),
        maximum_gain=('gain','max'),median_kappa=('kappa_gain','median'),
        added_active=('TP_ADD','median'),lost_active=('TP_LOST','median')).reset_index(),
        root/'support_rescue_summary.csv')
    columns=ID+['posterior','recipe','architecture','b']
    controls=valid.groupby(columns+['control']).gain.mean().unstack().reset_index()
    atomic_csv(controls,root/'rescue_control_comparisons.csv')
    allocation=valid.query("control == 'practical'")[columns+['evidence','D','precision_sha256','drop_indices','add_indices']]
    atomic_csv(allocation,root/'rescue_candidate_manifest.csv')
    atomic_csv(allocation,root/'precision_budget_manifest.csv')
    curves=frames['rescue_curve']
    atomic_csv(curves.groupby(['nuisance','rho','posterior','evidence','b','k']).agg(
        networks=('seed','nunique'),rescued_median=('rescued','median'),
        precision_median=('rescue_precision','median'),recall_median=('rescue_recall','median')).reset_index(),
        root/'complementary_evidence_summary.csv')
    ranks=frames['rank']
    matured=ranks.pivot(index=ID+['evidence'],columns='posterior',values=['AUPRC','AUROC','eligible'])
    matured.columns=['_'.join(c) for c in matured.columns]
    comparison=matured.reset_index()
    if {'AUPRC_P-U600','AUPRC_P-INIT'}<=set(comparison):
        comparison['AUPRC_delta']=comparison['AUPRC_P-U600']-comparison['AUPRC_P-INIT']
    stability=[]
    ranked=frames['scores'].dropna(subset=['rank'])
    for key,group in ranked.groupby(ID+['evidence']):
        early=set(map(tuple,group.query("posterior=='P-INIT' and rank<=20")[['target','source']].to_numpy()))
        late=set(map(tuple,group.query("posterior=='P-U600' and rank<=20")[['target','source']].to_numpy()))
        if len(early)==len(late)==20:
            stability.append(dict(zip(ID+['evidence'],key),top20_overlap=len(early&late),
                                  top20_jaccard=len(early&late)/len(early|late)))
    if stability:
        comparison=comparison.merge(pd.DataFrame(stability),on=ID+['evidence'],how='left',validate='one_to_one')
    atomic_csv(comparison,root/'posterior_maturation_comparisons.csv')
    return chosen


def choose_downstream(table, candidates, *, require_controls):
    if table.empty:
        return [],[]
    comparisons=kr.paired(table)
    selected,results=[],[]
    for candidate in candidates:
        name=candidate['name']
        primary=kr.outcomes(comparisons,name,'UNIFORM-600')
        strict300=kr.outcomes(comparisons,name,'UNIFORM-300')
        supple=kr.outcomes(comparisons,name,'UNIFORM-300',True)
        mag=kr.outcomes(comparisons,name,candidate['reference'])
        measures=['active_A_RMSE','true_GC_RMSE']
        useful=(mag['qualified_pairs']==6 and all(mag[x+'_percent']<=-2 for x in measures)
                and mag['inactive_GC_energy_percent']<=10 and mag['GC_AUPRC_delta']>=-.02)
        controls={}
        for control in (f'SHUFFLED-{name}-1',f'ROW-MEAN-{name}','MEAN-D6000'):
            r=kr.outcomes(comparisons,name,control)
            controls[control]=(r['qualified_pairs']==6 and all(r[x+'_percent']<0 for x in measures)
                               and r['inactive_GC_energy_percent']<=10 and r['GC_AUPRC_delta']>=-.02)
            results.append(dict(r,comparison='selectivity control',useful=controls[control]))
        results.extend((dict(primary,comparison='historical U600'),dict(strict300,comparison='historical U300'),
                        dict(supple,comparison='supplementary U300'),dict(mag,comparison='matched MAG',useful=useful)))
        if primary['passes'] and supple['passes'] and useful and (not require_controls or all(controls.values())):
            selected.append(candidate)
    return selected,results


def export_downstream(root,cases,fixed,candidates,edge_fixed):
    tables={key:[] for key in ('recovery','checkpoint','trajectory','uncertainty','predictive','spectral','runtime','edge')}
    trace=[]
    for meta,case,spec in cases:
        for key in tables:
            tables[key].extend(dict(row,**meta,method=spec['method'],family=spec['family'],
                                    D=spec['D'],reference=spec['reference']) for row in case.get(key,[]))
        trace.extend(dict(row,**meta,method=spec['method']) for row in case.get('edge_trace',[]))
    frames={key:pd.DataFrame(rows) for key,rows in tables.items()}
    terminal=frames['recovery']
    pairs=kr.paired(terminal)
    fixed_table=pd.DataFrame(fixed)
    fixed_pairs=kr.paired(fixed_table,('posterior',))
    matches=fixed_pairs.merge(pairs,on=ID+['method','family','control','metric'],
                              suffixes=('_fixed','_iterative'),validate='many_to_one')
    matches['feedback']=matches.absolute_iterative-matches.absolute_fixed
    selected,gates=choose_downstream(terminal,candidates,require_controls=True)
    explicit={'terminal_recovery':terminal,'fixed_posterior_recovery':fixed_table,'checkpoint_recovery':frames['checkpoint'],
              'optimization_trajectories':frames['trajectory'],'paired_recovery_comparisons':pairs,
              'matched_control_results':terminal[terminal.family.isin(('shuffle','row_mean','mean'))],
              'fixed_vs_iterative_comparison':matches,'downstream_gate_results':pd.DataFrame(gates),
              'active_attenuation':terminal[ID+['method','g_active','r_active','active_A_RMSE']],
              'posterior_uncertainty':frames['uncertainty'],'heldout_predictive_evaluation':frames['predictive'],
              'spectral_error':frames['spectral'],'runtime_convergence':frames['runtime'],
              'fixed_rescue_edge_recovery':pd.DataFrame(edge_fixed),'terminal_edge_recovery':frames['edge']}
    for role in ('rescued','removed'):
        explicit[role+'_edge_trajectories']=pd.DataFrame([row for row in trace if row['role']==role])
    for name,frame in explicit.items():
        atomic_csv(frame,root/f'{name}.csv')
    atomic_json(selected,root/'confirmation_selection.json')
    return selected


def finish(root):
    gates=pd.read_csv(root/'structural_gate_results.csv')
    chosen=json.loads((root/'structural_selection.json').read_text())
    union=pd.read_csv(root/'oracle_union_analysis.csv').query(
        "posterior=='P-INIT' and nuisance=='estimated' and b==20 and evidence=='ALL' and k==40")
    curves=pd.read_csv(root/'false_negative_rescue_curves.csv').query(
        "posterior=='P-INIT' and nuisance=='estimated' and b==20 and k==6")
    truth_rescue=curves.groupby('evidence').rescued.median().sort_values(ascending=False)
    baseline=float(truth_rescue.get('MAG',0))
    complement=[name for name,value in truth_rescue.items()
                if name!='MAG' and not name.startswith('RANDOM-') and value>baseline]
    threshold=int((union.attainable>=15).sum())
    best=gates.sort_values(['median_gain','positive'],ascending=False).iloc[0] if len(gates) else None
    diagnoses=[]
    if complement:
        diagnoses.append('COMPLEMENTARY-EVIDENCE-SUPPORTED')
    if threshold==0:
        diagnoses.append('CANDIDATE-POOL-LIMITED')
    if not chosen and threshold>=4:
        diagnoses.append('SUPPORT-REPLACEMENT-BOTTLENECK')
    if not complement and len(union) and union.false_negatives.median()<=1:
        diagnoses.append('COMMON-FALSE-NEGATIVE-BOTTLENECK')
    if chosen:
        diagnoses.append('FALSE-NEGATIVE-RESCUE-SUPPORTED')
    else:
        if best is not None and best.median_gain>0:
            diagnoses.append('PARTIAL-PARETO-IMPROVEMENT')
    confirmed=[]
    recovery_gate=root/'downstream_gate_results.csv'
    if recovery_gate.exists():
        downstream=pd.read_csv(recovery_gate)
        if downstream.query("comparison=='historical U600'").passes.any():
            diagnoses.append('RECOVERY-GATE-PASSED')
        if (root/'confirmation_selection.json').exists():
            confirmed=json.loads((root/'confirmation_selection.json').read_text())
        if confirmed:
            diagnoses.append('SPARSITY-BUDGETED-RESCUE-SUPPORTED')
        elif not downstream.query("comparison=='matched MAG'").useful.fillna(False).any():
            diagnoses.append('STRUCTURAL-IMPROVEMENT-WITHOUT-COEFFICIENT-IMPROVEMENT')
        feedback=pd.read_csv(root/'fixed_vs_iterative_comparison.csv')
        f=feedback.query("posterior=='P-INIT' and metric=='active_A_RMSE' and valid_pair_iterative and family=='budgeted'")
        if len(f):
            effect=f.feedback.median()
            base=f.before_iterative.median()
            if abs(effect)>.05*base:
                diagnoses.append('RECURRENT-FEEDBACK-AMPLIFIES-RESCUE' if effect<0 else 'RECURRENT-FEEDBACK-ERODES-RESCUE')
        gain=pd.read_csv(root/'active_attenuation.csv')
        if gain.query("nuisance=='estimated' and method.str.startswith('RESCUE-')",engine='python').g_active.median()<.9:
            diagnoses.append('POSTERIOR-ATTENUATION-PERSISTS')
    strength=pd.read_csv(root/'edge_strength_rescue_analysis.csv').query(
        "b==20 and k==6 and posterior=='P-INIT' and nuisance=='estimated' and evidence in @complement")
    denominators=strength.groupby('quartile').eligible.sum()
    by_quartile=strength.groupby('quartile').rescued.sum()/denominators.replace(0,np.nan)
    if len(by_quartile) and by_quartile.get(1,np.nan)<.5*by_quartile.get(4,np.nan):
        diagnoses.append('WEAK-EDGE-IDENTIFICATION-BOTTLENECK')
    if not diagnoses or not len(union):
        diagnoses.append('INSUFFICIENT-EVIDENCE')
    atomic_csv([dict(diagnosis=x) for x in diagnoses],root/'decision_summary.csv')
    atomic_json(dict(diagnoses=diagnoses,qualifying_structural=chosen,confirmation=confirmed,union_at_least_15=threshold,
                     channels_exceeding_MAG_tail=complement),root/'decision_details.json')
    lines=['# Experiment 41L scientific report','',', '.join(diagnoses)+'.','',
           '## Complementary relevance','',
           'The following values are medians of genuine MAG false negatives among the first six outside-MAG candidates.',
           '', '| Evidence | Genuine additions available |','|---|---:|']
    for name,value in truth_rescue.items():
        if not name.startswith('RANDOM-'):
            lines.append(f'| {name} | {value:.2f} |')
    lines+=['',f'The combined candidate union reached the 41K reference of 15 achievable genuine groups in {threshold}/{len(union)} conditions.',
            'The overlap and maturation tables show which misses persist across channels and posterior configurations.',
            '', 'Rescue fractions for qualifying complementary channels by increasing true strength quartile are '
            +(', '.join(f'{q}={v:.3f}' for q,v in by_quartile.items()) if len(by_quartile) else 'unavailable')+'.',
            '', '## Budget-preserving replacement','']
    if best is not None:
        lines+= [f'The largest median net gain was {best.median_gain:+.2f} genuine edges for {best.recipe} ({best.architecture}), '
                  f'with positive gains in {best.positive}/{best.n} configurations. '
                  f'Its median paired advantage was {best.over_mag:+.2f} over the MAG tail and {best.over_random:+.2f} over random rescue.']
    lines+=['The replacement table records genuine additions, genuine losses, and retained-edge relief. '
            'The structural gate table records each criterion independently.','',
            '## Full VB recovery and confirmation','']
    if not chosen:
        lines.append('The structural gate stayed closed. Converged rescue, recurrent feedback and independent confirmation remain unassessed.')
    else:
        lines.append(f'{len(chosen)} rescue recipes passed the structural gate. The fixed and converged tables give matched A and GC differences.')
        if confirmed:
            lines.append('Independent confirmation opened. The confirmation tables record prospective eligibility and outcomes.')
        else:
            lines.append('The downstream recovery and selectivity requirements kept independent confirmation closed.')
    text_file(root/'scientific_report.md',lines)
    text_file(root/'methodology.md',[
        '# Experiment 41L methodology','',
        'The primary P-INIT posterior uses the archived 40H sweep-10 start and the existing 41J initialization. '
        'Its uniform coefficient update is verified against the 41J fixed-posterior artifact. P-U600 uses the archived final smoother moments.',
        'Group Dantzig uses the 38K profiled standardized quadratic and SOCP with fractions 0.5, 0.25 and 0.125 of the zero-solution radius. '
        'Physical lag-vector norms at 0.125 are primary. The 38K cutoff identifies zero ties that cannot supply rescue candidates. '
        'Group OMP reuses 41B BOTH screening and row-wise pursuit, with a deterministic global merge using the next Q-weighted row gain.',
        'Conditional residual relevance uses the regularized Schur complement with the 10 MAG groups and self dynamics. '
        'A self-only comparison uses the same quadratic. Group Mahalanobis scores use full covariance blocks and the historical relative numerical floor.',
        'Exact score ties retain target-major/source-minor order. Precision-recall integrals process complete tie blocks. '
        'Percentile aggregation averages ties. Guarded removal uses equal MAG and alternative percentiles. '
        'Consensus uses finite full-ranking Dantzig, UQ, PATH and REPRO channels. Round-robin uses the four new channels in registered order.',
        'Rescue candidates occupy vacated MAG positions in outside-channel order. Remaining groups keep MAG order followed by removed groups. '
        'The 41K binary and taper constructions preserve the registered relief to 1e-7.',
        'Validation and structural selection use no held-out observations. The estimated-nuisance P-INIT B20 gate requires strictly positive median paired '
        'gains over both controls. TAPER additionally preserves median retained-active relief. A candidate must save at least 2% on both active errors '
        'against its matched MAG fit, keep GC-AUPRC within 0.02, and add at most 10% inactive GC energy to qualify downstream.',
        'Ground truth enters the named oracle controls, scoring audits and registered evaluation gates. '
        'Posterior uncertainty is conditional on the frozen map. Recurrent feedback comparisons are descriptive.'])
    figures(root,gate=bool(chosen))


def figures(root,gate):
    focus=lambda name:pd.read_csv(root/f'{name}.csv').query("nuisance=='estimated' and posterior=='P-INIT'")
    pr=focus('relevance_precision_recall')
    plot(root,'relevance_precision_recall',pr,'evidence',['precision'],'recall')
    plot(root,'support_budget',focus('relevance_budget_sensitivity'),'evidence',['precision','recall'],'b')
    fn=focus('false_negative_rescue_curves').query("b==20 and not evidence.str.startswith('RANDOM-')",engine='python')
    plot(root,'false_negative_rescue',fn,'evidence',['rescue_precision','rescue_recall'],'k')
    plot(root,'oracle_union',focus('oracle_union_analysis').query("b==20"),'evidence',['attainable'],'candidates')
    rescue=focus('support_replacement_results').query("b==20 and control=='practical' and status=='PASS'")
    plot(root,'net_support_gain',rescue,'evidence',['gain','TP_ADD','TP_LOST','kappa_gain'],'r')
    plot(root,'strength_quartiles',focus('edge_strength_rescue_analysis').query("b==20 and k==6"),
         'evidence',['rescued'],'quartile')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=root/'figures'
    directory.mkdir(exist_ok=True)
    overlap=focus('cross_evidence_overlap').query('b==20')
    mat=overlap.pivot_table(index='left',columns='right',values='top_overlap',aggfunc='median')
    labels=sorted(set(mat.index)|set(mat.columns))
    arr=mat.reindex(index=labels,columns=labels)
    arr=arr.combine_first(arr.T)
    array=arr.to_numpy(copy=True)
    np.fill_diagonal(array,20.)
    fig,axes=plt.subplots(1,2,figsize=(16,7),layout='constrained')
    genuine=overlap.pivot_table(index='left',columns='right',values='genuine_shared',aggfunc='median')
    genuine=genuine.reindex(index=labels,columns=labels)
    genuine=genuine.combine_first(genuine.T)
    for ax,values,title in zip(axes,(array,genuine),('Shared top-20 groups','Shared genuine top-20 groups')):
        image=ax.imshow(values,vmin=0,vmax=20)
        ax.set(title=title,xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,yticklabels=labels)
        ax.tick_params(axis='x',rotation=35)
        fig.colorbar(image,ax=ax,label='Matched median')
    fig.savefig(directory/'evidence_overlap.png',dpi=160,facecolor='white')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for arch,group in rescue.groupby('architecture'):
        axes[0].scatter(group.TP_LOST,group.TP_ADD,s=10,alpha=.35,label=arch)
    for arch,group in focus('precision_relief_decomposition').query("b==20 and control=='practical'").groupby('architecture'):
        axes[1].scatter(group.eta_D,group.kappa_A,s=10,alpha=.35,label=arch)
    axes[0].set(xlabel='Genuine groups removed',ylabel='Genuine groups added')
    axes[1].set(xlabel='Active relief fraction',ylabel='Active protection completeness')
    if len(rescue):
        axes[0].legend()
    fig.savefig(directory/'replacement_and_relief.png',dpi=160,facecolor='white')
    plt.close(fig)
    if gate and (root/'terminal_recovery.csv').exists():
        terminal=pd.read_csv(root/'terminal_recovery.csv')
        plot(root,'downstream_readouts',terminal,'family',['GC_AUPRC','active_A_RMSE','inactive_GC_energy','g_active'])
        plot(root,'full_vb_trajectories',pd.read_csv(root/'checkpoint_recovery.csv'),'family',
             ['GC_AUPRC','active_A_RMSE','state_NRMSE','ELBO'],'iteration')
        feedback=pd.read_csv(root/'fixed_vs_iterative_comparison.csv')
        plot(root,'fixed_and_converged',feedback.query("metric=='active_A_RMSE' and control=='UNIFORM-600'"),
             'posterior',['absolute_fixed','absolute_iterative','feedback'])
        for role in ('rescued','removed'):
            path=root/f'{role}_edge_trajectories.csv'
            if path.exists():
                rows=pd.read_csv(path)
                if 'active' in rows:
                    choose=rows.active.eq(role=='rescued')
                    plot(root,role+'_coefficient_trajectories',rows[choose],'method',
                         ['group_norm','error_RMSE'],'iteration')

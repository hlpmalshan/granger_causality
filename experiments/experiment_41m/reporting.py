"""Network-level structural gates and recovery reporting for 41M."""
import json

import numpy as np
import pandas as pd

from experiments.experiment_41i.report import text_file
from experiments.experiment_41e.__main__ import plot
from experiments.experiment_41k import reporting as kr
from src.utils.qshrink38_io import atomic_csv, atomic_json

ID=['seed','rho']


def structural_gate(rows,relief):
    b20=rows[rows.b.eq(20)]
    gates=[]
    for (scenario,n,method,arch),group in relief.query('b == 20 and K_context > 0').groupby(
            ['scenario','K_context','method','architecture']):
        if method.startswith(('LOCAL','ORACLE','SHUFFLED','MISMATCHED')) and not method.startswith('LOCAL-FIRST'):
            continue
        if method.endswith('-000') or method.startswith('CONTEXT-PERSISTENCE-B') and not method.endswith('B20'):
            continue
        peers=b20[(b20.scenario==scenario)&(b20.K_context==n)]
        pivot=peers.pivot(index=ID,columns='method',values='TP')
        candidate=peers[peers.method==method].set_index(ID)
        baseline=peers[peers.method=='LOCAL-MAG'].set_index(ID)
        gain=pivot[method]-pivot['LOCAL-MAG']
        shuffled=(pivot[method]-pivot['SHUFFLED-CONTEXT']).median()
        mismatch=(pivot[method]-pivot['MISMATCHED-CONTEXT']).median()
        delta=(candidate.emerging_protected-baseline.emerging_protected).median()
        obs=(candidate.obsolete_protected-baseline.obsolete_protected).median()
        mean_kappa=group.kappa_gain.median()
        budget=np.allclose(group.D,6000.,rtol=0,atol=1e-7)
        checks=dict(median_gain_pass=bool(gain.median()>=2),positive_pass=int((gain>0).sum())>=4,
                    no_large_loss_pass=bool(gain.min()>=-1),control_pass=bool(shuffled>0 and mismatch>0),
                    budget_pass=bool(budget),coverage_pass=len(gain)==6,
                    taper_pass=arch=='BINARY' or bool(mean_kappa>=.10 and (group.kappa_gain>0).sum()>=4
                                                     and group.retained_relief_gain.median()>=0))
        if arch=='TAPER':
            checks['median_gain_pass']=bool(mean_kappa>=.10)
            checks['positive_pass']=bool((group.kappa_gain>0).sum()>=4)
        gates.append(dict(scenario=scenario,K_context=int(n),method=method,architecture=arch,n=len(gain),
                          median_gain=gain.median(),positive=int((gain>0).sum()),minimum=gain.min(),
                          shuffled_gain=shuffled,mismatched_gain=mismatch,emerging_delta=delta,obsolete_delta=obs,
                          kappa_gain=mean_kappa,passes=all(checks.values()),
                          robust=bool(scenario=='S2-04' and len(gain)==6 and gain.median()>=0 and delta>=0),**checks))
    winners=[r for r in gates if r['scenario']=='S0' and r['passes']]
    winners.sort(key=lambda r:(-r['median_gain'],-r['kappa_gain'],r['architecture']!='BINARY',r['K_context'],r['method']))
    distinct=[]
    if winners:
        distinct.append(winners[0])
        other=next((r for r in winners if r['method']!=winners[0]['method'] and r['method'].startswith('RESERVE')),None)
        other=other or next((r for r in winners if r['method']!=winners[0]['method']),None)
        if other:
            distinct.append(other)
    selected=[]
    for entry in distinct:
        base={key:entry[key] for key in ('scenario','K_context','method','architecture')}
        match=next((r for r in gates if r['scenario']=='S2-04' and all(r[k]==base[k] for k in
                    ('K_context','method','architecture'))),None)
        selected.append(dict(base,name=f"SHARED-{entry['method']}-K{entry['K_context']}-{entry['architecture']}",
                             structurally_robust=bool(match and match['robust'])))
    return gates,selected


def structure(root,audits):
    frames={key:pd.DataFrame([r for a in audits for r in a[key]])
            for key in ('rows','pools','edges','relief','assign','geometry')}
    rows=frames['rows']
    scores=frames['edges']
    summary=rows.groupby(['scenario','K_context','method','b']).agg(
        networks=('seed','nunique'),conditions=('rho','size'),median_TP=('TP','median'),median_gain=('gain','median'),
        median_AP=('AUPRC','median'),median_precision=('precision','median'),median_recall=('recall','median'),
        improved=('gain',lambda x:int((x>0).sum())),degraded=('gain',lambda x:int((x<0).sum()))).reset_index()
    for name,table in (
        ('local_relevance_scores',scores[scores.method.str.startswith('LOCAL-')]),
        ('context_relevance_scores',scores[scores.method.str.startswith(('CONTEXT-','POOLED-'))]),
        ('shared_relevance_scores',scores[scores.method.str.contains('FUSION|RESERVE|LOCAL-FIRST')]),
        ('relevance_ranking_summary',rows),('context_count_sensitivity',summary),
        ('relevance_fusion_sensitivity',summary[summary.method.str.contains('FUSION')]),
        ('context_persistence_summary',summary[summary.method.str.contains('PERSISTENCE')]),
        ('separate_vs_pooled_context',summary[summary.method.str.startswith(('POOLED','CONTEXT-MAG','CONTEXT-UQ'))]),
        ('complementary_evidence_summary',summary),('shared_false_negative_rescue',rows),
        ('size_matched_candidate_pool_analysis',frames['pools']),('structural_information_geometry',frames['geometry']),
        ('strength_variation_results',rows[rows.scenario.str.startswith('S1')]),
        ('support_mismatch_results',rows[rows.scenario.str.startswith('S2')]),
        ('target_reserved_budget_results',rows[rows.method.str.startswith(('RESERVE','LOCAL-FIRST'))]),
        ('persistent_edge_recovery',rows.filter(items=ID+['scenario','K_context','method','b','persistent_protected'])),
        ('emerging_edge_recovery',rows.filter(items=ID+['scenario','K_context','method','b','emerging_protected','emerging_total'])),
        ('obsolete_edge_protection',frames['relief'].filter(items=ID+['scenario','K_context','method','b','architecture','obsolete_relief'])),
        ('precision_budget_manifest',frames['relief'].filter(items=ID+['scenario','K_context','method','b','architecture','D','precision_sha256'])),
        ('precision_relief_decomposition',frames['relief']),('precision_assignment_table',frames['assign']),
        ('context_control_comparisons',rows[rows.method.str.startswith(('MISMATCHED','SHUFFLED','ORACLE'))])):
        atomic_csv(table,root/f'{name}.csv')
    gates,selected=structural_gate(rows,frames['relief'])
    atomic_csv(gates,root/'structural_gate_results.csv')
    atomic_json(selected,root/'structural_selection.json')
    return selected


def recovery_gate(table,choices,matched):
    pairs=kr.paired(table)
    selected,results=[],[]
    for choice in choices:
        name=choice['name']
        ref=f"MAG-{choice['architecture']}-B20-L300"
        full=kr.outcomes(pairs,name,'UNIFORM-600')
        noninferior=kr.outcomes(pairs,name,'UNIFORM-300',True)
        mag=kr.outcomes(pairs,name,ref)
        useful=lambda row:row['qualified_pairs']==6 and row['active_A_RMSE_percent']<0 and row['true_GC_RMSE_percent']<0 and (
            row['inactive_GC_energy_percent']<=10 and row['GC_AUPRC_delta']>=-.02)
        comparisons=[kr.outcomes(pairs,name,ctrl) for ctrl in ('MEAN-D6000','SHUFFLED-'+name+'-1','ROW-MEAN-'+name)]
        results.extend([full,noninferior,dict(mag,useful=useful(mag)),*(dict(r,useful=useful(r)) for r in comparisons)])
        if full['passes'] and noninferior['passes'] and useful(mag) and (not matched or all(useful(r) for r in comparisons)):
            selected.append(name)
    return selected,results


def recovery(root,terminal,fixed,choices,jobs,load):
    atomic_csv(terminal,root/'terminal_recovery.csv')
    pairs=kr.paired(terminal)
    atomic_csv(pairs,root/'paired_recovery_comparisons.csv')
    atomic_csv(terminal[terminal.estimation_scope.eq('pooled-coefficients')|
                        terminal.estimation_scope.eq('shared-prior-local')],root/'local_vs_pooled_estimation.csv')
    atomic_csv(terminal[terminal.family.isin(('mean','shuffle','row_mean'))],root/'matched_control_results.csv')
    atomic_csv(terminal.filter(items=ID+['method','g_active','r_active','active_A_RMSE']),root/'active_attenuation.csv')
    immediate=kr.paired(pd.DataFrame(fixed),('posterior',))
    together=immediate.merge(pairs,on=ID+['nuisance','method','family','control','metric'],
                             suffixes=('_fixed','_iterative'),validate='many_to_one')
    together['feedback']=together.absolute_iterative-together.absolute_fixed
    atomic_csv(together,root/'fixed_vs_iterative_comparison.csv')
    export={name:[] for name in ('checkpoint','uncertainty','predictive','spectral','runtime')}
    for job in jobs:
        case=load(job)
        for name in export:
            export[name].extend(dict(row,method=job[2]['method']) for row in case.get(name,[]))
    for key,name in [('checkpoint','checkpoint_recovery'),('uncertainty','posterior_uncertainty'),
                     ('predictive','heldout_predictive_evaluation'),('spectral','spectral_error'),('runtime','runtime_convergence')]:
        atomic_csv(export[key],root/f'{name}.csv')
    eligible,criteria=recovery_gate(terminal,choices,matched=True)
    atomic_csv(criteria,root/'downstream_gate_results.csv')
    atomic_json([x for x in choices if x['name'] in eligible],root/'confirmation_selection.json')


def finish(root):
    chosen=json.loads((root/'structural_selection.json').read_text())
    summary=pd.read_csv(root/'context_count_sensitivity.csv')
    stat=summary.query("scenario=='S0' and b==20")
    dyn=summary.query("scenario.str.startswith('S2') and b==20",engine='python')
    gate=pd.read_csv(root/'structural_gate_results.csv')
    nominees=json.loads((root/'confirmation_selection.json').read_text()) if (root/'confirmation_selection.json').exists() else []
    diagnoses=[]
    if chosen:
        diagnoses+=['SHARED-STRUCTURAL-EVIDENCE-SUPPORTED','STRUCTURAL-TRANSFER-BENEFICIAL']
        if any(not c['method'].startswith('POOLED') for c in chosen):
            diagnoses.append('SEPARATE-CONTEXT-AGGREGATION-SUFFICIENT')
    elif len(stat) and stat.median_gain.max()>0:
        diagnoses.append('PARTIAL-PARETO-IMPROVEMENT')
    if nominees:
        diagnoses.append('RECOVERY-GATE-PASSED')
    elif chosen:
        diagnoses.append('STRUCTURAL-IMPROVEMENT-WITHOUT-COEFFICIENT-IMPROVEMENT')
    if chosen and any(not c['structurally_robust'] for c in chosen):
        diagnoses.append('SUPPORT-PERSISTENCE-DEPENDENT')
    if not diagnoses:
        diagnoses.append('INSUFFICIENT-EVIDENCE')
    atomic_csv([dict(diagnosis=d) for d in diagnoses],root/'decision_summary.csv')
    atomic_json(dict(diagnoses=diagnoses,selected=chosen,confirmation=nominees),root/'decision_details.json')
    lines=['# Experiment 41M scientific report','',', '.join(diagnoses)+'.','',
           '## Independent shared evidence','',
           '| Scenario | Context trials | Method | Genuine groups at budget 20 | Paired gain |',
           '|---|---:|---|---:|---:|']
    for row in pd.concat([stat,dyn]).itertuples():
        if row.method in ('LOCAL-MAG','CONTEXT-MAG-MEAN','POOLED-CONTEXT-MAG','MAG-FUSION-050','RESERVE-C10-L10'):
            lines.append(f'| {row.scenario} | {row.K_context} | {row.method} | {row.median_TP:.1f} | {row.median_gain:+.1f} |')
    lines+=['','Candidate unions are compared against local pools of the same size in the pool audit. '
            'Independent windows support structural-persistence comparisons. Continuous-time detection delay remains unassessed.',
            '', '## Adaptability and selection','']
    for row in chosen:
        lines.append(f'{row["name"]} qualified under S0. The moderate-mismatch robustness rule was '
                     f'{"met" if row["structurally_robust"] else "unmet"}.')
    if not chosen:
        maximum=gate.median_gain.max() if 'median_gain' in gate else np.nan
        lines.append(f'The structural gate stayed closed. The largest tested median gain was {maximum:+.1f} genuine groups.')
    lines+=['','## Local coefficient recovery','']
    if chosen:
        lines.append('Target Full VB used the target likelihood and archived initialization. '
                     'The recovery tables compare matched selective and uniform priors against context-informed local fits.')
        if nominees:
            lines.append('Independent confirmation opened. The prospective gate results are saved separately.')
        else:
            lines.append('The downstream recovery and selectivity requirements kept independent confirmation closed.')
    else:
        lines.append('Local Full VB and independent confirmation stayed closed under the registered structural gate.')
    text_file(root/'scientific_report.md',lines)
    text_file(root/'methodology.md',[
        '# Experiment 41M methodology','',
        'The first archived trial remains the target. Trials two through six supply nested context sets. '
        'Trial seven is held out. Separate context initialization uses ten 40H sweeps on each context window.',
        'Pooled context inference uses the first context initialization and its nuisance estimates with a shared A and precision 600. '
        'S0 pools two and five trials for every condition. Dynamic pools of five are limited to the pilot. '
        'Only converged pooled scores enter the structural comparisons.',
        'Strength factors are uniform on [0.75, 1.25] or [0.5, 1.5]. Support changes move old lag vectors to row-matched edges. '
        'Unstable draws are rejected with seeds and retry counts recorded. Dynamic windows are independent and internally stationary.',
        'Stable target/source ordering resolves exact score ties. Persistence uses the context mean percentile as a secondary ordering. '
        'Reserved groups precede the remaining fused order in taper allocations. Oracle B20 maps rank true support first, '
        'then fill remaining opportunities deterministically.',
        'The B20 gate requires positive median advantage over both context controls. TAPER also preserves median retained-active relief. '
        'S0 selects up to two recipes. Moderate support drift is a separate structural robustness check. '
        'Only the precision map enters the target fit. Native posterior uncertainty conditions on that map.',
        'The optional continuous-window and dynamic target-plus-context coefficient fits were deferred. '
        'The registered archived K3/K6 pooled-coefficient comparisons apply to persistent dynamics.'])
    plot(root,'context_accumulation',stat.query("method in ['LOCAL-MAG','CONTEXT-MAG-MEAN','POOLED-CONTEXT-MAG','MAG-FUSION-050']"),
         'method',['median_TP','median_AP'],'K_context')
    plot(root,'support_change',dyn.query("method in ['LOCAL-MAG','CONTEXT-MAG-MEAN','MAG-FUSION-050','RESERVE-C10-L10']"),
         ['scenario','method'],['median_gain','median_TP'],'K_context')
    edge=pd.read_csv(root/'support_mismatch_results.csv')
    if 'b' in edge:
        plot(root,'emerging_and_obsolete',edge.query("b==20 and method in ['LOCAL-MAG','CONTEXT-MAG-MEAN','RESERVE-C10-L10']"),
             ['scenario','method'],['emerging_protected','obsolete_protected'],'K_context')
    if (root/'terminal_recovery.csv').exists():
        plot(root,'local_and_pooled_recovery',pd.read_csv(root/'terminal_recovery.csv'),'estimation_scope',
             ['GC_AUPRC','active_A_RMSE','inactive_GC_energy'])

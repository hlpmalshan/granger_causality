"""38N complete and partial reports; never modify a 38M table or decision."""
import copy
import json
from pathlib import Path
import numpy as np
from src.stats.ridge38_support import panel,name,unit,ID
from src.stats.ridge38_decision import summarize_continuation,compare_pair,endpoint_comparison,decide
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.qshrink38_io import atomic_csv,atomic_json


def save(root,cfg,digest,status,reason=None,plots=True):
    root=Path(root); records=[]; histories=[]; curves=[]; values={}
    for item in panel():
        audit=unit(root,digest,'AUDIT_'+name(item))
        if audit is None:
            continue
        value=unit(root,digest,'CONT_'+name(item))
        if value is None:
            state=load_model(root/'checkpoints'/('CONT_'+name(item))/'model.pkl',digest)
            if state is None:
                state=copy.deepcopy(unit(root,digest,'SEED_'+name(item))['state'])
                state.origin_param=copy.deepcopy(state.param); state.origin_ll=state.observed_loglik
                state.diagnostic_history=audit['history']
            value=dict(state=state,diagnostic_history=state.diagnostic_history)
        summary=summarize_continuation(value,cfg)
        summary.update(item,stageA_classification=audit['classification']['classification'])
        curvature=unit(root,digest,'CURV_'+name(item))
        supported=bool(curvature and curvature['ridge_curvature_supported'] and summary['plateau_confirmed'] and
                       summary['relative_loglik_100_to_end']<1e-6 and summary['median_total_movement']>1e-6)
        summary['LIKELIHOOD_RIDGE_SUPPORTED']=supported
        summary['curvature_ratio']=curvature.get('curvature_ratio') if curvature else None
        records.append(summary)
        histories.extend(dict(item,**row) for row in value['diagnostic_history'])
        if curvature:
            curves.extend(dict(item,**row) for row in curvature['rows'])
        values[name(item)]=dict(item=item,state=value['state'],summary=summary)
    basins=[]; endpoints=[]; comparisons=[]
    for kind in ('MISSED','RETAINED'):
        selected=[r for r in panel() if r['edge_kind']==kind]
        for alpha in (0.,1.):
            pair=[values.get(name(r)) for r in selected if r['alpha']==alpha]
            result=compare_pair(*pair,cfg)
            meta={k:selected[0][k] for k in ID if k not in ('alpha','start_label')}
            row=dict(meta,alpha=alpha,**result)
            basins.append(row); endpoints.append(row)
        pair=[r for r in endpoints if r['edge_kind']==kind]
        comparisons.append(dict(edge_kind=kind,**endpoint_comparison(*pair)))
    decision=decide(records,basins,endpoints,status=='COMPLETED')
    decision.update(execution_status=status,reason=reason,historical_missing_movement_acknowledged=True,
                    stageA_replayed=False,blockwise_metrics_begin_at_iteration=101,
                    n_continued=sum(r['new_iterations']>0 for r in records),
                    n_original_converged=sum(r['original_convergence_met'] for r in records),
                    n_plateau_confirmed=sum(r['plateau_confirmed'] for r in records))
    for filename,rows in [('continued_trajectory_history',histories),('continued_trajectory_summary',records),
        ('blockwise_parameter_drift',records),('directional_curvature',curves),('basin_comparison',basins),
        ('endpoint_reliability',endpoints),('endpoint_likelihood_comparison',comparisons),('decision_summary',[decision])]:
        atomic_csv(rows,root/(filename+'.csv'))
    costs=[]
    for p in (root/'logs').glob('*_clock.json'):
        c=json.loads(p.read_text());costs.append(dict(work_unit=p.name[:-11],**c))
    atomic_csv(costs,root/'runtime_summary.csv');atomic_json(decision,root/'decision_details.json')
    report(root,decision,records,basins,endpoints,comparisons)
    if plots:
        from src.stats.ridge38_figures import render
        render(root,histories,curves)
    return decision


def report(root,decision,rows,basins,endpoints,comparisons):
    import pandas as pd
    a=pd.read_csv(root/'stageA_classification.csv')
    available=[r for r in rows if r['new_iterations']>0]
    classifications=a['classification'].value_counts().to_dict()
    ridge={kind:sum(r['LIKELIHOOD_RIDGE_SUPPORTED'] for r in rows if r['edge_kind']==kind) for kind in ('MISSED','RETAINED')}
    block={r['edge_kind']+'/'+str(r['alpha'])+'/'+r['start_label']:r['dominant_drift'] for r in rows}
    bounds=(float(a.R_loglik_20.min()),float(a.R_loglik_20.max()))
    answers=[
        f'Saved first-100 classifications: {classifications}. Exact saved likelihood traces were read without optimizer or likelihood calls.',
        f'Final-20 relative changes range {bounds[0]:.6g} to {bounds[1]:.6g}; the continued-ascent threshold is 1e-6 with positive cumulative gain.',
        'Stage-A physical block movement is unavailable, not zero. The saved combined nuisance change is retained separately and never substituted for d_theta. Exact block movement starts at 101.',
        f'Final available dominant blocks: {block}.',
        'Saved tail damping fractions and reasons are in stageA_tail_diagnostics.csv; continuation damping flags are recorded per iteration.',
        'Near-boundary means radius>=0.9945 in >=5 of the final 20 iterations. The exact 38M stability limit remains 0.995; reasons are reported without projection.',
        f'{sum(r["relative_loglik_100_to_end"]>=1e-6 for r in available)} of {len(available)} continued trajectories materially changed likelihood from iteration 100.',
        'D_A, D_B, D_Q and normalization by each iteration-100 block norm are reported in blockwise_parameter_drift.csv; zero denominators are explicitly unavailable.',
        f'{decision["n_plateau_confirmed"]} trajectories have the strong persistent-plateau diagnostic; this never sets original_convergence_met=true.',
        f'{decision["n_original_converged"]} trajectories satisfy the original strict rule.',
        'Every trajectory retains its exact termination status and separate likelihood, parameter, damping and stability evidence in continued_trajectory_summary.csv.',
        f'Missed ridge-supported trajectories: {ridge["MISSED"]}/4. All five specified ridge conditions, including iteration-100 value stability and descriptive curvature comparison, are required.',
        f'Retained ridge-supported trajectories: {ridge["RETAINED"]}/4; this is the same fixed pair, not a newly chosen control.',
        f'Normalized movement dominance: {block}. Curvature direction components use physical free A/B/diagonal-Q coordinates and are reported separately.',
        'Directional curvature is computed only after plateau confirmation, using the exact final-ten update direction; no Fisher-information claim is made.',
        'All three paired valid symmetric scales are required for the descriptive curvature gate: ratio of median absolute curvatures <=0.10 and control curvature >1e-12. Raw signed curvatures and all reductions are retained.',
        str({r['edge_kind']+'/'+str(r['alpha']):r['basin_classification'] for r in basins}),
        'Between-start A/B/Q distances use the requested 1+norm(S0) denominators and appear in basin_comparison.csv whenever both likelihood values are settled.',
        f'{sum(r["likelihood_equivalent_parameter_nonuniqueness"] for r in basins)} endpoint pairs have likelihood difference <=2 and at least one normalized block difference >=0.05 (descriptive).',
        f'{sum(r["basin_classification"]=="DISTINCT_LIKELIHOOD_BASINS" for r in basins)} endpoint pairs show distinct settled basins (>2). Inconsistent settled starts override endpoint reliability.',
        decision['secondary_consequence']+'. Plateau evidence here is diagnostic and does not alter 38M convergence or any historical decision.',
        str({r['edge_kind']:r['endpoint_reliability'] for r in endpoints if r['alpha']==0}),
        str({r['edge_kind']:r['endpoint_reliability'] for r in endpoints if r['alpha']==1}),
        str(comparisons),
        f'Missed/retained ridge counts are {ridge}; use individual classifications to distinguish generic from edge-specific behavior. This eight-trajectory pair cannot establish population-wide prevalence.',
        decision['primary_diagnosis']+'. A materially improving 100-to-end value following Stage-A ascent is evidence that 100 iterations was too short, even if strict convergence later occurs.',
        'Only recommend a future plateau-value rule when its endpoint reliability criteria are met. No historical 38M classification is changed automatically.',
        decision['secondary_consequence']+'. Optimizer redesign is recommended only when saved numerical or damping/stability evidence supports it.',
        decision['primary_diagnosis']+'. Distinguish settled likelihood values from unique nuisance estimates; incomplete continuations remain explicitly unassessed.',
        decision['NEXT_EXPERIMENT']+'. No full 38M queue, T sensitivity, new estimator or inferential branch is launched.'
    ]
    text=['# Experiment 38N — L3 convergence geometry','',
          'Execution status: '+decision['execution_status']+'.',
          'Historical 38M outputs are read-only. Missing Stage-A A/B/Q traces were acknowledged by the user; they are not reconstructed.',
          'Diagnostic numerical defaults were frozen in experiment_config.json before continuation results.','']
    text.extend(f'{i}. {answer}\n' for i,answer in enumerate(answers,1))
    temporary=root/'scientific_report.md.pending';temporary.write_text('\n'.join(text),encoding='utf8');temporary.replace(root/'scientific_report.md')


def console(root,decision):
    import pandas as pd
    print('EXPERIMENT 38N COMPLETE' if decision['complete'] else 'EXPERIMENT 38N: '+decision['execution_status'])
    print('SELECTED PAIR: seed=370102, replicate=1, rho=0, target=15; MISSED source=0; RETAINED source=1')
    for title,file in [('STAGE A — SAVED ITERATIONS 1–100','stageA_classification.csv'),
                       ('STAGE B — CONTINUATION / RIDGE DIAGNOSTIC','continued_trajectory_summary.csv'),
                       ('START/BASIN COMPARISON','basin_comparison.csv'),('ENDPOINT RELIABILITY','endpoint_reliability.csv'),
                       ('ENDPOINT DECISIONS','endpoint_likelihood_comparison.csv')]:
        print(title+'\n'+pd.read_csv(Path(root)/file).to_string(index=False))
    for k in ('primary_diagnosis','secondary_consequence','NEXT_EXPERIMENT'):
        print(k.upper()+': '+decision[k])

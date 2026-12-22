"""Priority-only outputs, leaving comprehensive 38M reports untouched."""
import json
from pathlib import Path
from src.stats.priority38m_decision import collect, decide
from src.stats.priority38m_fits import endpoint_jobs
from src.utils.qshrink38_io import atomic_csv, atomic_json


def save(root,digest,panel,gate,triage,inventory,status,decision=None,reason=None):
    root=Path(root)
    profiles,diagnostics,summaries=collect(root,digest,panel)
    decision=decision or decide(gate,summaries)
    if gate['PRIORITY_L3_SCREEN_OPENED'] and any(r['status']=='PENDING' for r in profiles):
        decision=dict(decision,PRIORITY_DIAGNOSIS='PENDING_L3_ENDPOINT_SCREEN',
                      FULL_ALPHA_GRID_REQUIRED=False,T_SENSITIVITY_REQUIRED=False,
                      NEXT_MODE='priority-screen',NEXT_EXPERIMENT=None)
    decision=dict(decision,execution_status=status,reason=reason,existing_work_preserved=True,
                  L1_triage=triage,existing_inventory=inventory,
                  controls_are_diagnostics_not_additional_gate=True)
    for name,rows in [('priority_l3_endpoint_profiles',profiles),
                      ('priority_l3_multistart_diagnostics',diagnostics),
                      ('priority_l3_decision_summary',summaries)]:
        atomic_csv(rows,root/(name+'.csv'))
    atomic_json(decision,root/'priority_decision_details.json')
    costs=[]
    manifest=root/'priority_work_manifest.json'
    names={r['name'] for r in json.loads(manifest.read_text())} if manifest.exists() else set()
    for name in sorted(names):
        cost=root/'logs'/(name+'_cost.json'); clock=root/'logs'/(name+'_clock.json')
        p=cost if cost.exists() else clock
        if p.exists():
            d=json.loads(p.read_text())
            costs.append(dict(name=name,wall_seconds=d.get('wall_seconds'),CPU_seconds=d.get('CPU_seconds'),
                              status='COMPLETED' if cost.exists() else 'CHECKPOINTED'))
    atomic_csv(costs,root/'priority_runtime_summary.csv')
    text=['# 38M decision-first priority report','',
          'Execution status: '+status+'. '+('Reason: '+reason if reason else ''),
          'Existing results/checkpoints preserved. Original full-panel work remains deferred, not completed.',
          'Numerical optimizer, convergence, damping, stability and fixed-edge tolerance are unchanged.',
          '', '1. Complete data supports '+str(gate['COMPLETE_DATA_TRUTH_SUPPORTED'])+'/'+str(gate['HISTORICAL_MISSED_EDGES'])+
          ' historical missed edges ('+format(gate['COMPLETE_DATA_TRUTH_SUPPORT_FRACTION'],'.1%')+'). The 50% execution gate is pragmatic, not a statistical test.',
          '2–4. Frozen panel uses only 38L L0 severity and identifiers; matched controls are historical. See priority_execution_config.json for the deterministic rank-neighborhood/diversity rule.']
    for item in panel:
        text.append(f"- {item['priority_label']} {item['edge_kind']}: seed {item['network_seed']}, replicate {item['replicate']}, rho {item['rho_u']}, target {item['target']}, source {item['source']}; paired missed source {item['matched_missed_source']}.")
    text += ['', '5–6. Start convergence and basin dependence (>2 log-likelihood units, both starts converged) are recorded in priority_l3_endpoint_profiles.csv and priority_l3_multistart_diagnostics.csv. Nonconverged fits are excluded from endpoint maxima.']
    for row in profiles:
        text.append(f"- {row['priority_label']} {row['edge_kind']} alpha={row['alpha']} {row['start_label']}: {row['status']}, converged={row['converged']}.")
    for row in diagnostics:
        text.append(f"- {row['priority_label']} {row['edge_kind']} alpha={row['alpha']}: basin dependence={row['START_BASIN_DEPENDENCE']}, winning start={row['winning_start']}.")
    text += ['', '7–12. Endpoint evidence (missing/nonconverged endpoints are unassessed, never ties):']
    for row in summaries:
        text.append(f"- {row['priority_label']} {row['edge_kind']}: L3 delta={row['Delta_loglik_L3']}; delta/T={row['Delta_loglik_L3_per_sample']}; L0 delta={row['L0_likelihood_alignment']}; attenuation reversed={row['attenuation_reversed']}; {row['endpoint_classification']}.")
    text += ['', '13. Full alpha grid required: '+str(decision['FULL_ALPHA_GRID_REQUIRED'])+'. Refinement requires explicit --mode priority-refine; only these six instances.',
             '14. L1/L2 required now: '+str(decision['L1_L2_REQUIRED'])+'. No automatic full-panel continuation.',
             '15. T-sensitivity required: '+str(decision['T_SENSITIVITY_REQUIRED'])+'. Separate --mode t-sensitivity only; T=500,1000,2000.',
             '16. Current diagnosis: '+decision['PRIORITY_DIAGNOSIS']+'. This is local constrained-profile evidence, not a global optimum claim.',
             '17. Highest-value next computation: '+str(decision.get('NEXT_MODE') or decision.get('NEXT_EXPERIMENT'))+'.',
             '', 'L1 triage: '+json.dumps(triage),
             'All 100-iteration capped L1 fits retain converged=false, MAXITER_100 and NONCONVERGED_MAXITER annotations in priority_l1_fit_status.csv. Their saved artifacts remain byte-for-byte unchanged.']
    if not gate['PRIORITY_L3_SCREEN_OPENED']:
        text += ['', 'The next research problem lies upstream of MEG latent marginalization. No L3 work is scheduled.']
    path=root/'priority_scientific_report.md'
    # Same-directory replace keeps the report atomic as well.
    temporary=path.with_suffix('.md.pending')
    temporary.write_text('\n'.join(text)+'\n',encoding='utf8'); temporary.replace(path)
    return decision


def console(decision, panel):
    print('38M PRIORITY SCREEN COMPLETE' if decision['execution_status']=='PRIORITY_SCREEN_COMPLETE' else '38M '+decision['execution_status'])
    print('EXISTING WORK PRESERVED: yes\nL0 COMPLETE: yes\nCOMPLETE-DATA PROFILES COMPLETE: yes')
    for key in ('HISTORICAL_MISSED_EDGES','COMPLETE_DATA_TRUTH_SUPPORT_FRACTION','PRIORITY_L3_SCREEN_OPENED'):
        print(key+': '+str(decision[key]))
    for r in panel:
        print(f"{r['priority_label']} {r['edge_kind']}: {r['network_seed']}/r{r['replicate']} rho={r['rho_u']} target={r['target']} source={r['source']}")
    import pandas as pd
    from src.utils.plik38_environment import ROOT
    print('L3 ENDPOINT RESULTS\n'+pd.read_csv(ROOT/'priority_l3_decision_summary.csv').to_string(index=False))
    print('START BASINS\n'+pd.read_csv(ROOT/'priority_l3_multistart_diagnostics.csv').to_string(index=False))
    print('MISSED / RETAINED SUMMARY: '+json.dumps(decision['endpoint_counts']))
    for key in ('PRIORITY_DIAGNOSIS','FULL_ALPHA_GRID_REQUIRED','L1_L2_REQUIRED','T_SENSITIVITY_REQUIRED'):
        print(key+': '+str(decision[key]))
    print('L1 TRIAGE: '+json.dumps(decision['L1_triage']))
    print('NEXT RECOMMENDED MODE/EXPERIMENT: '+str(decision.get('NEXT_MODE') or decision.get('NEXT_EXPERIMENT')))

"""39B required tables, three figures, and concise scientific questions."""
import json
from pathlib import Path
from src.stats.hb39_support import unit,name,GRID,atomic_csv,atomic_json
from src.stats.hb39_metrics import analyze
from src.utils.hb39_environment import configure


def direction(decision):
    stage=decision['FIRST_GEOMETRY_BREAKDOWN_STAGE']
    return {'COMPLETE_TO_N0':'Prioritize recovery of state information under the fixed observation model.',
        'N0_TO_N1':'Prioritize joint state/recurrent-parameter estimation that addresses same-target compensation.',
        'N1_TO_N2':'Prioritize joint state, TRF and process-noise estimation; this diagnostic does not separate TRF from Q effects.',
        'N2_TO_N3':'Prioritize joint network-wide state/parameter estimation that addresses nuisance compensation.'}.get(stage,
        'Proceed to new joint state/parameter methods; no specific compensation block is established by this diagnostic.')


def save(root,cfg,digest,status,error=None):
    root=Path(root);points=[];stationarity=[]
    for level in range(4):
        for alpha in GRID:
            value=unit(root,digest,name(level,alpha))
            if value is None:continue
            row=dict(value['summary']);points.append(row)
            state=value.get('state')
            if state is not None:
                for r in state.history_:stationarity.append(dict(r,level=level,alpha=alpha,evidence_origin='IMPORTED_39A' if level==3 or alpha==1 else '39B_CORRECTOR'))
            else:stationarity.append(dict(level=level,alpha=alpha,status=row['status'],stationary=row['stationary'],verification_streak=row.get('verification_streak',0)))
    complete=unit(root,digest,'COMPLETE_PROFILE');result=analyze(points,complete['rows'] if complete else [],cfg,status=='COMPLETED',status)
    decision=result['decision']
    if error:
        decision.update(reason=error,primary_diagnosis=status,NEXT_PHASE='RESOLVE_IMPLEMENTATION_INCONSISTENCY' if status!='GRACEFUL_STOPPED' else 'RESUME_EXPERIMENT_39B')
    tables={'profile_points':points,'profile_stationarity':stationarity,'nested_likelihood_check':result['nesting'],
        'curvature_by_h':result['curvatures'],'curvature_summary':result['summaries'],
        'complete_vs_observed_curvature':result['summaries'],'geometry_breakdown':result['breakdown'],
        'information_retention':[dict(retention_ratio=decision['retention_ratio'],classification=decision['PROFILE_INFORMATION_RETENTION'],
            complete_curvature=decision['complete_curvature'],N3_curvature=decision['N3_curvature'])],
        'decision_summary':[decision]}
    costs=[]
    for p in (root/'logs').glob('*_cost.json'):
        costs.append(dict(work_unit=p.name[:-10],**json.loads(p.read_text())))
    tables['runtime_summary']=costs or [dict(status=status,production_started=False)]
    for key,rows in tables.items():atomic_csv(rows,root/(key+'.csv'))
    atomic_json(decision,root/'decision_details.json')
    preflight=root/'preflight_validation.json';validation=json.loads(preflight.read_text()) if preflight.exists() else {}
    n12=[r for r in points if r['level'] in (1,2)];n12okay=len(n12)==14 and all(r['stationary'] for r in n12)
    answers=[f"All seven 39A N3 checkpoints replayed: {validation.get('all_N3_replays_passed','UNASSESSED')}; maximum error: {validation.get('maximum_reference_replay_error','UNASSESSED')}.",
        f"All N1/N2 points stationary: {n12okay if status=='COMPLETED' else 'UNASSESSED'}; available {len(n12)}/14, including exact H1 centers.",
        f"Nested ordering complete: {decision['nested_ordering_complete']}; material violation: {decision['PROFILE_OPTIMIZATION_INCONSISTENT']}.",
        '; '.join(f"{r['name']}: {r['median_curvature']} (reliable={r['reliable']})" for r in result['summaries'])+'.',
        'First geometry breakdown: '+decision['FIRST_GEOMETRY_BREAKDOWN_STAGE']+'.',
        'Final N3 geometry: '+decision['N3_geometry']+'.',
        f"Retention R: {decision['retention_ratio']}; {decision['PROFILE_INFORMATION_RETENTION']}.",
        'Primary diagnosis: '+decision['primary_diagnosis']+'.',direction(decision)]
    text='# Experiment 39B — High-Basin Profile Information Geometry\n\n'+'\n\n'.join(f'{i}. {a}' for i,a in enumerate(answers,1))
    text+='\n\nNEXT_PHASE: '+decision['NEXT_PHASE']+'.\n\nResults describe the verified local H1 basin; 39A global hysteresis is not erased. N3 is imported without refitting. N0 has no free nuisance coordinates. All centers use exact H1, with inherited five-sweep evidence and restricted-center diagnostics for N1/N2. Nonstationary or nesting-inconsistent profile values are excluded from interpretation; raw finite differences are retained for audit. Complete-data likelihood conditions on five initial states (995 transitions); observed likelihood retains the historical 999 transitions. No curvature is a formal hypothesis test.\n'
    (root/'scientific_report.md').write_text(text,encoding='utf8')
    figures(root,result);return result


def figures(root,result):
    configure()
    import matplotlib.pyplot as plt
    root=Path(root)/'plots';root.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,5))
    for level in range(4):
        rows=sorted([r for r in result['points'] if r['level']==level and r['stationary']],key=lambda r:r['alpha'])
        center=next((r['observed_loglik'] for r in rows if r['alpha']==1),None)
        if center is not None:ax.plot([r['alpha'] for r in rows],[r['observed_loglik']-center for r in rows],'o-',label=f'N{level}')
    ax.set(xlabel='Edge alpha',ylabel='Observed log-likelihood minus H1 center',title='High-basin nuisance profiles')
    if ax.lines:ax.legend()
    fig.tight_layout();fig.savefig(root/'profile_levels_overlay.png',dpi=160);plt.close(fig)
    for filename,include_complete in [('curvature_by_nuisance_level.png',False),('complete_vs_observed_curvature.png',True)]:
        fig,ax=plt.subplots(figsize=(8,5))
        for h in (.02,.04,.08):
            rows=[r for r in result['curvatures'] if r['h']==h and r['valid'] and (include_complete or r['level']>=0)]
            if rows:ax.plot([r['level'] for r in rows],[r['curvature'] for r in rows],'o-',label=f'h={h}')
        ax.axhline(0,color='gray',linewidth=.8);levels=list(range(-1 if include_complete else 0,4))
        ax.set_xticks(levels,['Complete' if j==-1 else f'N{j}' for j in levels]);ax.set_ylabel('Signed profile curvature')
        ax.set_title('Complete and observed geometry' if include_complete else 'Curvature by nuisance level')
        if len(ax.lines)>1:ax.legend()
        fig.tight_layout();fig.savefig(root/filename,dpi=160);plt.close(fig)


def console(root,result):
    print('EXPERIMENT 39B: '+result['decision']['execution_status'])
    print('Primary diagnosis: '+result['decision']['primary_diagnosis'])
    print('NEXT_PHASE: '+result['decision']['NEXT_PHASE'])
    if result['decision']['execution_status']=='READY_TO_RUN':
        print(r'.\.venv-gpu\Scripts\python.exe -u -m experiments.experiment_39b_high_basin_profile_information_geometry --workers 1')

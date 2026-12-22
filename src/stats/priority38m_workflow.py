"""Decision-first schedule; deferred original jobs retain their identities."""
import json
from pathlib import Path

from src.stats.plik38_support import unit, edge_key, freeze_panels
from src.stats.plik38_geometry import GRID, summarize
from src.stats.plik38_workflow import plan
from src.stats.priority38m_fits import endpoint_jobs, fit_name, job, STARTS
from src.stats.priority38m_decision import collect, decide, best
from src.stats.dntk38_workflow import Study
from src.utils.qshrink38_io import atomic_json, atomic_csv


def persist_jobs(root, jobs, mode):
    path = Path(root)/'priority_work_manifest.json'
    previous = json.loads(path.read_text()) if path.exists() else []
    known = {r['name']:r for r in previous}
    for name, spec in jobs:
        if name in known:
            if known[name]['spec'] != spec:
                # NaN-containing frozen control metadata is canonically compared.
                if json.dumps(known[name]['spec'],sort_keys=True)!=json.dumps(spec,sort_keys=True):
                    raise ValueError('Priority saved work-unit specification changed: '+name)
        else:
            previous.append(dict(name=name,spec=spec,first_mode=mode))
    atomic_json(previous,path)


def scheduler_state(root, mode, jobs):
    root = Path(root)
    existing = {p.stem for p in (root/'artifacts').glob('*.pkl')}
    original = json.loads((root/'work_manifest.json').read_text())
    deferred = [dict(name=r['name'],phase=r['phase'],
                     status='COMPLETED' if r['name'] in existing else 'DEFERRED_BY_PRIORITY_GATE') for r in original]
    state = dict(mode=mode, original_work=deferred,
                 priority_work=[dict(name=n,status='COMPLETED' if n in existing else 'PENDING') for n,_ in jobs],
                 completed_priority_work=sum(n in existing for n,_ in jobs),required_priority_work=len(jobs),
                 original_pending_work_marked_complete=False)
    atomic_json(state,root/'priority_scheduler_state.json')
    return state


def batch(root, cfg, digest, executor, progress, jobs, mode):
    persist_jobs(root,jobs,mode)
    update = lambda:scheduler_state(root,mode,jobs)
    update()
    try:
        Study(root,cfg,digest,executor,progress,update).batch(jobs,mode.upper())
    finally:
        update()


def screen(root, cfg, digest, executor, progress, panel, gate):
    if gate['PRIORITY_L3_SCREEN_OPENED']:
        batch(root,cfg,digest,executor,progress,endpoint_jobs(panel),'priority-screen')
    else:
        scheduler_state(root,'priority-screen',[])
    return decide(gate,collect(root,digest,panel)[2])


def refinement_rows(root,digest,item):
    rows=[]
    for alpha in GRID:
        for label in (*STARTS,'P1_NEAREST_ENDPOINT'):
            value=unit(root,digest,fit_name(item,alpha,label))
            if value is not None:
                rows.append(value['row'])
    return rows


def refine(root,cfg,digest,executor,progress,panel,gate):
    endpoint_decision=decide(gate,collect(root,digest,panel)[2])
    if not endpoint_decision['FULL_ALPHA_GRID_REQUIRED']:
        raise ValueError('priority-refine requires Gate C from converged priority endpoints')
    jobs={}; skipped=[]
    for item in panel:
        rows=refinement_rows(root,digest,item)
        anchors=[best(rows,a) for a in (0.,1.)]
        anchors=[r for r in anchors if r is not None]
        for alpha in (.25,.5,.75,1.25):
            if not anchors:
                skipped.append(dict(edge=edge_key(item),alpha=alpha,reason='NO_CONVERGED_ENDPOINT'))
                continue
            anchor=min(anchors,key=lambda r:(abs(r['alpha']-alpha),-r['observed_loglik'],r['alpha'],r['start_label']))
            name,spec=job(item,alpha,'P1_NEAREST_ENDPOINT',fit_name(item,anchor['alpha'],anchor['start_label']))
            jobs.setdefault(name,spec)
    batch(root,cfg,digest,executor,progress,list(jobs.items()),'priority-refine')
    # At most four new coarse maxima can need independent-start verification.
    for _ in range(4):
        verify={}
        for item in panel:
            rows=refinement_rows(root,digest,item)
            geometry=summarize(rows)
            if not geometry['reliable']:
                continue
            alpha=geometry['alpha_hat_grid']
            for label in STARTS:
                name,spec=job(item,alpha,label)
                if unit(root,digest,name) is None:
                    verify.setdefault(name,spec)
        if not verify:
            break
        batch(root,cfg,digest,executor,progress,list(verify.items()),'priority-refine-basin-check')
    geometry_rows=[]
    for item in panel:
        geometry_rows.append(dict(edge=edge_key(item),edge_kind=item['edge_kind'],priority_label=item['priority_label'],
                                  **summarize(refinement_rows(root,digest,item))))
    atomic_csv(geometry_rows,Path(root)/'priority_refined_geometry.csv')
    atomic_json(skipped,Path(root)/'priority_refinement_skipped.json')
    result=dict(endpoint_decision, refinement_completed=True, refinement_geometry=geometry_rows)
    missed=[r for r in geometry_rows if r['edge_kind']=='MISSED']
    if sum(r['profile_classification']=='PROFILE_WEAKLY_IDENTIFIED' for r in missed)>=2:
        result.update(PRIORITY_DIAGNOSIS='WEAK_OBSERVED_EDGE_IDENTIFIABILITY',T_SENSITIVITY_REQUIRED=True,NEXT_MODE='t-sensitivity')
    else:
        result.update(NEXT_MODE=None,NEXT_EXPERIMENT='REVIEW_PRIORITY_REFINED_GEOMETRY')
    return result


def t_sensitivity(root,cfg,digest,executor,progress):
    saved=Path(root)/'priority_decision_details.json'
    if not saved.exists():
        raise ValueError('T-sensitivity requires a completed priority decision')
    decision=json.loads(saved.read_text())
    if decision['PRIORITY_DIAGNOSIS'] not in (
        'OBSERVED_LIKELIHOOD_MISALIGNED_WITH_TRUE_EDGE','WEAK_OBSERVED_EDGE_IDENTIFIABILITY'):
        raise ValueError('Priority diagnosis does not open T-sensitivity')
    for phase,jobs in plan(freeze_panels(root)):
        if phase in ('COMMON PREFIX','T-SPECIFIC IND','T COMPLETE PROFILE','T L3 MULTISTART'):
            batch(root,cfg,digest,executor,progress,jobs,'t-sensitivity-'+phase)
    decision.update(T_SENSITIVITY_EXECUTED=True,NEXT_MODE=None)
    # Preserve comprehensive report: export only the saved T profile summaries.
    rows=[]
    for phase,jobs in plan(freeze_panels(root)):
        if phase in ('T COMPLETE PROFILE','T L3 MULTISTART'):
            for name,spec in jobs:
                value=unit(root,digest,name)
                rows.append(dict(name=name,**spec['meta'],level=spec['level'],**value['summary']))
    atomic_csv(rows,Path(root)/'priority_T_sensitivity_summary.csv')
    return decision

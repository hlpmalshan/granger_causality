"""Frozen four-component mechanism workflow with conditional secondary basins."""
from pathlib import Path
from src.stats.geom38_support import panel,name,unit,atomic_json


def run(root,cfg,digest,executor,progress):
    primary=[x for x in panel() if x['start_label']=='S2_TRUTH'];refs=[];geometries=[];manifest=[]
    def execute(work,spec):
        manifest.append(dict(name=work,**spec));atomic_json(manifest,Path(root)/'work_manifest.json')
        value,_=executor.run(work,dict(spec,meta=spec.get('item',{})))
        progress.done+=1;return value
    progress.phase('P1 REFERENCES',2)
    for item in primary:refs.append(execute('ACC_'+name(item),dict(kind='ACC',item=item)))
    progress.phase('P2 GEOMETRY',sum(1 if r['summary']['stationary'] else 2 for r in refs))
    for item,reference in zip(primary,refs):
        geometries.append(execute('GEOM_FINAL_'+name(item),dict(kind='GEOMETRY',item=item,reference='ACC_'+name(item),
            reference_label='FINAL_ACCELERATED',stationary=reference['summary']['stationary'])))
        if not reference['summary']['stationary']:
            execute('GEOM_1600_'+name(item),dict(kind='GEOMETRY',item=item,reference='SEED_'+name(item),reference_label='ITERATION1600',stationary=False))
    stationary=all(r['summary']['stationary'] for r in refs)
    delta=refs[1]['summary']['observed_loglik']-refs[0]['summary']['observed_loglik'] if stationary else None
    reasons=[]
    if not stationary:reasons.append('S2_REFERENCE_NONSTATIONARY')
    if stationary and abs(delta)<=2:reasons.append('AMBIGUOUS_ENDPOINTS')
    if any(r['summary']['gain']>2 for r in refs):reasons.append('S2_GAIN_ABOVE_TWO')
    if any(g.get('eigen') and g['eigen']['complete'] and sum(r['abs_eigenvalue']>=.99 for r in g['eigen']['rows'])>=2 for g in geometries):reasons.append('MULTIPLE_VALIDATED_WEAK_MODES')
    atomic_json(dict(open=bool(reasons),reasons=reasons),Path(root)/'basin_gate.json')
    if reasons:
        progress.phase('P1 SECONDARY BASINS',2)
        for item in [x for x in panel() if x['start_label']=='S0_IND']:
            execute('ACC_'+name(item),dict(kind='ACC',item=item))
    # Information is local to primary S2 fixed points. Do not silently substitute
    # a secondary basin for these derivatives; report any higher S0 basin.
    progress.phase('P3/P4 PROFILE INFORMATION',sum(r['summary']['stationary'] and g['jvp_validated'] for r,g in zip(refs,geometries)))
    for item,ref,geo in zip(primary,refs,geometries):
        if ref['summary']['stationary'] and geo['jvp_validated']:
            execute('PROFILE_'+name(item),dict(kind='PROFILE',item=item,reference='ACC_'+name(item),geometry='GEOM_FINAL_'+name(item)))
    atomic_json(dict(complete=True,completed_work_units=len(manifest)),Path(root)/'progress_status.json')
    return 'COMPLETED'

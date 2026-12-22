"""Small38Q audit: two score gates, two M-steps, four likelihood panels."""
import json
from pathlib import Path
from src.stats.align38_support import cases,key,atomic_json


def run(root,cfg,digest,executor,progress):
    if json.loads((Path(root)/'implementation_audit.json').read_text())['objectives_already_aligned']:return 'OBJECTIVES_ALREADY_ALIGNED'
    panel=cases();primary=panel[:2];manifest=[]
    def execute(kind,item):
        name=kind+'_'+key(item);spec=dict(kind=kind,item=item,meta=item);manifest.append(dict(name=name,**spec))
        atomic_json(manifest,Path(root)/'work_manifest.json');value,_=executor.run(name,spec);progress.done+=1;return value
    progress.phase('Q1 SCORE VALIDATION',2)
    for item in primary:
        score=execute('SCORE',item)
        if not score['passed']:return 'SCORE_DECOMPOSITION_INVALID'
    progress.phase('M-STEP OPTIMALITY',2)
    for item in primary:execute('MSTEP',item)
    progress.phase('LIKELIHOOD CONVENTIONS',4)
    conventions={key(item):execute('CONVENTIONS',item) for item in panel}
    if cfg['include_aligned_smoke']:
        progress.phase('OPTIONAL ALIGNED SMOKE',2)
        for item in primary:
            records=conventions[key(item)]['rows']
            if any(r['initial_reference']=='REF_IND' and r['jitter']=='NO_JITTER' and r['available'] for r in records):execute('ALIGNED',item)
    atomic_json(dict(complete=True,completed_work_units=len(manifest)),Path(root)/'progress_status.json')
    return 'COMPLETED'

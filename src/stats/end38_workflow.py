"""Exactly two S2 endpoints, with immediate stop at an unresolved hard cap."""
from pathlib import Path
from src.stats.end38_support import endpoint,key,atomic_json


def run(root,cfg,digest,executor,progress):
    manifest=[];progress.phase('ALIGNED ENDPOINTS',2)
    for alpha in (0.,1.):
        item=endpoint(alpha);work=key(alpha);spec=dict(kind='FIT',item=item,meta=item)
        manifest.append(dict(name=work,item=item));atomic_json(manifest,Path(root)/'work_manifest.json')
        value,_=executor.run(work,spec);progress.done+=1
        status=value['summary']['status']
        if status in ('NUMERICAL_FAILURE','CHECKPOINT_VALIDATION_FAILURE'):return status
        if status!='REFERENCE_STATIONARY':return f'ACCELERATED_ALPHA{int(alpha)}_STATIONARITY_FAILURE'
    return 'COMPLETED'

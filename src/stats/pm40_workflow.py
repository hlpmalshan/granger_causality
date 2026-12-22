"""Stage I all four arms, Stage II baseline/proposed, three controlled starts."""
from pathlib import Path
from src.stats.pm40_support import jobs,name,atomic_json


def run(root,cfg,digest,executor,progress):
    progress.phase('PRODUCTION',18);manifest=[]
    for item in jobs():
        key=name(item);manifest.append(dict(name=key,item=item));atomic_json(manifest,Path(root)/'work_manifest.json')
        executor.run(key,dict(kind='FIT',item=item,meta=item));progress.done+=1
    return 'COMPLETED'

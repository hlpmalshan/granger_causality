"""Twelve independent restricted fits, seven fixed evaluations, zero N3 fits."""
import copy
from pathlib import Path
from src.stats.hb39_support import unit,name,job,GRID,BRANCHES,atomic_json


def run(root,cfg,digest,executor,progress):
    root=Path(root);center=unit(root,digest,'H1');checks=unit(root,digest,'CENTER_DIAGNOSTICS')
    if checks is None or not checks['passed']:raise ValueError('Exact H1 restricted-center validation missing')
    for level in (1,2):
        value=copy.deepcopy(center)
        value['summary'].update(level=level,branch='CENTER',status='EXACT_H1_INHERITED_FIVE_SWEEPS',
            restricted_center_diagnostic=checks['diagnostics'][str(level)])
        unit(root,digest,name(level,1.),lambda:value)
    manifest=[];progress.phase('N0_FIXED',len(GRID))
    for alpha in GRID:
        item=job(0,alpha,'FIXED','H1');key=name(0,alpha);manifest.append(dict(name=key,item=item))
        atomic_json(manifest,root/'work_manifest.json')
        executor.run(key,dict(kind='FIT',item=item,meta=item));progress.done+=1
    for level in (1,2):
        for branch,targets in BRANCHES.items():
            seed='H1';progress.phase(f'N{level}_{branch}',len(targets))
            for alpha in targets:
                item=job(level,alpha,branch,seed);key=name(level,alpha)
                manifest.append(dict(name=key,item=item));atomic_json(manifest,root/'work_manifest.json')
                value,_=executor.run(key,dict(kind='FIT',item=item,meta=item))
                # Failed points remain reported, but never become warm starts.
                if value['summary']['stationary']:seed=key
                progress.done+=1
    return 'COMPLETED'

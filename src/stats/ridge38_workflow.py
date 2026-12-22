"""Stage-A-selected continuations and plateau-only curvature probes."""
from pathlib import Path
from src.stats.ridge38_support import panel,name,unit
from src.ssm.ridge38_continuation import CONFIRMED
from src.utils.qshrink38_io import atomic_json


def continuation_jobs(classifications):
    return [('CONT_'+name(item),dict(kind='CONTINUE',item={k:item[k] for k in panel()[0]},meta={k:item[k] for k in panel()[0]}))
            for item in classifications if item['stageB_eligible']]


def run(root,cfg,digest,classifications,executor,progress):
    jobs=continuation_jobs(classifications)
    progress.phase('SELECTIVE CONTINUATION',len(jobs))
    atomic_json(dict(continuations=[n for n,_ in jobs],curvature=[]),Path(root)/'work_manifest.json')
    for index,(work,spec) in enumerate(jobs):
        executor.run(work,spec)
        progress.done=index+1
        atomic_json(dict(completed_continuations=index+1,required_continuations=len(jobs),complete=False),Path(root)/'progress_status.json')
    curves=[]
    for item in panel():
        result=unit(root,digest,'CONT_'+name(item))
        if result is not None and result['status']==CONFIRMED:
            curves.append(('CURV_'+name(item),dict(kind='CURVATURE',item=item,meta=item)))
    atomic_json(dict(continuations=[n for n,_ in jobs],curvature=[n for n,_ in curves]),Path(root)/'work_manifest.json')
    progress.phase('GATED DIRECTIONAL CURVATURE',len(curves))
    for index,(work,spec) in enumerate(curves):
        executor.run(work,spec); progress.done=index+1
    atomic_json(dict(completed_continuations=len(jobs),required_continuations=len(jobs),
                     completed_curvature=len(curves),required_curvature=len(curves),complete=True),Path(root)/'progress_status.json')
    return 'COMPLETED'

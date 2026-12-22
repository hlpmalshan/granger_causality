"""Imported primary endpoints, mandatory S0 basin gate, and signed continuation."""
import copy
from pathlib import Path
from src.stats.prof38_support import endpoint,center,profiles,predecessor,name,unit,atomic_json


def run(root,cfg,digest,executor,progress):
    manifest=[]
    def execute(item):
        key=name(item);spec=dict(kind='FIT',item=item,meta=item)
        manifest.append(dict(name=key,item=item));atomic_json(manifest,Path(root)/'work_manifest.json')
        value,_=executor.run(key,spec);progress.done+=1;return value
    primary=[unit(root,digest,name(endpoint(a))) for a in (0.,1.)]
    if not all(v and v['summary']['stationary'] for v in primary):return 'STATIONARY_CHECKPOINT_VALIDATION_FAILURE'
    progress.phase('STATIONARY S0 BASIN CHECK',2)
    for alpha in (0.,1.):
        result=execute(endpoint(alpha,'S0_IND'))
        if not result['summary']['stationary']:return 'BASIN_CHECK_INCONCLUSIVE'
        gap=result['summary']['observed_loglik']-primary[int(alpha)]['summary']['observed_loglik']
        if abs(gap)>2:return 'MULTIPLE_STATIONARY_BASINS'
    progress.phase('RESTRICTED CENTER VALIDATION',2)
    for level in (0,3):
        value=copy.deepcopy(primary[1]);value['item']=center(level)
        value['summary'].update(center(level),profile_name=('N0_FIXED' if level==0 else 'N3_FULL_MODEL'),status='IMPORTED_STATIONARY_CENTER')
        unit(root,digest,name(center(level)),lambda:value)
    for level in (1,2):execute(center(level))
    panel=profiles();progress.phase('BRANCH-WISE LOCAL PROFILES',len(panel))
    for item in panel:
        prior=unit(root,digest,name(predecessor(item))) if item['level'] else primary[1]
        if prior is None or not prior['summary']['stationary']:
            value=dict(completed=True,item=item,param=None,state=None,summary=dict(item,stationary=False,
                status='SKIPPED_NONSTATIONARY_PREDECESSOR',observed_loglik=None,charged_evaluations=0,warm_start=name(predecessor(item))))
            unit(root,digest,name(item),lambda:value);progress.done+=1
        else:execute(item)
    atomic_json(dict(complete=True,work_units=len(manifest)),Path(root)/'progress_status.json')
    return 'COMPLETED'

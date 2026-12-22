"""Mandatory direct S0 test, isolated branches, and one midpoint per interval."""
from pathlib import Path
from src.stats.bas38_support import GRID,unit,job,name,direct_job,point_key,atomic_json


def run(root,cfg,digest,executor,progress):
    root=Path(root);manifest=[];refinements=[];branches=[]
    def execute(item):
        key=name(item);manifest.append(dict(name=key,item=item))
        atomic_json(manifest,root/'work_manifest.json')
        result,_=executor.run(key,dict(kind='FIT',item=item,meta=item))
        return result
    def select(branch,alpha,result):
        if not result['summary']['stationary']:raise ValueError('Cannot select a nonstationary branch point')
        key=point_key(branch,alpha);unit(root,digest,key,lambda:result)
        return key
    progress.phase('DIRECT ALPHA1 S0',1)
    direct=execute(direct_job());progress.done=1
    atomic_json(dict(stationary=direct['summary']['stationary'],status='DIRECT_STATIONARY' if direct['summary']['stationary'] else
        'ALPHA1_DIRECT_BASIN_CHECK_INCONCLUSIVE'),root/'direct_status.json')
    for branch in ('HIGH','LOW'):
        progress.phase(branch+' BRANCH',4);seed=point_key(branch,0.);failure=None
        for a,b in zip(GRID,GRID[1:]):
            coarse=job('CONTINUE',branch,b,seed,a,cfg['continuation_budget'],b)
            result=execute(coarse)
            if result['summary']['stationary']:
                seed=select(branch,b,result);progress.done+=1;continue
            if result['summary']['status']!='BUDGET_EXHAUSTED_NOT_STATIONARY':
                raise ValueError('Unexpected branch failure; midpoint rule applies only to budget exhaustion')
            middle=(a+b)/2
            row=dict(branch=branch,from_alpha=a,target_alpha=b,midpoint_alpha=middle,coarse_work=name(coarse),
                coarse_charged_evaluations=result['summary']['charged_evaluations'],midpoint_stationary=None,retry_stationary=None,
                midpoint_charged_evaluations=0,retry_charged_evaluations=0,status='MIDPOINT_PENDING')
            refinements.append(row);atomic_json(refinements,root/'adaptive_midpoint_log.json')
            midpoint=job('MIDPOINT',branch,middle,seed,a,cfg['midpoint_budget'],b)
            mid=execute(midpoint)
            row.update(midpoint_work=name(midpoint),midpoint_stationary=mid['summary']['stationary'],
                midpoint_charged_evaluations=mid['summary']['charged_evaluations'])
            if mid['summary']['stationary']:
                middle_key=select(branch,middle,mid)
                retry=job('RETRY',branch,b,middle_key,middle,cfg['retry_budget'],b)
                row['status']='RETRY_PENDING';atomic_json(refinements,root/'adaptive_midpoint_log.json')
                result=execute(retry)
                row.update(retry_work=name(retry),retry_stationary=result['summary']['stationary'],
                    retry_charged_evaluations=result['summary']['charged_evaluations'])
                if result['summary']['stationary']:
                    seed=select(branch,b,result);row['status']='RECOVERED_WITH_ONE_MIDPOINT'
                else:failure=dict(branch=branch,from_alpha=a,target_alpha=b,reason='RETRY_NOT_STATIONARY')
            else:failure=dict(branch=branch,from_alpha=a,target_alpha=b,reason='MIDPOINT_NOT_STATIONARY')
            if failure:row['status']='BRANCH_CONTINUATION_FAILURE'
            atomic_json(refinements,root/'adaptive_midpoint_log.json');progress.done+=1
            if failure:break
        branches.append(dict(branch=branch,complete=failure is None,failure=failure))
        atomic_json(branches,root/'branch_status.json')
    atomic_json(dict(complete=True,work_units=len(manifest),branches=branches),root/'progress_status.json')
    return 'COMPLETED'

"""Frozen prospective work plan, nested profiles and common-prefix T analysis."""
from src.stats.plik38_support import *
from src.stats.dntk38_workflow import Study as Batch


def unique(items):
    seen=set(); result=[]
    for item in items:
        k=edge_key(item)
        if k not in seen:
            seen.add(k); result.append(item)
    return result


def profile_name(item,T,level,scope):
    return 'PROFILE_'+edge_key(item)+f'_T{T}_{scope}_L{level}'


def plan(panels):
    groups=[]; primary=unique(panels['missed']+panels['retained'])
    groups.append(('38L L0 REPLAY',[('REPLAY_'+edge_key(i),dict(kind='REPLAY',item=i,meta=metadata(i))) for i in primary]))
    for level in (0,4,1,2):
        groups.append((LEVELS[level],[(profile_name(i,1000,level,'PRIMARY'),dict(kind='PROFILE',item=i,T=1000,level=level,scope='PRIMARY',meta=metadata(i))) for i in primary]))
    groups.append(('L3 MULTISTART',[(profile_name(i,1000,3,'PRIMARY'),dict(kind='PROFILE',item=i,T=1000,level=3,scope='PRIMARY',meta=metadata(i))) for i in unique(panels['L3'])]))
    by_case={key(*case(i)):i for i in panels['T']}
    groups.append(('COMMON PREFIX', [('COMMON_'+k,dict(kind='COMMON',item=i,meta=metadata(i))) for k,i in by_case.items()]))
    groups.append(('T-SPECIFIC IND', [('BASE_'+k+f'_T{T}',dict(kind='BASELINE',item=i,T=T,meta=metadata(i,T,'T'))) for T in (500,1000,2000) for k,i in by_case.items()]))
    groups.append(('T COMPLETE PROFILE',[(profile_name(i,T,4,'T'),dict(kind='PROFILE',item=i,T=T,level=4,scope='T',meta=metadata(i,T,'T'))) for T in (500,1000,2000) for i in unique(panels['T'])]))
    groups.append(('T L3 MULTISTART',[(profile_name(i,T,3,'T'),dict(kind='PROFILE',item=i,T=T,level=3,scope='T',meta=metadata(i,T,'T'))) for T in (500,1000,2000) for i in unique(panels['T'])]))
    return groups


def progress_counts(root,digest,groups):
    names=[n for _,jobs in groups for n,_ in jobs]
    existing={p.stem for p in (Path(root)/'artifacts').glob('*.pkl')}
    atomic_json(dict(execution_status='RUNNING',configuration_digest=digest,completed_work_units=sum(n in existing for n in names),
        required_work_units=len(names),complete=False),Path(root)/'progress_status.json')


def run(root,cfg,digest,executor,progress):
    panels=freeze_panels(root); groups=plan(panels)
    for c in cases():
        prepare_case(root,digest,dict(network_seed=c[0],replicate=c[1],rho_u=c[2]))
    atomic_json([dict(phase=phase,name=name,**spec) for phase,jobs in groups for name,spec in jobs],Path(root)/'work_manifest.json')
    batch=Batch(root,cfg,digest,executor,progress,lambda:progress_counts(root,digest,groups))
    for phase,jobs in groups:
        batch.batch(jobs,phase)
        if phase=='38L L0 REPLAY':
            checks=[unit(root,digest,name) for name,_ in jobs]
            if not all(r['passed'] for r in checks):
                raise ReplayFailure('Every tested L0 endpoint must replay before profiling')
            atomic_json(dict(passed=True,tested_edges=len(checks),max_absolute_error=max(c['absolute_error'] for r in checks for c in r['checks'])),Path(root)/'replay_gate.json')
    return 'COMPLETED'

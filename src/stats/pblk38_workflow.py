"""Replay-first factorial and conditionally opened, deduplicated response phase."""
from pathlib import Path
from src.stats.pblk38_support import *
from src.stats.dntk38_workflow import Study as BoundedBatch
from src.stats.pblk38_interventions import panel
from src.stats.pblk38_reporting import save_results


def progress_counts(root,digest,status='RUNNING'):
    folder=Path(root)/'artifacts'
    atomic_json(dict(execution_status=status,configuration_digest=digest,
        completed_posteriors=len(list(folder.glob('POST_*.pkl'))),required_posteriors=144,
        completed_readouts=len(list(folder.glob('READ_*.pkl'))),required_readouts=144,
        completed_edge_interventions=len(list(folder.glob('RESP_*.pkl'))),complete=False),Path(root)/'progress_status.json')


def replay_gate(root,digest):
    result={}
    for regime in ('TTT','III'):
        records=[unit(root,digest,'POST_'+key(*c)+'_'+regime) for c in cases()]
        if any(r is None or not r.get('replay',{}).get('passed',False) for r in records):
            raise ReplayFailure('Every TTT/III posterior must pass fresh38K replay before hybrids')
        result[regime]=dict(passed=True,n_cases=len(records),max_relative_error=max(max(r['replay']['relative_errors'].values()) for r in records))
    atomic_json(dict(passed=True,configuration_digest=digest,**result),Path(root)/'posterior_replay_gate.json')
    return result


def factorial_jobs(kind,regimes):
    prefix='POST_' if kind=='POSTERIOR' else 'READ_'
    return [(prefix+key(*c)+'_'+r,dict(kind=kind,case=c,regime=r,meta=meta(c,r))) for r in regimes for c in cases()]


def response_jobs(root,digest,cfg):
    selected=[]; jobs={}
    for case in cases():
        k=key(*case); data=unit(root,digest,'DATA_'+k)['data']; ind=unit(root,digest,'B_'+k)
        retained=unit(root,digest,'S_'+k)['support']['retained']; historical=unit(root,digest,'HIST_'+k)
        own=panel(data,ind,retained,historical,meta(case,'III','PHASE_B'),cfg['include_null_controls'])
        selected.extend(own)
        for item in own:
            for level in item['levels']:
                name=f'RESP_{k}_{item["kind"]}_{item["target"]:02d}_{item["source"]:02d}_{int(level*100):03d}'
                jobs.setdefault(name,dict(kind='INTERVENTION',case=case,item=item,level=level,meta=meta(case,'III','PHASE_B')))
    atomic_json(selected,Path(root)/'edge_intervention_manifest.json')
    atomic_json([dict(name=n,**v) for n,v in jobs.items()],Path(root)/'phaseB_work_manifest.json')
    return list(jobs.items())


def run(root,cfg,digest,executor,progress):
    for case in cases():
        prepare_case(root,digest,case)
    batch=BoundedBatch(root,cfg,digest,executor,progress,lambda:progress_counts(root,digest))
    batch.batch(factorial_jobs('POSTERIOR',('TTT','III')),'REPLAY GATE')
    replay_gate(root,digest)
    save_results(root,cfg,digest,'RUNNING')
    batch.batch(factorial_jobs('POSTERIOR',[r for r in REGIMES if r not in ('TTT','III')]),'HYBRID POSTERIORS')
    batch.batch(factorial_jobs('READOUT',('TTT',)),'BASELINE READOUTS')
    batch.batch(factorial_jobs('READOUT',[r for r in REGIMES if r!='TTT']),'FROZEN READOUTS')
    decision=save_results(root,cfg,digest,'RUNNING')
    if decision['PHASE_B_OPENED']:
        batch.batch(response_jobs(root,digest,cfg),'EDGE RESPONSE')
    return 'COMPLETED'

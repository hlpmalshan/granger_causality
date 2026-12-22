"""Checkpointed 41O pilot on the six archived 41N streams."""
import argparse
import json
from pathlib import Path
from experiments import experiment_41o as _thread_settings

import numpy as np
import pandas as pd

from experiments.experiment_41o import audit, downstream, reporting, structure
from experiments.experiment_41o.__main__ import ROOT as ORIGINAL, dispatch
from src.stats import weighted_relevance41o as s
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_csv, atomic_json, unit

ROOT=ORIGINAL.with_name(ORIGINAL.name+'_reduced')
SCENARIOS=('N0','N2-04','N2-08')
STOPS=(6000,8000,11000)
POOLS=('POOL-FIXED-K5',*s.POOL)
RANKS=('UNIFORM-600','LOCAL-MAG','RANK-EWMA-050','RANK-EWMA-080')


def historical(root):
    config=json.loads((root/'experiment_config.json').read_text())
    return config,s.g.A.configuration_digest(config)


def archived_maps(config,item,scenario):
    label=f'{s.g.label(item)}_{scenario}'
    saved=structure.archive_unit(config,label+'_STRUCTURE')['maps']
    return {(stop,name):dict(saved[stop,s.BASELINES[name]],method=name)
            for stop in STOPS for name in RANKS[1:]}


def jobs(root,digest,config,items,stage,workers,selection=None):
    tasks,rows={},[]
    for item in items:
        for scenario in SCENARIOS:
            maps=archived_maps(config,item,scenario)
            if selection:
                method,comparator=selection
                pooled=s.j.i41.required(root,digest,f'{s.g.label(item)}_{scenario}_REDUCED')
                maps.update(pooled['maps'])
                methods=(method,comparator)
                stops=STOPS
            else:
                methods,stops=RANKS,(STOPS[0],STOPS[-1])
            for stop in stops:
                for method in methods:
                    spec=(s.j.specification(method,s.j.uniform(20,600),'uniform') if method=='UNIFORM-600'
                          else maps[stop,method])
                    key=(s.g.label(item),scenario,stop,spec['precision_sha256'])
                    tasks.setdefault(key,(root,digest,config,item,scenario,stop,spec,True))
                    rows.append(dict(item,scenario=scenario,window_end=stop,method=method,
                                     precision_sha256=key[-1],key=key))
    atomic_csv(rows,root/stage/'fit_manifest.csv')
    results=dispatch(root,stage,downstream.fit,tasks,workers)
    terminal,pairs=reporting.collect(root,digest,stage,rows,results)
    if selection:
        fields=reporting.RECOVERY_METRICS
        matched=reporting.paired(terminal,*selection,fields,'converged')
        atomic_csv(matched,root/stage/'selected_pooled_vs_rank.csv')
    return terminal


def pooled_stream(root,digest,config,item,scenario):
    label,stream,probes=structure.source(root,digest,config,item,scenario)
    _,parent=historical(ORIGINAL)
    trials=[s.n.window(stream,i,i+1000) for i in range(0,11000,1000)]
    identities=[s.j.array_hash(np.column_stack((t['observed']['y'],t['phi']))) for t in trials]
    phases=stream['blend'][999::1000]
    base=archived_maps(config,item,scenario)
    maps,metrics,inventory,weights_table,previous={},{},[],[],{}
    for stop in STOPS:
        count=stop//1000
        registry=structure.recipes(count,phases[:count])
        values=s.rank_baselines([p['MAG'] for p in probes[:count]])
        converged={}
        for method in POOLS:
            weights=registry[method]
            ids=np.flatnonzero(weights)
            identity=dict(anchor=identities[0],data=[identities[i] for i in ids],
                          weights=weights[ids].tolist(),scope='practical')
            key=f'{s.g.label(item)}_POOL_{s.g.A.configuration_digest(identity)[:24]}'
            archived=s.j.i41.unit(ORIGINAL,parent,key)
            reused=archived is not None
            if reused:
                result=archived
            else:
                result=unit(root,digest,key,lambda:s.pooled_fit(root,digest,config,key,trials[:count],
                            probes[0]['param'],weights,heartbeat=lambda msg: heartbeat(root,label,method,stop,msg)))
            inventory.append(dict(item,scenario=scenario,window_end=stop,method=method,artifact=key,
                                  reused_original=reused,sweeps=result['iteration'],seconds=result['seconds'],
                                  converged=result['converged']))
            values[method]=s.m.rank(result['MAG'])
            converged[method]=result['converged']
            weights_table.extend(dict(item,scenario=scenario,window_end=stop,method=method,
                source_window=(i+1)*1000,weight=w) for i,w in enumerate(weights))
        meta=dict(item,scenario=scenario,window_end=stop,target_y_sha256=identities[count-1])
        truth,classes=structure.truth_classes(stream,stop)
        specs,rows,_,_=structure.structural_scores(meta,values,truth,classes,previous)
        for name in RANKS[1:]:
            np.testing.assert_array_equal(specs[name]['map'],base[stop,name]['map'])
        maps.update({(stop,name):spec for name,spec in specs.items()})
        for row in rows:
            row['pool_converged']=converged.get(row['method'],True)
        metrics[stop]=rows
    return dict(maps=maps,metrics=[r for rows in metrics.values() for r in rows],inventory=inventory,weights=weights_table)


def heartbeat(root,label,method,stop,message):
    if (root/'_PAUSE_REQUESTED').exists():
        raise InterruptedError('Paused at last saved sweep block')
    if message.startswith('sweep ') and int(message.split()[1].split('/')[0])%10==1:
        atomic_json(dict(task=f'{label} {method} {stop} {message}'),root/'progress'/f'{label}.json')


def grouped(root,digest,config,item):
    for scenario in SCENARIOS:
        key=f'{s.g.label(item)}_{scenario}_REDUCED'
        unit(root,digest,key,lambda:pooled_stream(root,digest,config,item,scenario))
    return s.g.label(item)


def select(root,records):
    data=pd.DataFrame([r for x in records for r in x['metrics']])
    atomic_csv(data,root/'structural_recovery_results.csv')
    atomic_csv([r for x in records for r in x['inventory']],root/'pooled_fit_inventory.csv')
    atomic_csv([r for x in records for r in x['weights']],root/'temporal_weight_manifest.csv')
    comparisons=[]
    order=[]
    for method in POOLS:
        comparator=reporting.MATCH[method]
        paired=reporting.paired(data,method,comparator,['AUPRC','TP','persistent','emerging','obsolete'],'pool_converged')
        comparisons.append(paired)
        good=paired[paired.converged]
        stationary=good[good.scenario=='N0']
        changes=good[good.scenario!='N0']
        moderate=changes[changes.scenario=='N2-04']
        retained=len(stationary)==6 and stationary.TP.median()>=-1 and stationary.AUPRC.median()>=-.03
        fields=[moderate.emerging.median(),changes.persistent.median(),-changes.obsolete.median(),
                changes.AUPRC.median()]
        order.append((bool(retained),len(good),*np.nan_to_num(fields,nan=-np.inf),method))
    atomic_csv(pd.concat(comparisons,ignore_index=True),root/'paired_structural.csv')
    method=max((entry for entry in order if entry[-1] in s.POOL),key=lambda entry:entry[:-1])[-1]
    return method,reporting.MATCH[method]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--through-stage',choices=('rank','pool','validate'),default='validate')
    args=parser.parse_args()
    if args.workers<1:
        parser.error('Use at least one worker')
    config,items=audit.configure(ROOT.resolve())
    config.update(reduced=True,checkpoints=list(STOPS),scenarios=list(SCENARIOS),
                  deferred=['additional scenarios','archived replication','independent confirmation'],
                  ordering='stationary retention, converged pair count, moderate emerging, persistent, obsolete removal, dynamic AUPRC')
    digest=s.g.A.configuration_digest(config)
    items=[i for i in items if i['seed']==370121]
    root=s.g.A.native(ROOT)
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        cfg=root/'experiment_config.json'
        if cfg.exists() and json.loads(cfg.read_text())!=config:
            raise ValueError('Reduced configuration differs from saved configuration')
        atomic_json(config,cfg)
        (root/'_PAUSE_REQUESTED').unlink(missing_ok=True)
        for stage in ('rank','pool','validate'):
            marker=root/stage/'_COMPLETED.json'
            if not marker.exists():
                atomic_json(dict(status='RUNNING',stage=stage,digest=digest),root/'terminal_status.json')
                try:
                    if stage=='rank':
                        jobs(root,digest,config,items,stage,args.workers)
                    elif stage=='pool':
                        dispatch(root,stage,grouped,{s.g.label(i):(root,digest,config,i) for i in items},args.workers)
                        records=[s.j.i41.required(root,digest,f'{s.g.label(i)}_{scenario}_REDUCED')
                                 for i in items for scenario in SCENARIOS]
                        atomic_json(select(root,records),root/'selection.json')
                    else:
                        jobs(root,digest,config,items,stage,args.workers,json.loads((root/'selection.json').read_text()))
                except BaseException as exc:
                    atomic_json(dict(status='STOPPED',stage=stage,error=repr(exc),digest=digest),root/'terminal_status.json')
                    raise
                atomic_json(dict(digest=digest),marker)
            if stage==args.through_stage:
                atomic_json(dict(status='COMPLETED',stage=stage,digest=digest),root/'terminal_status.json')
                break


if __name__=='__main__':
    main()

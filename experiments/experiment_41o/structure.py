"""Read-only archived stream replay and resumable weighted structural tasks."""
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from scipy.stats import spearmanr

from src.stats import weighted_relevance41o as s
from src.utils.qshrink38_io import atomic_json, unit

n,m,j,g = s.n,s.m,s.j,s.g
CORE = (*n.CORE,'N4-RETURN')


def archive_unit(config,name):
    return j.i41.required(Path(config['source_n']),config['parent_n'],name)


def source(root,digest,config,item,scenario):
    label = f'{g.label(item)}_{scenario}'
    if item['kind']=='archived':
        stream = archive_unit(config,label+'_STREAM')
        probes = [archive_unit(config,f'{label}_PROBE{start:05d}') for start in range(0,n.W*n.HORIZON,n.W)]
    else:
        stream = unit(root,digest,label+'_STREAM',lambda:n.simulate(n.archive_model(config,item,True),item,
                                                                 scenario,config['initializer']))
        probes = [unit(root,digest,f'{label}_PROBE{start:05d}',
                       lambda:m.context_initial(n.window(stream,start,start+n.W),config))
                  for start in range(0,n.W*n.HORIZON,n.W)]
    return label,stream,probes


def recipes(count,regimes):
    info = s.weight_schedule(count)
    if count==5:
        history=np.r_[np.ones(4),0.]
        info=dict(fixed=history,rolling=history,ewma={f'{i:03d}':i/100*history+
                                                   np.r_[np.zeros(4),4*(1-i/100)] for i in s.FACTORS})
    output = {'POOL-FIXED-K5':info['fixed'],'POOL-ROLLING-K5':info['rolling'],
              **{f'POOL-EWMA-{name}':weights for name,weights in info['ewma'].items()}}
    compatible = np.flatnonzero(regimes==regimes[-1])[-5:]
    weights = np.zeros(count)
    weights[compatible] = info['fixed'].sum()/len(compatible)
    return dict(output,**{'ORACLE-COMPATIBLE-POOL':weights})


def truth_classes(stream,stop):
    original = np.linalg.norm(stream['base'],axis=0)[s.OFF]>0
    changed = np.linalg.norm(stream['post'],axis=0)[s.OFF]>0
    phase = stream['blend'][stop-1]
    A = (1-phase)*stream['base']+phase*stream['post']
    truth = np.linalg.norm(A,axis=0)[s.OFF]>0
    previous = changed if stop>8000 and stream['meta']['scenario']=='N4-RETURN' else original
    return truth,dict(persistent=truth&previous,emerging=truth&~previous,
                      obsolete=~truth&previous,inactive=~truth&~previous)


def structural_scores(meta, scores, truth, classes, previous_maps):
    specs,rows,edges,timings = {},[],[],[]
    for method,values in scores.items():
        began = perf_counter()
        spec = m.allocate(values,20,'BINARY',method)
        protected = spec['map'][s.OFF]<600
        if protected.sum()!=20 or spec['D']!=6000:
            raise ArithmeticError(f'Invalid structural budget for {method}')
        timings.append(dict(meta,method=method,precision_map_seconds=perf_counter()-began))
        previous = previous_maps.get(method)
        ap,auc,_,_ = m.l.precision_recall(truth,values)
        tp = int(np.sum(protected&truth))
        record = dict(meta,method=method,TP=tp,FP=20-tp,FN=int(truth.sum())-tp,
                      precision=tp/20,recall=tp/truth.sum(),F1=2*tp/(20+truth.sum()),AUPRC=ap,AUROC=auc,
                      accuracy_rank_spearman=spearmanr(values,truth).statistic,
                      D=spec['D'],protected_count=int(protected.sum()),precision_sha256=spec['precision_sha256'])
        if previous is not None:
            added,removed = protected&~previous,previous&~protected
            record.update(jaccard=np.sum(previous&protected)/np.sum(previous|protected),
                          turnover=int(added.sum()),false_add=int(np.sum(added&~truth)),
                          genuine_add=int(np.sum(added&truth)),genuine_remove=int(np.sum(removed&~truth)),
                          persistent_removed=int(np.sum(removed&classes['persistent'])))
        for category,mask in classes.items():
            size, protected_count = int(mask.sum()), int(np.sum(mask&protected))
            record.update({category:protected_count,category+'_total':size,
                           category+'_rate':protected_count/size if size else np.nan,
                           category+'_relief':300*protected_count})
            if category in ('emerging','obsolete'):
                edges.extend(dict(meta,method=method,edge=int(edge),edge_class=category,
                                  protected=bool(protected[edge]),score=values[edge])
                             for edge in np.flatnonzero(mask))
        specs[method]=spec
        rows.append(record)
        previous_maps[method]=protected
    return specs,rows,edges,timings


def evaluate(root,digest,config,item,scenario,heartbeat=lambda _:None):
    label,stream,probes = source(root,digest,config,item,scenario)
    trials = [n.window(stream,start,start+n.W) for start in range(0,n.W*n.HORIZON,n.W)]
    hashes = [j.array_hash(trial['observed']['y']) for trial in trials]
    identities = [j.array_hash(np.column_stack((trial['observed']['y'],trial['phi']))) for trial in trials]
    params = probes[0]['param']
    regimes = stream['blend'][n.W-1::n.W]
    history_maps,warm = {},{}
    output = {key:[] for key in ('scores','edges','weights','geometry','memory','cancellation','runtime','windows')}
    output['maps'] = {}
    for count in range(5,len(trials)+1):
        start,stop = (count-1)*n.W,count*n.W
        phase = stream['blend'][start:stop]
        kind = 'mixed' if np.ptp(phase)>0 else 'post' if phase[-1]==1 else 'return' if scenario=='N4-RETURN' and stop>8000 else 'pre'
        meta = dict(item, scenario=scenario,window_start=start,window_end=stop,classification=kind,
                    target_y_sha256=hashes[count-1])
        moments = np.stack([j.groups(np.hstack(p['param']['A']))[s.OFF] for p in probes[:count]])
        truth,classes = truth_classes(stream,stop)
        scores = s.rank_baselines([p['MAG'] for p in probes[:count]])
        scores['ORACLE-TARGET-B20'] = truth.astype(float)
        began = perf_counter()
        registry = recipes(count,regimes[:count])
        output['windows'].append(dict(meta,latest_available_sample=stop,history_initialized=count>=6,
                                      pre_fraction=float(np.mean(phase==0)),post_fraction=float(np.mean(phase==1))))
        output['runtime'].append(dict(meta,stage='weights',seconds=perf_counter()-began,
                                      posterior_initialization_seconds=probes[count-1]['seconds']))
        fit_info = {}
        for name,weights in registry.items():
            ids = np.flatnonzero(weights)
            # Include the anchor and ordered positive-weight observations in the cache key.
            identity = dict(anchor=identities[0],data=[identities[i] for i in ids],weights=weights[ids].tolist(),
                            scope='oracle' if name.startswith('ORACLE') else 'practical')
            key = g.A.configuration_digest(identity)
            task = f'{g.label(item)}_POOL_{key[:24]}'
            initial = warm.get(name) if name!='POOL-FIXED-K5' else None
            # Fixed fits and identical recipe objectives are solved once per stream pair.
            result = unit(root,digest,task,lambda:s.pooled_fit(
                root,digest,config,task,trials[:count],params,weights,initial,
                lambda tick:heartbeat(f'{scenario} {stop} {name} {tick}')))
            warm[name] = (result['a'],result['cov'])
            scores[name] = m.rank(result['MAG'])
            fit_info[name] = result['converged']
            geom = dict(result['geometry'])
            eigenvalues = geom.pop('eigenvalues')
            output['geometry'].append(dict(meta,method=name,**geom,eigenvalues=eigenvalues.tolist()))
            mass = weights.sum()
            output['memory'].append(dict(meta,method=name,total_weight=mass,K_eff=mass**2/np.sum(weights**2),
                                         effective_age=np.dot(weights,np.arange(count-1,-1,-1))/mass,
                                         pre_change_weight=weights[:5].sum()/mass,target_weight=weights[-1]/mass))
            output['weights'].extend(dict(meta,method=name,source_window=(i+1)*n.W,weight=w)
                                     for i,w in enumerate(weights))
            output['runtime'].append(dict(meta,method=name,stage='weighted pool',seconds=result['seconds'],
                                          sweeps=result['iteration'],converged=result['converged'],
                                          extraction_seconds=result['extraction_seconds'],
                                          relevance_seconds=result['relevance_seconds'],
                                          peak_rss=getattr(psutil.Process().memory_info(),'peak_wset',
                                                           psutil.Process().memory_info().rss)))
            reference = np.einsum('w,wgc->gc',weights/mass,moments)
            magnitude = (weights/mass)@np.linalg.norm(moments,axis=2)
            cancellation = 1-np.linalg.norm(reference,axis=1)/np.maximum(magnitude,1e-30)
            for category,mask in classes.items():
                if category=='inactive':
                    if mask.any():
                        output['cancellation'].append(dict(meta,method=name,edge_class=category,edge=-1,
                            cancellation=float(np.median(cancellation[mask])),
                            weighted_magnitude=float(np.median(magnitude[mask])),
                            pooled_magnitude=float(np.median(result['MAG'][mask])),
                            local_magnitude=float(np.median(probes[count-1]['MAG'][mask]))))
                    continue
                output['cancellation'].extend(dict(meta,method=name,edge=int(edge),edge_class=category,
                    cancellation=float(cancellation[edge]),weighted_magnitude=magnitude[edge],
                    pooled_magnitude=result['MAG'][edge],local_magnitude=probes[count-1]['MAG'][edge])
                    for edge in np.flatnonzero(mask))
        maps,rows,edges,times = structural_scores(meta,scores,truth,classes,history_maps)
        for row in rows:
            row['pool_converged'] = fit_info.get(row['method'],True)
            name=row['method']
            code=name.removeprefix('RANK-')
            row['target_contributes'] = bool(registry[name][-1]>0) if name in registry else (
                code.startswith('EWMA') or name in ('LOCAL-MAG','ORACLE-TARGET-B20'))
        output['maps'].update({(stop,name):value for name,value in maps.items()})
        output['scores'].extend(rows)
        output['edges'].extend(edges)
        output['runtime'].extend(times)
    return output


def stream_group(root,digest,config,item,scenarios):
    g.A.verify_threads()
    progress = root/'progress'/f'{g.label(item)}.json'
    previous = ''
    last = 0.
    def heartbeat(message):
        nonlocal last,previous
        if (root/'_PAUSE_REQUESTED').exists():
            raise InterruptedError('41O stopped at the latest saved sweep block')
        now = perf_counter()
        task = message.split(' sweep ')[0]
        if task!=previous or now-last>=5:
            atomic_json(dict(stream=g.label(item),task=message),progress)
            last,previous=now,task
    for scenario in scenarios:
        label = f'{g.label(item)}_{scenario}'
        heartbeat(scenario)
        saved = unit(root,digest,label+'_STRUCTURE',lambda:evaluate(root,digest,config,item,scenario,heartbeat))
        heartbeat(f'{scenario} completed ({len(saved["windows"])} windows)')
    return dict(item,status='COMPLETED',scenarios=len(scenarios))

"""Target-only Full VB jobs and their fixed-precision comparators."""
from time import perf_counter

import numpy as np
import psutil

from experiments.experiment_41o import structure as st
from src.stats import weighted_relevance41o as s
from src.utils.qshrink38_io import atomic_json, unit

n,j,g,k = s.n,s.j,s.g,s.k
BASE = ('UNIFORM-600','LOCAL-MAG','RANK-EWMA-050','RANK-EWMA-080','POOL-FIXED-K5',
        'POOL-ROLLING-K5','POOL-EWMA-050','POOL-EWMA-080')
PILOT = {'N0':(6000,11000),'N1-SUBSTANTIAL':(6000,11000),'N2-04':(6000,8000,11000),
         'N2-08':(6000,8000,11000),'N4-RETURN':(8000,9000,11000)}
REPLICATION = {name:(6000,11000) for name in n.CORE}


def load_target(root,digest,config,item,scenario,stop):
    label=f'{g.label(item)}_{scenario}'
    if item['kind']=='archived':
        stream=st.archive_unit(config,label+'_STREAM')
        probe=st.archive_unit(config,f'{label}_PROBE{stop-n.W:05d}')
    else:
        stream=j.i41.required(root,digest,label+'_STREAM')
        probe=j.i41.required(root,digest,f'{label}_PROBE{stop-n.W:05d}')
    trial=n.window(stream,stop-n.W,stop)
    trial['manifest']=dict(y_sha256=j.array_hash(trial['observed']['y']))
    mix=stream['blend'][stop-1]
    A=(1-mix)*stream['base']+mix*stream['post']
    truth=dict(stream['truth'],A=A,mask=(np.linalg.norm(A,axis=0)>0)&s.OFF,x=trial['data']['x'])
    held=g.sim_trial(truth,config['initializer'],item,7,411940+n.SCENARIOS.index(scenario))
    obs=g.A.observed_inputs(held['data'])
    held.update(phi=g.A.features(obs),observed=obs)
    return stream,dict(trials=[trial,*([None]*5),held],truth=truth,param=probe['param'],
                       true_gc=g.A.spectra(truth,config))


def result_metrics(out,model,stream,stop,config,decompose):
    truth=model.data['truth']
    arrays=out['arrays']
    A=j.vb.unpack(arrays['a'],5)
    gc=arrays['GC']
    row=out['recovery'][0]
    error=A-truth['A']
    active=truth['mask']&s.OFF
    precision=model.spec['map']
    active_norm=np.linalg.norm(truth['A'][:,active],axis=0)
    norms=np.linalg.norm(A[:,active],axis=0)
    lag_shape=A[:,active]/np.maximum(norms,1e-30)-truth['A'][:,active]/active_norm
    row.update(active_group_magnitude_bias=np.mean(norms-active_norm),active_group_lag_shape_RMSE=np.sqrt(np.mean(lag_shape**2)),
               R_relative_error=g.previous.relative(model.trials[0]['observed']['R'],truth['R']),
               Q_min_eigenvalue=model.q.min(),Q_max_eigenvalue=model.q.max(),
               Q_condition=model.q.max()/model.q.min())
    for label,mask in [('protected',active&(precision<600)),('unprotected',active&(precision==600))]:
        row[label+'_active_A_RMSE']=np.sqrt(np.mean(error[:,mask]**2)) if mask.any() else np.nan
    _,classes=st.truth_classes(stream,stop)
    out['classes']=[]
    for name,mask in classes.items():
        full=np.zeros_like(s.OFF)
        full[s.OFF]=mask
        if mask.any():
            out['classes'].append(dict(edge_class=name,edges=int(mask.sum()),A_RMSE=np.sqrt(np.mean(error[:,full]**2)),
                A_energy=np.sum(A[:,full]**2),GC_RMSE=np.sqrt(np.mean((gc[:,full]-arrays['truth_GC'][:,full])**2))
                if gc is not None else np.nan,GC_energy=np.sum(gc[:,full]**2) if gc is not None else np.nan))
    out['decomposition']=[]
    if decompose and gc is not None:
        for label,recur,process in [('truth',truth['A'],truth['Q']),('estimated',A,np.diag(model.q)),
                                    ('A_only',A,truth['Q']),('Q_only',truth['A'],np.diag(model.q))]:
            curve=g.A.spectra(dict(A=recur,Q=process),config)
            ap,auc=g.previous.greedy.ranking(active[s.OFF],np.trapezoid(curve[:,s.OFF],axis=0))
            out['decomposition'].append(dict(component=label,GC_AUPRC=ap,GC_AUROC=auc,
                GC_NRMSE=g.previous.relative(curve[:,s.OFF],arrays['truth_GC'][:,s.OFF])))


def fit(root,digest,config,item,scenario,stop,spec,decompose=False):
    g.A.verify_threads()
    label=f'{g.label(item)}_{scenario}_{stop:05d}_{spec["precision_sha256"][:20]}'
    def compute():
        stream,data=load_target(root,digest,config,item,scenario,stop)
        model=j.Fit(config,data,'estimated',spec)
        assert len(model.trials)==1
        progress=root/'progress'/f'{label}.json'
        last=0.
        def heartbeat(message):
            nonlocal last
            if (root/'_PAUSE_REQUESTED').exists():
                raise InterruptedError('41O stopped at the latest saved sweep block')
            if perf_counter()-last>=5:
                atomic_json(dict(stream=g.label(item),task=f'{scenario} {stop} {spec["method"]} {message}'),progress)
                last=perf_counter()
        state,history,seconds=k.rolling_fit(root,digest,model,label,config['budget'],heartbeat,config['block'])
        out=j.finish(model,item,state,history,seconds)
        result_metrics(out,model,stream,stop,config,decompose)
        q_error=out['recovery'][0]['Q_relative_error']
        for row in out['trajectory']:
            row['Q_relative_error']=q_error
        memory=psutil.Process().memory_info()
        out['runtime'][0]['peak_RSS']=getattr(memory,'peak_wset',memory.rss)
        checks=dict(target_y_sha256=data['trials'][0]['manifest']['y_sha256'],target_samples=len(model.trials[0]['phi']),
                    initial_A_sha256=j.array_hash(data['param']['A']),B_sha256=j.array_hash(model.b),
                    Q_sha256=j.array_hash(model.q))
        keys=('arrays','trajectory','recovery','runtime','classes','decomposition')
        return dict({key:out[key] for key in keys},checks=checks)
    unit(root,digest,label+'_FIT',compute)
    return label+'_FIT'


def registered_jobs(root,digest,config,items,checkpoints,methods,oracle=False):
    tasks={}
    assignments=[]
    for item in items:
        for scenario,stops in checkpoints.items():
            name=f'{g.label(item)}_{scenario}_STRUCTURE'
            record=j.i41.required(root,digest,name)
            for stop in stops:
                subset = (*methods,'ORACLE-TARGET-B20') if oracle and scenario=='N2-04' and stop==6000 else methods
                for method in subset:
                    spec = (j.specification(method,j.uniform(20,600),'uniform') if method=='UNIFORM-600'
                            else record['maps'][stop,method])
                    key = (g.label(item),scenario,stop,spec['precision_sha256'])
                    decompose=oracle and (scenario,stop) in (('N0',11000),('N2-04',6000))
                    tasks.setdefault(key,(root,digest,config,item,scenario,stop,spec,decompose))
                    assignments.append(dict(item,scenario=scenario,window_end=stop,method=method,
                                            precision_sha256=key[-1],key=key))
    return tasks,assignments

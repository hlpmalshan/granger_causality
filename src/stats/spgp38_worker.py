"""Bounded 38F baseline/reference/staged fit; original checkpoints remain read-only."""
from src.utils.spgp38_environment import configure
configure()
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
import psutil
from src.utils.restart38_environment import verify_threads
from src.utils.qshrink38_io import unit,atomic_json
from src.utils.opt38_io import save_checkpoint,flush_checkpoint,resumed_model,flush_tree
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.stats.gp_moment_meg_support import file_hash
from src.stats.intg38_support import baseline_checkpoint,checkpoint_record,core,read_parent
from src.stats.intg38_workflow import compare_model
from src.stats.spgp38_support import EROOT,M0,M1,M2,key
from src.ssm.intg38_model import make_model as dense_model,M0 as OLD0,M1 as OLD1
from src.ssm.spgp38_model import staged_model
from src.ssm.tempered_screen import frozen_screen_scores,make_support
from src.stats.spgp38_metrics import evaluate,cheap_checkpoint,spectral_energy
from src.stats.spgp38_lgc import evaluate as lgc
from src.stats.edge_uq_reporting import correlation
from src.stats.intg38_worker import ResourceStop
from src.ssm.hybrid_gp_refit import array_hash
from src.stats.spgp38_lgc_status import mark_skipped


def worker(request):
    job=json.loads(Path(request).read_text()); root,cache=Path(job['root']),Path(job['cache'])
    digest,cfg,spec,name=job['digest'],job['config'],job['spec'],job['name']
    model=safe=None; pools=[]; started=time.perf_counter()
    monitor=OptimizationMonitor(cache/'resources'/name,experiment='38F',sample=False,metadata=spec['meta'],status_path=cache/'logs'/(name+'_live.json'))
    control=cache/'logs'/(name+'_control.json')
    def guard():
        try:
            if psutil.Process(job['coordinator_pid']).create_time()!=job['coordinator_create_time']:
                raise ResourceStop('Coordinator PID changed')
        except psutil.NoSuchProcess:
            raise ResourceStop('Coordinator exited')
        if control.exists():
            raise ResourceStop(json.loads(control.read_text())['reason'])
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:
            raise ResourceStop('Hard work-unit wall limit')

    def checkpoint(current,force=False):
        nonlocal safe
        safe=copy.deepcopy(current.__getstate__())
        boundary=bool(current.history_ and current.history_[-1].get('stage_boundary'))
        if force or current.n_iter_%10==0 or current.converged_ or boundary:
            if not current.checkpoint_metrics_ or current.checkpoint_metrics_[-1]['iteration']!=current.n_iter_:
                row=cheap_checkpoint(current,data)
                if boundary:
                    evaluation=evaluate(current,data,cfg,rule)
                    row.update({k:evaluation['row_38f'][k] for k in ('GC_NRMSE','GC_AUPRC','FP_GC_MASS_FRACTION','FP_GC_ENERGY_Q95')})
                current.checkpoint_metrics_.append(row)
            safe=copy.deepcopy(current.__getstate__())
            save_checkpoint(current,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
        atomic_json(dict(iteration=current.n_iter_,stage=getattr(current,'stage_index_',None),converged=bool(current.converged_)),cache/'logs'/(name+'_progress.json'))
        guard()

    def screen(anchor):
        raw=anchor.smooth(data['y'],data['u'],anchor.A_mean_matrices_)
        stats=raw['sufficient_statistics']
        values=frozen_screen_scores(anchor.alpha_mean_,stats['S_zz'],stats['S_zx'])
        support=make_support(anchor.alpha_mean_,np.asarray(anchor.A_mean_matrices_),values,rule,file_hash(root/'frozen_screen_rule.json'))
        return dict(support=support,scores=values,anchor_iteration=anchor.n_iter_,meta=spec['meta'],truth_used_in_selection=False)

    def lgc_result(x):
        identity=dict(x_SHA256=array_hash(np.asarray(x)),u_SHA256=array_hash(data['u']),prehistory_SHA256=array_hash(data['input_prehistory']))
        def target_cache(target,calculate):
            value=unit(root,digest,f'LC_{name}_{target:02d}',lambda:dict(identity=identity,rows=calculate()))
            if value['identity']!=identity:
                raise ValueError('LGC target checkpoint state/input mismatch')
            return value['rows']
        def progress(done,total):
            iteration=0 if model is None else model.n_iter_
            atomic_json(dict(iteration=f'{iteration} LGC {done}/{total}',phase='LGC'),cache/'logs'/(name+'_progress.json'))
        return lgc(x,data,cfg,guard,target_cache,progress)

    try:
        pools=verify_threads()
        for path,sha in cfg['implementation_hashes'].items():
            if file_hash(path)!=sha:
                raise ValueError('38F source changed: '+path)
        data=unit(root,digest,spec['data_name'])['data']; rule=json.loads((root/'frozen_screen_rule.json').read_text())
        kind=spec['kind']; k=spec['case_key']
        if kind=='TRUE_LGC':
            if not cfg.get('lgc_enabled',False):
                raise ValueError('LGC is disabled by the revised protocol')
            value=lgc_result(data['x']); value.update(meta=spec['meta'])
            result=value
        elif kind=='REUSE_DENSE':
            saved=read_parent(EROOT,'GP_'+k)
            energy,edges,matrix=spectral_energy(saved['A'],saved['Q'],data,cfg,unit(root,digest,'S_'+k)['support']['retained'])
            result={**saved,'row':{**saved['row'],**energy},'edge_gc':edges,'gc_energy':matrix}
        else:
            model=resumed_model(cache,root,digest,name)
            identity={k:spec.get(k) for k in ('kind','data_name','eta','baseline_name')}
            if model is None:
                if kind in ('REUSE_BASELINE','SCREEN_CHECK'):
                    n,rep,rho=spec['meta']['network_seed'],spec['meta']['replicate'],spec['meta']['rho_u']
                    path=baseline_checkpoint(n,rep,rho); rec=checkpoint_record(path)
                    model=load_model(path,rec['configuration_digest']); compare_model(model,core(n,rep,rho))
                    model.checkpoint_metrics_=[]
                elif kind=='STAGED':
                    support=unit(root,digest,'S_'+k)['support']
                    if spec.get('anchor_path'):
                        anchor=load_model(spec['anchor_path'],spec['anchor_digest'])
                    else:
                        anchor=load_model(root/'checkpoints'/(spec['baseline_name']+'.pkl'),digest)
                    model=staged_model(anchor,support,spec['eta'],cfg,monitor,guard)
                else:
                    model=dense_model(data,OLD0 if kind=='BASELINE' else OLD1,cfg,'Q_FIX_010',monitor,guard=guard)
                    model.checkpoint_metrics_=[]
                model.fit_identity_=identity
            elif model.fit_identity_!=identity:
                raise ValueError('Resumed fit identity changed')
            model.attach_monitor(monitor,name,guard); monitor.model=model
            if kind not in ('REUSE_BASELINE','SCREEN_CHECK'):
                model.fit_latent(data['y'],data['u'],checkpoint,step_limit=spec.get('preflight_step_limit'))
                checkpoint(model,True)
            else:
                save_checkpoint(model,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
            if kind in ('BASELINE','REUSE_BASELINE','SCREEN_CHECK'):
                if not model.converged_:
                    raise ValueError('IND baseline did not converge; cannot construct specified screen')
                unit(root,digest,'S_'+k,lambda:screen(model))
            support=unit(root,digest,'S_'+k)
            evaluation=evaluate(model,data,cfg,rule,screen=None if support is None else support['support']['retained'])
            result={**evaluation,'row':evaluation['row_38f'],'history':model.history_,
                'checkpoint_metrics':model.checkpoint_metrics_,'q_trace':model.qshrink_trace_,
                'stage_endpoints':getattr(model,'stage_endpoints_',[]),
                'completed':bool(model.converged_ or model.n_iter_>=cfg['maximum_iterations'])}
            if kind=='SCREEN_CHECK':
                result['completed']=True
        if kind!='TRUE_LGC' and cfg.get('lgc_enabled',False):
            evaluation=lgc_result(result['smoothed_mean'])
            result['row'].update(evaluation['row'])
            result['row']['LGC_vs_integrated_GC_Spearman']=correlation(evaluation['scores'][~np.eye(len(data['Q']),dtype=bool)],
                result['gc_energy'][~np.eye(len(data['Q']),dtype=bool)],rank=True)
            look={(r['target'],r['source']):r for r in evaluation['edges']}
            result['edge_gc']=[dict(r,**{k:v for k,v in look[(r['target'],r['source'])].items() if k not in ('target','source')}) for r in result['edge_gc']]
        if kind!='TRUE_LGC':
            if not cfg.get('lgc_enabled',False):
                mark_skipped(result)
            result['row'].update(spec['meta'],runtime_seconds=job['elapsed_before']+time.perf_counter()-started,
                iterations=result['row']['n_iter'],reused=kind.startswith('REUSE'))
            result.update(meta=spec['meta'],completed=result.get('completed',True))
        guard()
        atomic_json(dict(**spec['meta'],wall_seconds=job['elapsed_before']+time.perf_counter()-started,CPU_seconds=time.process_time(),
            configuration_digest=digest,peak_RAM_bytes=monitor.peak_self_rss),root/'logs'/(name+'_cost.json'))
        unit(root,digest,name,lambda:result)
    except BaseException as error:
        failure=dict(category='RESOURCE_STOP' if isinstance(error,ResourceStop) else 'NUMERICAL_FAILURE' if isinstance(error,(np.linalg.LinAlgError,FloatingPointError)) else 'WORKER_FAILURE',reason=str(error),exception=type(error).__name__)
        if model is not None and safe is not None:
            try:
                model.__dict__.clear(); model.__dict__.update(safe); model.attach_monitor(monitor,name,None)
                save_checkpoint(model,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
            except OSError as secondary:
                failure['secondary_checkpoint_error']=str(secondary)
        atomic_json(failure,cache/'logs'/(name+'_failure.json')); print('SPGP_FAILURE='+json.dumps(failure),file=sys.stderr,flush=True)
        raise
    finally:
        monitor.finalize(); flush_tree(cache/'resources'/name,root/'resources'/name)
        atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))


if __name__=='__main__':
    worker(sys.argv[1])

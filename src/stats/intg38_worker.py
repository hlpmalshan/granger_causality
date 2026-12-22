"""Isolated bounded integrated fit with native atomic iteration checkpoints."""
from src.utils.intg38_environment import configure
configure()
import copy
import json
import os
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
from src.ssm.intg38_model import make_model
from src.stats.intg38_metrics import checkpoint_metrics,evaluate


class ResourceStop(RuntimeError):
    pass


def worker(request):
    job=json.loads(Path(request).read_text()); root,cache=Path(job['root']),Path(job['cache'])
    digest,config,spec,name=job['digest'],job['config'],job['spec'],job['name']
    model=safe=None; pools=[]; started=time.perf_counter()
    monitor=OptimizationMonitor(cache/'resources'/name,experiment='38E',sample=False,
        metadata=spec['meta'],status_path=cache/'logs'/(name+'_live.json'))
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
        if force or current.n_iter_%10==0 or current.converged_:
            if not current.checkpoint_metrics_ or current.checkpoint_metrics_[-1]['iteration']!=current.n_iter_:
                row,_,_=checkpoint_metrics(current,data,config,rule)
                current.checkpoint_metrics_.append(row)
            safe=copy.deepcopy(current.__getstate__())
            save_checkpoint(current,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
        atomic_json(dict(iteration=current.n_iter_,converged=bool(current.converged_)),cache/'logs'/(name+'_progress.json'))
        guard()

    try:
        pools=verify_threads()
        for path,sha in config['implementation_hashes'].items():
            if file_hash(path)!=sha:
                raise ValueError('38E implementation changed: '+path)
        data=unit(root,digest,spec['data_name'])['data']
        rule=json.loads((root/'frozen_screen_rule.json').read_text())
        identity={k:spec[k] for k in ('data_name','method','q_method')}
        model=resumed_model(cache,root,digest,name)
        if model is None:
            if spec.get('replay_checkpoint'):
                model=load_model(spec['replay_checkpoint'],spec['replay_digest'])
                model.checkpoint_metrics_=[]
            else:
                model=make_model(data,spec['method'],config,spec['q_method'],monitor,guard=guard)
                model.checkpoint_metrics_=[]
            model.fit_identity_=identity
        elif model.fit_identity_!=identity:
            raise ValueError('Resumed fit identity changed')
        model.attach_monitor(monitor,name,guard); monitor.model=model
        model.fit_latent(data['y'],data['u'],checkpoint,step_limit=spec.get('preflight_step_limit'))
        checkpoint(model,True)
        result=evaluate(model,data,config,rule)
        result.update(A=np.asarray(model.A_mean_matrices_),Q=model.Q.copy(),alpha=model.alpha_mean_.copy(),
            history=model.history_,q_trace=model.qshrink_trace_,checkpoint_metrics=model.checkpoint_metrics_,
            source_B_changes=model.source_B_trace_,joint_solver_diagnostics=model.joint_solver_trace_,
            projection_diagnostics=model.projection_trace_,smoothed_mean=model.smoothed_state_mean_.copy(),
            data_name=spec['data_name'],meta=spec['meta'],
            completed=bool(model.converged_ or model.n_iter_>=config['maximum_iterations']))
        result['row'].update(spec['meta'],runtime_seconds=job['elapsed_before']+time.perf_counter()-started,
            iterations=model.n_iter_,completed=result['completed'])
        guard()
        atomic_json(dict(**spec['meta'],configuration_digest=digest,wall_seconds=job['elapsed_before']+time.perf_counter()-started,
            CPU_seconds=time.process_time(),peak_RAM_bytes=monitor.peak_self_rss),root/'logs'/(name+'_cost.json'))
        unit(root,digest,name,lambda:result)
    except BaseException as error:
        failure=dict(category='RESOURCE_STOP' if isinstance(error,ResourceStop) else
            'NUMERICAL_FAILURE' if isinstance(error,(np.linalg.LinAlgError,FloatingPointError)) else 'WORKER_FAILURE',
            reason=str(error),exception=type(error).__name__)
        if model is not None and safe is not None:
            try:
                model.__dict__.clear(); model.__dict__.update(safe); model.attach_monitor(monitor,name,None)
                save_checkpoint(model,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
            except OSError as secondary:
                failure['secondary_checkpoint_error']=str(secondary)
        atomic_json(failure,cache/'logs'/(name+'_failure.json'))
        print('INTG_FAILURE='+json.dumps(failure),file=sys.stderr,flush=True)
        raise
    finally:
        monitor.finalize(); flush_tree(cache/'resources'/name,root/'resources'/name)
        atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))


if __name__=='__main__':
    worker(sys.argv[1])

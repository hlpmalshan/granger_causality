"""Serial isolated pilot jobs; completed work is reused and budgets survive restarts."""
from src.utils.opt38_environment import configure
configure()
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import numpy as np
import psutil
from src.stats.opt38_support import configuration,parent_unit,parent_configuration,hard_model,ALPHA_THRESHOLDS,parent_fit
from src.utils.opt38_io import artifact,save_checkpoint,flush_checkpoint,resumed_model,flush_tree
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.compact84_monitor import fresh_tree_rss
from src.stats.oracle_boundary_support import exclusive_run
from src.ssm.bq38_model import make_model
from src.ssm.opt38_optimizer import fit_optimized,converged
from src.stats.opt38_metrics import alpha_diagnostic
from src.ssm.hybrid_gp_refit import array_hash


class ControlledStop(RuntimeError):
    pass


def threshold_key(value):
    return format(value,'.8g').replace('.','p')


def new_model(spec,data,monitor,warm_model=None):
    if spec.get('start_artifact'):
        raise ValueError('Artifact model starts must be resolved by the worker')
    support=parent_unit(spec['support_name'])['support'] if spec.get('support_name') else None
    warm=warm_model if warm_model is not None else parent_fit(spec['warm_parent'])['model'] if spec.get('warm_parent') else None
    if warm is not None and support is not None:
        support=copy.deepcopy(support)
        support['initial_A']=np.asarray(warm.A_mean_matrices_)*support['retained'][None,:,:]
        support['initial_alpha']=warm.alpha_mean_.copy()
        support['initial_A_SHA256']=array_hash(support['initial_A'])
        support['initial_alpha_SHA256']=array_hash(support['initial_alpha'])
    model=make_model(data,spec['method'],spec['cell'],parent_configuration(),monitor,support)
    if warm is not None:
        if model.estimate_B_:
            model.B_matrices=list(np.asarray(warm.B_matrices).copy())
            model.B_initial_matrices_=np.asarray(model.B_matrices).copy()
        if model.estimate_Q_:
            model.Q=warm.Q.copy()
            model.Q_initial_=model.Q.copy()
    return model


def worker(path):
    request=json.loads(Path(path).read_text())
    root,cache=Path(request['root']),Path(request['cache'])
    digest,name,spec=request['digest'],request['name'],request['spec']
    if configuration()!=request['config']:
        raise ValueError('38A-OPT worker source/numerical configuration mismatch')
    data=parent_unit(spec['data_name'])['data']
    resource=cache/'resources'/(name+'_'+uuid.uuid4().hex[:10])
    monitor=OptimizationMonitor(resource,experiment='38A-OPT',sample=False,
        status_path=cache/'monitor_live.json',publish_interval=5.,metadata=dict(method=spec['method'],cell=spec['cell'],job=name))
    model=resumed_model(cache,root,digest,name)
    already_converged=model is not None and bool(model.converged_)
    if model is None:
        if spec.get('hard_case'):
            model=hard_model(spec['hard_case'])
        elif spec.get('start_artifact'):
            model=artifact(root,digest,spec['start_artifact'])['model']
        else:
            warm=artifact(root,digest,spec['warm_artifact'])['model'] if spec.get('warm_artifact') else None
            model=new_model(spec,data,monitor,warm)
        origin=getattr(model,'n_iter_',0)
        model._opt38_state=dict(origin_iteration=origin,origin_smoother_calls=getattr(model,'actual_smoother_calls_',0),
            origin_numerical_seconds=getattr(model,'fit_wall_seconds_',0.),origin_CPU_seconds=getattr(model,'fit_CPU_seconds_',0.),
            previous_alpha=getattr(model,'alpha_mean_',None),trace=[],inner_trace=[],alpha_diagnostics=[],offending_groups=[],
            snapshots=[],checkpoint_seconds=0.,number_checkpoint_writes=0,total_inner_cycles=0,inner_rejections=0,
            specification_digest=configuration_digest(spec))
    state=model._opt38_state
    if state['specification_digest']!=configuration_digest(spec):
        raise ValueError('Resumed optimizer protocol differs from its checkpoint')
    safe=None
    control=cache/'logs'/(name+'_control.json')
    def guard():
        if control.exists():
            raise ControlledStop(json.loads(control.read_text())['reason'])
        if request['elapsed_before']+time.perf_counter()-request['started']>request['config']['limits']['wall_seconds']:
            raise ControlledStop('hard wall time')
    model.attach_monitor(monitor,spec['method'],guard)
    monitor.model=model
    def persist(force=False):
        if not force and model.n_iter_%spec.get('checkpoint_interval',10):
            return
        start=time.perf_counter()
        state['number_checkpoint_writes']+=1
        save_checkpoint(model,cache,root,digest,name)
        if force or model.n_iter_%10==0:
            flush_checkpoint(cache,root,digest,name)
            state['number_durable_checkpoint_flushes']=state.get('number_durable_checkpoint_flushes',0)+1
        state['checkpoint_seconds']+=time.perf_counter()-start
        atomic_csv(state['trace'],cache/'logs'/(name+'_trace.csv'))
        atomic_json(dict(iteration=model.n_iter_,outer_iteration=model.n_iter_-state['origin_iteration'],
            converged=bool(model.converged_)),cache/'logs'/(name+'_progress.json'))
    def callback(current):
        nonlocal safe
        if current.history_:
            off=~np.eye(current.n_states,dtype=bool)
            selected=off.copy()
            if current.active_sources is not None:
                selected[:]=False
                for target,sources in enumerate(current.active_sources):
                    selected[target,sources]=True
                selected&=off
            if (not np.all(np.isfinite(current.A_mean_matrices_)) or
                not np.all(np.isfinite(current.B_matrices)) or not np.all(np.isfinite(current.Q)) or
                not np.array_equal(current.Q,np.diag(np.diag(current.Q))) or not np.all(np.diag(current.Q)>0) or
                not np.all(np.isfinite(current.alpha_mean_[selected])&(current.alpha_mean_[selected]>0)) or
                not np.all(np.isfinite(current.smoothed_state_mean_))):
                raise FloatingPointError('Nonfinite or invalid scientific state at complete-iteration boundary')
            row=current.history_[-1]
            if current.n_iter_>state['origin_iteration'] and (not state['trace'] or state['trace'][-1]['iteration']!=current.n_iter_):
                calls=getattr(current,'actual_smoother_calls_',0)-state['origin_smoother_calls']
                trace={**row,'iteration':current.n_iter_,'outer_iteration':current.n_iter_-state['origin_iteration'],
                    'inner_iteration':row.get('inner_iteration',1),'A_change':row['A_relative_change'],
                    'alpha_change':row['alpha_relative_change'],'B_change':row.get('B_relative_change',0.),
                    'Q_change':row.get('Q_relative_change',0.),'likelihood_change':row['observed_log_likelihood_relative_change'],
                    'objective':row['ELBO'],'spectral_radius':row['spectral_radius_before_projection'],
                    'kalman_calls':calls,'rts_calls':calls,'posterior_moment_computations':calls,
                    'cumulative_CPU_seconds':current.fit_CPU_seconds_-state['origin_CPU_seconds'],
                    'cumulative_wall_seconds':current.fit_wall_seconds_-state['origin_numerical_seconds']}
                previous_time=state['trace'][-1]['cumulative_wall_seconds'] if state['trace'] else 0.
                trace['iteration_wall_seconds']=trace['cumulative_wall_seconds']-previous_time
                state['trace'].append(trace)
                previous=state['previous_alpha']
                if previous is not None:
                    diagnostics,group=alpha_diagnostic(current,previous,data['mask'],current.n_iter_)
                    if diagnostics:
                        state['alpha_diagnostics'].append(diagnostics)
                        state['offending_groups'].append(group)
            state['previous_alpha']=current.alpha_mean_.copy()
            if current.n_iter_ in spec.get('save_milestones',[]):
                artifact(root,digest,f'{name}_iteration_{current.n_iter_}',lambda:dict(model=current))
            for tau in (*ALPHA_THRESHOLDS,5e-5):
                for rule in ('alpha','composite'):
                    key=f'{name}_{rule}_{threshold_key(tau)}'
                    already=any(r['snapshot']==key for r in state['snapshots'])
                    reached=(row['alpha_relative_change']<=tau if rule=='alpha' else converged(row,current,tau))
                    if not already and reached:
                        state['snapshots'].append(dict(snapshot=key,rule=rule,alpha_tolerance=tau,
                            iteration=current.n_iter_,outer_iteration=current.n_iter_-state['origin_iteration']))
                        artifact(root,digest,key,lambda:dict(model=current,snapshot=state['snapshots'][-1]))
        # Keep a complete in-memory boundary for a stop raised inside RTS or a
        # conditional cycle. It is restored before mandatory termination save.
        safe=copy.deepcopy(current.__getstate__())
        persist(force=bool(current.converged_))
        guard()
    started=time.perf_counter()
    try:
        if hasattr(model,'history_'):
            callback(model)
        with monitor.stage('FIT'):
            if already_converged:
                pass
            elif spec['optimizer']=='original':
                model.max_iter=spec['target_iteration']
                model.converged_=False
                model.fit_latent(data['y'],data['u'],callback)
            else:
                fit_optimized(model,data['y'],data['u'],spec.get('inner',1),spec['tau_alpha'],
                    spec.get('budget',1200),callback,use_squarem=spec.get('squarem',False),patience=spec.get('patience',False))
        persist(force=True)
        calls=getattr(model,'actual_smoother_calls_',0)-state['origin_smoother_calls']
        numerical=model.fit_wall_seconds_-state['origin_numerical_seconds']
        cost=dict(outer_iterations=model.n_iter_-state['origin_iteration'],kalman_calls=calls,rts_calls=calls,
            posterior_moment_computations=calls,total_inner_CM_cycles=state['total_inner_cycles'] or model.n_iter_-state['origin_iteration'],
            numerical_fit_wall_seconds=numerical,numerical_CPU_seconds=model.fit_CPU_seconds_-state['origin_CPU_seconds'],
            checkpoint_seconds=state['checkpoint_seconds'],telemetry_seconds=monitor.telemetry_seconds,
            number_checkpoint_writes=state['number_checkpoint_writes'],number_monitor_writes=monitor.monitor_writes,
            number_durable_checkpoint_flushes=state.get('number_durable_checkpoint_flushes',0),
            number_file_lock_retries=0,live_status_lock_failures=monitor.live_status_write_failures,
            inner_rejections=state['inner_rejections'],converged=bool(model.converged_),
            failure=getattr(model,'opt38_failure_',None),worker_wall_seconds=time.perf_counter()-started,
            **{k:state.get(k,0) for k in ('squarem_proposed','squarem_accepted','squarem_rejected','fallback_count')})
        artifact(root,digest,name,lambda:dict(model=model,cost=cost,spec=spec))
    except ControlledStop as error:
        if safe is not None:
            model.__dict__.clear()
            model.__dict__.update(safe)
            state=model._opt38_state
            model.attach_monitor(monitor,spec['method'],None)
            persist(force=True)
        atomic_json(dict(reason=str(error),checkpoint_retained=True),cache/'logs'/(name+'_failure.json'))
        raise
    finally:
        monitor.finalize()
        try:
            flush_tree(resource,root/'resources'/resource.name)
        except Exception as error:
            print('38A-OPT optional profiling copy deferred: '+str(error),flush=True)


def run_job(root,cache,digest,config,name,spec,progress):
    existing=artifact(root,digest,name)
    if existing is not None:
        if existing['spec']!=spec:
            raise ValueError('Completed optimizer specification changed')
        costs=Path(root)/'logs'/(name+'_cost.json')
        if costs.exists():
            existing['cost'].update(json.loads(costs.read_text()))
        return existing
    clock=Path(root)/'logs'/(name+'_clock.json')
    previous=json.loads(clock.read_text()) if clock.exists() else {}
    if previous and previous['configuration_digest']!=digest:
        raise ValueError('Optimizer resource budget configuration mismatch')
    if (Path(root)/'GRACEFUL_STOP.json').exists():
        raise ControlledStop('user requested graceful stop')
    local=Path(cache)
    control=local/'logs'/(name+'_control.json')
    control.unlink(missing_ok=True)
    start=time.perf_counter()
    cpu_start=time.process_time()
    elapsed_before=previous.get('wall_seconds',0.)
    job=dict(root=str(root),cache=str(cache),digest=digest,config=config,name=name,spec=spec,
        started=start,elapsed_before=elapsed_before)
    request=local/'logs'/(name+'_request.json')
    atomic_json(job,request)
    peak=previous.get('peak_RAM_bytes',0)
    log=Path(root)/'logs'/(name+'.log')
    failure=None
    last_flush=-float('inf')
    parent_resources=local/'resources'/(name+'_supervisor_'+uuid.uuid4().hex[:10])
    with OptimizationMonitor(parent_resources,experiment='38A-OPT',sampling_interval=5.,heartbeat_seconds=60.,
        heartbeat=getattr(progress,'heartbeat',None),status_path=local/'monitor_live.json',follow_status=True) as supervisor, \
        log.open('a',encoding='utf8') as output,supervisor.stage('METHOD_WORK_UNIT',method=spec['method'],cell=spec['cell']):
        process=subprocess.Popen([sys.executable,'-u','-m','src.stats.opt38_jobs',str(request)],
            stdout=output,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        try:
            while process.poll() is None:
                elapsed=elapsed_before+time.perf_counter()-start
                peak=max(peak,fresh_tree_rss(psutil.Process()))
                limits=config['limits']
                reason=('hard wall time' if elapsed>limits['wall_seconds'] else 'hard RAM cap' if peak>limits['RAM_bytes']
                    else 'checkpoint disk reserve' if min(shutil.disk_usage(root).free,shutil.disk_usage(cache).free)<limits['disk_reserve_bytes']
                    else 'user requested graceful stop' if (Path(root)/'GRACEFUL_STOP.json').exists() else None)
                if reason:
                    failure=reason
                    atomic_json({'reason':reason},control)
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        process.wait(timeout=10)
                    break
                status=local/'logs'/(name+'_progress.json')
                try:
                    current=json.loads(status.read_text())
                except (OSError,ValueError):
                    current={}
                progress.set(f'{name} outer {current.get("outer_iteration",0)} i{current.get("iteration",0)}')
                if time.perf_counter()-last_flush>=10:
                    atomic_json(dict(configuration_digest=digest,wall_seconds=elapsed,peak_RAM_bytes=peak),clock)
                    last_flush=time.perf_counter()
                time.sleep(.5)
        except BaseException:
            atomic_json({'reason':'supervisor interrupted'},control)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)
            raise
    elapsed=elapsed_before+time.perf_counter()-start
    atomic_json(dict(configuration_digest=digest,wall_seconds=elapsed,peak_RAM_bytes=peak,reason=failure),clock)
    try:
        flush_tree(parent_resources,Path(root)/'resources'/parent_resources.name)
    except Exception as error:
        print('38A-OPT optional supervisor profiling copy deferred: '+str(error),flush=True)
    if failure or process.returncode:
        detail=log.read_text(encoding='utf8',errors='replace')[-1800:]
        raise ControlledStop(f'{name}: {failure or "worker failure"}; checkpoint retained. '+detail)
    result=artifact(root,digest,name)
    if result is None:
        raise ValueError('Worker exited without a committed result')
    result['cost'].update(actual_process_wall_seconds=elapsed,peak_RAM_bytes=peak,
        operational_overhead_fraction=(elapsed-result['cost']['numerical_fit_wall_seconds'])/max(elapsed,1e-12),
        number_file_lock_retries=log.read_text(encoding='utf8',errors='replace').count('Windows sharing lock; retry'),
        supervisor_telemetry_seconds=supervisor.telemetry_seconds,coordinator_CPU_seconds=time.process_time()-cpu_start)
    worker_CPU=0.
    for summary in (local/'resources').glob(name+'_*/session_summary.json'):
        if '_supervisor_' in summary.parent.name:
            continue
        record=json.loads(summary.read_text())
        final=record.get('final_process',{})
        worker_CPU+=float(final.get('cpu_user_seconds',0))+float(final.get('cpu_system_seconds',0))
    result['cost']['actual_worker_CPU_seconds']=worker_CPU
    atomic_json(result['cost'],Path(root)/'logs'/(name+'_cost.json'))
    return result


if __name__=='__main__':
    request_path=Path(sys.argv[1])
    request=json.loads(request_path.read_text())
    with exclusive_run(Path(request['cache'])/'checkpoints'/(request['name']+'_RUNNING.lock')):
        worker(request_path)

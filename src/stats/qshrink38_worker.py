"""Isolated shrinkage work units with exact safe-boundary checkpoints."""
from src.utils.qshrink38_environment import configure
configure()
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
import psutil
from src.stats.qshrink38_support import configuration
from src.utils.restart38_environment import verify_threads
from src.utils.qshrink38_io import atomic_json,unit
from src.utils.opt38_io import save_checkpoint,flush_checkpoint,resumed_model,flush_tree
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.stats.gp_moment_meg_support import file_hash
from src.stats.oracle_boundary_support import exclusive_run
from src.ssm.qshrink38_model import make_model,convert_model
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.ssm.tempered_screen import frozen_screen_scores
from src.stats.qshrink38_metrics import evaluate
configure()


class ResourceStop(RuntimeError):
    pass


class CoordinatorLost(RuntimeError):
    pass


def pack_fit(model,data,support,spec):
    raw=model.smooth(data['y'],data['u'],model.A_mean_matrices_)
    stats=model._compute_posterior_sufficient_statistics(raw,data['u'])
    state=model.qshrink_run_state_
    result=dict(A=np.asarray(model.A_mean_matrices_),B=np.asarray(model.B_matrices),Q=model.Q.copy(),
        B_initial=model.B_initial_matrices_,Q_initial=model.Q_initial_,alpha_mean=model.alpha_mean_.copy(),
        state_mean=model.smoothed_state_mean_.copy(),filtered_state_mean=model.filtered_state_mean_.copy(),
        raw_moments=stats['raw_moments'],final_sufficient_statistics={k:stats[k] for k in ('S_zz','S_zx')},
        condition_number_SUU=float(np.linalg.cond(stats['raw_moments']['S_UU'])),epsilon_B=model.history_[-1].get('epsilon_B',0.),
        Q_floor_activations=model.Q_floor_activations_,Q_floor_repeated_suspicious=len(model.Q_floor_activations_)>=2,
        source='38A_QSHRINK_'+('common_start' if spec.get('source_checkpoint') else 'from_scratch'),
        retained=np.ones((model.n_states,model.n_states),bool) if support is None else support['retained'],
        n_iter=model.n_iter_,converged=bool(model.converged_),history=model.history_,last_iteration=model.history_[-1],
        final_radius=var_companion_spectral_radius(model.A_mean_matrices_),continued_beyond_600=model.n_iter_>600,
        support_SHA256=getattr(model,'support_SHA256_',None),initialization_hashes=getattr(model,'initialization_hashes_',None),
        actual_smoother_calls=getattr(model,'actual_smoother_calls_',0)-state['origin_smoother_calls'],
        component_seconds={k:v-state['origin_components'].get(k,0.) for k,v in model.component_seconds_.items()},
        fit_numerical_wall_seconds=model.fit_wall_seconds_-state['origin_wall'],
        fit_numerical_CPU_seconds=model.fit_CPU_seconds_-state['origin_CPU'],origin_iteration=state['origin_iteration'],
        q_method=model.q_method_,q_trace=model.qshrink_trace_,initial_observed_likelihood=model.qshrink_initial_likelihood_,
        E_profiles=model.restart38_E_profiles_,solver_fallbacks=model.restart38_solver_fallbacks_,
        failure_category=None if model.converged_ or spec.get('proxy') else 'SCIENTIFIC_CONVERGENCE_FAILURE',
        finite_proxy_trajectory=bool(spec.get('proxy') and not model.converged_))
    if spec['method']=='IND-DENSE':
        result['screen_values']=frozen_screen_scores(result['alpha_mean'],stats['S_zz'],stats['S_zx'])
    return result


def failure_category(error):
    if isinstance(error,ResourceStop):
        return 'RESOURCE_STOP'
    if isinstance(error,(np.linalg.LinAlgError,FloatingPointError)):
        return 'NUMERICAL_LINEAR_ALGEBRA_FAILURE'
    if isinstance(error,OSError):
        return 'CONTROL_FILE_IO_FAILURE'
    return 'WORKER_FAILURE'


def worker(path):
    job=json.loads(Path(path).read_text()); root,cache=Path(job['root']),Path(job['cache'])
    name,digest,spec=job['name'],job['digest'],job['spec']
    model=None; safe=None; primary=None; pools=[]
    monitor=OptimizationMonitor(cache/'resources'/name,experiment='38A-QSHRINK',sample=False,metadata=spec['meta'],
        status_path=cache/'logs'/(name+'_live.json'))
    control=cache/'logs'/(name+'_control.json')
    def guard():
        if job.get('coordinator_pid'):
            try:
                coordinator=psutil.Process(job['coordinator_pid'])
                if coordinator.create_time()!=job['coordinator_create_time']:
                    raise CoordinatorLost('Coordinator PID was reused; saving the last complete iteration')
            except psutil.NoSuchProcess:
                raise CoordinatorLost('Coordinator exited; saving the last complete iteration')
        if control.exists():
            raise ResourceStop(json.loads(control.read_text())['reason'])
        if job['elapsed_before']+time.perf_counter()-job['started']>job['remaining_wall_seconds']:
            raise ResourceStop('hard work-unit wall limit')
    def checkpoint(current,force=False):
        nonlocal safe
        safe=copy.deepcopy(current.__getstate__())
        if force or current.n_iter_%10==0 or current.converged_ or control.exists():
            save_checkpoint(current,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
        try:
            atomic_json(dict(iteration=current.n_iter_,converged=bool(current.converged_)),cache/'logs'/(name+'_progress.json'))
        except OSError:
            pass
        guard()
    try:
        if configuration()!=job['config']:
            raise ValueError('QSHRINK worker source/numerical configuration changed')
        pools=verify_threads()
        for path,sha in spec['input_hashes'].items():
            if file_hash(path)!=sha:
                raise ValueError('Committed scientific input changed: '+path)
        data=unit(root,digest,spec['data_name'])['data']
        support=unit(root,digest,spec['support_name'])['support'] if spec.get('support_name') else None
        if spec['kind']=='fit':
            model=resumed_model(cache,root,digest,name)
            if model is None and spec.get('source_checkpoint'):
                source=load_model(spec['source_checkpoint'],spec['source_digest'])
                model=convert_model(source,spec['q_method'],monitor,guard,spec.get('maximum',1600))
            elif model is None:
                model=make_model(data,spec['method'],spec['meta']['cell'],job['config'],spec['q_method'],monitor,support,guard,
                    spec.get('q_start',.5),spec.get('maximum',1600))
            else:
                model.attach_monitor(monitor,name,guard)
            if model.cell_!=spec['meta']['cell'] or model.q_method_!=spec['q_method'] or model.qshrink_max_iterations_!=spec.get('maximum',1600):
                raise ValueError('Resumed cell/Q estimator/iteration budget mismatch')
            if not hasattr(model,'qshrink_run_state_'):
                model.qshrink_run_state_=dict(origin_wall=getattr(model,'fit_wall_seconds_',0.),origin_CPU=getattr(model,'fit_CPU_seconds_',0.),
                    origin_components=dict(model.component_seconds_),origin_smoother_calls=getattr(model,'actual_smoother_calls_',0),
                    origin_iteration=getattr(model,'n_iter_',0))
                model.restart38_E_profiles_=[]
            if support is not None:
                if not all(np.array_equal(a,b) for a,b in zip(model.active_sources,support['sources'])) or model.initialization_hashes_!=dict(A=support['initial_A_SHA256'],alpha=support['initial_alpha_SHA256']):
                    raise ValueError('Refit support or historical A/alpha initialization changed')
                model.support_SHA256_=file_hash(root/'artifacts'/(spec['support_name']+'.pkl'))
            monitor.model=model
            if hasattr(model,'history_'):
                checkpoint(model,True)
            model.fit_latent(data['y'],data['u'],checkpoint)
            checkpoint(model,True)
            result=pack_fit(model,data,support,spec)
        elif spec['kind']=='evaluate':
            result=evaluate(data,unit(root,digest,spec['fit_name']),spec['meta'],unit(root,digest,spec['truth_name']),job['config'],monitor)
        else:
            raise ValueError('Unsupported QSHRINK work unit')
        guard()
        atomic_json(dict(**spec['meta'],configuration_digest=digest,wall_seconds=job['elapsed_before']+time.perf_counter()-job['started'],
            CPU_seconds=time.process_time(),peak_RAM_bytes=monitor.peak_self_rss,resource_status='WITHIN_CAPS',
            components_current=result.get('component_seconds',{}),failure_kind=result.get('failure_category')),root/'logs'/(name+'_cost.json'))
        unit(root,digest,name,lambda:result)
    except BaseException as error:
        primary=dict(category=failure_category(error),reason=str(error),exception=type(error).__name__)
        if model is not None and safe is not None:
            try:
                model.__dict__.clear(); model.__dict__.update(safe); model.attach_monitor(monitor,name,None)
                save_checkpoint(model,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
            except OSError as secondary:
                primary['secondary_checkpoint_error']=str(secondary)
        print('QSHRINK_FAILURE='+json.dumps(primary),file=sys.stderr,flush=True)
        try:
            atomic_json(primary,cache/'logs'/(name+'_failure.json'))
        except OSError as secondary:
            print('Secondary failure-record write: '+str(secondary),file=sys.stderr,flush=True)
        raise
    finally:
        monitor.finalize()
        try:
            flush_tree(cache/'resources'/name,root/'resources'/name)
        except OSError:
            pass
        try:
            cpu=psutil.Process().cpu_times()
            atomic_json(dict(CPU_seconds=cpu.user+cpu.system,threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))
        except OSError as secondary:
            if primary is None:
                raise
            print('Secondary resource-record write: '+str(secondary),file=sys.stderr,flush=True)


if __name__=='__main__':
    path=Path(sys.argv[1]); request=json.loads(path.read_text())
    with exclusive_run(Path(request['cache'])/'checkpoints'/(request['name']+'_RUNNING.lock')):
        worker(path)

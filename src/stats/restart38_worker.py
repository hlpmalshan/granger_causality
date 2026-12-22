"""One isolated exact scientific fit/evaluation, checkpointed at safe boundaries."""
from src.utils.restart38_environment import configure
configure()
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
from src.stats.restart38_support import configuration,parent_configuration
from src.utils.restart38_environment import PARENT,verify_threads
from src.utils.opt38_io import resumed_model,save_checkpoint,flush_checkpoint,flush_tree
from src.utils.restart38_io import unit
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.gp_nonvar_io import atomic_json
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.stats.oracle_boundary_support import exclusive_run
from src.stats.gp_moment_meg_support import file_hash
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.restart38_model import make_model,convert_model,ConvergenceFailure
from src.stats.bq38_metrics import evaluate
from src.ssm.tempered_screen import frozen_screen_scores
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius


class ControlledStop(RuntimeError):
    pass


def worker(request_path):
    job=json.loads(Path(request_path).read_text())
    root,cache=Path(job['root']),Path(job['cache'])
    name,digest,spec=job['name'],job['digest'],job['spec']
    if configuration()!=job['config']:
        raise ValueError('38A-R worker source/configuration changed')
    for path,expected in spec['input_hashes'].items():
        if file_hash(path)!=expected:
            raise ValueError('38A-R committed input changed: '+path)
    pools=verify_threads()
    resource=cache/'resources'/name
    monitor=OptimizationMonitor(resource,experiment='38A-R',sample=False,metadata=spec['meta'],status_path=cache/'logs'/(name+'_live.json'))
    model=None; safe=None
    control=cache/'logs'/(name+'_control.json')
    def guard():
        if control.exists():
            raise ControlledStop(json.loads(control.read_text())['reason'])
        if job['lifetime_elapsed_before']+time.perf_counter()-job['started']>job['remaining_wall_seconds']:
            raise ControlledStop('hard wall time')
    def checkpoint(current,force=False):
        nonlocal safe
        safe=copy.deepcopy(current.__getstate__())
        due=force or current.n_iter_%10==0 or current.converged_ or control.exists()
        if due:
            start=time.perf_counter()
            save_checkpoint(current,cache,root,digest,name)
            flush_checkpoint(cache,root,digest,name)
            state=current.restart38_run_state_
            state['checkpoint_seconds']+=time.perf_counter()-start
            state['checkpoint_writes']+=1
        try:
            atomic_json(dict(iteration=current.n_iter_,converged=bool(current.converged_)),cache/'logs'/(name+'_progress.json'))
        except OSError:
            pass  # Optional display must not invalidate a scientific checkpoint.
        guard()
    try:
        data=unit(root,digest,spec['data_name'])['data']
        support=unit(root,digest,spec['support_name'])['support'] if spec.get('support_name') else None
        if spec['kind']=='fit':
            model=resumed_model(cache,root,digest,name)
            if model is None and spec.get('parent_checkpoint'):
                model=load_model(spec['parent_checkpoint'],configuration_digest(parent_configuration()))
                if model is None:
                    raise ValueError('Missing authoritative parent checkpoint')
                model=convert_model(model,spec['solver'],monitor,guard)
            elif model is None:
                model=make_model(data,spec['method'],spec['meta']['cell'],job['config'],spec['solver'],monitor,support,guard,spec.get('q_start',.5))
            else:
                if model.restart38_solver_!=spec['solver']:
                    raise ValueError('Checkpoint solver differs from the validated selection')
                model.attach_monitor(monitor,spec['method'],guard)
            if model.cell_!=spec['meta']['cell'] or model.q_start_!=spec.get('q_start',.5):
                raise ValueError('Checkpoint nuisance cell/initialization mismatch')
            if not hasattr(model,'restart38_run_state_'):
                model.restart38_run_state_=dict(origin_numerical_seconds=getattr(model,'fit_wall_seconds_',0.),
                    origin_CPU_seconds=getattr(model,'fit_CPU_seconds_',0.),origin_iteration=getattr(model,'n_iter_',0),
                    origin_smoother_calls=getattr(model,'actual_smoother_calls_',0),
                    origin_components=dict(getattr(model,'component_seconds_',{})),checkpoint_seconds=0.,checkpoint_writes=0)
            if support is not None:
                model.support_SHA256_=file_hash(root/'artifacts'/(spec['support_name']+'.pkl'))
                if not all(np.array_equal(a,b) for a,b in zip(model.active_sources,support['sources'])):
                    raise ValueError('Checkpoint support differs from the committed screen')
                if model.initialization_hashes_!={'A':support['initial_A_SHA256'],'alpha':support['initial_alpha_SHA256']}:
                    raise ValueError('Checkpoint method initialization differs from the committed Dense screen')
            monitor.model=model
            if hasattr(model,'history_'):
                checkpoint(model,True)
            with monitor.stage('FIT'):
                model.fit_latent(data['y'],data['u'],checkpoint)
            if not model.converged_:
                raise ConvergenceFailure('Fit did not satisfy the strict convergence rule')
            checkpoint(model,True)
            raw=model.smooth(data['y'],data['u'],model.A_mean_matrices_)
            stats=model._compute_posterior_sufficient_statistics(raw,data['u'])
            state=model.restart38_run_state_
            components={k:v-state['origin_components'].get(k,0.) for k,v in model.component_seconds_.items()}
            m=model.n_states
            fit=dict(A=np.asarray(model.A_mean_matrices_),B=np.asarray(model.B_matrices),Q=model.Q.copy(),
                B_initial=model.B_initial_matrices_,Q_initial=model.Q_initial_,alpha_mean=model.alpha_mean_.copy(),
                state_mean=model.smoothed_state_mean_.copy(),filtered_state_mean=model.filtered_state_mean_.copy(),
                raw_moments=stats['raw_moments'],condition_number_SUU=float(np.linalg.cond(stats['raw_moments']['S_UU'])),
                epsilon_B=model.history_[-1].get('epsilon_B',0.),Q_floor_activations=model.Q_floor_activations_,
                Q_floor_repeated_suspicious=len(model.Q_floor_activations_)>=2,
                source='38A_R_parent_checkpoint_continuation' if spec.get('parent_checkpoint') else '38A_R_new_fit',
                retained=np.ones((m,m),bool) if support is None else support['retained'],converged=True,n_iter=model.n_iter_,
                last_iteration=model.history_[-1],history=model.history_,final_radius=var_companion_spectral_radius(model.A_mean_matrices_),
                component_seconds=components,fit_numerical_wall_seconds=model.fit_wall_seconds_-state['origin_numerical_seconds'],
                fit_numerical_CPU_seconds=model.fit_CPU_seconds_-state['origin_CPU_seconds'],continued_beyond_600=model.n_iter_>600,
                support_SHA256=getattr(model,'support_SHA256_',None),initialization_hashes=getattr(model,'initialization_hashes_',None),
                actual_smoother_calls=getattr(model,'actual_smoother_calls_',0)-state['origin_smoother_calls'],
                final_sufficient_statistics={key:stats[key] for key in ('S_zz','S_zx')},
                extension_log=model.restart38_extension_log_,solver_fallbacks=model.restart38_solver_fallbacks_,E_profiles=model.restart38_E_profiles_,
                checkpoint_seconds=state['checkpoint_seconds'],checkpoint_writes=state['checkpoint_writes'],
                algorithm_lifetime_numerical_wall_seconds=model.fit_wall_seconds_,origin_iteration=state['origin_iteration'])
            if spec['method']=='IND-DENSE':
                from src.ssm.hybrid_gp_refit import array_hash
                fit['screen_values']=frozen_screen_scores(fit['alpha_mean'],stats['S_zz'],stats['S_zx'])
                fit['screen_anchor_A_SHA256']=array_hash(fit['A'])
            result=fit
        elif spec['kind']=='evaluate':
            fit=unit(root,digest,spec['fit_name'])
            truth=unit(root,digest,spec['truth_name'])
            result=evaluate(data,fit,spec['meta'],truth,job['config'],monitor)
        else:
            raise ValueError('Unknown scientific work unit')
        guard()
        # A provisional resource record is published first, so a completed
        # scientific artifact can always be reused after coordinator failure.
        atomic_json(dict(**spec['meta'],configuration_digest=digest,
            wall_seconds=job['elapsed_before']+time.perf_counter()-job['started'],
            lifetime_wall_seconds=job['lifetime_elapsed_before']+time.perf_counter()-job['started'],
            CPU_seconds=time.process_time(),peak_RAM_bytes=monitor.peak_self_rss,resource_status='WITHIN_CAPS',
            failure_kind=None,components_current=result.get('component_seconds',{}),resource_record_provisional=True),
            root/'logs'/(name+'_cost.json'))
        unit(root,digest,name,lambda:result)
    except ControlledStop as error:
        if model is not None and safe is not None:
            model.__dict__.clear(); model.__dict__.update(safe)
            model.attach_monitor(monitor,spec['method'],None)
            save_checkpoint(model,cache,root,digest,name)
            flush_checkpoint(cache,root,digest,name)
        atomic_json(dict(kind='interrupted',reason=str(error)),cache/'logs'/(name+'_failure.json'))
        raise
    except (ConvergenceFailure,ValueError,FloatingPointError,np.linalg.LinAlgError) as error:
        atomic_json(dict(kind='numerical',reason=str(error)),cache/'logs'/(name+'_failure.json'))
        raise
    finally:
        monitor.finalize()
        try:
            flush_tree(resource,root/'resources'/name)
        except OSError as error:
            print('Optional profiling copy deferred: '+str(error),flush=True)
        import psutil
        cpu=psutil.Process().cpu_times()
        atomic_json(dict(CPU_seconds=cpu.user+cpu.system,threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))


if __name__=='__main__':
    path=Path(sys.argv[1])
    job=json.loads(path.read_text())
    with exclusive_run(Path(job['cache'])/'checkpoints'/(job['name']+'_RUNNING.lock')):
        worker(path)

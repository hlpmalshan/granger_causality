"""One E-step or one frozen-regression fit per supervised atomic work unit."""
from src.utils.brdg38_environment import configure
configure()
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
import psutil
from src.utils.brdg38_io import posterior_unit
from src.utils.qshrink38_io import atomic_json,unit
from src.utils.opt38_io import save_checkpoint,flush_checkpoint,resumed_model,flush_tree
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.restart38_environment import verify_threads
from src.stats.brdg38_support import parent_unit,data_name,reference_name
from src.ssm.brdg38_posterior import smooth_parameters,frozen_moments
from src.stats.brdg38_fit import fit_fixed
from src.stats.brdg38_curves import interpolate_states,state_error
from src.stats.brdg38_metrics import coefficient_scores,posterior_state_scores
from src.stats.gp_moment_meg_support import file_hash
configure()


class ResourceStop(RuntimeError):
    pass


def worker(path):
    job=json.loads(Path(path).read_text())
    root,cache,name,digest,spec,cfg=Path(job['root']),Path(job['cache']),job['name'],job['digest'],job['spec'],job['config']
    n,rep,rho=spec['n'],spec['rep'],spec['rho']
    model=safe=None; pools=[]; started=time.perf_counter()
    monitor=OptimizationMonitor(cache/'resources'/name,experiment='38D',sample=False,metadata=spec['meta'],
        status_path=cache/'logs'/(name+'_live.json'))
    control=cache/'logs'/(name+'_control.json')
    def guard():
        try:
            coordinator=psutil.Process(job['coordinator_pid'])
            if coordinator.create_time()!=job['coordinator_create_time']:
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
            save_checkpoint(current,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
        atomic_json(dict(iteration=current.n_iter_,converged=bool(current.converged_)),cache/'logs'/(name+'_progress.json'))
        guard()
    try:
        pools=verify_threads()
        for source,sha in cfg['implementation_hashes'].items():
            if file_hash(source)!=sha:
                raise ValueError('Frozen source changed: '+source)
        data=parent_unit(data_name(n,rep,rho))['data']
        if spec['kind']=='SMOOTH':
            family=spec['family']; reference=None
            if family=='TP':
                A,Theta,B,Q=data['A'],data['Theta_true'],data['B'],data['Q']
            else:
                reference=parent_unit(reference_name(n,rep,rho,'LATENT'))
                if not reference['row']['converged']:
                    raise ValueError('LP replay requires a converged 38C reference')
                A,Theta,B,Q=reference['A'],reference['Theta'],reference['B'],reference['Q']
            posterior_name=name+'_post'
            posterior=posterior_unit(root,digest,posterior_name,lambda:smooth_parameters(
                data['y'],data['u'],data['input_prehistory'],A,Theta,B,Q,data['C'],data['R'],cfg,guard))
            info={**posterior['info'],'family':family}
            replay=None
            if reference is not None:
                replay=float(np.max(abs(posterior['arrays']['state_mean']-reference['smoothed_mean'])))
                np.testing.assert_allclose(posterior['arrays']['state_mean'],reference['smoothed_mean'],
                    rtol=cfg['replay_rtol'],atol=cfg['replay_atol'])
            result=dict(posterior_name=posterior_name,info=info,
                row={**spec['meta'],**posterior_state_scores(posterior,data['x'],family),
                     'LP_saved_mean_max_abs_discrepancy':replay},one_E_step=True)
        else:
            posterior=posterior_unit(root,digest,spec['posterior_name']) if spec.get('posterior_name') else None
            moments=frozen_moments(posterior) if spec['kind']=='MOMENTS' else None
            if spec['kind']=='ORACLE_CHECK':
                trajectory=data['x'].copy()
            elif spec['kind']=='MOMENTS':
                trajectory=posterior['arrays']['state_mean']
            else:
                trajectory=interpolate_states(data['x'],posterior['arrays']['state_mean'],spec['alpha'])
                actual=state_error(trajectory,data['x'])['state_error_MSE']
                endpoint=state_error(posterior['arrays']['state_mean'],data['x'])['state_error_MSE']
                if not np.isclose(actual,spec['alpha']**2*endpoint,rtol=1e-12,atol=1e-14):
                    raise AssertionError('State MSE did not follow alpha squared')
            rule=json.loads((root/'frozen_screen_rule.json').read_text())
            model=resumed_model(cache,root,digest,name)
            identity={k:spec.get(k) for k in ('kind','family','alpha','n','rep','rho','posterior_name')}
            if model is not None and model.bridge_identity_!=identity:
                raise ValueError('Resumed regression work-unit identity changed')
            # Identity is attached before the first checkpoint, including iteration zero.
            def save_current(current,force=False):
                nonlocal model
                model=current
                current.bridge_identity_=identity; checkpoint(current,force)
            core,model=fit_fixed(data,trajectory,cfg,rule,monitor,moments,model,save_current,guard)
            save_current(model,True)
            row=coefficient_scores(core,data,{**spec['meta'],'reused':False,
                'runtime_seconds':job['elapsed_before']+time.perf_counter()-started},trajectory,cfg)
            result=dict(row=row,core=core,history=core['history'],E_steps_in_refit=0,
                frozen_statistics_SHA256=core['frozen_statistics_SHA256'],meta=spec['meta'])
        guard()
        atomic_json(dict(**spec['meta'],configuration_digest=digest,
            wall_seconds=job['elapsed_before']+time.perf_counter()-started,
            CPU_seconds=time.process_time(),resource_status='WORKER_COMMITTED'),root/'logs'/(name+'_cost.json'))
        unit(root,digest,name,lambda:result)
    except BaseException as error:
        failure=dict(category='RESOURCE_STOP' if isinstance(error,ResourceStop) else 'NUMERICAL_FAILURE' if isinstance(
            error,(np.linalg.LinAlgError,FloatingPointError)) else 'CONTROL_FILE_IO_FAILURE' if isinstance(error,OSError) else 'WORKER_FAILURE',
            reason=str(error),exception=type(error).__name__)
        if model is not None and safe is not None:
            try:
                model.__dict__.clear(); model.__dict__.update(safe); model.attach_monitor(monitor,name,None)
                save_checkpoint(model,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
            except OSError as secondary:
                failure['secondary_checkpoint_error']=str(secondary)
        atomic_json(failure,cache/'logs'/(name+'_failure.json'))
        print('BRIDGE_FAILURE='+json.dumps(failure),file=sys.stderr,flush=True)
        raise
    finally:
        monitor.finalize(); flush_tree(cache/'resources'/name,root/'resources'/name)
        atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))


if __name__=='__main__':
    worker(sys.argv[1])

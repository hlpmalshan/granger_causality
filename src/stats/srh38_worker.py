"""38H isolated mixed-prior fitting with durable complete-iteration checkpoints."""
from src.utils.srh38_environment import configure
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
from src.stats.intg38_worker import ResourceStop
from src.stats.srh38_support import PARENT
from src.stats.srh38_metrics import evaluate
from src.stats.spgp38_metrics import cheap_checkpoint
from src.ssm.srh38_model import make_model,SoftRescue,residual_with_A_uncertainty
from src.ssm.srh38_priors import precision_scales
from src.ssm.qshrink38_covariance import diagonal_shrinkage
from src.ssm.hybrid_gp_refit import array_hash


def worker(request):
    job=json.loads(Path(request).read_text()); root,cache=Path(job['root']),Path(job['cache'])
    cfg,digest,spec,name=job['config'],job['digest'],job['spec'],job['name']
    started=time.perf_counter(); pools=[]; model=safe=None
    monitor=OptimizationMonitor(cache/'resources'/name,experiment='38H',sample=False,metadata=spec['meta'],status_path=cache/'logs'/(name+'_live.json'))
    control=cache/'logs'/(name+'_control.json'); progress_path=cache/'logs'/(name+'_progress.json')
    def guard():
        try:
            if psutil.Process(job['coordinator_pid']).create_time()!=job['coordinator_create_time']:
                raise ResourceStop('Coordinator PID changed')
        except psutil.NoSuchProcess:
            raise ResourceStop('Coordinator exited')
        if control.exists():
            raise ResourceStop(json.loads(control.read_text())['reason'])
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:
            raise ResourceStop('38H work-unit lifetime wall limit')

    def checkpoint(current,force=False):
        nonlocal safe
        safe=copy.deepcopy(current.__getstate__())
        boundary=bool(current.history_ and current.history_[-1].get('stage_boundary'))
        if force or current.n_iter_%10==0 or current.converged_ or boundary:
            if not current.checkpoint_metrics_ or current.checkpoint_metrics_[-1]['iteration']!=current.n_iter_:
                row=cheap_checkpoint(current,data)
                if boundary:
                    measured=evaluate(current,data,cfg,rule,normalization,hard,frozen_eval)['row']
                    row.update({k:measured[k] for k in ('GC_NRMSE','GC_AUPRC','FP_GC_MASS_FRACTION','FP_GC_ENERGY_Q95',
                        'MISSED_ACTIVE_LAG_VECTOR_RMSE','MISSED_ACTIVE_RMSE_REDUCTION','RESCUE_NULL_A_RMSE')})
                current.checkpoint_metrics_.append(row)
            safe=copy.deepcopy(current.__getstate__())
            save_checkpoint(current,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
        atomic_json(dict(iteration=f'{current.n_iter_} {current.history_[-1]["stage"] if current.history_ else "IND initialization"}',
            converged=bool(current.converged_)),progress_path)
        guard()
    try:
        pools=verify_threads()
        for p,sha in cfg['implementation_hashes'].items():
            if file_hash(p)!=sha:
                raise ValueError('Frozen 38H implementation changed: '+p)
        k=spec['case_key']; data=unit(root,digest,'DATA_'+k)['data']
        rule=json.loads((root/'frozen_screen_rule.json').read_text())
        support=unit(root,digest,'S_'+k)['support']; hard=unit(root,digest,'T_'+k+'_e025')
        frozen_eval=unit(root,digest,'EVAL_'+k)
        if frozen_eval is None:
            raise ValueError('Evaluation populations must be frozen before candidate fitting')
        if spec['kind']=='LGC':
            from src.stats.spgp38_lgc import evaluate as evaluate_lgc
            reference=unit(root,digest,spec['reference_name']); mean=reference['smoothed_mean']
            signature=dict(state=array_hash(mean),input=array_hash(data['u']),prehistory=array_hash(data['input_prehistory']))
            def target_cache(target,calculate):
                value=unit(root,digest,f'LC_{name}_{target:02d}',lambda:dict(signature=signature,rows=calculate()))
                if value['signature']!=signature:
                    raise ValueError('38H LGC mean/input identity changed')
                return value['rows']
            result=evaluate_lgc(mean,data,cfg,guard,target_cache,lambda done,total:atomic_json(dict(iteration=f'LGC target {done}/{total}'),progress_path))
            missed=data['mask']&~support['retained']
            result['row']['LGC_missed_active_mean']=float(np.mean(result['scores'][missed])) if missed.any() else np.nan
            result.update(completed=True,meta=spec['meta'],secondary_only=True)
        else:
            def normalize():
                anchor=load_model(PARENT/'checkpoints'/('B_'+k+'.pkl'),cfg['parent_configuration_digest'])
                if not anchor.converged_:
                    raise ValueError('Rescue scales require converged historical IND')
                anchor.attach_monitor(monitor,'38H_IND_NORMALIZATION',guard)
                stats=anchor.smooth(data['y'],data['u'],anchor.A_mean_matrices_)['sufficient_statistics']
                values=precision_scales(stats['S_zz'],anchor.Q,anchor.na)
                values.update(N_eff=stats['n_transitions'],anchor_A_SHA256=array_hash(np.asarray(anchor.A_mean_matrices_)),
                    anchor_Theta_SHA256=array_hash(anchor.Theta_))
                return values
            normalization=unit(root,digest,'R_'+k,normalize)
            identity=dict(case_key=k,kappa=spec['kappa'],initialization=spec['meta']['initialization'],
                frozen_support_SHA256=array_hash(support['retained']),rescue_scale_SHA256=array_hash(normalization['d']))
            model=resumed_model(cache,root,digest,name)
            if model is None:
                anchor=load_model(PARENT/'checkpoints'/('B_'+k+'.pkl'),cfg['parent_configuration_digest'])
                model=make_model(anchor,support,normalization,spec['kappa'],cfg,monitor,guard,spec['meta']['initialization'])
                model.fit_identity_=identity
                if spec['meta']['initialization']=='IND_INIT_RESCUE':
                    np.testing.assert_array_equal(model.A_mean_matrices_,anchor.A_mean_matrices_)
                np.testing.assert_array_equal(model.Theta_,anchor.Theta_); np.testing.assert_array_equal(model.Q,anchor.Q)
                del anchor
            elif model.fit_identity_!=identity:
                raise ValueError('38H resumed model identity changed')
            model.attach_monitor(monitor,name,guard); monitor.model=model
            initial_B=np.asarray(model.B_matrices).copy(); initial_Q=model.Q.copy()
            model.fit_latent(data['y'],data['u'],checkpoint,step_limit=spec.get('preflight_step_limit'))
            checkpoint(model,True)
            result=evaluate(model,data,cfg,rule,normalization,hard,frozen_eval)
            result.update(history=model.history_,q_trace=model.qshrink_trace_,checkpoint_metrics=model.checkpoint_metrics_,
                stage_endpoints=model.stage_endpoints_,source_B_trace=model.source_B_trace_,projection_trace=model.projection_trace_,
                completed=bool(model.converged_ or model.n_iter_>=cfg['maximum_iterations']),meta=spec['meta'])
            if spec['kind']=='VALIDATE':
                np.testing.assert_array_equal(model.B_matrices,initial_B); np.testing.assert_array_equal(model.Q,initial_Q)
                probe=SoftRescue.__new__(SoftRescue); probe.__setstate__(copy.deepcopy(model.__getstate__()))
                probe.attach_monitor(monitor,name+'_BC',guard); probe.stage_index_=1
                raw=probe.smooth(data['y'],data['u'],probe.A_mean_matrices_)['sufficient_statistics']['raw_moments']
                from src.ssm.bq38_moments import centered_statistics
                probe.regression_step(centered_statistics(raw,probe.Theta_.reshape(probe.n_states,-1)))
                np.testing.assert_array_equal(probe.Q,initial_Q)
                probe.stage_index_=2
                stats=probe.smooth(data['y'],data['u'],probe.A_mean_matrices_)['sufficient_statistics']
                probe.regression_step(stats)
                S,extra=residual_with_A_uncertainty(stats['raw_moments'],probe._beta_means_,probe.Theta_.reshape(probe.n_states,-1),probe.A_row_covariances_)
                expected=diagonal_shrinkage(S,stats['raw_moments']['N_eff'],'Q_FIX_010')['Q']
                np.testing.assert_array_equal(probe.Q,expected)
                if not np.all(extra>0) or not np.isnan(probe.alpha_mean_[probe.rescue_mask_]).all():
                    raise AssertionError('Native full-covariance Q/rescue ARD check failed')
                result['validation']=dict(passed=True,production_fits_promoted=0,iterations=model.n_iter_,
                    stage_A_B_and_Q_bitwise_fixed=True,stage_B_Q_bitwise_fixed=True,stage_C_Q_formula_bitwise=True,
                    full_A_covariance_in_Q=True,Q_A_uncertainty_min=float(extra.min()),rescue_alpha_NA=True,
                    N_eff=stats['n_transitions'],final_radius=result['row']['final_radius'],
                    native_covariance_finite=result['row']['native_covariance_finite'],GC_finite=result['row']['GC_spectra_finite'])
                del probe
            result['row'].update(spec['meta'],runtime_seconds=job['elapsed_before']+time.perf_counter()-started,
                iterations=model.n_iter_,completed=result['completed'],reused=False)
            for population in ('edges','targets'):
                result['populations'][population]=[dict(spec['meta'],**e) for e in result['populations'][population]]
        guard()
        atomic_json(dict(**spec['meta'],configuration_digest=digest,wall_seconds=job['elapsed_before']+time.perf_counter()-started,
            CPU_seconds=time.process_time(),peak_RAM_bytes=monitor.peak_self_rss),root/'logs'/(name+'_cost.json'))
        unit(root,digest,name,lambda:result)
    except BaseException as error:
        failure=dict(category='RESOURCE_STOP' if isinstance(error,ResourceStop) else 'NUMERICAL_FAILURE' if isinstance(error,(np.linalg.LinAlgError,FloatingPointError)) else 'WORKER_FAILURE',reason=str(error),exception=type(error).__name__)
        if model is not None and safe is not None:
            try:
                model.__dict__.clear(); model.__dict__.update(safe); model.attach_monitor(monitor,name,None)
                save_checkpoint(model,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
            except OSError as secondary:
                failure['secondary_checkpoint_error']=str(secondary)
        atomic_json(failure,cache/'logs'/(name+'_failure.json'))
        print('SRH_FAILURE='+json.dumps(failure),file=sys.stderr,flush=True); raise
    finally:
        monitor.finalize(); flush_tree(cache/'resources'/name,root/'resources'/name)
        atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))


if __name__=='__main__':
    worker(sys.argv[1])

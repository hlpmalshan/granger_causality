"""Bounded score-case and unchanged staged-refit worker; atomic edge/column reuse."""
from src.utils.hfdg38_environment import configure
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
from src.utils.hfdg38_checkpoint import column_cache
from src.stats.gp_moment_meg_support import file_hash
from src.stats.intg38_worker import ResourceStop
from src.stats.hfdg38_support import PARENT
from src.stats.hfdg38_geometry import edge,PRIMARY_EPS,AUDIT_EPS,STABILITY_TOLERANCE
from src.stats.spgp38_metrics import evaluate,cheap_checkpoint
from src.stats.spgp38_lgc_status import mark_skipped
from src.ssm.spgp38_model import staged_model


def worker(request):
    job=json.loads(Path(request).read_text()); root,cache=Path(job['root']),Path(job['cache'])
    cfg,digest,spec,name=job['config'],job['digest'],job['spec'],job['name']
    started=time.perf_counter(); pools=[]; model=safe=None
    monitor=OptimizationMonitor(cache/'resources'/name,experiment='38G',sample=False,metadata=spec['meta'],status_path=cache/'logs'/(name+'_live.json'))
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
            raise ResourceStop('HFD/fit work-unit wall limit')

    def checkpoint(current,force=False):
        nonlocal safe
        safe=copy.deepcopy(current.__getstate__())
        boundary=bool(current.history_ and current.history_[-1].get('stage_boundary'))
        if force or current.n_iter_%10==0 or current.converged_ or boundary:
            if not current.checkpoint_metrics_ or current.checkpoint_metrics_[-1]['iteration']!=current.n_iter_:
                row=cheap_checkpoint(current,data)
                if boundary:
                    r=evaluate(current,data,cfg,rule)['row_38f']
                    row.update({k:r[k] for k in ('GC_NRMSE','GC_AUPRC','FP_GC_MASS_FRACTION','FP_GC_ENERGY_Q95')})
                current.checkpoint_metrics_.append(row)
            safe=copy.deepcopy(current.__getstate__())
            save_checkpoint(current,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
        atomic_json(dict(iteration=current.n_iter_,converged=bool(current.converged_)),progress_path); guard()
    try:
        pools=verify_threads()
        for path,sha in cfg['implementation_hashes'].items():
            if file_hash(path)!=sha:
                raise ValueError('Frozen 38G implementation changed: '+path)
        k=spec['case_key']; data=unit(root,digest,'DATA_'+k)['data']
        rule=json.loads((root/'frozen_screen_rule.json').read_text())
        if spec['kind']=='LGC':
            from src.stats.spgp38_lgc import evaluate as evaluate_lgc
            from src.ssm.hybrid_gp_refit import array_hash
            reference=unit(root,digest,spec['reference_name']); mean=reference['smoothed_mean']
            signature=dict(state=array_hash(mean),input=array_hash(data['u']),prehistory=array_hash(data['input_prehistory']))
            def target_cache(target,calculate):
                value=unit(root,digest,f'LC_{name}_{target:02d}',lambda:dict(signature=signature,rows=calculate()))
                if value['signature']!=signature:
                    raise ValueError('Post-hoc LGC state/input mismatch')
                return value['rows']
            def lgc_progress(done,total):
                atomic_json(dict(iteration=f'LGC target {done}/{total}'),progress_path)
            result=evaluate_lgc(mean,data,cfg,guard,target_cache,lgc_progress)
            result.update(meta=spec['meta'],completed=True,label='SECONDARY_DIAGNOSTIC_ONLY',used_in_gates=False)
        elif spec['kind'] in ('HFD','VALIDATE'):
            fit=unit(root,digest,'T_'+k+'_e025'); m=len(data['Q'])
            pairs=spec.get('edge_pairs') or [(i,j) for i in range(m) for j in range(m) if i!=j]
            names=[]; audits=[]
            for index,(i,j) in enumerate(pairs):
                guard(); edge_name=f'E_{k}_{i:02d}_{j:02d}'
                def heartbeat(token):
                    atomic_json(dict(iteration=f'edge {index+1}/{len(pairs)} {token}',completed_edges=index),progress_path)
                    guard()
                p_cache=column_cache(root/'checkpoints'/(edge_name+'_p.pkl'),digest,heartbeat)
                value=unit(root,digest,edge_name,lambda i=i,j=j,p_cache=p_cache:edge(data,fit,i,j,cache=p_cache,guard=guard))
                names.append(edge_name)
                if (i,j)==(0,1):
                    audit_name=edge_name+'_audit'
                    a_cache=column_cache(root/'checkpoints'/(edge_name+'_a.pkl'),digest,heartbeat,base_cache=p_cache)
                    audit=unit(root,digest,audit_name,lambda i=i,j=j,a_cache=a_cache:edge(data,fit,i,j,epsilon=AUDIT_EPS,cache=a_cache,guard=guard))
                    difference=float(np.linalg.norm(value['H_sym']-audit['H_sym'])/max(1.,np.linalg.norm(value['H_sym'])))
                    audits.append(dict(target=i,source=j,D_epsilon=difference,epsilon_stable=difference<=STABILITY_TOLERANCE,
                        score_derivative_relative_difference=float(np.linalg.norm(value['score_mean']-audit['score_mean'])/max(1.,np.linalg.norm(value['score_mean']))),
                        delta_relative_difference=float(np.linalg.norm(value['delta']-audit['delta'])/max(1.,np.linalg.norm(value['delta']))),
                        primary_singular_values=np.linalg.svd(value['H_sym'],compute_uv=False).tolist() if np.isfinite(value['H_sym']).all() else [],
                        audit_singular_values=np.linalg.svd(audit['H_sym'],compute_uv=False).tolist() if np.isfinite(audit['H_sym']).all() else []))
                atomic_json(dict(iteration=f'edge {index+1}/{len(pairs)} committed',completed_edges=index+1),progress_path)
            result=dict(edge_names=names,audits=audits,meta=spec['meta'],completed=len(pairs)==m*(m-1),
                partial_numerical_smoke=len(pairs)!=m*(m-1))
            if spec['kind']=='VALIDATE':
                i,j=pairs[0]; edge_name=names[0]; actual=unit(root,digest,edge_name)
                c_cache=column_cache(root/'checkpoints'/(edge_name+'_c.pkl'),digest,lambda token:guard())
                reference=unit(root,digest,edge_name+'_canonical',lambda:edge(data,fit,i,j,backend='canonical',guard=guard,cache=c_cache))
                mean_error=float(np.linalg.norm(actual['score_mean']-reference['score_mean'])/max(np.linalg.norm(reference['score_mean']),1e-8))
                H_error=float(np.linalg.norm(actual['H_sym']-reference['H_sym'])/max(1.,np.linalg.norm(reference['H_sym'])))
                sequence_error=float(np.linalg.norm(actual['time_scores']-reference['time_scores'])/max(1.,np.linalg.norm(reference['time_scores'])))
                result['validation']=dict(passed=bool(actual['row']['HFD_valid'] and mean_error<=1e-4 and H_error<=1e-3 and sequence_error<=1e-4
                    and all(a['epsilon_stable'] for a in audits)),observed_gradient_relative_error=actual['row']['observed_gradient_relative_error'],
                    canonical_mean_score_relative_error=mean_error,canonical_HFD_relative_error=H_error,canonical_temporal_score_relative_error=sequence_error,
                    edge_zero_anchor_exact=actual['row']['edge_zero_anchor_exact'],
                    HAC_symmetric=bool(np.allclose(actual['J'],actual['J'].T,rtol=0,atol=1e-12)),
                    sandwich_symmetric=bool(np.allclose(actual['V'],actual['V'].T,rtol=0,atol=1e-12)),
                    sandwich_min_eigenvalue=actual['row']['sandwich_min_eigenvalue'],audits=audits)
        else:
            model=resumed_model(cache,root,digest,name)
            identity=dict(case_key=k,method=spec['meta']['method'],support_name='S3_'+k,eta=.25)
            if model is None:
                support=unit(root,digest,'S3_'+k)['support']
                anchor=load_model(PARENT/'checkpoints'/('B_'+k+'.pkl'),cfg['parent_configuration_digest'])
                model=staged_model(anchor,support,.25,cfg,monitor,guard); model.fit_identity_=identity
            elif model.fit_identity_!=identity:
                raise ValueError('38G fit support/identity changed')
            model.attach_monitor(monitor,name,guard); monitor.model=model
            model.fit_latent(data['y'],data['u'],checkpoint,step_limit=spec.get('preflight_step_limit'))
            checkpoint(model,True)
            evaluated=evaluate(model,data,cfg,rule)
            result={**evaluated,'row':evaluated['row_38f'],'history':model.history_,'q_trace':model.qshrink_trace_,
                'checkpoint_metrics':model.checkpoint_metrics_,'stage_endpoints':model.stage_endpoints_,
                'completed':bool(model.converged_ or model.n_iter_>=cfg['maximum_iterations']),'meta':spec['meta']}
            mark_skipped(result)
            result['row'].update(spec['meta'],iterations=model.n_iter_,runtime_seconds=job['elapsed_before']+time.perf_counter()-started,
                completed=result['completed'],reused=False)
        guard()
        atomic_json(dict(**spec['meta'],configuration_digest=digest,wall_seconds=job['elapsed_before']+time.perf_counter()-started,
            CPU_seconds=time.process_time(),peak_RAM_bytes=monitor.peak_self_rss),root/'logs'/(name+'_cost.json'))
        unit(root,digest,name,lambda:result)
    except BaseException as error:
        failure=dict(category='RESOURCE_STOP' if isinstance(error,ResourceStop) else 'HFD_OR_FIT_NUMERICAL_FAILURE' if isinstance(error,(np.linalg.LinAlgError,FloatingPointError)) else 'WORKER_FAILURE',reason=str(error),exception=type(error).__name__)
        if model is not None and safe is not None:
            try:
                model.__dict__.clear(); model.__dict__.update(safe); model.attach_monitor(monitor,name,None)
                save_checkpoint(model,cache,root,digest,name); flush_checkpoint(cache,root,digest,name)
            except OSError as secondary:
                failure['secondary_checkpoint_error']=str(secondary)
        atomic_json(failure,cache/'logs'/(name+'_failure.json'))
        print('HFDG_FAILURE='+json.dumps(failure),file=sys.stderr,flush=True); raise
    finally:
        monitor.finalize(); flush_tree(cache/'resources'/name,root/'resources'/name)
        atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))


if __name__=='__main__':
    worker(sys.argv[1])

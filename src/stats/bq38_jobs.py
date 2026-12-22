"""38A serial production work units and complete-iteration model checkpoints."""
from src.utils.bq38_environment import configure
configure()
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
from src.stats.bq38_support import configuration,unit,file_hash,atomic_json,filesystem_path,SCREEN_SHA,KERNEL_SHA,historical_fit
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.pipeline_resource_monitor import process_final_snapshot
from src.utils.bq38_monitor import NuisanceMonitor as ProductionMonitor
from src.utils.bq38_monitor import fresh_tree_rss
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model
from src.ssm.bq38_model import make_model
from src.ssm.tempered_screen import frozen_screen_scores
from src.ssm.hybrid_gp_refit import array_hash
from src.ssm.ssm_varx_p_simulator import var_companion_spectral_radius
from src.stats.bq38_metrics import evaluate,production_spectra


class ProductionFailure(RuntimeError):
    def __init__(self,kind,reason,phase=None):
        super().__init__(reason)
        self.kind,self.phase=kind,phase


def verify_job(job):
    if configuration()!=job['config']:
        raise ValueError('38A worker source/numerical configuration mismatch')
    for path,sha in job['input_hashes'].items():
        if file_hash(path)!=sha:
            raise ValueError(f'38A committed input changed: {path}')


def valid_model(model,support):
    A=np.asarray(model.A_mean_matrices_)
    if not np.all(np.isfinite(A)):
        raise FloatingPointError('Nonfinite VAR coefficients')
    if not np.all(np.isfinite(model.B_matrices)):
        raise FloatingPointError('Nonfinite B coefficients')
    if not np.all(np.isfinite(model.Q)) or not np.all(np.diag(model.Q)>0) or not np.array_equal(model.Q,np.diag(np.diag(model.Q))):
        raise FloatingPointError('Nonfinite, nonpositive or nondiagonal Q')
    m=model.n_states
    selected=~np.eye(m,dtype=bool)
    if support is not None:
        selected &= support['retained']
        if np.any(A[:,~support['retained']]!=0):
            raise FloatingPointError('Excluded coefficient changed from zero')
    alpha=model.alpha_mean_[selected]
    if not np.all(np.isfinite(alpha)&(alpha>0)):
        raise FloatingPointError('Nonfinite/nonpositive retained ARD precision')
    if model.history_:
        last=model.history_[-1]
        if not all(np.isfinite(last[key]) for key in ('ELBO','A_relative_change','alpha_relative_change','observed_log_likelihood')):
            raise FloatingPointError('Nonfinite iterative diagnostic')
        if not np.all(np.isfinite(model.smoothed_state_mean_)):
            raise FloatingPointError('Nonfinite smoothed state')


def checkpoint_due(model,interval=10):
    return True  # 20-source model states are small: every complete iteration.


def read_progress(path,previous):
    """Windows replace locks may briefly hide UI telemetry; retain last sample.

    This is deliberately limited to display-only progress. Source, input,
    checkpoint, control and resource-budget integrity reads remain mandatory.
    """
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError,PermissionError,json.JSONDecodeError):
        return previous


def worker(path):
    job=json.loads(Path(path).read_text())
    verify_job(job)
    root,digest,name=Path(job['root']),job['digest'],job['name']
    cfg=job['config']
    monitor=ProductionMonitor(job['resource_directory'],experiment=cfg['experiment'],metadata=job['meta'],sample=False,
        status_path=root/'monitor_live.json')
    monitor.work_started=job['start_monotonic']
    monitor.elapsed_before=job['elapsed_before']
    stop=root/'checkpoints'/(name+'_stop.json')
    phase=job['kind']
    def guard():
        if stop.exists():
            reason=json.loads(stop.read_text())['reason']
            raise ProductionFailure('interrupted' if reason=='interrupted' else 'compute',reason,phase)
        if job['elapsed_before']+time.perf_counter()-job['start_monotonic']>job.get('remaining_wall_seconds',cfg['limits']['wall_seconds']):
            raise ProductionFailure('compute','hard wall time',phase)
    try:
        with monitor.stage('DATA_LOAD'):
            context=unit(root,digest,job['data_name'])
            data=context['data']
            support=unit(root,digest,job['support_name'])['support'] if job.get('support_name') else None
        if job['kind']=='fit':
            model_path=filesystem_path(root/'checkpoints'/(name+'.pkl'))
            model=load_model(model_path,digest)
            if model is None:
                model=make_model(data,job['method'],job['meta']['cell'],cfg,monitor,support,guard,q_start=job.get('q_start',.5))
            else:
                prefix={'IND-DENSE':'IND_DENSE','IND-HARD-REFIT':'IND_HARD_REFIT','G2_TDC_025':'G2_REFIT'}[job['method']]
                model.attach_monitor(monitor,prefix,guard)
            if model.cell_!=job['meta']['cell'] or model.q_start_!=job.get('q_start',.5):
                raise ValueError('Resumed nuisance cell/initialization differs')
            expected_kernel=np.eye(5) if job['method']!='G2_TDC_025' else np.asarray(cfg['kernel_matrix'])
            if not np.array_equal(model.kernel,expected_kernel):
                raise ValueError('Resumed kernel differs from the frozen method')
            if support is not None:
                signature=file_hash(root/'artifacts'/(job['support_name']+'.pkl'))
                if getattr(model,'support_SHA256_',signature)!=signature or model.initialization_hashes_!={
                    'A':support['initial_A_SHA256'],'alpha':support['initial_alpha_SHA256']}:
                    raise ValueError('Resumed support or common warm start changed')
                if any(not np.array_equal(a,b) for a,b in zip(model.active_sources,support['sources'])):
                    raise ValueError('Resumed model changed its fixed source lists')
                model.support_SHA256_=signature
            monitor.model=model
            def checkpoint(value):
                valid_model(value,support)
                at_limit=job['elapsed_before']+time.perf_counter()-job['start_monotonic']>=job.get('remaining_wall_seconds',cfg['limits']['wall_seconds'])
                safe_save=checkpoint_due(value,cfg['checkpoint_every_iterations']) or stop.exists() or at_limit
                if safe_save:
                    with monitor.stage('CHECKPOINT_WRITE',iteration=value.n_iter_):
                        save_model(value,model_path,digest)
                atomic_json({'iteration':value.n_iter_,'converged':value.converged_,'last_safe_checkpoint_iteration':
                    value.n_iter_ if safe_save else (value.n_iter_//cfg['checkpoint_every_iterations'])*cfg['checkpoint_every_iterations']},
                    root/'checkpoints'/(name+'_progress.json'))
                monitor.flush()
                if (root/'checkpoints/GRACEFUL_STOP.json').exists():
                    raise ProductionFailure('interrupted',f'User requested stop after committed iteration {value.n_iter_}',phase)
                guard()
            prefix={'IND-DENSE':'IND_DENSE','IND-HARD-REFIT':'IND_HARD_REFIT','G2_TDC_025':'G2_REFIT'}[job['method']]
            with monitor.stage(prefix):
                model.fit_latent(data['y'],data['u'],checkpoint)
            valid_model(model,support)
            if not model.converged_:
                raise ProductionFailure('numerical','1200-iteration hard cap reached without convergence',phase)
            m=len(data['Q'])
            final=model.smooth(data['y'],data['u'],model.A_mean_matrices_)
            stats=model._compute_posterior_sufficient_statistics(final,data['u'])
            raw=stats['raw_moments']
            result={'A':np.asarray(model.A_mean_matrices_),'B':np.asarray(model.B_matrices),'Q':model.Q.copy(),
                'B_initial':model.B_initial_matrices_,'Q_initial':model.Q_initial_,
                'alpha_mean':model.alpha_mean_,'state_mean':model.smoothed_state_mean_,
                'filtered_state_mean':model.filtered_state_mean_,
                'raw_moments':raw,'condition_number_SUU':float(np.linalg.cond(raw['S_UU'])),
                'epsilon_B':max((r['epsilon_B'] for r in model.B_solve_diagnostics_),default=0.),
                'Q_floor_activations':model.Q_floor_activations_,
                'Q_floor_repeated_suspicious':len(model.Q_floor_activations_)>=2,
                'source':'38A_regression_refit' if job['meta']['run_scope']=='regression' else '38A_new_fit',
                'retained':np.ones((m,m),bool) if support is None else support['retained'],
                'converged':model.converged_,'n_iter':model.n_iter_,'last_iteration':model.history_[-1],'history':model.history_,
                'final_radius':var_companion_spectral_radius(model.A_mean_matrices_),
                'component_seconds':model.component_seconds_,'fit_numerical_wall_seconds':model.fit_wall_seconds_,
                'fit_numerical_CPU_seconds':model.fit_CPU_seconds_,'continued_beyond_600':model.n_iter_>600,
                'support_SHA256':getattr(model,'support_SHA256_',None),'initialization_hashes':getattr(model,'initialization_hashes_',None)}
            result['final_sufficient_statistics']={key:stats[key] for key in ('S_zz','S_zx')}
            if job['method']=='IND-DENSE':
                phase='screen'
                with monitor.stage('SCREEN_CONSTRUCTION'):
                    result['screen_values']=frozen_screen_scores(result['alpha_mean'],stats['S_zz'],stats['S_zx'])
                    result['screen_anchor_A_SHA256']=array_hash(result['A'])
            monitor.model=None
            result['actual_smoother_calls']=getattr(model,'actual_smoother_calls_',0)
            del model
        elif job['kind']=='historical':
            saved=historical_fit(job['meta']['network'],job['meta']['replicate'],job['method'])
            model=saved['model']
            diagnostic=make_model(data,job['method'],'BKNOWN_QKNOWN',cfg,monitor,support,guard)
            with monitor.stage('FINAL_SMOOTHER'):
                smooth=diagnostic.smooth(data['y'],data['u'],saved['A'])
            stats=diagnostic._compute_posterior_sufficient_statistics(smooth,data['u'])
            result={key:saved[key] for key in ('A','alpha_mean','state_mean','retained','converged','n_iter',
                'last_iteration','history','final_radius','support_SHA256','component_seconds','continued_beyond_600')}
            result.update(B=np.asarray(model.B_matrices),Q=model.Q.copy(),filtered_state_mean=model.filtered_state_mean_,
                B_initial=np.asarray(model.B_matrices),Q_initial=model.Q.copy(),raw_moments=stats['raw_moments'],
                final_sufficient_statistics={key:stats[key] for key in ('S_zz','S_zx')},
                condition_number_SUU=float(np.linalg.cond(stats['raw_moments']['S_UU'])),epsilon_B=0.,
                Q_floor_activations=[],Q_floor_repeated_suspicious=False,source='historical_37G_reuse',
                initialization_hashes=getattr(model,'initialization_hashes_',None),actual_smoother_calls=0,
                fit_numerical_wall_seconds=saved['fit_numerical_wall_seconds'],fit_numerical_CPU_seconds=saved['fit_numerical_CPU_seconds'])
            if support is not None:
                result['historical_support_SHA256']=result['support_SHA256']
                result['support_SHA256']=file_hash(root/'artifacts'/(job['support_name']+'.pkl'))
            if job['method']=='IND-DENSE':
                result['screen_values']=saved['screen_values']
                result['screen_anchor_A_SHA256']=array_hash(saved['A'])
            del saved,model,diagnostic,smooth
        elif job['kind']=='truth_gc':
            phase='spectral'
            with monitor.stage('SPECTRAL_GC'):
                result=production_spectra(data['A'],data['Q'],np.linspace(0,np.pi,cfg['n_frequencies']))
                if not np.all(np.isfinite(result)):
                    raise FloatingPointError('Nonfinite true production spectral-GC reference')
        elif job['kind']=='evaluate':
            phase='spectral'
            fit=unit(root,digest,job['fit_name'])
            truth=unit(root,digest,job['truth_name'])
            result=evaluate(data,fit,job['meta'],truth,cfg,monitor)
        else:
            raise ValueError('Unrecognized production work unit')
        guard()
        with monitor.stage('CHECKPOINT_WRITE'):
            unit(root,digest,name,lambda:result)
        guard()
    except ProductionFailure as error:
        atomic_json({'kind':error.kind,'phase':error.phase,'reason':str(error)},root/'logs'/(name+'_failure.json'))
        raise
    except (MemoryError,np.linalg.LinAlgError,FloatingPointError) as error:
        kind='compute' if isinstance(error,MemoryError) else 'spectral' if phase=='spectral' else 'numerical'
        atomic_json({'kind':kind,'phase':phase,'reason':repr(error)},root/'logs'/(name+'_failure.json'))
        raise
    finally:
        monitor.finalize()
        final=process_final_snapshot()
        atomic_json({'configuration_digest':digest,'wall_seconds':job['elapsed_before']+time.perf_counter()-job['start_monotonic'],
            'CPU_seconds':final['cpu_user_seconds']+final['cpu_system_seconds'],'peak_self_RSS_bytes':monitor.peak_self_rss,
            'final_process':final},root/'logs'/(name+'_worker_resources.json'))


def run_job(root,digest,name,specification,monitor,progress):
    root=Path(root)
    if (root/'checkpoints/GRACEFUL_STOP.json').exists():
        raise ProductionFailure('interrupted','User requested stop at a committed work-unit boundary','between_units')
    verify_job(specification)
    decision=root/'logs'/(name+'_resources.json')
    if decision.exists():
        cost=json.loads(decision.read_text())
        if cost['configuration_digest']!=digest:
            raise ValueError('Resource budget configuration mismatch')
        if cost.get('failure_kind') not in (None,'interrupted'):
            raise ProductionFailure(cost['failure_kind'],cost['reason'],cost.get('failure_phase'))
    result=unit(root,digest,name)
    if result is not None:
        if not decision.exists():
            measured=json.loads((root/'logs'/(name+'_worker_resources.json')).read_text())
            atomic_json({**measured,**specification['meta'],'peak_RAM_bytes':measured['peak_self_RSS_bytes'],
                'resource_status':'WITHIN_CAPS','failure_kind':None,'resource_record_recovered':True},decision)
        return result,json.loads(decision.read_text())
    clock=root/'logs'/(name+'_clock.json')
    previous=json.loads(clock.read_text()) if clock.exists() else {}
    if previous and previous['configuration_digest']!=digest:
        raise ValueError('Resumed clock configuration mismatch')
    elapsed_before=previous.get('wall_seconds',0.)
    peak=previous.get('peak_RAM_bytes',0)
    stop=root/'checkpoints'/(name+'_stop.json')
    failure=root/'logs'/(name+'_failure.json')
    measured_path=root/'logs'/(name+'_worker_resources.json')
    for stale in (stop,failure,measured_path):
        if stale.exists():
            stale.unlink()
    start=time.perf_counter()
    resource=root/'resources'/(name+'_'+uuid.uuid4().hex[:10])
    job={**specification,'root':str(root),'digest':digest,'name':name,'resource_directory':str(resource),
        'start_monotonic':start,'elapsed_before':elapsed_before}
    path=root/'checkpoints'/(name+'_job.json')
    atomic_json(job,path)
    limits=job['config']['limits']
    wall_limit=job.get('remaining_wall_seconds',limits['wall_seconds'])
    reason=None
    telemetry_gap=False
    safety_process=psutil.Process()
    with monitor.stage('METHOD_WORK_UNIT/'+name+'/'+resource.name[-10:],**job['meta']):
        log=root/'logs'/(name+'.log')
        with log.open('a',encoding='utf8') as output:
            process=subprocess.Popen([sys.executable,'-u','-m','src.stats.bq38_jobs',str(path)],stdout=output,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            child=psutil.Process(process.pid)
            detail={}
            try:
                while process.poll() is None:
                    elapsed=elapsed_before+time.perf_counter()-start
                    # This call is independent of the profiling thread, CSV,
                    # GPU query and progress heartbeat. Never reuse stale RSS
                    # for enforcing the hard memory cap.
                    peak=max(peak,fresh_tree_rss(safety_process))
                    try:
                        cpu=child.cpu_times()
                        partial_cpu=cpu.user+cpu.system
                    except psutil.Error:
                        partial_cpu=0.
                    atomic_json({'configuration_digest':digest,'wall_seconds':elapsed,'peak_RAM_bytes':peak,
                        'CPU_seconds':previous.get('CPU_seconds',0.)+partial_cpu},clock)
                    reason=('hard wall time' if elapsed>wall_limit else 'hard process-tree RSS' if peak>limits['RAM_bytes']
                        else 'checkpoint disk reserve' if shutil.disk_usage(root).free<limits['disk_reserve_bytes'] else None)
                    if reason:
                        atomic_json({'reason':reason},stop)
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            process.terminate()
                            process.wait(timeout=10)
                        break
                    age=time.perf_counter()-monitor.latest.get('sample_monotonic',monitor.started)
                    if age>10 and not telemetry_gap:
                        with (root/'logs'/'telemetry_gaps.jsonl').open('a',encoding='utf8') as gaps:
                            gaps.write(json.dumps({'name':name,'age_seconds':age,'fresh_tree_RSS_bytes':peak,
                                'hard_limits_enforced':True})+'\n')
                    telemetry_gap=age>10
                    status=root/'checkpoints'/(name+'_progress.json')
                    detail=read_progress(status,detail)
                    progress.set(f"{job['meta']['cell']} {job['meta']['dataset_id']} {job['meta']['method']} {monitor.latest.get('stage',job['kind']).rsplit('/',1)[-1]} i{detail.get('iteration',0)}/1200")
                    time.sleep(.5)
            except BaseException:
                atomic_json({'reason':'interrupted'},stop)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=10)
                raise
        elapsed=elapsed_before+time.perf_counter()-start
        measured=json.loads(measured_path.read_text()) if measured_path.exists() else {}
        if measured.get('final_process') and monitor.sampler:
            monitor.sampler.final_process(measured['final_process'])
        peak=max(peak,monitor.latest.get('RSS_bytes',0),measured.get('peak_self_RSS_bytes',0))
        reason=reason or ('hard wall time' if elapsed>wall_limit else 'hard process-tree RSS' if peak>limits['RAM_bytes']
            else 'checkpoint disk reserve' if shutil.disk_usage(root).free<limits['disk_reserve_bytes'] else None)
        problem=json.loads(failure.read_text()) if failure.exists() else {}
        kind='compute' if reason else problem.get('kind')
        cost={**job['meta'],'configuration_digest':digest,'wall_seconds':elapsed,
            'CPU_seconds':previous.get('CPU_seconds',0.)+measured.get('CPU_seconds',0.),'peak_RAM_bytes':peak,
            'resource_status':'FAILED' if kind else 'WITHIN_CAPS','failure_kind':kind,'failure_phase':problem.get('phase',job['kind']),
            'reason':reason or problem.get('reason'),'log':str(log)}
        atomic_json(cost,clock)
        atomic_json(cost,decision)
        if kind:
            raise ProductionFailure(kind,cost['reason'],cost['failure_phase'])
        if process.returncode:
            raise RuntimeError(f"38A worker failed; committed work retained. {log}\n"+log.read_text(encoding='utf8',errors='replace')[-2500:])
        return unit(root,digest,name),cost


if __name__=='__main__':
    location=Path(sys.argv[1])
    spec=json.loads(location.read_text())
    with exclusive_run(Path(spec['root'])/'checkpoints'/(spec['name']+'_RUNNING.lock')):
        worker(location)

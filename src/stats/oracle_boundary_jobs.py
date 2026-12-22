"""Isolated resumable oracle work units, with inherited process-tree limits."""
from src.utils.oracle_boundary_environment import configure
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
from src.utils.pipeline_resource_monitor import process_final_snapshot
from src.utils.oracle_boundary_monitor import OracleResourceMonitor as PipelineResourceMonitor
from src.stats.oracle_boundary_support import configuration,unit,atomic_json,file_hash,exclusive_run
from src.stats.oracle_boundary_metrics import evaluate,gramians
from src.stats.oracle_boundary_geometry import select_geometry
from src.ssm.oracle_boundary_smoother import oracle_smoother


class ComputeLimit(RuntimeError):
    pass


def check_job(job):
    if configuration()!=job['config']:
        raise ValueError('37I worker numerical/source configuration mismatch')
    for path,expected in job['input_hashes'].items():
        if file_hash(path)!=expected:
            raise ValueError(f'37I committed input changed: {path}')


def worker(path):
    job=json.loads(Path(path).read_text())
    check_job(job)
    root,digest,name=Path(job['root']),job['digest'],job['name']
    monitor=PipelineResourceMonitor(job['resource_directory'],experiment=job['config']['experiment'],sample=False,
        metadata=job['meta'],status_path=root/'monitor_live.json')
    stop=root/'checkpoints'/(name+'_stop.json')
    def guard():
        if stop.exists():
            raise ComputeLimit(json.loads(stop.read_text())['reason'])
        if job['elapsed_before']+time.perf_counter()-job['start_monotonic']>job['config']['limits']['wall_seconds']:
            raise ComputeLimit('hard wall time')
    try:
        cfg=job['config']
        if job['kind']=='geometry':
            pool=unit(root,digest,job['pool_name'])
            result=select_geometry(pool,job['M_x'],job['pool_size'],job['selector'],cfg,monitor,guard)
        else:
            geometry=unit(root,digest,job['geometry_name'])
            net=unit(root,digest,job['network_name'])
            if job['kind']=='gramian':
                result=[{**job['meta'],**row} for row in gramians(net['A'],geometry['C'],geometry['R'],cfg,monitor,guard)]
            elif job['kind']=='oracle':
                latent=unit(root,digest,job['trajectory_name'])
                def observations():
                    with monitor.stage('DATA_SIMULATION'):
                        noise=np.random.default_rng(job['observation_seed']).multivariate_normal(np.zeros(cfg['M_y']),geometry['R'],cfg['T'])
                        return {**net,**latent,'C':geometry['C'],'R':geometry['R'],'y':latent['x']@geometry['C'].T+noise,
                            'observation_seed':job['observation_seed']}
                data_name=name+'_observations'
                data=unit(root,digest,data_name)
                if data is None:
                    data=observations()
                    with monitor.stage('CHECKPOINT_WRITE'):
                        unit(root,digest,data_name,lambda:data)
                result=oracle_smoother(data,monitor,guard)
                if any(not np.all(np.isfinite(result[key])) for key in ('filtered_mean','smoothed_mean','filtered_covariance','smoothed_covariance')):
                    raise FloatingPointError('Nonfinite oracle posterior')
                result={'evaluation':evaluate(data,result,geometry,job['meta'],monitor),'arrays':result,
                    'observation_data_SHA256':file_hash(root/'artifacts'/(data_name+'.pkl'))}
            else:
                raise ValueError('Unrecognized oracle-only work unit')
        guard()
        with monitor.stage('CHECKPOINT_WRITE'):
            unit(root,digest,name,lambda:result)
        guard()
    except BaseException as error:
        atomic_json({'exception':type(error).__name__,'reason':str(error),'compute_limited':isinstance(error,(ComputeLimit,MemoryError))},
            root/'logs'/(name+'_failure.json'))
        raise
    finally:
        monitor.finalize()
        final=process_final_snapshot()
        atomic_json({'configuration_digest':digest,'worker_CPU_seconds':final['cpu_user_seconds']+final['cpu_system_seconds'],
            'final_process':final,'peak_self_RSS_bytes':monitor.peak_self_rss,
            'elapsed_seconds':job['elapsed_before']+time.perf_counter()-job['start_monotonic']},root/'logs'/(name+'_worker_resources.json'))


def run_job(root,digest,name,specification,monitor,progress):
    root=Path(root)
    check_job(specification)
    decision=root/'logs'/(name+'_resources.json')
    if decision.exists():
        cost=json.loads(decision.read_text())
        if cost['configuration_digest']!=digest:
            raise ValueError('37I resource budget configuration mismatch')
        if cost['compute_limited']:
            raise ComputeLimit(cost['reason'])
    result=unit(root,digest,name)
    if result is not None:
        if specification['kind']=='oracle':
            observed=root/'artifacts'/(name+'_observations.pkl')
            if file_hash(observed)!=result['observation_data_SHA256']:
                raise ValueError('37I completed oracle observation-data hash mismatch')
        if not decision.exists():
            measured=json.loads((root/'logs'/(name+'_worker_resources.json')).read_text())
            atomic_json({'configuration_digest':digest,'wall_seconds':measured['elapsed_seconds'],
                'CPU_seconds':measured['worker_CPU_seconds'],'peak_RAM_bytes':measured['peak_self_RSS_bytes'],
                'compute_limited':False,'resource_record_recovered':True},decision)
        return result,json.loads(decision.read_text())
    clock=root/'logs'/(name+'_clock.json')
    prior=json.loads(clock.read_text()) if clock.exists() else {}
    if prior and prior['configuration_digest']!=digest:
        raise ValueError('37I resumed wall clock configuration mismatch')
    elapsed_before=prior.get('wall_seconds',0.)
    peak=prior.get('peak_RAM_bytes',0)
    stop=root/'checkpoints'/(name+'_stop.json')
    failure=root/'logs'/(name+'_failure.json')
    measured_path=root/'logs'/(name+'_worker_resources.json')
    for stale in (stop,failure,measured_path):
        if stale.exists():
            stale.unlink()
    start=time.perf_counter()
    resource=root/'resources'/(name+'_'+uuid.uuid4().hex[:10])
    job={**specification,'name':name,'root':str(root),'digest':digest,'resource_directory':str(resource),
        'start_monotonic':start,'elapsed_before':elapsed_before}
    job_path=root/'checkpoints'/(name+'_job.json')
    atomic_json(job,job_path)
    limits=job['config']['limits']
    reason=None
    with monitor.stage('METHOD_WORK_UNIT',**job['meta']):
        log=root/'logs'/(name+'.log')
        with log.open('a',encoding='utf8') as output:
            process=subprocess.Popen([sys.executable,'-u','-m','src.stats.oracle_boundary_jobs',str(job_path)],stdout=output,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            child=psutil.Process(process.pid)
            try:
                while process.poll() is None:
                    elapsed=elapsed_before+time.perf_counter()-start
                    peak=max(peak,monitor.latest.get('RSS_bytes',0))
                    try:
                        cpu=child.cpu_times()
                        cpu_seconds=cpu.user+cpu.system
                    except psutil.Error:
                        cpu_seconds=0.
                    atomic_json({'configuration_digest':digest,'wall_seconds':elapsed,'peak_RAM_bytes':peak,
                        'CPU_seconds':prior.get('CPU_seconds',0.)+cpu_seconds},clock)
                    if elapsed>limits['wall_seconds']:
                        reason='hard wall time'
                    elif peak>limits['RAM_bytes']:
                        reason='hard process-tree RSS'
                    elif shutil.disk_usage(root).free<limits['disk_reserve_bytes']:
                        reason='checkpoint disk reserve'
                    if reason:
                        atomic_json({'reason':reason},stop)
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            process.terminate()
                            process.wait(timeout=10)
                        break
                    latest=monitor.latest
                    if latest and time.perf_counter()-latest['sample_monotonic']>10:
                        raise RuntimeError('Resource sampler heartbeat became stale; safety accounting cannot continue')
                    progress.set(f"{job['meta'].get('dataset_id',name)} {latest.get('stage',job['kind'])}")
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
        if reason is None:
            reason=('hard wall time' if elapsed>limits['wall_seconds'] else 'hard process-tree RSS' if peak>limits['RAM_bytes']
                else 'checkpoint disk reserve' if shutil.disk_usage(root).free<limits['disk_reserve_bytes'] else None)
        problem=json.loads(failure.read_text()) if failure.exists() else {}
        limited=bool(reason or problem.get('compute_limited'))
        cost={**job['meta'],'configuration_digest':digest,'wall_seconds':elapsed,
            'CPU_seconds':prior.get('CPU_seconds',0.)+measured.get('worker_CPU_seconds',0.),'peak_RAM_bytes':peak,
            'compute_limited':limited,'reason':reason or problem.get('reason'),
            'historical_wall_warning':elapsed>limits['warning_wall_seconds'],'historical_RAM_warning':peak>limits['warning_RAM_bytes']}
        atomic_json(cost,decision)
        atomic_json(cost,clock)
        if limited:
            raise ComputeLimit(cost['reason'])
        if process.returncode:
            raise RuntimeError(f"37I numerical/implementation failure; no scientific completion claimed. {log}\n"+log.read_text(encoding='utf8',errors='replace')[-2500:])
        return unit(root,digest,name),cost


if __name__=='__main__':
    location=Path(sys.argv[1])
    job=json.loads(location.read_text())
    with exclusive_run(Path(job['root'])/'checkpoints'/(job['name']+'_RUNNING.lock')):
        worker(location)

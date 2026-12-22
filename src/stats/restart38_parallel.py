"""Fixed-work 1/2/4 process benchmark with independent aggregate safety checks."""
from src.utils.restart38_environment import configure
configure()
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time
import numpy as np
import psutil
from src.utils.restart38_environment import verify_threads
from src.utils.restart38_paging import PagingCounters,paging_safe,unsafe_pressure,resource_sample,POLICY
from src.utils.pipeline_resource_monitor import ProcessTreeSampler
from src.utils.compact84_monitor import fresh_tree_rss
from src.stats.restart38_validation import raw_step
from src.stats.opt38_support import hard_model,identify_hard_case,parent_unit
from src.utils.restart38_io import unit as artifact
from src.utils.gp_nonvar_io import atomic_json,atomic_csv


def benchmark_worker(argument):
    solver,steps=argument
    configure()
    pools=verify_threads()
    model=hard_model(identify_hard_case())
    data=parent_unit('data_370106_0')['data']
    start,cpu=time.perf_counter(),time.process_time()
    for _ in range(steps):
        raw,stats,profile=raw_step(model,data,solver,False)
        del raw,stats
    return dict(numerical_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu,
        E_steps=steps,threadpools=pools)


def choose_workers(rows):
    baseline=next(r for r in rows if r['workers']==1)
    eligible=[r for r in rows if r.get('completed') and r.get('RAM_safe') and not r.get('stop_reason') and
        (r.get('paging_safe') or r['workers']==1 and r.get('paging_reason')=='INSUFFICIENT_OR_MISSING_PAGING_TELEMETRY') and
        r.get('parallel_efficiency',0)>=.65 and (r['workers']==1 or r.get('throughput_speedup',0)>=1.10)]
    if not eligible:
        return dict(workers=1,status='38A_R_COMPUTE_LIMITED',safety='Serial benchmark did not complete safely',
            throughput_speedup=None,parallel_efficiency=None)
    chosen=max(eligible,key=lambda r:r['workers'])
    return dict(workers=chosen['workers'],throughput_speedup=chosen.get('throughput_speedup',1.),
        parallel_efficiency=chosen.get('parallel_efficiency',1.),
        status='SELECTED_SAFE_PARALLELISM' if chosen['workers']>1 else 'SERIAL_FALLBACK',
        safety=chosen.get('paging_reason','one-worker conservative fallback'))


def cached_selection(root,digest):
    for name in ('parallelism_benchmark_selection','parallelism_benchmark'):
        cached=artifact(root,digest,name)
        if cached is not None and cached.get('status')!='38A_R_COMPUTE_LIMITED' and cached.get('paging_policy_version')==POLICY['version']:
            return cached
    return None


def benchmark(root,digest,config,solver,progress):
    cached=cached_selection(root,digest)
    if cached is not None:
        return cached
    root=Path(root)
    steps=max(2,int(math.ceil(30./max(solver['median_E_step_seconds'],1e-6))))
    rows=[]; resources=[]
    for workers in (1,2,4):
        progress.set(f'parallel benchmark workers={workers}, {steps} E-steps/task')
        paging=PagingCounters()
        if workers>1 and not paging.available:
            rows.append(dict(workers=workers,completed=False,RAM_safe=False,paging_safe=False,
                paging_reason='PAGING_TELEMETRY_UNAVAILABLE',E_steps_per_task=steps))
            paging.close()
            continue
        sampler=ProcessTreeSampler()
        executor=ProcessPoolExecutor(max_workers=workers)
        start=time.perf_counter()
        futures=[executor.submit(benchmark_worker,(solver['solver'],steps)) for _ in range(4)]
        peak=0; samples=[]; stop_reason=None; last=-float('inf')
        try:
            while not all(f.done() for f in futures):
                elapsed=time.perf_counter()-start
                peak=max(peak,fresh_tree_rss(psutil.Process()))
                if peak>config['aggregate_RAM_limit_bytes']:
                    stop_reason='AGGREGATE_RAM_LIMIT'
                if (root/'GRACEFUL_STOP.json').exists():
                    stop_reason='USER_REQUESTED_STOP'
                if elapsed>config['limits']['wall_seconds']:
                    stop_reason='HARD_WALL_LIMIT'
                if elapsed-last>=5:
                    sample=resource_sample(sampler,paging,workers=workers,elapsed_seconds=elapsed,
                        I_O_wait=None if not hasattr(psutil.cpu_times(),'iowait') else psutil.cpu_times().iowait)
                    samples.append(sample)
                    last=elapsed
                    okay,reason=paging_safe(samples)
                    if not okay and unsafe_pressure(reason):
                        stop_reason=reason
                if stop_reason:
                    for process in list(executor._processes.values()):
                        process.terminate()
                    break
                progress.set(f'parallel benchmark {workers} workers, {sum(f.done() for f in futures)}/4 tasks')
                time.sleep(.5)
            elapsed=time.perf_counter()-start
            results=[] if stop_reason else [f.result() for f in futures]
        except BaseException:
            for process in list(executor._processes.values()):
                process.terminate()
            raise
        finally:
            executor.shutdown(wait=True,cancel_futures=True)
            paging.close()
        safe,reason=paging_safe(samples)
        cpu=[r['normalized_CPU_percent'] for r in samples]
        row=dict(workers=workers,completed=bool(results),total_batch_wall_seconds=elapsed,
            sum_worker_numerical_seconds=sum(r['numerical_seconds'] for r in results),
            peak_process_tree_RAM=peak,RAM_safe=peak<=config['aggregate_RAM_limit_bytes'],paging_safe=safe,
            paging_reason=reason,mean_CPU_utilization=float(np.mean(cpu)) if cpu else None,
            max_CPU_utilization=max(cpu) if cpu else None,swap_activity=reason,I_O_wait=None,
            E_steps_per_task=steps,task_count=4,scientific_outputs_committed=False,stop_reason=stop_reason)
        base=elapsed if workers==1 else rows[0]['total_batch_wall_seconds']
        row.update(throughput_speedup=base/elapsed,parallel_efficiency=base/elapsed/workers)
        rows.append(row); resources.extend(samples)
        atomic_csv(rows,root/'parallelism_benchmark.csv')
        atomic_csv(resources,root/'parallelism_resource_summary.csv')
        if stop_reason:
            break
    selected=choose_workers(rows)
    selected.update(E_steps_per_task=steps,paging_policy_version=POLICY['version'])
    atomic_json(selected,root/'selected_worker_count.json')
    attempts=root/'stage_3_parallelism_benchmark'/'attempts'
    attempt=attempts/f'{len(list(attempts.glob("attempt_*")))+1:04d}'
    attempt=attempts/('attempt_'+attempt.name)
    from src.utils.opt38_io import atomic_copy
    for name in ('parallelism_benchmark.csv','parallelism_resource_summary.csv','selected_worker_count.json'):
        atomic_copy(root/name,attempt/name)
    if selected['status']=='38A_R_COMPUTE_LIMITED':
        return selected  # A transient safety stop must be benchmarked afresh on resume.
    return artifact(root,digest,'parallelism_benchmark_selection',lambda:selected)


configure()

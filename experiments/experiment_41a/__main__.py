"""Run the 41A smoke, pilot and confirmation stages with resumable work units."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import os
import shutil
import sys
import time

from src.stats import sparse41_study as study
from src.stats.sparse41_checks import validate
from src.stats.sparse41_report import report
from src.stats.oracle_boundary_support import exclusive_run
from src.utils.qshrink38_io import atomic_json, unit
from src.utils.research_progress import duration
import psutil


STAGES = ('smoke','pilot','confirmation')
LAUNCHER = 'experiments/experiment_41a/__main__.py'
SERIAL_LARGE_LAUNCHER = 'f3e46d4365a2d966f6a90276534c397cac07c3d9ce47746080beef083d23f732'


def phase(root,cfg,digest,stage,workers,large_workers):
    items = list(study.jobs(cfg,stage))
    done = {}
    mesh = [[],[]]
    for job in items:
        name = study.key(job)
        saved = unit(root,digest,name+'_DONE')
        if saved is None:
            mesh[int(job['kind']=='large')].append(job)
        else:
            done[name] = saved
    started = time.monotonic()
    width = 0
    def bar(active):
        nonlocal width
        n = int(18*len(done)/len(items))
        elapsed = time.monotonic()-started
        columns = max(40,shutil.get_terminal_size(fallback=(120,24)).columns)-1
        prefix = f"41A {stage} [{'#'*n}{'-'*(18-n)}] {len(done)}/{len(items)}"
        clock = f' | {duration(elapsed)}'
        detail = ', '.join(f"{j['kind']} {j['seed']} rho={j['rho']:g}" for j in active)
        line = prefix + f' | {len(active)} workers | ' + detail
        line = line[:columns-len(clock)] + clock
        sys.stderr.write('\r'+line+' '*max(0,min(width,columns)-len(line)))
        sys.stderr.flush()
        width = len(line)
    bar([])
    try:
        # Give high-scale Kalman work a separate process pool and release its
        # allocator before coordinator-side report aggregation.
        for group, limit in zip(mesh,(workers,large_workers)):
            if not group:
                continue
            live = {}
            pool = ProcessPoolExecutor(max_workers=min(limit,len(group)))
            try:
                pending = iter(group)
                for job in pending:
                    live[pool.submit(study.execute_job,root,digest,cfg,job)] = job
                    if len(live)==limit:
                        break
                while live:
                    bar(live.values())
                    ready, _ = wait(live,timeout=2,return_when=FIRST_COMPLETED)
                    for future in ready:
                        job = live.pop(future)
                        done[study.key(job)] = future.result()
                        next_job = next(pending,None)
                        if next_job is not None:
                            live[pool.submit(study.execute_job,root,digest,cfg,next_job)] = next_job
            finally:
                pool.shutdown(wait=True,cancel_futures=True)
        bar([])
    finally:
        sys.stderr.write('\n')
        sys.stderr.flush()
    costs = [done[study.key(i)] for i in items]
    return costs,time.monotonic()-started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through-stage',choices=STAGES,default='confirmation')
    parser.add_argument('--workers',type=int,choices=(1,2,3,4),default=2,
        help='Maximum concurrent ordinary cases.')
    parser.add_argument('--large-workers',type=int,choices=(1,2),default=1,
        help='Maximum concurrent 84-source cases, subject to a stricter memory limit.')
    parser.add_argument('--resume',action='store_true',help='Reuse all digest-verified completed work.')
    args = parser.parse_args()
    cfg = study.configuration()
    launcher_hash = cfg['code'][LAUNCHER]
    root = study.ROOT
    root.mkdir(parents=True,exist_ok=True)
    with exclusive_run(root/'_RUNNING.lock'):
        config_path = root/'experiment_config.json'
        if config_path.exists():
            if not args.resume:
                parser.error('Saved 41A results exist. Use --resume.')
            saved = json.loads(config_path.read_text())
            # The pilot launcher was serial at 84 sources. Only its scheduler
            # and resource plan changed. Preserve its fingerprint for existing
            # work after checking every scientific field and implementation hash.
            if saved['code'].get(LAUNCHER)==SERIAL_LARGE_LAUNCHER:
                cfg['code'][LAUNCHER] = SERIAL_LARGE_LAUNCHER
            if study.configuration_digest(saved) != study.configuration_digest(cfg):
                parser.error('41A saved configuration or code differs. Preserve these outputs before starting a new design.')
        else:
            atomic_json(cfg,config_path)
        digest = study.configuration_digest(cfg)
        try:
            study.verify_threads()
            checks = validate(cfg['tolerance'])
            atomic_json(checks,root/'validation.json')
            vm = psutil.virtual_memory()
            cores = psutil.cpu_count(logical=False) or 1
            # Allow 1.25 GiB per ordinary worker plus 1.5 GiB free for OS/Drive.
            memory_limit = max(1,int((vm.available-1.5*2**30)//(1.25*2**30)))
            workers = min(args.workers,cores,memory_limit)
            large_memory_limit = max(1,int((vm.available-1.5*2**30)//(2*2**30)))
            large_workers = min(args.large_workers,cores,large_memory_limit)
            print(f'41A using up to {workers} ordinary and {large_workers} 84-source workers, 1 BLAS thread each.')
            atomic_json(dict(requested=args.workers,ordinary_workers=workers,
                requested_large=args.large_workers,large_workers=large_workers,launcher_SHA256=launcher_hash,
                inner_threads=1,physical_cores=cores,logical_cpus=os.cpu_count(),
                installed_RAM=vm.total,available_RAM=vm.available),root/'worker_plan.json')
            for stage in STAGES[:STAGES.index(args.through_stage)+1]:
                status = root/stage/'_COMPLETED.json'
                if status.exists():
                    if json.loads(status.read_text())['configuration_digest'] != digest:
                        raise ValueError(f'{stage} completion digest mismatch')
                    continue
                atomic_json(dict(status='RUNNING',stage=stage,configuration_digest=digest),
                            root/'terminal_status.json')
                # Recheck at stage entry after the preceding report frees its
                # arrays. A busier machine can fall back to a single large case.
                vm = psutil.virtual_memory()
                stage_large_workers = min(large_workers,max(1,int((vm.available-1.5*2**30)//(2*2**30))))
                costs,wall = phase(root,cfg,digest,stage,workers,stage_large_workers)
                report(root,digest,cfg,stage,costs,wall,workers)
                atomic_json(dict(configuration_digest=digest,stage=stage),status)
            atomic_json(dict(status='COMPLETED',through_stage=args.through_stage,configuration_digest=digest),
                        root/'terminal_status.json')
        except (Exception,KeyboardInterrupt) as error:
            atomic_json(dict(status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAILED',
                error=repr(error),configuration_digest=digest),root/'terminal_status.json')
            raise


if __name__ == '__main__':
    main()

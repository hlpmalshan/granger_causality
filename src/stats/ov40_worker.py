"""Single-thread bounded 40C worker; durable completed maps survive restarts."""
from src.utils.ov40_environment import configure
configure()
import json
import sys
import time
from pathlib import Path
import psutil
from src.stats.ov40_support import unit,file_hash
from src.stats.ov40_jobs import fit
from src.utils.qshrink38_io import atomic_json
from src.utils.restart38_environment import verify_threads
from src.stats.intg38_worker import ResourceStop
configure()


def worker(request):
    job=json.loads(Path(request).read_text());root,cache=Path(job['root']),Path(job['cache'])
    cfg,digest,spec,work=job['config'],job['digest'],job['spec'],job['name'];started=time.perf_counter();pools=[]
    def guard():
        try:
            if psutil.Process(job['coordinator_pid']).create_time()!=job['coordinator_create_time']:raise ResourceStop('Coordinator changed')
        except psutil.NoSuchProcess:raise ResourceStop('Coordinator exited')
        control=cache/'logs'/(work+'_control.json')
        if control.exists():raise ResourceStop(json.loads(control.read_text())['reason'])
        if (root/'GRACEFUL_STOP.json').exists():raise ResourceStop('User requested graceful stop')
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:raise ResourceStop('40C work-unit wall limit')
    def progress(text):atomic_json(dict(iteration=text),cache/'logs'/(work+'_progress.json'));guard()
    try:
        pools=verify_threads()
        for source,sha in {**cfg['implementation_hashes'],**cfg['dependency_hashes']}.items():
            if file_hash(source)!=sha:raise ValueError('Frozen 40C source changed: '+source)
        if spec['kind']=='RESCUE':
            from src.stats.ov40_validation import rescue
            value=rescue(root,cfg,guard,progress)
        elif spec['kind']=='PREFLIGHT':
            from src.stats.ov40_validation import native
            value=native(root,cfg,digest,guard,progress)
        else:
            from src.stats.ov40_jobs import evaluate_fit
            operation=evaluate_fit if spec['kind']=='EVAL' else fit
            value=operation(root,digest,cfg,spec['item'],guard,progress)
        guard();unit(root,digest,work,lambda:value)
    except BaseException as error:
        atomic_json(dict(category='RESOURCE_STOP' if isinstance(error,ResourceStop) else getattr(error,'category','40C_IMPLEMENTATION_FAILURE'),reason=str(error)),cache/'logs'/(work+'_failure.json'))
        raise
    finally:atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(work+'_worker_cost.json'))


if __name__=='__main__':worker(sys.argv[1])

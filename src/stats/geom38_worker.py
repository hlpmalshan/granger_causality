"""Resource-bounded 38P jobs, one numerical thread and one worker."""
from src.utils.geom38_environment import configure
configure()
import json
import sys
import time
from pathlib import Path
import psutil
from src.stats.geom38_support import unit,name,file_hash
from src.stats.geom38_jobs import acquire,geometry,profiles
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
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:raise ResourceStop('38P work-unit lifetime wall limit')
    def progress(text):
        atomic_json(dict(iteration=text),cache/'logs'/(work+'_progress.json'));guard()
    try:
        pools=verify_threads()
        for source,sha in {**cfg['implementation_hashes'],**cfg['dependency_hashes']}.items():
            if file_hash(source)!=sha:raise ValueError('Frozen 38P source changed: '+source)
        item=spec.get('item')
        if spec['kind']=='ACC':value=acquire(root,digest,cfg,item,guard,progress)
        elif spec['kind']=='SMOKE':
            from src.stats.geom38_validation import native_smoke
            value=native_smoke(root,digest,cfg,guard,progress)
        else:
            reference=unit(root,digest,spec['reference'])
            param=reference['param'] if 'param' in reference else reference['state'].param
            if spec['kind']=='GEOMETRY':
                value=geometry(root,digest,cfg,item,param,spec['reference_label'],spec['stationary'],guard,progress)
            elif spec['kind']=='PROFILE':
                value=profiles(root,digest,cfg,item,param,unit(root,digest,spec['geometry']),guard,progress)
            else:raise ValueError('Unknown 38P work kind')
        guard();unit(root,digest,work,lambda:value)
    except BaseException as error:
        atomic_json(dict(category='RESOURCE_STOP' if isinstance(error,ResourceStop) else '38P_IMPLEMENTATION_FAILURE',
            reason=str(error),exception=type(error).__name__),cache/'logs'/(work+'_failure.json'))
        raise
    finally:atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(work+'_worker_cost.json'))


if __name__=='__main__':worker(sys.argv[1])

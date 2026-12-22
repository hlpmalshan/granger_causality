"""One 38N continuation or curvature unit; no historical writes."""
from src.utils.ridge38_environment import configure
configure()
import json
import sys
import time
from pathlib import Path
import psutil
from src.ssm.ridge38_continuation import continue_fit
from src.ssm.ridge38_curvature import probe
from src.stats.ridge38_support import unit,name,file_hash
from src.utils.qshrink38_io import atomic_json
from src.utils.restart38_environment import verify_threads
from src.stats.intg38_worker import ResourceStop
configure()


def worker(request):
    job=json.loads(Path(request).read_text()); root,cache=Path(job['root']),Path(job['cache'])
    cfg,digest,spec,work=job['config'],job['digest'],job['spec'],job['name']
    started=time.perf_counter(); pools=[]
    def guard():
        try:
            if psutil.Process(job['coordinator_pid']).create_time()!=job['coordinator_create_time']:
                raise ResourceStop('Coordinator PID changed')
        except psutil.NoSuchProcess:
            raise ResourceStop('Coordinator exited')
        control=cache/'logs'/(work+'_control.json')
        if control.exists():
            raise ResourceStop(json.loads(control.read_text())['reason'])
        if (root/'GRACEFUL_STOP.json').exists():
            raise ResourceStop('User requested graceful stop')
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:
            raise ResourceStop('38N trajectory lifetime wall limit')
    def progress(text):
        atomic_json(dict(iteration=text),cache/'logs'/(work+'_progress.json')); guard()
    try:
        pools=verify_threads()
        for source,sha in {**cfg['implementation_hashes'],**cfg['dependency_hashes']}.items():
            if file_hash(source)!=sha:
                raise ValueError('Frozen 38N implementation changed: '+source)
        item=spec['item']; data=unit(root,digest,'DATA')['data']
        if spec['kind'] in ('CONTINUE','QUALIFY'):
            seed=unit(root,digest,'SEED_'+name(item))['state']
            identity=dict(trajectory=item,seed_SHA256=file_hash(root/'artifacts'/('SEED_'+name(item)+'.pkl')),
                          numerical_config=digest,max_total_iterations=cfg['max_total_iterations'])
            value=continue_fit(data,seed,item,cfg,root/'checkpoints'/work/'model.pkl',digest,identity,
                               guard,progress,step_limit=spec.get('step_limit'))
            if spec['kind']=='QUALIFY':
                value=dict(completed=True,qualification=value)
        elif spec['kind']=='CURVATURE':
            state=unit(root,digest,'CONT_'+name(item))['state']
            value=probe(data,state,item,cfg,root/'probes'/name(item),digest,guard)
        else:
            raise ValueError('Unknown 38N work type')
        guard(); unit(root,digest,work,lambda:value)
    except BaseException as error:
        failure=dict(category=getattr(error,'category','RESOURCE_STOP' if isinstance(error,ResourceStop) else '38N_IMPLEMENTATION_FAILURE'),
                     reason=str(error),exception=type(error).__name__)
        atomic_json(failure,cache/'logs'/(work+'_failure.json'))
        print(json.dumps(failure),file=sys.stderr,flush=True)
        raise
    finally:
        atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(work+'_worker_cost.json'))


if __name__=='__main__':
    worker(sys.argv[1])

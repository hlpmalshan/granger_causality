"""Resource-supervised single-thread 40H work units."""
import json
import sys
import time
from pathlib import Path
from src.stats.structured40h_data import ROOT,legacy,verify,unit,atomic_json
from src.stats.structured40h_work import screen,trajectory_rows,candidates,score_case,branches
from src.stats.structured40h_checks import preflight,metric_qualification,scale_probe
import psutil
from src.utils.restart38_environment import verify_threads
from src.stats.intg38_worker import ResourceStop


def worker(request):
    job=json.loads(Path(request).read_text())
    root,cache=Path(job['root']),Path(job['cache'])
    if not root.resolve().is_relative_to(ROOT.resolve()) or not cache.resolve().is_relative_to(root.resolve()):
        raise ValueError('40H worker path escapes the experiment')
    cfg,digest,spec,name=(job[k] for k in ('config','digest','spec','name'))
    started=time.perf_counter();pools=[]
    def guard():
        try:
            if psutil.Process(job['coordinator_pid']).create_time()!=job['coordinator_create_time']:
                raise ResourceStop('Coordinator changed')
        except psutil.NoSuchProcess:
            raise ResourceStop('Coordinator exited')
        control=cache/'logs'/(name+'_control.json')
        if control.exists():
            raise ResourceStop(json.loads(control.read_text())['reason'])
        if (ROOT/'GRACEFUL_STOP.json').exists():
            raise ResourceStop('User requested graceful stop')
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:
            raise ResourceStop('40H work-unit wall limit')
    def progress(message):
        atomic_json(dict(iteration=message),cache/'logs'/(name+'_progress.json'))
        guard()
    try:
        legacy.configure()
        pools=verify_threads()
        verify(cfg)
        kind=spec['kind']
        if kind in ('PREFLIGHT','SMOKE'):
            result=preflight(root,cfg,digest,guard,progress,smoke=kind=='SMOKE')
        elif kind=='SCALE':
            result=scale_probe(cfg,spec['dimension'],guard)
        elif kind=='DIAGNOSTICS':
            result=trajectory_rows(root,cfg,digest,spec['item'],spec['arms'],guard)
        elif kind=='SCREEN':
            result=screen(root,cfg,digest,spec['item'],guard,progress,spec.get('arms'))
        else:
            action={'CAND':candidates,'SCORE':score_case,'BRANCH':branches,'METRIC_CHECK':metric_qualification}[kind]
            result=action(root,cfg,digest,spec['item'],guard,progress)
        guard()
        unit(root,digest,name,lambda:result)
    except BaseException as error:
        atomic_json(dict(category='RESOURCE_STOP' if isinstance(error,ResourceStop) else '40H_IMPLEMENTATION_FAILURE',
            reason=str(error)),cache/'logs'/(name+'_failure.json'))
        raise
    finally:
        atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(name+'_worker_cost.json'))


if __name__=='__main__':
    worker(sys.argv[1])

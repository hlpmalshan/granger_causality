"""Single-thread bounded 40E worker; durable completed maps survive restarts."""
from src.stats.trajectory40_data import ROOT,configure,verify_sources
configure()
import json
import sys
import time
from pathlib import Path
import psutil
from src.stats.fwl40_support import unit,file_hash
from src.stats.trajectory40_workflow import dispatch
from src.utils.qshrink38_io import atomic_json
from src.utils.restart38_environment import verify_threads
from src.stats.intg38_worker import ResourceStop
configure()


def worker(request):
    job=json.loads(Path(request).read_text());root,cache=Path(job['root']),Path(job['cache'])
    if not root.resolve().is_relative_to(ROOT.resolve()) or not cache.resolve().is_relative_to(root.resolve()):
        raise ValueError('40E worker output path escapes the dedicated results directory')
    cfg,digest,spec,work=job['config'],job['digest'],job['spec'],job['name'];started=time.perf_counter();pools=[]
    def guard():
        try:
            if psutil.Process(job['coordinator_pid']).create_time()!=job['coordinator_create_time']:raise ResourceStop('Coordinator changed')
        except psutil.NoSuchProcess:raise ResourceStop('Coordinator exited')
        control=cache/'logs'/(work+'_control.json')
        if control.exists():raise ResourceStop(json.loads(control.read_text())['reason'])
        if (ROOT/'GRACEFUL_STOP.json').exists():raise ResourceStop('User requested graceful stop')
        if job['elapsed_before']+time.perf_counter()-started>job['remaining_wall_seconds']:raise ResourceStop('40E work-unit wall limit')
    def progress(text):atomic_json(dict(iteration=text),cache/'logs'/(work+'_progress.json'));guard()
    try:
        pools=verify_threads()
        verify_sources(cfg)
        value=dispatch(spec['kind'],root,digest,cfg,spec.get('item'),guard,progress)
        if spec['kind']=='PREFLIGHT' and sys.platform.startswith('linux'):
            from src.stats.portable_40e_runtime import replay_saved_transition
            from src.utils.edge_uq_experiment_support import configuration_digest
            value['saved_transition_replay']=replay_saved_transition(ROOT,cfg,configuration_digest(cfg),guard)
            value['archive_replay_comparison']='cross_platform_relative_tolerance'
            value['archive_replay_sweeps']=value.pop('exact_archive_replay_sweeps')
        guard();unit(root,digest,work,lambda:value)
    except BaseException as error:
        atomic_json(dict(category='RESOURCE_STOP' if isinstance(error,ResourceStop) else getattr(error,'category','40E_IMPLEMENTATION_FAILURE'),reason=str(error)),cache/'logs'/(work+'_failure.json'))
        raise
    finally:atomic_json(dict(CPU_seconds=time.process_time(),threadpools=pools),cache/'logs'/(work+'_worker_cost.json'))


if __name__=='__main__':worker(sys.argv[1])

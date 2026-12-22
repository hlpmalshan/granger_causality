"""Reuse resource supervision with coordinator-owned, uniquely written controls."""
from src.utils.qshrink38_environment import configure
configure()
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import psutil
from src.stats.restart38_execution import Executor as ResourceExecutor
from src.utils.qshrink38_io import atomic_json,atomic_csv,unit
from src.utils.gp_nonvar_io import checkpoint_load
from src.stats.gp_moment_meg_support import file_hash
from src.stats.qshrink38_support import load_parent
from src.utils.restart38_environment import PARENT
configure()


class WorkFailure(RuntimeError):
    def __init__(self,category,reason):
        self.category=category
        super().__init__(reason)


class Executor(ResourceExecutor):
    def __init__(self,*args,**kwargs):
        self.first_failure=None
        super().__init__(*args,**kwargs)

    def request_stop(self,reason,category='RESOURCE_STOP'):
        with self.lock:
            if self.reason is None:
                self.reason=reason; self.first_failure=dict(category=category,reason=reason)
            for name in list(self.active):
                try:
                    atomic_json(self.first_failure,self.cache/'logs'/(name+'_control.json'))
                except OSError as error:
                    # Keep the original scientific/resource failure intact.
                    self.first_failure.setdefault('secondary_control_io_errors',[]).append(str(error))

    def close(self):
        self.stop.set(); self.thread.join(timeout=10)
        if self.samples:
            try:
                atomic_csv(self.samples,self.root/'resource_samples.csv')
            except OSError as error:
                print('Optional resource-summary write deferred: '+str(error),flush=True)

    def run(self,name,spec):
        saved=unit(self.root,self.digest,name)
        if saved is not None:
            return saved,json.loads((self.root/'logs'/(name+'_cost.json')).read_text())
        reused=self.reuse(name,spec)
        if reused is not None:
            return reused
        while not self.slots.acquire(timeout=.5):
            if self.reason:
                raise WorkFailure(self.first_failure['category'],self.reason)
        try:
            if self.reason:
                raise WorkFailure(self.first_failure['category'],self.reason)
            return self._process(name,spec,self.root/'logs'/(name+'_cost.json'))
        finally:
            self.slots.release()

    def reuse(self,name,spec):
        if spec.get('reuse_name'):
            value=unit(self.root,self.digest,spec['reuse_name'])
            if value is None or not value.get('converged',False) or value.get('q_method')!=spec['q_method']:
                return None
            value={**value,'source':'38A_QSHRINK_verified_same_estimator_reuse','reused_from':spec['reuse_name']}
        elif spec['kind']=='fit' and spec['q_method']=='KNOWN':
            from src.stats.restart38_support import eligible_parent,parent_prefix
            meta=spec['meta']; prefix=parent_prefix(meta['cell'],meta['network'],meta['replicate'])
            value=eligible_parent(prefix+'_'+spec['method']+'_fit',meta['cell'])
            if value is None:
                return None
            value={**value,'q_method':'KNOWN','q_trace':[],'source':'historical_known_Q_same_estimator_reuse','failure_category':None}
        else:
            return None
        if spec.get('support_name'):
            support=unit(self.root,self.digest,spec['support_name'])['support']
            if not np.array_equal(value['retained'],support['retained']) or value['initialization_hashes']!=dict(A=support['initial_A_SHA256'],alpha=support['initial_alpha_SHA256']):
                return None
            value['support_SHA256']=file_hash(self.root/'artifacts'/(spec['support_name']+'.pkl'))
        cost=dict(**spec['meta'],configuration_digest=self.digest,wall_seconds=0.,CPU_seconds=0.,peak_RAM_bytes=0,
            resource_status='REUSED',components_current={},failure_kind=value.get('failure_category'))
        atomic_json(cost,self.root/'logs'/(name+'_cost.json')); unit(self.root,self.digest,name,lambda:value)
        return value,cost

    def _process(self,name,spec,cost_path):
        clock=self.root/'logs'/(name+'_clock.json')
        previous=json.loads(clock.read_text()) if clock.exists() else {}
        if previous and previous['configuration_digest']!=self.digest:
            raise WorkFailure('WORKER_FAILURE','Resumed work-unit budget/configuration mismatch')
        elapsed=previous.get('wall_seconds',0.)
        cpu_before=previous.get('CPU_seconds',0.); sampled_CPU=0.
        for suffix in ('_control.json','_failure.json','_worker_cost.json'):
            (self.cache/'logs'/(name+suffix)).unlink(missing_ok=True)
        start=time.perf_counter(); limit=spec.get('remaining_wall_seconds',self.config['limits']['wall_seconds'])
        request=self.cache/'logs'/(name+'_request.json')
        atomic_json(dict(root=str(self.root),cache=str(self.cache),config=self.config,digest=self.digest,name=name,spec=spec,
            started=start,elapsed_before=elapsed,remaining_wall_seconds=limit,coordinator_pid=os.getpid(),
            coordinator_create_time=psutil.Process().create_time()),request)
        with (self.root/'logs'/(name+'.log')).open('a',encoding='utf8') as output:
            process=subprocess.Popen([sys.executable,'-u','-m','src.stats.qshrink38_worker',str(request)],stdout=output,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            with self.lock:
                self.active[name]=dict(pid=process.pid,started=start,lifetime_before=elapsed,limit=limit)
            try:
                last=-float('inf')
                while process.poll() is None:
                    if time.perf_counter()-last>=10:
                        try:
                            cpu=psutil.Process(process.pid).cpu_times(); sampled_CPU=cpu.user+cpu.system
                        except psutil.NoSuchProcess:
                            pass
                        atomic_json(dict(configuration_digest=self.digest,wall_seconds=elapsed+time.perf_counter()-start,
                            CPU_seconds=cpu_before+sampled_CPU),clock)
                        last=time.perf_counter()
                    if self.reason:
                        self.request_stop(self.reason,self.first_failure['category'])
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            process.terminate(); process.wait(timeout=10)
                        break
                    time.sleep(.5)
            except BaseException as error:
                self.request_stop(str(error),'CONTROL_FILE_IO_FAILURE' if isinstance(error,OSError) else 'WORKER_FAILURE')
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.terminate(); process.wait(timeout=10)
                raise
            finally:
                with self.lock:
                    self.active.pop(name,None)
        wall=elapsed+time.perf_counter()-start
        measured_path=self.cache/'logs'/(name+'_worker_cost.json')
        measured=json.loads(measured_path.read_text()) if measured_path.exists() else {}
        cpu_total=cpu_before+measured.get('CPU_seconds',sampled_CPU)
        atomic_json(dict(configuration_digest=self.digest,wall_seconds=wall,CPU_seconds=cpu_total,
            CPU_accounting_incomplete=not bool(measured)),clock)
        if process.returncode:
            failure=self.cache/'logs'/(name+'_failure.json')
            if failure.exists():
                problem=json.loads(failure.read_text())
            else:
                lines=(self.root/'logs'/(name+'.log')).read_text(encoding='utf8',errors='replace').splitlines()
                records=[json.loads(line.partition('=')[2]) for line in lines if line.startswith('QSHRINK_FAILURE=')]
                problem=records[-1] if records else dict(category='WORKER_FAILURE',reason='Worker exited without a failure record')
            raise WorkFailure(problem['category'],problem['reason'])
        if self.reason:
            raise WorkFailure(self.first_failure['category'],self.reason)
        value=unit(self.root,self.digest,name)
        if value is None:
            raise WorkFailure('WORKER_FAILURE','Worker exited without a committed result')
        if not measured:
            raise WorkFailure('WORKER_FAILURE','Successful worker lacks its final resource record')
        cost=dict(**spec['meta'],configuration_digest=self.digest,wall_seconds=wall,CPU_seconds=cpu_total,
            peak_RAM_bytes=max((r['RSS_bytes'] for r in self.samples),default=0),resource_status='WITHIN_CAPS',
            components_current=value.get('component_seconds',{}),failure_kind=value.get('failure_category'),threadpools=measured['threadpools'])
        atomic_json(cost,cost_path)
        return value,cost

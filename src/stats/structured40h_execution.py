"""40H bounded trajectory/probe workers with inherited RAM/paging supervision."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
from src.stats.qshrink38_execution import Executor as ParentExecutor, WorkFailure
from src.utils.qshrink38_io import atomic_json
from src.utils.qshrink38_io import unit
from src.stats.structured40h_data import legacy
configure=legacy.configure
configure()


class Executor(ParentExecutor):
    def run(self,name,spec):
        saved=unit(self.root,self.digest,name)
        if saved is not None:
            path=self.root/'logs'/(name+'_cost.json')
            if not path.exists():
                clock=self.root/'logs'/(name+'_clock.json')
                previous=json.loads(clock.read_text()) if clock.exists() else {}
                if previous and previous['configuration_digest']!=self.digest:
                    raise WorkFailure('WORKER_FAILURE','Committed-unit clock configuration changed')
                measured=self.cache/'logs'/(name+'_worker_cost.json')
                worker=json.loads(measured.read_text()) if measured.exists() else {}
                # A crash after the atomic science commit must not redo it.
                atomic_json(dict(**spec['meta'],configuration_digest=self.digest,
                    wall_seconds=previous.get('wall_seconds'),CPU_seconds=worker.get('CPU_seconds'),
                    resource_status='COMMITTED_RESULT_RECOVERED',CPU_accounting_incomplete=not bool(worker)),path)
            return saved,json.loads(path.read_text())
        while not self.slots.acquire(timeout=.5):
            if self.reason:
                raise WorkFailure((self.first_failure or {}).get('category','RESOURCE_STOP'),self.reason)
        try:
            if self.reason:
                raise WorkFailure((self.first_failure or {}).get('category','RESOURCE_STOP'),self.reason)
            return self._process(name,spec,self.root/'logs'/(name+'_cost.json'))
        finally:
            self.slots.release()

    def reuse(self, name, spec):
        # q2 fits are scientific references, never interchangeable fitted TRFs.
        return None

    def _process(self, name, spec, cost_path):
        clock = self.root/'logs'/(name+'_clock.json')
        previous = json.loads(clock.read_text()) if clock.exists() else {}
        if previous and previous['configuration_digest'] != self.digest:
            raise WorkFailure('WORKER_FAILURE', 'Resumed numerical configuration changed')
        elapsed, cpu_before = previous.get('wall_seconds', 0.), previous.get('CPU_seconds', 0.)
        for suffix in ('_control.json', '_failure.json', '_worker_cost.json'):
            (self.cache/'logs'/(name+suffix)).unlink(missing_ok=True)
        start = time.perf_counter()
        limit = self.config['limits']['wall_seconds']
        request = self.cache/'logs'/(name+'_request.json')
        atomic_json(dict(root=str(self.root), cache=str(self.cache), config=self.scientific_config, digest=self.digest,
            name=name, spec=spec, started=start, elapsed_before=elapsed, remaining_wall_seconds=limit,
            coordinator_pid=os.getpid(), coordinator_create_time=psutil.Process().create_time()), request)
        with (self.root/'logs'/(name+'.log')).open('a', encoding='utf8') as output:
            process = subprocess.Popen([sys.executable, '-u', '-m', 'src.stats.structured40h_worker', str(request)],
                stdout=output, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            with self.lock:
                self.active[name] = dict(pid=process.pid, started=start, lifetime_before=elapsed, limit=limit)
            sampled_CPU = 0.
            try:
                last = -float('inf')
                while process.poll() is None:
                    if time.perf_counter()-last >= 10:
                        try:
                            cpu = psutil.Process(process.pid).cpu_times(); sampled_CPU = cpu.user+cpu.system
                        except psutil.NoSuchProcess:
                            pass
                        atomic_json(dict(configuration_digest=self.digest, wall_seconds=elapsed+time.perf_counter()-start,
                            CPU_seconds=cpu_before+sampled_CPU), clock)
                        last = time.perf_counter()
                    if time.monotonic()>=self.deadline:
                        self.request_stop('Requested invocation wall budget reached')
                    if self.reason:
                        self.request_stop(self.reason, (self.first_failure or {}).get('category','RESOURCE_STOP'))
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            process.terminate(); process.wait(timeout=10)
                        break
                    time.sleep(.5)
            except BaseException as error:
                self.request_stop(str(error), 'WORKER_FAILURE')
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.terminate(); process.wait(timeout=10)
                raise
            finally:
                with self.lock:
                    self.active.pop(name, None)
        measured_path = self.cache/'logs'/(name+'_worker_cost.json')
        measured = json.loads(measured_path.read_text()) if measured_path.exists() else {}
        wall = elapsed+time.perf_counter()-start
        atomic_json(dict(configuration_digest=self.digest, wall_seconds=wall,
            CPU_seconds=cpu_before+measured.get('CPU_seconds', sampled_CPU)), clock)
        if process.returncode:
            failure = self.cache/'logs'/(name+'_failure.json')
            problem = json.loads(failure.read_text()) if failure.exists() else dict(category='WORKER_FAILURE',
                reason='Worker exited without failure record; inspect '+str(self.root/'logs'/(name+'.log')))
            raise WorkFailure(problem['category'], problem['reason'])
        if self.reason:
            raise WorkFailure((self.first_failure or {}).get('category','RESOURCE_STOP'), self.reason)
        value = unit(self.root, self.digest, name)
        if value is None or not measured:
            raise WorkFailure('WORKER_FAILURE', 'Worker lacks committed result or resource record')
        cost = dict(**spec['meta'], configuration_digest=self.digest, wall_seconds=wall,
            CPU_seconds=cpu_before+measured['CPU_seconds'], resource_status='WITHIN_CAPS', threadpools=measured['threadpools'])
        atomic_json(cost, cost_path)
        return value, cost

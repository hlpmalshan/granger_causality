"""Bounded process jobs, aggregate safety and reuse of immutable parent fits."""
from src.utils.restart38_environment import configure
configure()
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import numpy as np
import psutil
from src.utils.restart38_environment import PARENT
from src.utils.restart38_io import unit
from src.stats.restart38_support import eligible_parent,parent_prefix,parent_configuration
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.stats.gp_moment_meg_support import file_hash
from src.utils.compact84_monitor import fresh_tree_rss
from src.utils.pipeline_resource_monitor import ProcessTreeSampler
from src.utils.restart38_paging import PagingCounters,paging_safe,unsafe_pressure,resource_sample
from src.stats.bq38_jobs import ProductionFailure
configure()


class Executor:
    def __init__(self,root,cache,config,digest,solver,workers,progress):
        self.root,self.cache,self.config,self.digest=Path(root),Path(cache),config,digest
        self.solver,self.workers,self.progress=solver,workers,progress
        self.slots=threading.BoundedSemaphore(workers)
        self.lock=threading.RLock()
        self.active={}; self.reason=None; self.samples=[]
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self._safety,name='38A-R safety',daemon=True)
        self.thread.start()

    def _safety(self):
        try:
            self._sample_safety()
        except Exception as error:
            self.request_stop('Safety monitoring failed: '+repr(error))

    def _sample_safety(self):
        sampler=ProcessTreeSampler()
        paging=PagingCounters()
        started=time.perf_counter(); last=-float('inf'); first_active=None
        while not self.stop.wait(.5):
            now=time.perf_counter()
            peak=fresh_tree_rss(psutil.Process())
            with self.lock:
                active=list(self.active.items())
            if active and first_active is None:
                first_active=now
            if peak>self.config['aggregate_RAM_limit_bytes']:
                self.request_stop('aggregate RAM exceeds 70% physical RAM')
            if (self.root/'GRACEFUL_STOP.json').exists():
                self.request_stop('user requested graceful stop')
            if now-last>=5:
                row=resource_sample(sampler,paging,elapsed_seconds=now-started,active_workers=len(active))
                self.samples.append(row)
                last=now
                if first_active is not None and now-first_active>=25:
                    okay,why=paging_safe(self.samples)
                    if not okay and (unsafe_pressure(why) or self.workers>1):
                        self.request_stop(why)
                try:
                    atomic_csv(self.samples,self.cache/'resources/resource_samples.csv')
                except OSError:
                    pass  # Display/profiling is optional; fresh RSS is not.
            details=[]
            for name,item in active:
                if now-item['started']+item['lifetime_before']>item['limit']:
                    self.request_stop('hard method wall limit')
                if min(shutil.disk_usage(self.root).free,shutil.disk_usage(self.cache).free)<self.config['limits']['disk_reserve_bytes']:
                    self.request_stop('checkpoint disk reserve')
                try:
                    status=json.loads((self.cache/'logs'/(name+'_progress.json')).read_text())
                    details.append(name.replace('primary_','')+f' i{status.get("iteration",0)}')
                except (OSError,ValueError):
                    details.append(name.replace('primary_',''))
            if details:
                self.progress.set(f'{len(active)}/{self.workers} workers | '+', '.join(details))
        paging.close()

    def request_stop(self,reason):
        with self.lock:
            if self.reason is None:
                self.reason=reason
            active=list(self.active)
        for name in active:
            atomic_json({'reason':self.reason},self.cache/'logs'/(name+'_control.json'))

    def close(self):
        self.stop.set()
        self.thread.join(timeout=10)
        if self.samples:
            atomic_csv(self.samples,self.root/'resource_samples.csv')

    def reuse(self,name,spec):
        meta=spec['meta']
        prefix=parent_prefix(meta['cell'],meta['network'],meta['replicate'],meta['run_scope'])
        original=prefix+'_'+spec['method']+'_fit'
        saved=eligible_parent(original,meta['cell'],spec.get('q_start',.5))
        if saved is None:
            return None
        if spec.get('support_name'):
            support=unit(self.root,self.digest,spec['support_name'])['support']
            if not np.array_equal(saved['retained'],support['retained']):
                return None
            hashes=saved.get('initialization_hashes')
            if hashes and (hashes['A']!=support['initial_A_SHA256'] or hashes['alpha']!=support['initial_alpha_SHA256']):
                return None
        path=PARENT/'artifacts'/(original+'.pkl')
        value={**saved,'source':'historical_38A_validated_fit','parent_path':str(path),'parent_hash':file_hash(path),
            'configuration_digest':self.config['parent_38A_digest']}
        if spec.get('support_name'):
            value['parent_support_SHA256']=saved['support_SHA256']
            value['support_SHA256']=file_hash(self.root/'artifacts'/(spec['support_name']+'.pkl'))
        if spec['kind']=='evaluate':
            # Reuse evaluation only when the scientific point was reused too.
            fit=unit(self.root,self.digest,spec['fit_name'])
            evaluation=prefix+'_'+spec['method']+'_evaluation'
            if fit.get('source')!='historical_38A_validated_fit' or not (PARENT/'artifacts'/(evaluation+'.pkl')).exists():
                return None
            from src.stats.restart38_support import parent_unit
            value=copy.deepcopy(parent_unit(evaluation))
        cost=dict(**meta,configuration_digest=self.digest,wall_seconds=0.,lifetime_wall_seconds=0.,CPU_seconds=0.,
            peak_RAM_bytes=0,resource_status='REUSED',failure_kind=None,source='historical_38A_validated_fit',
            parent_path=str(path),parent_hash=file_hash(path),components_current={})
        atomic_json(cost,self.root/'logs'/(name+'_cost.json'))
        unit(self.root,self.digest,name,lambda:value)
        return value,cost

    def run(self,name,spec):
        existing=unit(self.root,self.digest,name)
        cost_path=self.root/'logs'/(name+'_cost.json')
        if existing is not None:
            if not cost_path.exists():
                raise ValueError('Committed work lacks a resource record: '+name)
            return existing,json.loads(cost_path.read_text())
        reused=self.reuse(name,spec)
        if reused is not None:
            return reused
        while not self.slots.acquire(timeout=.5):
            if self.reason:
                raise ProductionFailure('compute',self.reason)
        try:
            if self.reason:
                raise ProductionFailure('compute',self.reason)
            return self._process(name,spec,cost_path)
        finally:
            self.slots.release()

    def _process(self,name,spec,cost_path):
        clock=self.root/'logs'/(name+'_clock.json')
        previous=json.loads(clock.read_text()) if clock.exists() else {}
        if previous and previous['configuration_digest']!=self.digest:
            raise ValueError('Resumed resource budget differs from configuration')
        elapsed_before=previous.get('wall_seconds',0.)
        parent_wall=previous.get('parent_wall_seconds',0.)
        own_pointer=self.root/'checkpoints'/(name+'.pkl.model.json')
        parent_pointer=PARENT/'checkpoints'/(name+'.pkl.model.json')
        if spec['kind']=='fit' and not own_pointer.exists() and parent_pointer.exists() and spec.get('q_start',.5)==.5:
            spec={**spec,'parent_checkpoint':str(PARENT/'checkpoints'/(name+'.pkl'))}
            parent_clock=PARENT/'logs'/(name+'_clock.json')
            if parent_clock.exists():
                parent_wall=json.loads(parent_clock.read_text()).get('wall_seconds',0.)
        for suffix in ('_control.json','_failure.json','_worker_cost.json'):
            (self.cache/'logs'/(name+suffix)).unlink(missing_ok=True)
        start=time.perf_counter()
        limit=spec.get('remaining_wall_seconds',self.config['limits']['wall_seconds'])
        request=dict(root=str(self.root),cache=str(self.cache),config=self.config,digest=self.digest,name=name,spec=spec,
            started=start,elapsed_before=elapsed_before,lifetime_elapsed_before=parent_wall+elapsed_before,remaining_wall_seconds=limit)
        path=self.cache/'logs'/(name+'_request.json')
        atomic_json(request,path)
        with (self.root/'logs'/(name+'.log')).open('a',encoding='utf8') as output:
            process=subprocess.Popen([sys.executable,'-u','-m','src.stats.restart38_worker',str(path)],stdout=output,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            with self.lock:
                self.active[name]=dict(pid=process.pid,started=start,lifetime_before=parent_wall+elapsed_before,limit=limit)
            try:
                last=-float('inf')
                while process.poll() is None:
                    if time.perf_counter()-last>=10:
                        atomic_json(dict(configuration_digest=self.digest,wall_seconds=elapsed_before+time.perf_counter()-start,
                            parent_wall_seconds=parent_wall),clock)
                        last=time.perf_counter()
                    if self.reason:
                        atomic_json({'reason':self.reason},self.cache/'logs'/(name+'_control.json'))
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            process.terminate(); process.wait(timeout=10)
                        break
                    time.sleep(.5)
            finally:
                with self.lock:
                    self.active.pop(name,None)
        wall=elapsed_before+time.perf_counter()-start
        atomic_json(dict(configuration_digest=self.digest,wall_seconds=wall,parent_wall_seconds=parent_wall),clock)
        if self.reason:
            raise ProductionFailure('interrupted' if 'user requested' in self.reason else 'compute',self.reason)
        if process.returncode:
            failed=self.cache/'logs'/(name+'_failure.json')
            problem=json.loads(failed.read_text()) if failed.exists() else dict(kind='numerical',reason='Worker failure; '+(self.root/'logs'/(name+'.log')).read_text()[-1600:])
            raise ProductionFailure(problem['kind'],problem['reason'])
        value=unit(self.root,self.digest,name)
        if value is None:
            raise ValueError('Worker completed without an immutable scientific result')
        measured=json.loads((self.cache/'logs'/(name+'_worker_cost.json')).read_text())
        cost=dict(**spec['meta'],configuration_digest=self.digest,wall_seconds=wall,parent_wall_seconds=parent_wall,
            lifetime_wall_seconds=parent_wall+wall,CPU_seconds=measured['CPU_seconds'],peak_RAM_bytes=max((r['RSS_bytes'] for r in self.samples),default=0),
            resource_status='WITHIN_CAPS',failure_kind=None,components_current=value.get('component_seconds',{}),
            checkpoint_seconds=value.get('checkpoint_seconds',0.),checkpoint_writes=value.get('checkpoint_writes',0),
            threadpools=measured['threadpools'])
        atomic_json(cost,cost_path)
        return value,cost


configure()

"""Reusable process-tree sampling and lightweight pipeline stage timers.

One coordinator samples the process tree. Worker monitors can use sample=False
and publish their active context through status_path while retaining local timers.
Monitoring neither calls random generators nor changes numerical operations.
"""
from contextlib import contextmanager
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
import time
import uuid
try:
    import psutil
except ImportError:
    psutil=None

NA="NOT_AVAILABLE"
GIB=2**30
IDENTIFIERS=("experiment","network","replicate","dataset_id","method","stage","substage","iteration")


def _write_json(value,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    with temporary.open("w",encoding="utf8") as handle:
        json.dump(value,handle,allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary,path)


def _write_csv(rows,path):
    import pandas as pd
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    frame=pd.DataFrame(rows)
    if not len(frame.columns):
        frame=pd.DataFrame(columns=["status"])
    frame.to_csv(temporary,index=False)
    os.replace(temporary,path)


class ProcessTreeSampler:
    """Cumulative CPU/I/O deltas retain the last counters of exited children."""
    def __init__(self,pid=None):
        if psutil is None:
            raise RuntimeError("PipelineResourceMonitor requires psutil; install it in the experiment environment")
        self.process=psutil.Process(pid or os.getpid())
        self.logical=psutil.cpu_count(logical=True) or 1
        self.physical=psutil.cpu_count(logical=False)
        self.seen={}
        self.total={k:0. for k in ("cpu_user_seconds","cpu_system_seconds","read_bytes","write_bytes","read_count","write_count")}
        self.previous=time.perf_counter()
        self.last_sample_cpu=0.
        self.peak_rss=0
        self.lock=threading.RLock()
        self._collect(prime=True)
        psutil.cpu_percent(interval=None)

    def _collect(self,prime=False):
        try:
            processes=[self.process,*self.process.children(recursive=True)]
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            processes=[]
        rss,vms,threads=0,0,0
        io_available=True
        for process in processes:
            try:
                with process.oneshot():
                    identity=(process.pid,process.create_time())
                    cpu=process.cpu_times()
                    memory=process.memory_info()
                    values={"cpu_user_seconds":cpu.user,"cpu_system_seconds":cpu.system}
                    rss+=memory.rss
                    vms+=memory.vms
                    threads+=process.num_threads()
                    try:
                        io=process.io_counters()
                        values.update({k:getattr(io,k) for k in ("read_bytes","write_bytes","read_count","write_count")})
                    except (AttributeError,psutil.AccessDenied,NotImplementedError):
                        io_available=False
                    old=self.seen.get(identity,values if prime else {})
                    for key,value in values.items():
                        self.total[key]+=max(0.,value-old.get(key,0.))
                    self.seen[identity]=values
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                continue
        self.peak_rss=max(self.peak_rss,rss)
        return {**self.total,"RSS_bytes":rss,"VMS_bytes":vms,"peak_RSS_bytes":self.peak_rss,
            "active_child_processes":max(0,len(processes)-1),"number_of_threads":threads,"io_available":io_available}

    def sample(self):
        with self.lock:
            return self._sample()

    def _sample(self):
        now=time.perf_counter()
        delta=max(now-self.previous,1e-12)
        value=self._collect()
        after=value["cpu_user_seconds"]+value["cpu_system_seconds"]
        raw=100*max(after-self.last_sample_cpu,0.)/delta
        self.last_sample_cpu=after
        self.previous=now
        memory=psutil.virtual_memory()
        return {**value,"raw_process_tree_CPU_percent":raw,"normalized_CPU_percent":raw/self.logical,
            "CPU_core_equivalents":raw/100,"system_CPU_percent":psutil.cpu_percent(interval=None),
            "RSS_GiB":value["RSS_bytes"]/GIB,"VMS_GiB":value["VMS_bytes"]/GIB,"peak_RSS_GiB":value["peak_RSS_bytes"]/GIB,
            "logical_CPU_count":self.logical,"physical_CPU_count":self.physical if self.physical else NA,
            "system_used_memory_bytes":memory.used,"system_available_memory_bytes":memory.available,"system_memory_percent":memory.percent,
            "system_used_memory_GiB":memory.used/GIB,"system_available_memory_GiB":memory.available/GIB,
            **{key:(value[key] if value["io_available"] else NA) for key in ("read_bytes","write_bytes","read_count","write_count")}}

    def final_process(self,values):
        with self.lock:
            identity=(values["pid"],values["create_time"])
            old=self.seen.get(identity,{})
            for key in self.total:
                if isinstance(values.get(key),(int,float)):
                    self.total[key]+=max(0.,values[key]-old.get(key,0.))
            self.seen[identity]={k:values[k] for k in self.total if isinstance(values.get(k),(int,float))}


def process_final_snapshot():
    process=psutil.Process()
    cpu=process.cpu_times()
    value={"pid":process.pid,"create_time":process.create_time(),"cpu_user_seconds":cpu.user,"cpu_system_seconds":cpu.system}
    try:
        counters=process.io_counters()
        value.update({k:getattr(counters,k) for k in ("read_bytes","write_bytes","read_count","write_count")})
    except (AttributeError,psutil.AccessDenied,NotImplementedError):
        pass
    return value


def gpu_snapshot():
    unavailable={"gpu_available":False,**{key:NA for key in ("GPU_utilization_percent","GPU_memory_used_bytes","GPU_memory_total_bytes",
        "GPU_memory_utilization_percent","GPU_power_watts")}}
    executable=shutil.which("nvidia-smi")
    if executable is None:
        return unavailable
    try:
        result=subprocess.run([executable,"--query-gpu=utilization.gpu,memory.used,memory.total,utilization.memory,power.draw",
            "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=2,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0,check=True)
        devices=[]
        for line in result.stdout.strip().splitlines():
            fields=[field.strip() for field in line.split(',')]
            def number(i):
                try:
                    return float(fields[i])
                except (ValueError,IndexError):
                    return NA
            devices.append({"utilization":number(0),"memory_used":number(1),"memory_total":number(2),"memory_utilization":number(3),"power":number(4)})
        numeric=lambda key:[r[key] for r in devices if isinstance(r[key],(int,float))]
        mean=lambda key:sum(numeric(key))/len(numeric(key)) if numeric(key) else NA
        return {"gpu_available":bool(devices),"GPU_utilization_percent":mean("utilization"),
            "GPU_memory_used_bytes":sum(numeric("memory_used"))*2**20 if numeric("memory_used") else NA,
            "GPU_memory_total_bytes":sum(numeric("memory_total"))*2**20 if numeric("memory_total") else NA,
            "GPU_memory_utilization_percent":mean("memory_utilization"),"GPU_power_watts":sum(numeric("power")) if numeric("power") else NA}
    except (OSError,subprocess.SubprocessError):
        return unavailable


class PipelineResourceMonitor:
    def __init__(self,output_dir,experiment="",metadata=None,enabled=True,sample=True,sampling_interval=1.,
                 heartbeat_seconds=30.,heartbeat=None,status_path=None,follow_status=False,session_id=None):
        self.enabled=enabled
        self.output_dir=Path(output_dir)
        self.experiment=experiment
        self.metadata={"experiment":experiment,**(metadata or {})}
        self.sample_enabled=sample and enabled
        self.interval=sampling_interval
        self.heartbeat_seconds=heartbeat_seconds
        self.heartbeat=heartbeat
        self.status_path=Path(status_path) if status_path else None
        self.follow_status=follow_status
        self.session_id=session_id or uuid.uuid4().hex
        self.started=time.perf_counter()
        self.stack=[]
        self.timings={}
        self.iterations=[]
        self.lock=threading.RLock()
        self.stop=threading.Event()
        self.thread=None
        self.latest={}
        self.sample_count=0
        self.finalized=False
        self.sampler=None
        self.last_iteration_cpu=None
        self.peak_self_rss=0
        if not enabled:
            return
        if psutil is None:
            raise RuntimeError("Install psutil before enabling resource monitoring")
        self.output_dir.mkdir(parents=True,exist_ok=True)
        self.self_process=psutil.Process()
        self.peak_self_rss=self.self_process.memory_info().rss
        if not self.sample_enabled:
            initial_cpu=self.self_process.cpu_times()
            self.last_iteration_cpu=initial_cpu.user+initial_cpu.system
        _write_json({"enabled":enabled,"sampling_enabled":sample,"sampling_interval":sampling_interval,
            "heartbeat_seconds":heartbeat_seconds,"logical_CPUs":psutil.cpu_count(),"physical_CPUs":psutil.cpu_count(logical=False),
            "raw_CPU_definition":"100 * process-tree CPU-seconds delta / wall-seconds delta; may exceed 100",
            "normalized_CPU_definition":"raw CPU percent / logical CPU count","RSS_scope":"sum of RSS across process and descendants",
            "CPU_counter_scope":"sampled lifetime deltas; exited child counters are retained at their last observed sample",
            "session_id":self.session_id,"metadata":self.metadata},self.output_dir/"resource_monitor_config.json")
        if self.sample_enabled:
            self.sampler=ProcessTreeSampler()
            self.thread=threading.Thread(target=self._loop,name="pipeline-resource-sampler",daemon=True)
            self.thread.start()

    def _context(self):
        with self.lock:
            value={**self.metadata,**(self.stack[-1] if self.stack else {}),"session_id":self.session_id}
        if self.follow_status and self.status_path and self.status_path.exists():
            try:
                external=json.loads(self.status_path.read_text())
                pid=external.get("worker_pid")
                if external.get("active",True) and pid and psutil.pid_exists(pid) and psutil.Process(pid).create_time()==external.get("worker_create_time"):
                    value.update(external)
            except (OSError,ValueError,psutil.Error):
                pass
        return value

    def _publish(self):
        if self.status_path and not self.follow_status and self.enabled:
            _write_json({**self._context(),"worker_pid":os.getpid(),"worker_create_time":self.self_process.create_time(),"active":True},self.status_path)

    def _event(self,value):
        with (self.output_dir/"pipeline_stage_events.jsonl").open("a",encoding="utf8") as handle:
            handle.write(json.dumps(value,allow_nan=False)+"\n")
            handle.flush()

    def _cpu(self):
        self.peak_self_rss=max(self.peak_self_rss,self.self_process.memory_info().rss)
        if self.sampler:
            with self.sampler.lock:
                self.sampler._collect()
                return self.sampler.total["cpu_user_seconds"]+self.sampler.total["cpu_system_seconds"]
        cpu=self.self_process.cpu_times()
        return cpu.user+cpu.system

    @contextmanager
    def timer(self,name,event=False,**metadata):
        if not self.enabled:
            yield
            return
        start=time.perf_counter()
        cpu=self._cpu()
        with self.lock:
            parent=self.stack[-1] if self.stack else self.metadata
            context={**parent,**metadata,"stage":name,"substage":name.rsplit('/',1)[-1],
                "stage_start_monotonic":start,"scope":"high_level" if event else "substage","session_id":self.session_id}
            self.stack.append(context)
        self._publish()
        if event:
            self._event({**self._context(),"event":"start","timestamp_utc":datetime.now(timezone.utc).isoformat()})
        error=None
        try:
            yield
        except BaseException as exception:
            error=type(exception).__name__
            raise
        finally:
            end=time.perf_counter()
            key=(context.get("network"),context.get("replicate"),context.get("method"),name,context["scope"])
            with self.lock:
                row=self.timings.setdefault(key,{**context,"wall_seconds":0.,"process_cpu_seconds":0.,"calls":0})
                row["wall_seconds"]+=end-start
                row["process_cpu_seconds"]+=max(self._cpu()-cpu,0.)
                row["calls"]+=1
                row["end_monotonic"]=end
                row["last_status"]="error" if error else "complete"
                self.stack.pop()
            if event:
                self._event({**context,"event":"end","status":"error" if error else "complete","exception":error,
                    "timestamp_utc":datetime.now(timezone.utc).isoformat(),"wall_seconds":end-start})
            self._publish()
            if error:
                self.flush()

    def stage(self,name,**metadata):
        return self.timer(name,event=True,**metadata)

    def iteration(self,**values):
        if not self.enabled:
            return
        cpu=self._cpu()
        if not self.sample_enabled:
            values["RSS_GiB"]=self.self_process.memory_info().rss/GIB
            values["process_CPU_core_equivalents"]=max(0.,cpu-(self.last_iteration_cpu if self.last_iteration_cpu is not None else 0.))/max(values.get("iteration_wall_seconds",1.),1e-12)
        self.last_iteration_cpu=cpu
        with self.lock:
            row={**self._context(),**values,"timestamp_utc":datetime.now(timezone.utc).isoformat()}
            self.iterations.append(row)
        self.flush()

    def _loop(self):
        last_heartbeat=0.
        last_gpu=-1e30
        gpu=gpu_snapshot()
        while not self.stop.is_set():
            try:
                now=time.perf_counter()
                if now-last_gpu>=30:
                    gpu=gpu_snapshot()
                    last_gpu=now
                context=self._context()
                row={**{key:context.get(key,"") for key in IDENTIFIERS},"session_id":self.session_id,
                    "timestamp_utc":datetime.now(timezone.utc).isoformat(),"sample_monotonic":now,"experiment_elapsed_seconds":now-self.started,
                    "stage_elapsed_seconds":max(0.,now-context.get("stage_start_monotonic",now)),**self.sampler.sample(),**gpu}
                path=self.output_dir/"resource_samples.csv"
                exists=path.exists()
                with path.open("a",newline="",encoding="utf8") as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(row))
                    if not exists:
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
                with self.lock:
                    self.latest=row
                    self.sample_count+=1
                if self.heartbeat and now-last_heartbeat>=self.heartbeat_seconds:
                    self.heartbeat(row)
                    last_heartbeat=now
            except Exception as error:
                with (self.output_dir/"resource_sampler_errors.log").open("a",encoding="utf8") as handle:
                    handle.write(repr(error)+"\n")
            self.stop.wait(self.interval)

    def flush(self):
        if not self.enabled:
            return
        with self.lock:
            rows=list(self.timings.values())
            iterations=list(self.iterations)
        if rows:
            _write_csv(rows,self.output_dir/"stage_resource_summary.csv")
        if iterations:
            _write_csv(iterations,self.output_dir/"iteration_timing.csv")

    def finalize(self):
        if self.finalized:
            return
        self.finalized=True
        if not self.enabled:
            return
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)
        self.flush()
        if self.status_path and not self.follow_status:
            _write_json({"active":False,"worker_pid":os.getpid(),"session_id":self.session_id},self.status_path)
        _write_json({"session_id":self.session_id,"wall_seconds":time.perf_counter()-self.started,"sampling_enabled":self.sample_enabled,
            "resource_samples":self.sample_count,"metadata":self.metadata,"peak_self_RSS_bytes":self.peak_self_rss,
            "final_process":process_final_snapshot()},self.output_dir/"session_summary.json")

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.finalize()


def aggregate_resource_sessions(root):
    """Merge coordinator samples and completed worker timings without re-sampling."""
    import numpy as np
    import pandas as pd
    root=Path(root)
    def tables(name):
        frames=[]
        for path in (root/"resources").glob("*/"+name):
            if path.stat().st_size:
                frame=pd.read_csv(path)
                if len(frame):
                    frames.append(frame)
        return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    samples=tables("resource_samples.csv")
    stages=tables("stage_resource_summary.csv")
    iterations=tables("iteration_timing.csv")
    for name,frame in (("resource_samples",samples),("iteration_timing",iterations)):
        _write_csv(frame.to_dict("records"),root/(name+".csv"))
    rows=[]
    for _,stage in stages.iterrows():
        selected=samples
        for key in ("network","replicate","method"):
            value=stage.get(key)
            if pd.notna(value) and str(value):
                if key not in selected:
                    selected=selected.iloc[0:0]
                elif key in ("network","replicate") and str(value).replace('.','',1).isdigit():
                    selected=selected[pd.to_numeric(selected[key],errors="coerce")==float(value)]
                else:
                    selected=selected[selected[key].astype(str)==str(value)]
        if len(selected):
            selected=selected[(selected.sample_monotonic>=stage.stage_start_monotonic)&(selected.sample_monotonic<=stage.end_monotonic)]
            if stage.stage not in ("METHOD_WORK_UNIT","DATASET","RUN"):
                selected=selected[selected.stage.astype(str).str.startswith(str(stage.stage))]
        logical=int(selected.logical_CPU_count.iloc[0]) if len(selected) else (os.cpu_count() or 1)
        row=stage.to_dict()
        row.update(CPU_efficiency=stage.process_cpu_seconds/max(stage.wall_seconds*logical,1e-30),number_resource_samples=len(selected))
        for column,out in (("CPU_core_equivalents","mean_process_CPU_core_equivalents"),("normalized_CPU_percent","mean_normalized_CPU_percent"),
            ("system_CPU_percent","mean_system_CPU_percent"),("GPU_utilization_percent","mean_GPU_utilization")):
            values=pd.to_numeric(selected[column],errors="coerce").dropna() if column in selected else pd.Series(dtype=float)
            row[out]=float(values.mean()) if len(values) else NA
        cores=pd.to_numeric(selected.get("CPU_core_equivalents",pd.Series(dtype=float)),errors="coerce").dropna()
        rss=pd.to_numeric(selected.get("RSS_bytes",pd.Series(dtype=float)),errors="coerce").dropna()
        gpu_memory=pd.to_numeric(selected.get("GPU_memory_used_bytes",pd.Series(dtype=float)),errors="coerce").dropna()
        row.update(p95_process_CPU_core_equivalents=float(cores.quantile(.95)) if len(cores) else NA,
            mean_RSS_GiB=float(rss.mean()/GIB) if len(rss) else NA,peak_RSS_GiB=float(rss.max()/GIB) if len(rss) else NA,
            peak_GPU_memory_GiB=float(gpu_memory.max()/GIB) if len(gpu_memory) else NA)
        for column,out in (("read_bytes","read_GiB"),("write_bytes","write_GiB")):
            values=pd.to_numeric(selected.get(column,pd.Series(dtype=float)),errors="coerce").dropna()
            row[out]=float((values.max()-values.min())/GIB) if len(values)>1 else NA
        rows.append(row)
    stage_frame=pd.DataFrame(rows)
    if len(stage_frame):
        datasets=stage_frame[stage_frame.stage=="DATASET"]
        totals=datasets.groupby(["network","replicate"],dropna=False).wall_seconds.sum().to_dict() if len(datasets) else {}
        stage_frame["stage_wall_fraction"]=[r.wall_seconds/max(totals.get((r.get("network"),r.get("replicate")),float('inf')),1e-30) for _,r in stage_frame.iterrows()]
        rows=stage_frame.to_dict("records")
    _write_csv(rows,root/"stage_resource_summary.csv")
    # Work-unit envelopes provide non-overlapping per-method wall time.
    envelopes=stage_frame[stage_frame.stage=="METHOD_WORK_UNIT"] if len(stage_frame) else stage_frame
    for keys,name in ((["network","replicate","method"],"method_resource_summary"),(["network","replicate"],"dataset_resource_summary")):
        output=[]
        chosen=stage_frame[stage_frame.stage=="DATASET"] if name=="dataset_resource_summary" and len(stage_frame) else envelopes
        if len(chosen):
            for key,group in chosen.groupby(keys,dropna=False):
                values=key if isinstance(key,tuple) else (key,)
                output.append({**dict(zip(keys,values)),"wall_seconds":float(group.wall_seconds.sum()),
                    "process_cpu_seconds":float(group.process_cpu_seconds.sum()),
                    "peak_RSS_GiB":pd.to_numeric(group.peak_RSS_GiB,errors="coerce").max()})
        _write_csv(output,root/(name+".csv"))
    peak=pd.to_numeric(samples.get("RSS_bytes",pd.Series(dtype=float)),errors="coerce").max()
    session_wall=sum(json.loads(p.read_text())["wall_seconds"] for p in (root/"resources").glob("*/session_summary.json") if json.loads(p.read_text()).get("sampling_enabled"))
    run_cpu=float(stage_frame[stage_frame.stage=="RUN"].process_cpu_seconds.sum()) if len(stage_frame) else 0.
    _write_csv([{"wall_seconds":session_wall,"process_cpu_seconds":run_cpu,
        "CPU_efficiency":run_cpu/max(session_wall*(os.cpu_count() or 1),1e-30),
        "mean_process_CPU_core_equivalents":float(pd.to_numeric(samples.CPU_core_equivalents,errors="coerce").mean()) if len(samples) else NA,
        "mean_normalized_CPU_percent":float(pd.to_numeric(samples.normalized_CPU_percent,errors="coerce").mean()) if len(samples) else NA,
        "number_resource_samples":len(samples),"peak_RSS_bytes":float(peak) if pd.notna(peak) else NA,
        "peak_RSS_GiB":float(peak/GIB) if pd.notna(peak) else NA,"GPU_available":bool(samples.gpu_available.any()) if "gpu_available" in samples else False}],root/"run_resource_summary.csv")
    with (root/"pipeline_stage_events.jsonl").open("w",encoding="utf8") as output:
        for path in sorted((root/"resources").glob("*/pipeline_stage_events.jsonl")):
            output.write(path.read_text())
    return {"samples":samples,"stages":stage_frame,"iterations":iterations}

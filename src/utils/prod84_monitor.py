"""37J logging additions to the validated monitor; no numerical updates change."""
from contextlib import contextmanager
import time
import numpy as np
import psutil
from src.utils.oracle_boundary_monitor import OracleResourceMonitor
from src.utils.gp_nonvar_io import atomic_csv


class ProductionMonitor(OracleResourceMonitor):
    def __init__(self,*args,**kwargs):
        self.model=None
        self.work_started=time.perf_counter()
        self.elapsed_before=0.
        self.projections=[]
        self.leaf_stack=[]
        self.leaf_rows={}
        super().__init__(*args,**kwargs)

    @contextmanager
    def timer(self,name,event=False,**metadata):
        name=name.replace('ELBO_OR_OBJECTIVE','OBJECTIVE_OR_ELBO')
        if not self.enabled:
            yield
            return
        start=time.perf_counter()
        context={**self._context(),**metadata}
        frame={'child_wall':0.}
        self.leaf_stack.append(frame)
        try:
            with super().timer(name,event=event,**metadata):
                yield
        finally:
            wall=time.perf_counter()-start
            self.leaf_stack.pop()
            if self.leaf_stack:
                self.leaf_stack[-1]['child_wall']+=wall
            key=(context.get('network'),context.get('replicate'),context.get('method'),name)
            row=self.leaf_rows.setdefault(key,{**context,'stage':name,'exclusive_wall_seconds':0.,'calls':0})
            row['exclusive_wall_seconds']+=max(0.,wall-frame['child_wall'])
            row['calls']+=1

    def iteration(self,**values):
        if not self.enabled:
            return
        if self.model is not None:
            alpha=np.asarray(self.model.alpha_mean_)
            valid=alpha[np.isfinite(alpha)&(alpha>0)]
            values.update(mean_alpha=float(valid.mean()) if len(valid) else 'NOT_AVAILABLE',
                median_alpha=float(np.median(valid)) if len(valid) else 'NOT_AVAILABLE',
                number_effectively_active_groups=int(len(valid)),
                effective_group_definition='retained groups with finite positive alpha; inherited count, no shrinkage cutoff')
        cpu=self._cpu()
        prior=self.last_iteration_cpu if self.last_iteration_cpu is not None else cpu
        cores=max(0.,cpu-prior)/max(values['iteration_wall_seconds'],1e-12)
        rss=self.self_process.memory_info().rss
        self.peak_self_rss=max(self.peak_self_rss,rss)
        values.update(objective_or_ELBO=values.get('objective'),CPU_core_equivalents=cores,
            normalized_CPU_percent=100*cores/(psutil.cpu_count() or 1),peak_RSS_GiB=self.peak_self_rss/2**30,
            cumulative_wall_seconds=self.elapsed_before+time.perf_counter()-self.work_started,
            cumulative_wall_scope='actual method work-unit wall, including startup/checkpoints and earlier attempts')
        super().iteration(**values)
        n=int(values['iteration'])
        if self.model is not None and n in (5,10,20,50,100):
            average=self.model.fit_wall_seconds_/n
            self.projections.append({**self._context(),'iteration':n,'mean_seconds_per_iteration':average,
                'projected_seconds_to_600':600*average,'projected_seconds_to_1200':1200*average,
                'projected_total_dataset_seconds':3*600*average,
                'assumption':'three 600-iteration methods at this method mean fit time; excludes shared work/GC; descriptive only',
                'used_for_stopping':False})
            self.flush()

    def flush(self):
        if not self.enabled:
            return
        with self.lock:
            stages=list(self.timings.values())
            iterations=list(self.iterations)
        if stages:
            atomic_csv(stages,self.output_dir/'stage_resource_summary.csv')
        if iterations:
            atomic_csv(iterations,self.output_dir/'iteration_timing.csv')
        if self.projections:
            atomic_csv(self.projections,self.output_dir/'runtime_projection.csv')
        if self.leaf_rows:
            atomic_csv(list(self.leaf_rows.values()),self.output_dir/'exclusive_stage_timing.csv')

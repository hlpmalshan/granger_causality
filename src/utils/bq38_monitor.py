"""38A adds cell-aware aggregation to the validated resource monitor."""
from pathlib import Path
import json
import os
import uuid
import numpy as np
import pandas as pd
from src.utils.prod84_monitor import ProductionMonitor
from src.utils.compact84_monitor import fresh_tree_rss
from src.utils.pipeline_resource_monitor import aggregate_resource_sessions
from src.utils.gp_nonvar_io import atomic_csv
from src.utils.edge_uq_experiment_support import _json_default


class NuisanceMonitor(ProductionMonitor):
    def __init__(self,*args,**kwargs):
        self.live_status_write_failures=0
        self.live_status_deferred=0
        super().__init__(*args,**kwargs)

    def _write_live_status(self,value):
        """Only display telemetry may be skipped when Windows denies replace.

        Scientific artifacts, model checkpoints, control files and resource
        budgets retain their existing mandatory writes and integrity checks.
        Unique temporary names also avoid collisions between status writers.
        """
        temporary=self.status_path.with_name(self.status_path.name+'.'+uuid.uuid4().hex+'.tmp')
        try:
            with temporary.open('x',encoding='utf8') as handle:
                json.dump(value,handle,default=_json_default)
            os.replace(temporary,self.status_path)
        except PermissionError as error:
            if getattr(error,'winerror',None) not in (5,32,33):
                raise
            self.live_status_write_failures+=1
            self.live_status_deferred+=1
            if self.live_status_deferred==1:
                print(f'38A live-status update deferred by Windows file lock: {error}. '
                    'Estimation continues; scientific checkpoint writes remain mandatory.',flush=True)
            return False
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except PermissionError as error:
                if getattr(error,'winerror',None) not in (5,32,33):
                    raise
        if self.live_status_deferred:
            print(f'38A live-status publishing recovered after {self.live_status_deferred} '
                'deferred updates.',flush=True)
            self.live_status_deferred=0
        return True

    def _publish(self):
        if self.status_path and not self.follow_status and self.enabled:
            self._write_live_status({**self._context(),'worker_pid':os.getpid(),
                'worker_create_time':self.self_process.create_time(),'active':True})

    def finalize(self):
        if self.finalized:
            return
        status_path=self.status_path
        publish=bool(self.enabled and status_path and not self.follow_status)
        # The historical base finalizer uses a mandatory atomic live-status
        # write. Route just that optional write through this adapter instead.
        self.status_path=None
        try:
            super().finalize()
        finally:
            self.status_path=status_path
        if publish:
            self._write_live_status({'active':False,'worker_pid':os.getpid(),
                'session_id':self.session_id,'live_status_write_failures':self.live_status_write_failures})
        if self.live_status_write_failures:
            print(f'38A live-status summary: {self.live_status_write_failures} Windows '
                'lock failures; scientific output writes were not bypassed.',flush=True)

    def iteration(self,**values):
        model=self.model
        if model is not None and model.history_:
            row=model.history_[-1]
            cached=getattr(model,'_bq38_cache_result',None)
            raw=cached['sufficient_statistics']['raw_moments'] if cached is not None else None
            for key in ('B_relative_change','Q_relative_change','epsilon_B','Q_floor_count'):
                values[key]=row.get(key,0.)
            values['condition_number_SUU']=row.get('condition_number_SUU',float(np.linalg.cond(raw['S_UU'])) if raw else np.nan)
            values['N_eff']=row.get('N_eff',raw['N_eff'] if raw else np.nan)
        return super().iteration(**values)


def aggregate_resources(root,costs):
    root=Path(root)
    resources=aggregate_resource_sessions(root)
    samples,stages=resources['samples'],resources['stages']
    # Each supervisor envelope has a unique name/session. Its time bounds map
    # sampler rows to cells without changing the historical monitor's schema.
    if len(samples):
        samples['cell']=''
        samples['run_scope']=''
        envelopes=stages[stages.stage.astype(str).str.startswith('METHOD_WORK_UNIT/')]
        for _,row in envelopes.iterrows():
            selected=(samples.session_id==row.session_id)&(samples.sample_monotonic>=row.stage_start_monotonic)&(samples.sample_monotonic<=row.end_monotonic)
            samples.loc[selected,'cell']=row.get('cell','')
            samples.loc[selected,'run_scope']=row.get('run_scope','')
        atomic_csv(samples,root/'resource_samples.csv')
    frame=pd.DataFrame(costs)
    for keys,name in ((['cell','method'],'method_resource_summary'),(['cell'],'cell_resource_summary'),
                      (['network','replicate'],'dataset_resource_summary')):
        output=[]
        if len(frame):
            for values,group in frame.groupby(keys,dropna=False):
                values=values if isinstance(values,tuple) else (values,)
                output.append({**dict(zip(keys,values)),'wall_seconds':float(group.wall_seconds.sum()),
                    'CPU_seconds':float(group.CPU_seconds.sum()),'peak_RAM_bytes':int(group.peak_RAM_bytes.max()),
                    'work_units':len(group),'scope':'actual execution of this study; historical fit time excluded'})
        atomic_csv(output,root/(name+'.csv'))
    return resources

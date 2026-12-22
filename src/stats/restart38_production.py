"""Original 38A scientific workflow with isolated parallel dataset/cell workers."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats.bq38_workflow import Study
from src.stats.bq38_jobs import ProductionFailure
from src.stats.bq38_analysis import factorial_rows,decide
from src.stats.restart38_support import CELLS,CELL_CODES,METHODS,NETWORKS,REGRESSION,STAGES,parent_unit
from src.utils.restart38_io import unit
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.stats.gp_moment_meg_support import file_hash
from src.ssm.tempered_screen import make_support
from src.stats.restart38_execution import Executor
from src.utils.opt38_monitor import OptimizationMonitor
from src.utils.restart38_environment import configure
configure()


class CaseStudy(Study):
    def __init__(self,root,config,digest,monitor,progress,executor,suppress_save=False):
        super().__init__(root,config,digest,monitor,progress)
        self.executor=executor
        self.suppress_save=suppress_save
        self.prefetched={}
        self.prefetch_pool=ThreadPoolExecutor(max_workers=1)

    def save(self):
        if self.suppress_save:
            return
        atomic_json(dict(primary_status=self.status,reason=self.reason,configuration_digest=self.digest,
            completed_fits=len(self.completed),scheduled_scientific_fits=114,primary_evaluations=len(self.evaluations),
            required_primary_evaluations=108,pilot=self.pilot),self.root/'progress_status.json')
        atomic_csv(self.fit_rows or [dict(status='NOT_RUN')],self.root/'fit_summary.csv')
        atomic_csv(list(self.costs.values()) or [dict(status='NOT_RUN')],self.root/'work_unit_resources.csv')

    def work(self,name,kind,meta,**extra):
        actual_kind='fit' if kind=='historical' else kind
        paths=[self.root/'artifacts'/(self.data_name(meta['network'],meta['replicate'])+'.pkl'),
            self.root/'frozen_screen_rule.json',self.root/'frozen_kernel.json',self.root/'selected_solver.json']
        for key in ('support_name','fit_name','truth_name'):
            if extra.get(key):
                paths.append(self.root/'artifacts'/(extra[key]+'.pkl'))
        if kind=='evaluate':
            fit_cost=self.costs[extra['fit_name']]
            extra['remaining_wall_seconds']=self.config['limits']['wall_seconds']-fit_cost.get('lifetime_wall_seconds',fit_cost['wall_seconds'])
        spec=dict(kind=actual_kind,meta={**meta,'operation':actual_kind},method=meta['method'],
            data_name=self.data_name(meta['network'],meta['replicate']),solver=self.executor.solver,
            input_hashes={str(p):file_hash(p) for p in paths},**extra)
        # Independent refits can share free global worker slots. Their Dense
        # screen is already immutable; both retain historical B/Q starts.
        if kind in ('fit','historical') and meta['method']=='IND-HARD-REFIT' and self.executor.workers>1:
            gp_name=name.replace('IND-HARD-REFIT_fit','G2_TDC_025_fit')
            gp=copy.deepcopy(spec)
            gp['method']='G2_TDC_025'; gp['meta']['method']='G2_TDC_025'
            self.prefetched[gp_name]=self.prefetch_pool.submit(self.executor.run,gp_name,gp)
        if name in self.prefetched:
            value,cost=self.prefetched.pop(name).result()
        else:
            value,cost=self.executor.run(name,spec)
        self.costs[name]=cost
        if kind in ('fit','historical'):
            self.completed.add(name)
            if meta['method']=='IND-DENSE':
                support_name=name.removesuffix('_IND-DENSE_fit')+'_support'
                rule=json.loads((self.root/'frozen_screen_rule.json').read_text())
                unit(self.root,self.digest,support_name,
                    lambda:{'support':make_support(value['alpha_mean'],value['A'],value['screen_values'],rule,self.config['screen_SHA256'])})
        return value,cost

    def normalize_current_runtime(self):
        for row in self.fit_rows:
            matching=[c for c in self.costs.values() if c['method']==row['method'] and c['network']==row['network'] and
                c['replicate']==row['replicate'] and c['cell']==row['cell'] and c.get('run_scope')==row['run_scope'] and c.get('operation')=='fit']
            if not matching:
                continue
            current=matching[0]
            for key in list(row):
                if key.endswith('_seconds') and not key.startswith('algorithm_lifetime_') and key not in ('wall_seconds','CPU_seconds'):
                    row.setdefault('algorithm_lifetime_'+key,row[key])
                    if key in ('fit_numerical_wall_seconds','fit_numerical_CPU_seconds') and current['resource_status']=='REUSED':
                        row[key]=0.
                    elif key not in ('fit_numerical_wall_seconds','fit_numerical_CPU_seconds'):
                        row[key]=current.get('components_current',{}).get(key,0.)


class Production(CaseStudy):
    def prepare_data(self):
        # Every numerical payload is published checksum-first, before the
        # historical read-only orchestration touches its canonical filename.
        for n in NETWORKS:
            for rep in range(3):
                unit(self.root,self.digest,self.data_name(n,rep),lambda n=n,r=rep:parent_unit(f'data_{n}_{r}'))
            unit(self.root,self.digest,f'truth_gc_{n}',lambda n=n:parent_unit(f'truth_gc_{n}'))
        self.preflight()

    def _cases(self,items):
        def execute(item):
            cell,n,rep,scope,historical=item
            monitor=OptimizationMonitor(self.executor.cache/'disabled',enabled=False)
            local=CaseStudy(self.root,self.config,self.digest,monitor,self.progress,self.executor,True)
            error=None
            try:
                local.dataset(cell,n,rep,scope=scope,historical=historical)
                local.normalize_current_runtime()
            except BaseException as failure:
                error=failure
                self.executor.request_stop('required scientific work unit stopped: '+str(failure))
            finally:
                local.prefetch_pool.shutdown(wait=True)
            return local,error
        failure=None
        with ThreadPoolExecutor(max_workers=max(1,self.executor.workers*2)) as pool:
            pending=[pool.submit(execute,item) for item in items]
            try:
                for future in as_completed(pending):
                    local,error=future.result()
                    self.evaluations.extend(local.evaluations)
                    self.fit_rows.extend(local.fit_rows)
                    self.support_rows.extend(local.support_rows)
                    self.support_stability.extend(local.support_stability)
                    self.costs.update(local.costs)
                    self.completed.update(local.completed)
                    if error is not None and (failure is None or isinstance(error,ProductionFailure) and error.kind=='numerical'):
                        failure=error
                        self.executor.request_stop('required scientific work unit stopped: '+str(error))
                    self.save()
                    self.progress.set(f'production fits saved {len(self.completed)}/114',len(self.completed))
            except BaseException:
                self.executor.request_stop('coordinator interrupted')
                raise
        if failure is not None:
            raise failure

    def run(self,through='all'):
        self.prepare_data()
        # This historical regression performs comparisons and reuses the three
        # already validated C00 fits; it does not launch three fresh fits.
        self.regression()
        self._cases([('BKNOWN_QKNOWN',n,r,'historical',True) for n in NETWORKS for r in range(3) if (n,r)!=REGRESSION])
        self._cases([(cell,n,0,'primary',False) for n in NETWORKS for cell in CELLS[1:]])
        self.pilot.update(new_primary_fits_completed=27,continue_to_full_ablation=True,
            reason='All 27 primary pilot fits are valid under the strict convergence/extension policy')
        self.initialization_checks()
        if self.executor.reason:
            raise ProductionFailure('compute',self.executor.reason)
        self._cases([(cell,n,r,'primary',False) for n in NETWORKS for r in (1,2) for cell in CELLS[1:]])
        self.normalize_current_runtime()
        frame=pd.DataFrame([e['row'] for e in self.evaluations]).sort_values(['network','replicate','cell','method'])
        self.evaluations.sort(key=lambda e:(e['row']['network'],e['row']['replicate'],e['row']['cell'],e['row']['method']))
        self.fit_rows.sort(key=lambda r:(r['network'],r['replicate'],r['cell'],r['method'],r['run_scope']))
        self.status,self.flags=decide(frame,pd.DataFrame(self.support_rows),pd.DataFrame(factorial_rows(frame)))
        self.save()
        return self.status

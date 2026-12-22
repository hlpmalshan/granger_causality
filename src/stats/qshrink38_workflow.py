"""Development-only choice, frozen confirmation and the unchanged 38A chain."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import threading
import numpy as np
import pandas as pd
from src.stats.qshrink38_support import STAGES,RESTART,load_parent,GEOMETRY_ROOT
from src.stats.qshrink38_execution import WorkFailure
from src.stats.qshrink38_selection import select,confirmation,comparable
from src.stats.qshrink38_scaling import covariance_ladder,proxy_inventory,load_proxy,proxy_memory_admissible
from src.ssm.qshrink38_covariance import CANDIDATES
from src.ssm.tempered_screen import make_support
from src.stats.bq38_support import CELLS,CELL_CODES,METHODS,NETWORKS
from src.stats.bq38_metrics import support_diagnostics
from src.utils.qshrink38_io import atomic_json,atomic_csv,unit
from src.stats.gp_moment_meg_support import file_hash
from src.utils.opt38_monitor import OptimizationMonitor

SHORT={'IND-DENSE':'DENSE','IND-HARD-REFIT':'HARD','G2_TDC_025':'GP'}


class Study:
    def __init__(self,root,config,digest,cache,executor,progress):
        self.root,self.config,self.digest,self.cache=Path(root),config,digest,Path(cache)
        self.executor,self.progress=executor,progress
        self.evaluations=[]; self.evaluation_names=set(); self.fit_rows=[]; self.costs={}; self.completed=set()
        self.support_rows=[]; self.support_stability=[]; self.initialization=[]
        self.selected=None; self.fixed_scale=None; self.development={}; self.confirmation={}; self.scale=[]; self.proxy=[]
        self.stage=0; self.status='NOT_ASSESSED'; self.reason=None; self.flags={}; self.pilot={}; self.lock=threading.RLock()
        self.scientific_failures=[]

    def save(self):
        atomic_json(dict(stage=self.stage,selected_Q_method=self.selected,completed_fit_units=len(self.completed),
            evaluated_units=len(self.evaluations),status=self.status,reason=self.reason,configuration_digest=self.digest),self.root/'progress_status.json')
        atomic_csv(self.fit_rows,self.root/'fit_summary.csv')
        atomic_csv(list(self.costs.values()),self.root/'work_unit_resources.csv')

    def guard(self):
        if self.executor.reason:
            raise WorkFailure(self.executor.first_failure['category'],self.executor.reason)
        if (self.root/'GRACEFUL_STOP.json').exists():
            self.executor.request_stop('user requested graceful stop','RESOURCE_STOP')
            raise WorkFailure('RESOURCE_STOP','user requested graceful stop')

    def data(self,n,rep):
        name=f'data_{n}_{rep}'
        with self.lock:
            unit(self.root,self.digest,name,lambda:load_parent(name))
        return name

    def truth(self,n):
        name=f'truth_gc_{n}'
        with self.lock:
            unit(self.root,self.digest,name,lambda:load_parent(name))
        return name

    def run_job(self,name,spec):
        paths=[self.root/'experiment_config.json',self.root/'frozen_kernel.json',self.root/'frozen_screen_rule.json',
            self.root/'artifacts'/(spec['data_name']+'.pkl')]
        for key in ('support_name','fit_name','truth_name'):
            if spec.get(key):
                paths.append(self.root/'artifacts'/(spec[key]+'.pkl'))
        if spec.get('source_checkpoint'):
            source=Path(spec['source_checkpoint']); pointer=source.with_suffix(source.suffix+'.model.json')
            paths.append(pointer if pointer.exists() else source)
        spec={**spec,'input_hashes':{str(p):file_hash(p) for p in paths}}
        value,cost=self.executor.run(name,spec)
        with self.lock:
            self.costs[name]=cost
            if spec['kind']=='fit' and name not in self.completed:
                self.completed.add(name)
                self.fit_rows.append({**spec['meta'],**cost,'name':name,'q_method':value['q_method'],'source':value['source'],
                    'converged':value['converged'],'n_iter':value['n_iter'],'final_radius':value['final_radius'],
                    'failure_category':value.get('failure_category'),
                    'fit_numerical_wall_seconds':0. if cost['resource_status']=='REUSED' else value['fit_numerical_wall_seconds'],
                    'fit_numerical_CPU_seconds':0. if cost['resource_status']=='REUSED' else value['fit_numerical_CPU_seconds'],
                    **({k:0. for k in value['component_seconds']} if cost['resource_status']=='REUSED' else value['component_seconds'])})
        return value

    def fit(self,stage,q_method,n=370106,rep=0,method='IND-DENSE',cell='BEST_QEST',common=False,
            support_name=None,name=None,q_start=.5,maximum=1600,data_name=None,reuse_name=None,proxy=False):
        data_name=data_name or self.data(n,rep)
        name=name or f'{stage}_{q_method}_{n}r{rep}_{SHORT[method]}_fit'
        meta=dict(stage=stage,run_scope=stage,cell=cell,cell_code=CELL_CODES[cell],network=n,replicate=rep,
            dataset_id=f'{n}-r{rep}',method=method,q_method=q_method,operation='fit')
        spec=dict(kind='fit',meta=meta,method=method,q_method=q_method,data_name=data_name,q_start=q_start,
            maximum=maximum,proxy=proxy)
        if support_name:
            spec['support_name']=support_name
        if reuse_name:
            spec['reuse_name']=reuse_name
        if common:
            spec.update(source_checkpoint=str(self.root/'checkpoints/COMMON_START.pkl'),source_digest=self.digest)
        if stage=='P' and q_method=='KNOWN' and cell=='BEST_QKNOWN':
            parent_name=f'primary_C10_{n}_{rep}_{method}_fit'
            source=RESTART/'checkpoints'/(parent_name+'.pkl')
            if source.with_suffix('.pkl.model.json').exists():
                spec.update(source_checkpoint=str(source),source_digest=self.config['parent_R_digest'])
        return name,self.run_job(name,spec)

    def evaluate(self,fit_name,stage,q_method,n=370106,rep=0,method='IND-DENSE',cell='BEST_QEST',support_name=None):
        name=fit_name.removesuffix('_fit')+'_evaluation'
        spec=dict(kind='evaluate',meta=dict(stage=stage,run_scope=stage,cell=cell,cell_code=CELL_CODES[cell],network=n,
            replicate=rep,dataset_id=f'{n}-r{rep}',method=method,q_method=q_method,operation='evaluate'),
            method=method,q_method=q_method,data_name=self.data(n,rep),fit_name=fit_name,truth_name=self.truth(n))
        if support_name:
            spec['support_name']=support_name
        result=self.run_job(name,spec)
        result['row'].update(unit_name=name,q_method=q_method,stage=stage)
        with self.lock:
            if name not in self.evaluation_names:
                self.evaluation_names.add(name); self.evaluations.append(result)
        return result

    def batch(self,jobs):
        values=[]; failure=None
        def execute(job):
            failed=self.root/'logs'/(f'{job["stage"]}_{job["q_method"]}_{job.get("n",370106)}r{job.get("rep",0)}_scientific_failure.json')
            if failed.exists():
                record=json.loads(failed.read_text())
                if record['configuration_digest']!=self.digest:
                    raise ValueError('Scientific-failure checkpoint configuration changed')
                return record['row']
            fit_name,fit=self.fit(**job)
            return self.evaluate(fit_name,job['stage'],job['q_method'],job.get('n',370106),job.get('rep',0),
                job.get('method','IND-DENSE'),job.get('cell','BEST_QEST'))['row']
        with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
            futures={pool.submit(execute,job):job for job in jobs}
            for future in as_completed(futures):
                try:
                    row=future.result(); values.append(row)
                    if row.get('failure_category')=='NUMERICAL_LINEAR_ALGEBRA_FAILURE':
                        self.scientific_failures.append(row)
                except WorkFailure as error:
                    if error.category=='NUMERICAL_LINEAR_ALGEBRA_FAILURE':
                        job=futures[future]
                        row=dict(q_method=job['q_method'],stage=job['stage'],network=job.get('n',370106),replicate=job.get('rep',0),method=job.get('method','IND-DENSE'),
                            converged=False,feasible=False,failure_category=error.category,reason=str(error),
                            Q_VARIANCE_COLLAPSE_WARNING=False,stable=False,repeated_Q_floor=False,
                            **{k:float('nan') for k in ('active_RMSE','B_RMSE','smoothed_state_MSE','active_spectral_gc_NRMSE','A_AUPRC','GC_AUPRC','Q_diag_relative_error')})
                        values.append(row); self.scientific_failures.append(row)
                        atomic_json(dict(configuration_digest=self.digest,row=row),self.root/'logs'/
                            f'{job["stage"]}_{job["q_method"]}_{job.get("n",370106)}r{job.get("rep",0)}_scientific_failure.json')
                    elif failure is None:
                        failure=error; self.executor.request_stop(str(error),error.category)
                self.save()
        if failure:
            raise failure
        return sorted(values,key=lambda r:(r['network'],r['replicate'],r['q_method']))

    def hard_screen(self):
        rows=self.batch([dict(stage='S2',q_method=m,common=True) for m in CANDIDATES])
        decision=select(rows)
        self.development['screen']=decision
        atomic_csv(rows,self.root/STAGES[2]/'hard_case_screen.csv')
        atomic_json(decision,self.root/STAGES[2]/'development_selection.json')
        return decision['selected']

    def scratch(self,promoted):
        if not promoted:
            return None
        rows=self.batch([dict(stage='S3',q_method=m) for m in ('Q_RAW',*promoted)])
        raw=next(r for r in rows if r['q_method']=='Q_RAW')
        # A converged point is not sufficient when it harms recovery. RAW's
        # capped endpoint stays an explicitly nonconverged diagnostic control.
        valid=[r for r in rows if r['q_method']=='Q_RAW' or comparable(r,raw)]
        decision=select(valid,1)
        self.development.update(scratch=decision,RAW_recovery_preserved={r['q_method']:comparable(r,raw) for r in rows},
            scratch_feasible_methods=[r['q_method'] for r in rows if r['q_method']!='Q_RAW' and r.get('feasible')])
        selected=decision['selected'][0] if decision['selected'] else None
        fixed=[r for r in rows if r['q_method'].startswith('Q_FIX_') and r['feasible'] and comparable(r,raw)]
        fixed_scale=min(fixed,key=lambda r:(r['median_lambda'],r['q_method']))['q_method'] if fixed else None
        frozen=dict(selected_Q_method=selected,fixed_scale_sensitivity=fixed_scale,stage='AFTER_FROM_SCRATCH_BEFORE_CONFIRMATION',
            confirmation_truth_metrics_used=False,decision=decision,
            development_evaluation_SHA256={r['unit_name']:file_hash(self.root/'artifacts'/(r['unit_name']+'.pkl')) for r in rows if r.get('unit_name')})
        path=self.root/'frozen_Q_method.json'
        if path.exists() and json.loads(path.read_text())!=frozen:
            raise ValueError('Frozen Q method changed; confirmation cannot select a different estimator')
        atomic_json(frozen,path); atomic_csv(rows,self.root/'from_scratch_validation.csv')
        self.selected,self.fixed_scale=selected,fixed_scale
        return self.selected

    def confirm(self):
        if self.selected is None:
            return
        # Replicate zero on both untouched networks is completed first.
        jobs=lambda reps:[dict(stage='S4',q_method=m,n=n,rep=rep) for rep in reps for n in (370107,370108) for m in ('Q_RAW',self.selected)]
        rows=self.batch(jobs((0,)))+self.batch(jobs((1,2)))
        self.confirmation=confirmation(rows)
        atomic_csv(rows,self.root/'untouched_confirmation.csv')
        atomic_json(self.confirmation,self.root/STAGES[4]/'confirmation_gate.json')

    def existing_selected_fit(self,n,rep):
        stage='S3' if (n,rep)==(370106,0) else 'S4' if n in (370107,370108) else None
        return f'{stage}_{self.selected}_{n}r{rep}_DENSE_fit' if stage else None

    def chain(self,cell,n,rep,scope='P',q_start=.5):
        q_method='KNOWN' if cell in CELLS[:2] else self.selected
        prefix=f'{scope}_{CELL_CODES[cell]}_{n}r{rep}'
        dense_name,dense=self.fit(scope,q_method,n,rep,cell=cell,name=prefix+'_DENSE_fit',q_start=q_start,
            reuse_name=self.existing_selected_fit(n,rep) if scope=='P' and cell=='BEST_QEST' else None)
        if not dense['converged']:
            self.evaluate(dense_name,scope,q_method,n,rep,cell=cell)
            return dict(complete=False,cell=cell,network=n,replicate=rep,reason='SCIENTIFIC_CONVERGENCE_FAILURE')
        rule=json.loads((self.root/'frozen_screen_rule.json').read_text())
        support_name=prefix+'_support'
        support=unit(self.root,self.digest,support_name,lambda:dict(support=make_support(dense['alpha_mean'],dense['A'],
            dense['screen_values'],rule,self.config['screen_SHA256'])))['support']
        # Support is committed before truth-based diagnostics/evaluation.
        with ThreadPoolExecutor(max_workers=min(2,self.executor.workers)) as pool:
            futures={method:pool.submit(self.fit,scope,q_method,n,rep,method,cell,False,support_name,prefix+'_'+SHORT[method]+'_fit',q_start)
                for method in METHODS[1:]}
            fits={'IND-DENSE':(dense_name,dense)}
            for method,future in futures.items():
                fits[method]=future.result()
        if fits['IND-HARD-REFIT'][1]['support_SHA256']!=fits['G2_TDC_025'][1]['support_SHA256'] or fits['IND-HARD-REFIT'][1]['initialization_hashes']!=fits['G2_TDC_025'][1]['initialization_hashes']:
            raise ValueError('The two restricted estimators do not share the same committed support and A/alpha initialization')
        data=unit(self.root,self.digest,self.data(n,rep))['data']
        if cell==CELLS[0]:
            baseline,values=support,dense['screen_values']
        else:
            baseline=unit(self.root,self.digest,f'P_C00_{n}r{rep}_support')['support']
            values=unit(self.root,self.digest,f'P_C00_{n}r{rep}_DENSE_fit')['screen_values']
        meta=dict(cell=cell,network=n,replicate=rep,method='IND-DENSE',run_scope=scope,stage=scope)
        summary,stability=support_diagnostics(support,data['mask'],dense['screen_values'],baseline,values,meta)
        if scope=='P':
            with self.lock:
                self.support_rows.append(summary); self.support_stability.append(stability)
        evaluations=[]
        for method,(name,fit) in fits.items():
            evaluation=self.evaluate(name,scope,q_method,n,rep,method,cell,support_name)
            evaluation['row']['screen_recall']=summary['recall']; evaluations.append(evaluation)
        return dict(complete=all(f['converged'] for _,f in fits.values()),fits=fits,evaluations=evaluations,cell=cell,network=n,replicate=rep)

    def production(self):
        if self.selected is None or not self.confirmation.get('passed'):
            return
        outcomes=[]
        # Establish all C00 baseline screens before any C10/C01/C11 audit.
        for cells in ((CELLS[0],),CELLS[1:]):
            with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
                futures=[pool.submit(self.chain,cell,n,rep) for cell in cells for n in NETWORKS for rep in range(3)]
                for future in as_completed(futures):
                    try:
                        value=future.result()
                        outcomes.append({k:v for k,v in value.items() if k not in ('fits','evaluations')})
                    except WorkFailure as error:
                        if error.category!='NUMERICAL_LINEAR_ALGEBRA_FAILURE':
                            raise
                        outcomes.append(dict(complete=False,failure_category=error.category,reason=str(error)))
                    self.save()
        for start,scope in ((.25,'I025'),(1.,'I100')):
            value=self.chain('BEST_QEST',370106,0,scope,start)
            if not value['complete']:
                self.initialization.append(dict(Q_start=start,complete=False,initialization_robust=False,primary_replaced=False))
                continue
            for method,(name,fit) in value['fits'].items():
                base_name=f'P_C11_370106r0_{SHORT[method]}'
                base=unit(self.root,self.digest,base_name+'_fit')
                base_row=unit(self.root,self.digest,base_name+'_evaluation')['row']
                row=next(e['row'] for e in value['evaluations'] if e['row']['method']==method)
                differences={key+'_relative_difference':float(np.linalg.norm(fit[key]-base[key])/max(np.linalg.norm(base[key]),1e-12)) for key in ('A','B','Q')}
                for key in ('global_correlation','active_RMSE','B_relative_error','Q_diag_relative_error'):
                    differences[key+'_relative_difference']=abs(float(row[key])-float(base_row[key]))/max(abs(float(base_row[key])),1e-12)
                a,b=fit['last_iteration']['observed_log_likelihood'],base['last_iteration']['observed_log_likelihood']
                differences['objective_relative_difference']=abs(a-b)/max(abs(b),1e-12)
                self.initialization.append(dict(network=370106,replicate=0,method=method,Q_start=start,primary_Q_start=.5,
                    complete=True,**differences,initialization_robust=all(v<=.05 for v in differences.values()),primary_replaced=False))
        atomic_csv(outcomes,self.root/STAGES[5]/'pipeline_completion.csv')

    def latent_proxy(self):
        if self.selected is None:
            return
        manifest=self.config['proxy_inputs']; atomic_json(manifest,self.root/STAGES[7]/'geometry_lineage.json')
        for record in manifest:
            for method in ('Q_RAW',self.selected):
                admissible,cost=proxy_memory_admissible(record['M_x'])
                metadata={**record,'q_method':method,'evidence_level':3,**cost}
                if not admissible:
                    self.proxy.append({**metadata,'status':'RESOURCE_STOP_BEFORE_ALLOCATION','full_estimator_validated':False})
                    continue
                data_name=f'proxy_data_{record["M_x"]}'
                data=unit(self.root,self.digest,data_name,lambda:dict(data=load_proxy(record)))['data']
                network=int(record['name'].split('_')[-3])
                # Proxy runs are serial even when current-model fits use two slots.
                name,fit=self.fit('S7',method,network,0,maximum=record['maximum'],data_name=data_name,proxy=True)
                q=np.diag(fit['Q'])
                self.proxy.append({**metadata,'status':'FINITE_TRAJECTORY','n_iter':fit['n_iter'],'converged':fit['converged'],
                    'q_min':float(q.min()),'q_median':float(np.median(q)),'q_min_over_median':float(q.min()/np.median(q)),
                    'CV_Q':float(q.std(ddof=0)/q.mean()),'spectral_radius':fit['final_radius'],
                    'wall_seconds':self.costs[name]['wall_seconds'],'peak_RAM':self.costs[name]['peak_RAM_bytes'],
                    'E_step_seconds':float(np.mean([r['total_E_step_seconds'] for r in fit.get('E_profiles',[])])) if fit.get('E_profiles') else None,
                    'outer_iteration_seconds':float(np.mean([r['outer_iteration_seconds'] for r in fit.get('q_trace',[])])) if fit.get('q_trace') else None,
                    'median_lambda':float(np.median([r['lambda_value'] for r in fit.get('q_trace',[])])) if fit.get('q_trace') else None,
                    'full_estimator_validated':False,**{k:fit['last_iteration'][k] for k in
                        ('A_relative_change','alpha_relative_change','B_relative_change','Q_relative_change','observed_log_likelihood_relative_change')}})
            atomic_csv(self.proxy,self.root/'latent_scale_proxy.csv')
        atomic_csv(self.proxy,self.root/'latent_scale_runtime.csv'); atomic_csv(self.proxy,self.root/'latent_scale_stability.csv')

    def run(self,through=9):
        promoted=[]
        for stage in range(2,through+1):
            self.stage=stage; self.progress.set(STAGES[stage],stage); self.guard()
            if stage==2:
                promoted=self.hard_screen()
            elif stage==3:
                self.scratch(promoted)
            elif stage==4:
                self.confirm()
            elif stage==5:
                self.production()
            elif stage==6:
                self.scale=covariance_ladder(self.root,self.digest,self.config,self.fixed_scale or self.selected,self.progress,self.guard)
            elif stage==7:
                self.latent_proxy()
            elif stage==8:
                from src.stats.qshrink38_validation import trf_interface
                atomic_json(trf_interface(),self.root/'TRF_Q_interface_test.json')
            self.save()
        return self

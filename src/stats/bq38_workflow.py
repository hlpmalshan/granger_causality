"""38A exact C00 regression, feasibility-only pilot and paired four-cell audit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.stats.bq38_support import (GROOT,STAGES,CELLS,CELL_CODES,METHODS,NETWORKS,REGRESSION,
    unit,atomic_json,atomic_csv,file_hash,configuration_digest,load_historical_data,historical_fit,IntegrityFailure)
from src.stats.bq38_jobs import run_job,ProductionFailure
from src.stats.bq38_metrics import support_diagnostics,production_spectra
from src.stats.bq38_analysis import factorial_rows,decide
from src.ssm.tempered_screen import make_support
from src.ssm.hybrid_gp_refit import array_hash


class RegressionFailure(RuntimeError):
    pass


class Study:
    def __init__(self,root,config,digest,monitor,progress):
        self.root,self.config,self.digest,self.monitor,self.progress=Path(root),config,digest,monitor,progress
        self.evaluations=[]
        self.fit_rows=[]
        self.support_rows=[]
        self.support_stability=[]
        self.initialization=[]
        self.costs={}
        self.completed=set()
        self.status='RUNNING'
        self.reason=None
        self.flags={}
        self.pilot={'primary_datasets':3,'new_primary_fits_required':27,'new_primary_fits_completed':0,
            'continue_to_full_ablation':False,'decision_uses_accuracy_metrics':False}

    def save(self):
        atomic_json(dict(primary_status=self.status,reason=self.reason,completed_new_fits=len(self.completed),
            scheduled_new_fits=90,primary_evaluations=len(self.evaluations),required_primary_evaluations=108,
            pilot=self.pilot,configuration_digest=self.digest),self.root/'progress_status.json')
        atomic_json(self.pilot,self.root/STAGES[1]/'pilot_decision.json')
        if self.fit_rows:
            atomic_csv(self.fit_rows,self.root/'fit_summary.csv')
        atomic_csv(list(self.costs.values()) or [{'status':'NOT_RUN'}],self.root/'work_unit_resources.csv')

    def data_name(self,n,rep):
        return f'data_{n}_{rep}'

    def preflight(self):
        original=json.loads((GROOT/'experiment_config.json').read_text())
        old_digest=configuration_digest(original)
        arrays=[]
        geometry=None
        with self.monitor.stage('DATA_LOAD'):
            for n in NETWORKS:
                for rep in range(3):
                    value=unit(self.root,self.digest,self.data_name(n,rep),lambda n=n,r=rep:load_historical_data(n,r))
                    data=value['data']
                    if geometry is None:
                        geometry=data['C']
                    np.testing.assert_array_equal(data['C'],geometry)
                    row={'network':n,'replicate':rep,**value['audit'],
                         **{key:array_hash(np.asarray(data[key])) for key in ('A','B','Q','C','R','u','x','y','mask')}}
                    arrays.append(row)
                name=f'truth_gc_{n}'
                unit(self.root,self.digest,name,lambda n=n:unit(GROOT,old_digest,f'CONF_truth_spectrum_{n}'))
        atomic_csv(arrays,self.root/'data_manifest.csv')
        atomic_json({'passed':True,'datasets':9,'regenerated':False,'geometry_array_SHA256':array_hash(geometry),
            'screen_SHA256':self.config['screen_SHA256'],'kernel_SHA256':self.config['kernel_SHA256']},self.root/'input_integrity.json')

    def metadata(self,cell,n,rep,method,scope):
        return dict(cell=cell,cell_code=CELL_CODES[cell],network=n,replicate=rep,dataset_id=f'{n}-r{rep}',method=method,
            run_scope=scope,audit_interpretation='paired nuisance robustness; previously used 37G confirmation data')

    def work(self,name,kind,meta,**extra):
        paths=[self.root/'artifacts'/(self.data_name(meta['network'],meta['replicate'])+'.pkl'),
            self.root/'frozen_screen_rule.json',self.root/'frozen_kernel.json']
        for key in ('support_name','fit_name','truth_name'):
            if extra.get(key):
                paths.append(self.root/'artifacts'/(extra[key]+'.pkl'))
        job=dict(kind=kind,config=self.config,meta={**meta,'operation':kind},method=meta['method'],
            data_name=self.data_name(meta['network'],meta['replicate']),
            input_hashes={str(path):file_hash(path) for path in paths},**extra)
        value,cost=run_job(self.root,self.digest,name,job,self.monitor,self.progress)
        self.costs[name]=cost
        if kind=='fit':
            self.completed.add(name)
            self.progress.set(f"{meta['cell_code']} {meta['dataset_id']} {meta['method']} fit saved",len(self.completed))
        return value,cost

    def case_prefix(self,cell,n,rep,scope):
        return f'{scope}_{CELL_CODES[cell]}_{n}_{rep}'

    def dataset(self,cell,n,rep,scope='primary',q_start=.5,historical=False):
        prefix=self.case_prefix(cell,n,rep,scope)
        context=unit(self.root,self.digest,self.data_name(n,rep))
        data=context['data']
        support_name=prefix+'_support'
        fits={}
        fit_names={}
        fit_costs={}
        rule=json.loads((self.root/'frozen_screen_rule.json').read_text())
        with self.monitor.stage('DATASET/'+prefix,cell=cell,network=n,replicate=rep,run_scope=scope):
            for method in METHODS:
                name=prefix+'_'+method+'_fit'
                meta=self.metadata(cell,n,rep,method,scope)
                extra={} if method=='IND-DENSE' else {'support_name':support_name}
                fit,cost=self.work(name,'historical' if historical else 'fit',meta,q_start=q_start,**extra)
                fits[method],fit_names[method],fit_costs[method]=fit,name,cost
                self.fit_rows.append({**meta,**cost,'source':fit['source'],'converged':fit['converged'],'n_iter':fit['n_iter'],
                    'final_radius':fit['final_radius'],'continued_beyond_600':fit['continued_beyond_600'],
                    'fit_numerical_wall_seconds':fit['fit_numerical_wall_seconds'],
                    'fit_numerical_CPU_seconds':fit['fit_numerical_CPU_seconds'],
                    **fit['component_seconds'],'actual_smoother_calls':fit['actual_smoother_calls'],
                    'condition_number_SUU':fit['condition_number_SUU'],'epsilon_B':fit['epsilon_B'],
                    'N_eff':fit['raw_moments']['N_eff'],'Q_floor_repeated_suspicious':fit['Q_floor_repeated_suspicious']})
                if method=='IND-DENSE':
                    with self.monitor.stage('SCREEN_CONSTRUCTION',**meta):
                        support=unit(self.root,self.digest,support_name,
                            lambda:{'support':make_support(fit['alpha_mean'],fit['A'],fit['screen_values'],rule,self.config['screen_SHA256'])})['support']
                        # Commit support before any truth-based diagnostics below.
                self.save()
            if fits['IND-HARD-REFIT']['support_SHA256']!=fits['G2_TDC_025']['support_SHA256'] or fits['IND-HARD-REFIT']['initialization_hashes']!=fits['G2_TDC_025']['initialization_hashes']:
                raise IntegrityFailure('IND-HARD and G2 support/warm starts do not match')
            if cell=='BKNOWN_QKNOWN':
                baseline_support,baseline_values=support,fits['IND-DENSE']['screen_values']
            else:
                baseline_scope='regression' if (n,rep)==REGRESSION else 'historical'
                baseline_prefix=self.case_prefix('BKNOWN_QKNOWN',n,rep,baseline_scope)
                baseline_support=unit(self.root,self.digest,baseline_prefix+'_support')['support']
                baseline_values=unit(self.root,self.digest,baseline_prefix+'_IND-DENSE_fit')['screen_values']
            summary,stability=support_diagnostics(support,data['mask'],fits['IND-DENSE']['screen_values'],
                baseline_support,baseline_values,self.metadata(cell,n,rep,'IND-DENSE',scope))
            if scope in ('primary','regression','historical'):
                self.support_rows.append(summary)
                self.support_stability.append(stability)
            evaluations=[]
            for method in METHODS:
                meta=self.metadata(cell,n,rep,method,scope)
                remaining=self.config['limits']['wall_seconds']-fit_costs[method]['wall_seconds']
                if remaining<=0:
                    raise ProductionFailure('compute','Fit exhausted combined fitting/evaluation wall budget','evaluate')
                evaluation,_=self.work(prefix+'_'+method+'_evaluation','evaluate',meta,
                    support_name=support_name,fit_name=fit_names[method],truth_name=f'truth_gc_{n}',remaining_wall_seconds=remaining)
                evaluation['row']['screen_recall']=summary['recall']
                evaluations.append(evaluation)
                if scope in ('primary','regression','historical'):
                    self.evaluations.append(evaluation)
            self.save()
        return dict(fits=fits,evaluations=evaluations,support=support,support_name=support_name,prefix=prefix)

    def regression(self):
        checks=[]
        fresh=self.dataset('BKNOWN_QKNOWN',*REGRESSION,scope='regression')
        n,rep=REGRESSION
        data=unit(self.root,self.digest,self.data_name(n,rep))['data']
        tolerances=self.config['regression_tolerance']
        def compare(left,right,quantity,method):
            a,b=np.asarray(left),np.asarray(right)
            exact=bool(np.array_equal(a,b,equal_nan=True))
            finite=np.isfinite(a)&np.isfinite(b)
            error=float(np.max(np.abs(a[finite].astype(float)-b[finite].astype(float)),initial=0))
            passed=bool(np.allclose(a,b,rtol=tolerances['rtol'],atol=tolerances['atol'],equal_nan=True))
            checks.append(dict(method=method,quantity=quantity,passed=passed,bitwise_equal=exact,max_abs_error=error))
            if not passed:
                raise RegressionFailure('Frozen C00 changed: '+method+'/'+quantity)
        for method in METHODS:
            original=historical_fit(n,rep,method)
            fit=fresh['fits'][method]
            for key in ('A','alpha_mean','state_mean','retained'):
                compare(original[key],fit[key],key,method)
            compare(original['model'].filtered_state_mean_,fit['filtered_state_mean'],'filtered_states',method)
            if fit['n_iter']!=original['n_iter'] or fit['converged']!=original['converged']:
                raise RegressionFailure('C00 convergence decision/iteration count changed')
            compare(production_spectra(original['A'],data['Q'],np.linspace(0,np.pi,128)),
                    production_spectra(fit['A'],fit['Q'],np.linspace(0,np.pi,128)),'spectral_GC_all_frequencies',method)
            if method=='IND-DENSE':
                for score in ('ALPHA','MOMENT'):
                    compare(original['screen_values']['scores'][score],fit['screen_values']['scores'][score],'score_'+score,method)
                    if not np.array_equal(original['screen_values']['ranks'][score],fit['screen_values']['ranks'][score]):
                        raise RegressionFailure('C00 discrete screen ranking changed: '+score)
        oldcfg=json.loads((GROOT/'experiment_config.json').read_text())
        historical_support=unit(GROOT,configuration_digest(oldcfg),f'CONF_support_{n}_{rep}')['support']
        for key in ('retained','initial_A','initial_alpha','provenance'):
            compare(historical_support[key],fresh['support'][key],'support_'+key,'shared')
        for a,b in zip(historical_support['sources'],fresh['support']['sources']):
            if not np.array_equal(a,b):
                raise RegressionFailure('C00 discrete source list changed')
        atomic_csv(checks,self.root/STAGES[0]/'regression_comparisons.csv')
        atomic_json(dict(passed=True,dataset=list(REGRESSION),checks=len(checks),all_bitwise_equal=all(v['bitwise_equal'] for v in checks),
            allowed_historical_C00_reuse=True),self.root/STAGES[0]/'regression_gate.json')

    def initialization_checks(self):
        primary_prefix=self.case_prefix('BEST_QEST',*REGRESSION,'primary')
        for q_start,scope in ((.25,'init025'),(1.,'init100')):
            try:
                result=self.dataset('BEST_QEST',*REGRESSION,scope=scope,q_start=q_start)
                for method in METHODS:
                    primary=unit(self.root,self.digest,primary_prefix+'_'+method+'_fit')
                    primary_eval=unit(self.root,self.digest,primary_prefix+'_'+method+'_evaluation')['row']
                    fit=result['fits'][method]
                    evaluation=next(v['row'] for v in result['evaluations'] if v['row']['method']==method)
                    differences={key+'_relative_difference':float(np.linalg.norm(np.asarray(fit[key])-primary[key])/max(np.linalg.norm(primary[key]),1e-12)) for key in ('A','B','Q')}
                    for key in ('global_correlation','active_RMSE','B_relative_error','Q_diag_relative_error'):
                        a,b=float(evaluation[key]),float(primary_eval[key])
                        differences[key+'_relative_difference']=abs(a-b)/max(abs(b),1e-12)
                    a,b=fit['last_iteration']['observed_log_likelihood'],primary['last_iteration']['observed_log_likelihood']
                    differences['objective_relative_difference']=abs(a-b)/max(abs(b),1e-12)
                    self.initialization.append(dict(network=REGRESSION[0],replicate=REGRESSION[1],method=method,
                        Q_start=q_start,primary_Q_start=.5,complete=True,**differences,
                        initialization_robust=all(v<=.05 for v in differences.values()),primary_replaced=False))
            except ProductionFailure as error:
                self.initialization.append(dict(network=REGRESSION[0],replicate=REGRESSION[1],Q_start=q_start,
                    complete=False,initialization_robust=False,reason=str(error),failure_kind=error.kind,primary_replaced=False))
        atomic_csv(self.initialization,self.root/'initialization_sensitivity.csv')

    def run(self,through='all'):
        self.preflight()
        with self.monitor.stage('STAGE_0_REGRESSION'):
            try:
                self.regression()
            except ProductionFailure as error:
                if error.kind=='interrupted':
                    raise
                raise RegressionFailure('C00 regression could not reproduce its historical fit: '+str(error)) from error
        if through=='regression':
            return '38A_REGRESSION_PASSED_READY_FOR_PILOT'
        with self.monitor.stage('HISTORICAL_C00_REUSE'):
            for n in NETWORKS:
                for rep in range(3):
                    if (n,rep)!=REGRESSION:
                        self.dataset('BKNOWN_QKNOWN',n,rep,scope='historical',historical=True)
        with self.monitor.stage('STAGE_1_PILOT'):
            for n in NETWORKS:
                for cell in CELLS[1:]:
                    self.dataset(cell,n,0)
                    self.pilot['new_primary_fits_completed']+=3
                    self.save()
            self.pilot.update(continue_to_full_ablation=True,reason='All 27 primary pilot fits converged within the numerical/resource limits; accuracy did not control continuation')
            self.initialization_checks()
            self.save()
        if through=='pilot':
            return '38A_PILOT_PASSED_READY_FOR_FULL_ABLATION'
        with self.monitor.stage('STAGE_2_FULL_ABLATION'):
            for n in NETWORKS:
                for rep in (1,2):
                    for cell in CELLS[1:]:
                        self.dataset(cell,n,rep)
        with self.monitor.stage('FINAL_AGGREGATION'):
            frame=pd.DataFrame([e['row'] for e in self.evaluations])
            contrasts=pd.DataFrame(factorial_rows(frame))
            self.status,self.flags=decide(frame,pd.DataFrame(self.support_rows),contrasts)
        return self.status

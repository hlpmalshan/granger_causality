"""37K integrity, feasibility-only pilot, immutable nine-dataset production run."""
import json
import time
from pathlib import Path
import numpy as np
from src.stats.compact84_support import (ROOT,STAGES,HROOT,IROOT,METHODS,NETWORKS,SCREEN_SHA,IntegrityFailure,
    historical_data,unit,atomic_json,atomic_csv,file_hash)
from src.stats.compact84_jobs import ProductionFailure,run_job
from src.stats.prod84_metrics import audit_support,describe,cluster_bootstrap
from src.stats.scale84_benchmark import load_benchmark
from src.ssm.tempered_screen import make_support
from src.ssm.synthetic_meg_geometry import geometry_summary


def pilot_failure_status(method,kind,phase):
    if kind=='spectral' or phase=='spectral':
        return '37K_PILOT_SPECTRAL_FAILURE'
    if method=='IND-DENSE':
        return '37K_PILOT_IND_DENSE_COMPUTE_FAILURE' if kind=='compute' else '37K_PILOT_IND_DENSE_NUMERICAL_FAILURE'
    return '37K_PILOT_RESTRICTED_REFIT_FAILURE'


class Study:
    def __init__(self,root,config,digest,monitor,progress):
        self.root,self.config,self.digest,self.monitor,self.progress=Path(root),config,digest,monitor,progress
        self.records={'fits':[],'evaluations':[],'support':[],'targets':[],'capacity':[],'data':[]}
        self.costs={}
        self.status=None
        self.reason=None
        self.gates={}
        self.geometry=None
        self.benchmark=None
        self.pilot={key:False for key in ('IND_DENSE_completed','screen_completed','IND_HARD_completed','G2_completed','spectral_GC_completed',
            'numerical_feasible','computational_feasible','continue_to_full_scale')}
        self.pilot.update(wall_seconds_by_method={},peak_RAM_by_method={},reason='Not run')
        self.done=0
        self.active_method='IND-DENSE'

    def save_unit(self,name,factory):
        value=unit(self.root,self.digest,name)
        if value is None:
            value=factory()
            with self.monitor.stage('CHECKPOINT_WRITE'):
                unit(self.root,self.digest,name,lambda:value)
        return value

    def save(self):
        root=self.root
        names={'fit_summary':self.records['fits'],'support_summary':self.records['support'],'support_by_target':self.records['targets'],
            'support_capacity_audit':self.records['capacity'],'latent_recovery':[e['latent'] for e in self.records['evaluations']],
            'oracle_gap':[e['oracle_gap'] for e in self.records['evaluations']],'A_recovery':[e['A_recovery'] for e in self.records['evaluations']],
            'A_norm_network_ranking':[e['ranking_A'] for e in self.records['evaluations']],
            'spectral_gc_recovery':[e['spectral'] for e in self.records['evaluations']],
            'spectral_gc_network_ranking':[e['gc_ranking'] for e in self.records['evaluations']]}
        for name,rows in names.items():
            if rows:
                atomic_csv(rows,root/(name+'.csv'))
        atomic_json(self.pilot,root/STAGES[1]/'pilot_decision.json')
        atomic_json({'primary_status':self.status or 'RUNNING','completed_fits':len(self.records['fits']),
            'completed_evaluations':len(self.records['evaluations']),'required_fits':27,'reason':self.reason,
            'active_method':self.active_method,'pilot':self.pilot},root/'progress_status.json')
        atomic_csv(list(self.costs.values()) or [{'status':'NOT_RUN'}],root/'work_unit_resources.csv')

    def preflight(self):
        with self.monitor.stage('STAGE_0_INTEGRITY'):
            self.benchmark=load_benchmark(self.root)
            C=np.load(HROOT/'C_synthetic_meg.npy',allow_pickle=False)
            summary,obs,coherence=geometry_summary(C,.6*np.eye(155))
            self.geometry={'C':C,'summary':summary,'observability':obs,'coherence':coherence}
            atomic_csv([summary],self.root/STAGES[0]/'geometry_summary.csv')
            atomic_csv([{'source_index':i,'source_observability':float(value),'whitened_source_gain':float(np.sqrt(value))}
                for i,value in enumerate(obs)],self.root/STAGES[0]/'source_observability.csv')
            references=[]
            networks={}
            for network in NETWORKS:
                for rep in range(3):
                    with self.monitor.stage('DATA_LOAD_OR_SIMULATION',network=network,replicate=rep):
                        name=f'data_{network}_{rep}'
                        context=self.save_unit(name,lambda n=network,r=rep:historical_data(self.config,n,r))
                        row={**context['meta'],**context['array_hashes'],'data_artifact_SHA256':file_hash(self.root/'artifacts'/(name+'.pkl')),
                            'historical_observation_SHA256':context['historical_observation_SHA256']}
                        self.records['data'].append(row)
                        net={key:row[key] for key in ('A','B','Q','mask','x','u')}
                        if network in networks and networks[network]!=net:
                            raise IntegrityFailure('A/B/x/u changed across observation replicates')
                        networks[network]=net
                        references.append(context['oracle']['smoothed'])
            expected={'global_correlation':.9683880191,'median_source_correlation':.9419130117,'q10_source_correlation':.7334353160,
                'minimum_source_correlation':.526265262,'state_MSE':.423883473,'normalized_state_MSE':.0630203104}
            means={key:float(np.mean([r[key] for r in references])) for key in expected}
            if any(not np.isclose(means[k],v,rtol=0,atol=1e-8) for k,v in expected.items()):
                raise IntegrityFailure('Pooled 37I oracle reference did not reproduce')
            deadline=time.perf_counter()+10.
            while self.monitor.enabled and self.monitor.sampler and not self.monitor.latest and time.perf_counter()<deadline:
                time.sleep(.05)
            if not self.monitor.enabled or not self.monitor.sampler or not self.monitor.latest:
                raise IntegrityFailure('Coordinator resource sampling did not initialize during integrity checks')
            atomic_csv(references,self.root/STAGES[0]/'oracle_reference.csv')
            atomic_json({str(n):v for n,v in networks.items()},self.root/'network_hashes.json')
            atomic_json({f"{r['network']}-{r['replicate']}":r for r in self.records['data']},self.root/'data_hashes.json')
            self.gates['integrity']={'passed':True,'datasets':9,'oracle_pooled_means':means,'oracle_inference_rerun':False,
                'static_geometry_gates_used_for_stopping':False,'data_regenerated':False,
                'resource_monitor_sampling_verified':True,'sample_interval':1.,'heartbeat_interval':30.}
            atomic_json(self.gates['integrity'],self.root/STAGES[0]/'integrity_checks.json')
        self.progress.set('Integrity verified; production not started',self.done)
        return self.gates['integrity']

    def metadata(self,n,rep,method):
        return {'network':n,'replicate':rep,'method':method,'dataset_id':f'{n}-r{rep}',
            'split':'pilot' if (n,rep)==(380100,0) else 'full_scale'}

    def job(self,kind,meta,data_name,**extra):
        paths=[self.root/'artifacts'/(data_name+'.pkl'),self.root/'frozen_screen_rule.json',self.root/'frozen_kernel.json',HROOT/'C_synthetic_meg.npy']
        for key in ('support_name','fit_name','truth_name'):
            if extra.get(key):
                paths.append(self.root/'artifacts'/(extra[key]+'.pkl'))
        return {'kind':kind,'config':self.config,'meta':meta,'data_name':data_name,
            'input_hashes':{str(p):file_hash(p) for p in paths},**extra}

    def work(self,name,job):
        value,cost=run_job(self.root,self.digest,name,job,self.monitor,self.progress)
        self.costs[name]=cost
        return value,cost

    def dataset(self,n,rep):
        pilot=(n,rep)==(380100,0)
        flag={'IND-DENSE':'IND_DENSE_completed','IND-HARD-REFIT':'IND_HARD_completed','G2_TDC_025':'G2_completed'}
        data_name=f'data_{n}_{rep}'
        support_name=f'support_{n}_{rep}'
        fit_names={}
        fit_rows={}
        fit_costs={}
        with self.monitor.stage('DATASET',network=n,replicate=rep,dataset_id=f'{n}-r{rep}'):
            context=unit(self.root,self.digest,data_name)
            for method in METHODS:
                self.active_method=method
                meta=self.metadata(n,rep,method)
                name=f'{n}_{rep}_{method}_fit'
                extra={'method':method}
                if method!='IND-DENSE':
                    extra['support_name']=support_name
                fit,cost=self.work(name,self.job('fit',meta,data_name,**extra))
                fit_names[method]=name
                fit_costs[method]=cost
                row={**meta,**cost,'converged':fit['converged'],'n_iter':fit['n_iter'],'final_radius':fit['final_radius'],
                    'continued_beyond_600':fit['continued_beyond_600'],'support_SHA256':fit['support_SHA256'],
                    'actual_smoother_calls':fit['actual_smoother_calls'],**fit['component_seconds']}
                self.records['fits'].append(row)
                fit_rows[method]=row
                self.done+=1
                if pilot:
                    self.pilot[flag[method]]=True
                    self.pilot['wall_seconds_by_method'][method]=cost['wall_seconds']
                    self.pilot['peak_RAM_by_method'][method]=cost['peak_RAM_bytes']
                if method=='IND-DENSE':
                    with self.monitor.stage('SCREEN_CONSTRUCTION',**meta):
                        rule=json.loads((self.root/'frozen_screen_rule.json').read_text())
                        support=self.save_unit(support_name,lambda:{'support':make_support(fit['alpha_mean'],fit['A'],fit['screen_values'],rule,SCREEN_SHA)})['support']
                        # The immutable support is committed before any truth-based audit.
                        summary,targets,capacity=audit_support(support,context['data']['mask'],{**meta,
                            'support_SHA256':file_hash(self.root/'artifacts'/(support_name+'.pkl'))})
                        self.records['support'].append(summary)
                        self.records['targets'].extend(targets)
                        self.records['capacity'].append(capacity)
                        if pilot:
                            self.pilot['screen_completed']=True
                self.progress.set(f'{n}-r{rep} {method} fit committed',self.done)
                self.save()
                del fit
            hard=unit(self.root,self.digest,fit_names['IND-HARD-REFIT'])
            gp=unit(self.root,self.digest,fit_names['G2_TDC_025'])
            if hard['support_SHA256']!=gp['support_SHA256'] or hard['initialization_hashes']!=gp['initialization_hashes']:
                raise IntegrityFailure('Restricted fits did not share identical support and warm starts')
            del hard,gp
            self.active_method='SPECTRAL_GC'
            truth_name=f'truth_gc_{n}'
            self.work(truth_name,self.job('truth_gc',self.metadata(n,rep,'TRUTH_GC'),data_name))
            for method in METHODS:
                self.active_method=method
                remaining=self.config['limits']['wall_seconds']-fit_costs[method]['wall_seconds']
                if remaining<=0:
                    raise ProductionFailure('compute','Fit exhausted its combined method/dataset wall budget','spectral')
                evaluation,cost=self.work(f'{n}_{rep}_{method}_evaluation',self.job('evaluate',self.metadata(n,rep,method),data_name,
                    support_name=support_name,fit_name=fit_names[method],truth_name=truth_name,remaining_wall_seconds=remaining))
                self.records['evaluations'].append(evaluation)
                row=fit_rows[method]
                row.update(wall_seconds=row['wall_seconds']+cost['wall_seconds'],CPU_seconds=row['CPU_seconds']+cost['CPU_seconds'],
                    peak_RAM_bytes=max(row['peak_RAM_bytes'],cost['peak_RAM_bytes']))
                if pilot:
                    self.pilot['wall_seconds_by_method'][method]=row['wall_seconds']
                    self.pilot['peak_RAM_by_method'][method]=row['peak_RAM_bytes']
                self.save()
            if pilot:
                self.pilot.update(spectral_GC_completed=True,numerical_feasible=True,computational_feasible=True,
                    continue_to_full_scale=True,reason='All three fits converged and spectral evaluation completed within actual hard limits; no accuracy metric controlled continuation')
                self.save()

    def run(self):
        self.preflight()
        try:
            with self.monitor.stage('STAGE_1_PILOT'):
                self.dataset(380100,0)
        except ProductionFailure as error:
            self.pilot.update(pilot_status=pilot_failure_status(self.active_method,error.kind,error.phase),
                numerical_feasible=False if error.kind!='compute' else None,computational_feasible=False if error.kind=='compute' else None,
                continue_to_full_scale=False,reason=str(error))
            self.save()
            raise
        with self.monitor.stage('STAGE_2_FULL_SCALE'):
            for n in NETWORKS:
                for rep in range(3):
                    if (n,rep)!=(380100,0):
                        self.dataset(n,rep)
        with self.monitor.stage('FINAL_AGGREGATION'):
            status,description=describe(self.records['evaluations'],self.records['support'],self.benchmark)
            self.gates['scientific']=description
            atomic_json(description,self.root/STAGES[3]/'scientific_decision.json')
            atomic_csv(cluster_bootstrap(self.records['evaluations'],self.config),self.root/'cluster_bootstrap_summary.csv')
        return status

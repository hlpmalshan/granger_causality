"""Endpoint references, exactly deduplicated response fits and partial reporting."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import threading
import numpy as np
from src.stats.brdg38_support import parent_unit,data_name,reference_name,case_key,PARENT,cases
from src.stats.brdg38_metrics import coefficient_scores,compare_posteriors
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.brdg38_io import posterior_unit
from src.ssm.hybrid_gp_refit import array_hash
from src.stats.gp_moment_meg_support import file_hash


def metadata(n,rep,rho,**extra):
    audit=parent_unit(data_name(n,rep,rho))['audit']
    return dict(experiment='38D',stage='BRIDGE',network=n,network_seed=n,replicate=rep,rho_u=rho,
        data_seed=audit['observation_seed'],input_seed=audit['input_seed'],process_seed=audit['process_seed'],
        observation_seed=audit['observation_seed'],cell='BEST_QEST',method='IND-DENSE',q_method='Q_FIX_010',**extra)


def references(root,config,digest,n,rep,rho):
    key=case_key(n,rep,rho)
    def calculate():
        value=parent_unit(data_name(n,rep,rho)); data=value['data']
        rows={}
        for branch,label in (('ORACLE','TRUE_STATE_ORACLE'),('LATENT','FULL_EM_38C')):
            core=parent_unit(reference_name(n,rep,rho,branch))
            if not core['row']['converged']:
                raise ValueError('Endpoint reference not converged')
            trajectory=data['x'] if branch=='ORACLE' else core['smoothed_mean']
            rows[branch]=coefficient_scores(core,data,metadata(n,rep,rho,branch=label,reused=True,
                runtime_seconds=0.,reference_artifact=reference_name(n,rep,rho,branch)),trajectory,config)
        return dict(oracle=rows['ORACLE'],full=rows['LATENT'],meta=metadata(n,rep,rho),
            data_SHA256=file_hash(PARENT/'artifacts'/(data_name(n,rep,rho)+'.pkl')),
            array_SHA256={k:array_hash(np.asarray(data[k])) for k in ('A','B','Theta_true','Q','R','C','u','y','x')})
    return unit(root,digest,'REF_'+key,calculate)


def posterior_job(n,rep,rho,family):
    key=case_key(n,rep,rho); name=f'P_{key}_{family}'
    return name,dict(kind='SMOOTH',n=n,rep=rep,rho=rho,family=family,
        meta=metadata(n,rep,rho,family=family,branch=family+'_PARAMETER_SMOOTHER'))


def regression_job(n,rep,rho,family,alpha=None,moments=False):
    key=case_key(n,rep,rho)
    name=f'M_{key}_TP' if moments else f'F_{key}_{family}_a{round(100*alpha):03d}'
    branch='TP_POSTERIOR_MOMENTS' if moments else (family+'_MEAN_REFIT' if alpha==1 else family+'_ALPHA_REFIT')
    return name,dict(kind='MOMENTS' if moments else 'CURVE',n=n,rep=rep,rho=rho,family=family,
        alpha=alpha,posterior_name=f'P_{key}_{family}_post',
        meta=metadata(n,rep,rho,branch=branch,error_source=family,alpha=alpha))


def prepare_manifest(root,config,digest):
    records=[]
    for n,rep,rho in cases():
        reference=references(root,config,digest,n,rep,rho)
        records.append({**reference['meta'],'parent_configuration_digest':config['parent_configuration_digest'],
            'dataset_artifact':data_name(n,rep,rho),'dataset_SHA256':reference['data_SHA256'],
            **{k+'_SHA256':v for k,v in reference['array_SHA256'].items()}})
    atomic_csv(records,root/'dataset_manifest.csv')


class Study:
    def __init__(self,root,config,digest,executor,progress):
        self.root,self.config,self.digest=root,config,digest
        self.executor,self.progress=executor,progress
        self.lock=threading.RLock()

    def run_job(self,name,spec):
        result,cost=self.executor.run(name,spec)
        with self.lock:
            from src.stats.brdg38_reporting import save_results
            save_results(self.root,self.config,self.digest,'RUNNING')
            count=sum(len(list((self.root/'artifacts').glob(prefix+'*.pkl'))) for prefix in ('P_','F_','M_'))
            self.progress.set(name+' committed',count)
        return result

    def case(self,n,rep,rho):
        key=case_key(n,rep,rho)
        references(self.root,self.config,self.digest,n,rep,rho)
        for family in ('TP','LP'):
            name,spec=posterior_job(n,rep,rho,family); self.run_job(name,spec)
            # The alpha=1 fit is the named mean refit; do not fit it twice.
            name,spec=regression_job(n,rep,rho,family,1.); self.run_job(name,spec)
            if family=='TP':
                name,spec=regression_job(n,rep,rho,'TP',moments=True); self.run_job(name,spec)
            for alpha in (.25,.5,.75):
                name,spec=regression_job(n,rep,rho,family,alpha); self.run_job(name,spec)
        comparison_name='STATE_'+key
        def comparison():
            data=parent_unit(data_name(n,rep,rho))['data']
            tp=posterior_unit(self.root,self.digest,f'P_{key}_TP_post')
            lp=posterior_unit(self.root,self.digest,f'P_{key}_LP_post')
            value=compare_posteriors(tp,lp,data)
            value['row'].update(metadata(n,rep,rho))
            value['sources']=[{**metadata(n,rep,rho),**r} for r in value['sources']]
            return value
        unit(self.root,self.digest,comparison_name,comparison)
        with self.lock:
            from src.stats.brdg38_reporting import save_results
            save_results(self.root,self.config,self.digest,'RUNNING',plots=False)

    def run(self):
        with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
            futures=[pool.submit(self.case,*case) for case in cases()]
            for future in as_completed(futures):
                try:
                    future.result()
                except BaseException as error:
                    self.executor.request_stop(str(error),getattr(error,'category','WORKER_FAILURE'))
                    raise

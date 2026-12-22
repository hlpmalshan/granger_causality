"""38H: six-strength triage, frozen winner, full development, then confirmation."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import numpy as np
from src.stats.srh38_support import *
from src.stats.srh38_gates import triage_summary,choose,development_gate
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.ssm.hybrid_gp_refit import array_hash


def specification(n,r,rho,kappa,initialization='IND_INIT_RESCUE'):
    return fit_name(n,r,rho,kappa,initialization),dict(kind='FIT',case_key=key(n,r,rho),kappa=kappa,
        meta=metadata(n,r,rho,method(kappa),kappa,initialization))


def reference_rows(root,digest,case_list):
    return [dict(unit(root,digest,'T_'+key(n,r,rho)+'_e025')['row'],**metadata(n,r,rho,HARD,np.inf)) for n,r,rho in case_list]


def initialization_difference(ind,zero):
    result={}
    for field,label in (('A','A'),('B','B'),('Q','Q'),('Theta','Theta')):
        a,b=np.asarray(ind[field]),np.asarray(zero[field])
        result[label+'_relative_solution_difference']=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12))
    for metric in ('A_active_RMSE','A_zero_RMSE','B_RMSE','Q_RMSE','state_MSE','GC_NRMSE'):
        a,b=ind['row'][metric],zero['row'][metric]
        result[metric+'_relative_difference']=float(abs(a-b)/max(abs(a),1e-12))
    result['GC_AUPRC_absolute_difference']=abs(ind['row']['GC_AUPRC']-zero['row']['GC_AUPRC'])
    converged=bool(ind['row']['converged'] and zero['row']['converged'])
    result.update(both_converged=converged,materially_sensitive=bool(converged and
        (any(v>.05 for k,v in result.items() if k.endswith(('_relative_solution_difference','_relative_difference')))
            or result['GC_AUPRC_absolute_difference']>.02)),secondary_only=True)
    return result


class Study:
    def __init__(self,root,cfg,digest,executor,progress,report=None):
        self.root,self.cfg,self.digest,self.executor,self.progress=root,cfg,digest,executor,progress
        self.report=report

    def prepare(self,case_list):
        for n,r,rho in case_list:
            prepare_case(self.root,self.digest,n,r,rho)
        rows=[]
        for scope in ('DEV','CONF'):
            for n,r,rho in cases(scope):
                value=unit(self.root,self.digest,'DATA_'+key(n,r,rho))
                if value:
                    rows.append(dict(metadata(n,r,rho,BASE),**{field+'_SHA256':array_hash(value['data'][field])
                        for field in ('A','B','Theta_true','C','Q','R','u','x','y','input_prehistory')}))
        atomic_csv(rows,self.root/'dataset_manifest.csv')

    def batch(self,jobs,label):
        if hasattr(self.progress,'phase'):
            self.progress.phase(label,len(jobs))
        completed=0
        with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
            futures={pool.submit(self.executor.run,name,spec):name for name,spec in jobs}
            try:
                for future in as_completed(futures):
                    result,_=future.result()
                    if not result['completed']:
                        raise ValueError('A partial smoke cannot satisfy a production fit')
                    completed+=1; self.progress.done=completed
                    if self.report:
                        self.report()
            except BaseException as error:
                self.executor.request_stop(str(error),getattr(error,'category','WORKER_FAILURE'))
                for future in futures:
                    future.cancel()
                raise

    def values(self,case_list,kappa):
        return [unit(self.root,self.digest,fit_name(*c,kappa)) for c in case_list]

    def run(self):
        anchors=cases('DEV',True); self.prepare(anchors)
        jobs=[specification(*c,k) for k in KAPPAS for c in anchors]
        self.batch(jobs,'TRIAGE')
        summary=triage_summary({k:self.values(anchors,k) for k in KAPPAS},reference_rows(self.root,self.digest,anchors))
        selection=choose(summary)
        selection.update(configuration_digest=self.digest,triage_artifact_SHA256={name:file_hash(self.root/'artifacts'/(name+'.pkl')) for name,_ in jobs})
        previous=self.root/'selected_rescue_strength.json'
        if previous.exists() and json.loads(previous.read_text())!=selection:
            raise ValueError('Frozen 38H kappa selection changed')
        atomic_json(selection,previous)
        for row in summary:
            row['selected']=bool(selection['selected'] and row['kappa']==selection['kappa'])
        atomic_json(dict(selected=selection['selected'],selection=selection,candidates=summary,confirmation_used=False),self.root/'triage_decision.json')
        atomic_csv([{k:v for k,v in row.items() if k!='safety_details'} for row in summary],self.root/'triage_summary.csv')
        if not selection['selected']:
            return 'SOFT_RESCUE_NO_SAFE_OPERATING_POINT'
        kappa=selection['kappa']
        diagnostic=[(370102,0,rho) for rho in (0.,.95)]
        self.batch([specification(*c,kappa,'ZERO_INIT_RESCUE') for c in diagnostic],'INITIALIZATION')
        sensitivity=[]
        for c in diagnostic:
            ind=unit(self.root,self.digest,fit_name(*c,kappa))
            zero=unit(self.root,self.digest,fit_name(*c,kappa,'ZERO_INIT_RESCUE'))
            sensitivity.append(dict(metadata(*c,method(kappa),kappa),**initialization_difference(ind,zero)))
        atomic_csv(sensitivity,self.root/'initialization_sensitivity.csv')
        atomic_json(dict(sensitive=any(r['materially_sensitive'] for r in sensitivity),secondary_only=True,
            confirmation_used=False,rows=sensitivity),self.root/'initialization_sensitivity.json')
        development=cases('DEV'); self.prepare(development)
        self.batch([specification(*c,kappa) for c in development],'DEVELOPMENT')
        gate=development_gate(self.values(development,kappa),reference_rows(self.root,self.digest,development))
        atomic_json(gate,self.root/'development_gate.json')
        if not gate['passed']:
            return 'SOFT_RESCUE_DEVELOPMENT_GATE_FAILED'
        atomic_json(dict(opened=True,kappa=kappa,selection_SHA256=file_hash(previous),
            development_gate_SHA256=file_hash(self.root/'development_gate.json')),self.root/'confirmation_opened.json')
        confirmation=cases('CONF'); self.prepare(confirmation)
        self.batch([specification(*c,kappa) for c in confirmation],'CONFIRMATION')
        return 'COMPLETED'

"""Independent directional continuation with bounded recursive step halving."""
import copy
from pathlib import Path
from src.stats.topo39_support import FORWARD,BACKWARD,DIRECT,LOCAL,unit,point_key,job,name,atomic_json


class Runner:
    def __init__(self,root,cfg,digest,executor,progress):
        self.root=Path(root);self.cfg=cfg;self.digest=digest;self.executor=executor;self.progress=progress
        self.manifest=[];self.attempts=[];self.paths={};self.statuses={}

    def seed(self,branch,phase,reference):
        value=copy.deepcopy(unit(self.root,self.digest,'REF_'+reference))
        value['item'].update(branch=branch,phase=phase);value['summary'].update(branch=branch,phase=phase,role='IMPORTED_START')
        key=point_key(branch,phase,value['summary']['alpha']);unit(self.root,self.digest,key,lambda:value)
        return key

    def alpha(self,key):return unit(self.root,self.digest,key)['summary']['alpha']

    def attempt(self,branch,phase,history,target,budget,role):
        item=job(branch,phase,target,history[-1],history[-2] if len(history)>1 else None,len(self.manifest)+1,budget,role)
        key=name(item);self.manifest.append(dict(name=key,item=item));atomic_json(self.manifest,self.root/'work_manifest.json')
        result,_=self.executor.run(key,dict(kind='FIT',item=item,meta=item))
        row=dict(branch=branch,phase=phase,from_alpha=self.alpha(history[-1]),target_alpha=target,
            step_size=abs(target-self.alpha(history[-1])),role=role,budget=budget,work_unit=key,
            stationary=result['summary']['stationary'],status=result['summary']['status'],charged_evaluations=result['summary']['charged_evaluations'])
        self.attempts.append(row);atomic_json(self.attempts,self.root/'adaptive_step_log.json')
        if row['stationary']:
            selected=point_key(branch,phase,target);unit(self.root,self.digest,selected,lambda:result);history.append(selected)
            self.paths[branch]=history.copy();atomic_json(self.paths,self.root/'stationary_paths.json')
        return row['stationary']

    def global_target(self,branch,history,target,budget,role):
        if self.attempt(branch,'GLOBAL',history,target,budget,role):return True
        a=self.alpha(history[-1]);half=abs(target-a)/2
        if half<self.cfg['minimum_global_step']-1e-12:return False
        middle=round((target+a)/2,8)
        if not self.global_target(branch,history,middle,self.cfg['inserted_budget'],'INSERTED'):return False
        return self.global_target(branch,history,target,self.cfg['retry_budget'],'RETRY')

    def global_path(self,branch,references,targets,budget):
        history=[self.seed(branch,'GLOBAL',r) for r in references];self.paths[branch]=history.copy()
        self.progress.phase(branch,len(targets));failed=None
        for target in targets:
            origin=self.alpha(history[-1])
            if not self.global_target(branch,history,target,budget,'REQUESTED'):
                failed=dict(last_stationary_alpha=self.alpha(history[-1]),requested_target=target,original_from_alpha=origin,
                    blocked_target=self.attempts[-1]['target_alpha'],failure_status=self.attempts[-1]['status'])
                break
            self.progress.done+=1
        attempts=[r for r in self.attempts if r['branch']==branch]
        self.statuses[branch]=dict(complete=failed is None,failed_interval=failed,
            minimum_step_attempted=min((r['step_size'] for r in attempts),default=None),
            stationary_alphas=[self.alpha(k) for k in history])
        self.commit()

    def local_target(self,branch,phase,history,target):
        if self.attempt(branch,phase,history,target,self.cfg['local_budget'],'REQUESTED'):return True
        a=self.alpha(history[-1]);step=self.cfg['local_helper_step']
        if abs(target-a)<=step+1e-12:return False
        helper=round(a+(step if target>a else -step),8)
        if not self.attempt(branch,phase,history,helper,self.cfg['local_helper_budget'],'LOCAL_HELPER'):return False
        return self.attempt(branch,phase,history,target,self.cfg['local_retry_budget'],'RETRY')

    def local_path(self,branch,targets):
        history=[self.seed(branch,'OUT','H1')];self.paths[branch]=history.copy();failed=None
        self.progress.phase(branch,6)
        for phase,sequence in [('OUT',targets),('RETURN',tuple(reversed(targets[:-1]))+(1.,))]:
            if failed:break
            for target in sequence:
                if not self.local_target(branch,phase,history,target):
                    failed=dict(phase=phase,last_stationary_alpha=self.alpha(history[-1]),requested_target=target);break
                self.progress.done+=1
        self.statuses[branch]=dict(complete=failed is None,failed_interval=failed,stationary_alphas=[self.alpha(k) for k in history])
        self.commit()

    def commit(self):
        atomic_json(self.statuses,self.root/'branch_status.json');atomic_json(self.paths,self.root/'stationary_paths.json')


def run(root,cfg,digest,executor,progress):
    r=Runner(root,cfg,digest,executor,progress)
    r.global_path('HIGH_FORWARD',('H0','H025'),FORWARD,cfg['high_budget'])
    r.global_path('HIGH_BACKWARD',('H1',),BACKWARD,cfg['high_budget'])
    r.global_path('DIRECT_S0_BRANCH',('D1',),DIRECT,cfg['direct_budget'])
    for branch,targets in LOCAL.items():r.local_path(branch,targets)
    atomic_json(dict(complete=True,work_units=len(r.manifest)),Path(root)/'progress_status.json')
    return 'COMPLETED'

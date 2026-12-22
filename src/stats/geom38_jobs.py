"""Small resumable 38P work units, one selected reference at a time."""
import copy
import hashlib
import numpy as np
from pathlib import Path
from src.ssm.geom38_map import Layout,sweep,valid,stationarity,NAMES
from src.ssm.geom38_tangent import Tangent,BranchFailure
from src.ssm.geom38_anderson import accelerate
from src.ssm.plik38_likelihood import features,innovations
from src.stats.geom38_numerics import validate_jvp,eigenmodes,implicit_response,energies,overlap
from src.stats.geom38_profile import complete_curvature,curvature
from src.stats.geom38_support import unit,name
from src.utils.geom38_cache import Memo,state_path


class Context:
    def __init__(self,root,digest,item,param,guard=None,progress=None):
        self.root,self.digest,self.item,self.param=root,digest,item,param
        self.guard,self.progress=guard,progress
        bundle=unit(root,digest,'DATA');self.data,self.anchor=bundle['data'],bundle['anchor']
        self.layout=Layout(param,item['target'],item['source']);self.phi=features(self.data)
        self.edge0=self.anchor['A'][:,item['target'],item['source']]
        self.direction=self.data['A'][:,item['target'],item['source']]-self.edge0
        key=hashlib.sha256(self.layout.pack(param).tobytes()+self.edge0.tobytes()).hexdigest()
        self.memo=Memo(Path(root)/'_work'/name(item),digest,key,guard)

    def at(self,x,alpha):
        param=self.layout.unpack(x,self.param)
        param['A'][:,self.item['target'],self.item['source']]=self.edge0+alpha*self.direction
        return param

    def map(self,x,alpha=None,level=5):
        alpha=self.item['alpha'] if alpha is None else alpha
        def calculate():
            if self.progress:self.progress(f'{name(self.item)} {NAMES[level]} ordinary map')
            param,record=sweep(self.data,self.at(x,alpha),self.layout,level,self.phi,self.guard)
            return self.layout.pack(param),record
        return self.memo.get('MAP'+str(level),[x,np.array(alpha)],calculate)

    def evaluate(self,x,alpha=None):
        alpha=self.item['alpha'] if alpha is None else alpha
        def calculate():
            p=self.at(x,alpha);okay,record=valid(p,self.layout,self.edge0+alpha*self.direction)
            if not okay:return dict(record,valid=False,reason='INVALID_PARAMETER_CONSTRAINT')
            try:ll=innovations(self.data,p,self.phi,self.guard)
            except (np.linalg.LinAlgError,FloatingPointError):return dict(record,valid=False,reason='NONFINITE_LIKELIHOOD')
            return dict(record,valid=True,observed_loglik=ll)
        return self.memo.get('LL',[x,np.array(alpha)],calculate)

    def assess(self,x,y,oldll,newll):return stationarity(self.at(x,self.item['alpha']),self.at(y,self.item['alpha']),self.layout,oldll,newll)

    def analytic(self):
        self.tangent=Tangent(self.data,self.param,self.layout,self.guard)
        def jvp(v,level=5):
            return self.memo.get('JVP'+str(level),[v],lambda:self.tangent.jvp(v,level))
        return jvp


def acquire(root,digest,cfg,item,guard=None,progress=None,budget=None,checkpoint_name=None):
    seed=unit(root,digest,'SEED_'+name(item))['state'];context=Context(root,digest,item,seed.param,guard,progress)
    path=state_path(root,checkpoint_name or 'ACC_'+name(item));x=context.layout.pack(seed.param)
    def evaluate(y):
        record=context.evaluate(y);return record['valid'],record
    state=accelerate(x,seed.observed_loglik,context.map,evaluate,context.assess,path,digest,
        dict(item=item,seed='iteration1600',budget=budget or cfg['acceleration_budget']),budget or cfg['acceleration_budget'],guard,progress)
    param=context.at(state.x,item['alpha'])
    summary=dict(item,status=state.status,stationary=state.stationary,observed_loglik=state.ll,
        initial_loglik=state.initial_ll,gain=state.ll-state.initial_ll,ordinary_map_evaluations=state.map_evaluations,
        smoother_calls=state.map_evaluations,accelerated_proposals=state.proposals,accepted=state.accepted,rejected=state.rejected,
        charged_evaluations=state.used,wall_seconds=state.fit_wall_seconds_,ANDERSON_VALIDATED=state.stationary,
        ANDERSON_SAME_FIXED_POINT='CURRENT_MAP_FIXED_POINT_VERIFIED' if state.stationary else 'UNASSESSED',
        ANDERSON_SPEEDUP='UNASSESSED_NO_STATIONARY_ORDINARY_COMPARATOR',same_basin_as_ordinary_limit='UNASSESSED',
        final_residual=state.history_[-1]['fixed_point_residual'])
    return dict(completed=True,param=param,state=state,summary=summary,item=item)


def geometry(root,digest,cfg,item,reference,reference_label,stationary,guard=None,progress=None,random_count=10,eigen=True):
    context=Context(root,digest,item,reference,guard,progress);layout=context.layout;x=layout.pack(reference)
    _,meta=context.map(x)
    if not meta['smooth_branch']:
        return dict(completed=True,item=item,reference_label=reference_label,stationary=stationary,jvp_validated=False,
                    validation=[],reason='LOCAL_MAP_BRANCH_NOT_SMOOTH',eigen=None)
    try:
        jvp=context.analytic()
        validation=context.memo.get('VALID'+str(random_count),[x],lambda:validate_jvp(x,layout,context.map,jvp,cfg,random_count=random_count))
    except BranchFailure as error:
        return dict(completed=True,item=item,reference_label=reference_label,stationary=stationary,jvp_validated=False,validation=[],reason=str(error),eigen=None)
    result=dict(completed=True,item=item,reference_label=reference_label,stationary=stationary,jvp_validated=validation['passed'],
                validation=validation['rows'],eigen=None,scales=layout.scales(reference),map_metadata=meta)
    if not validation['passed'] or not eigen:return result
    scales=result['scales'];operator=lambda v:jvp(scales*v)/scales
    eig=context.memo.get('EIG',[x],lambda:eigenmodes(operator,len(x),cfg))
    result['eigen']=eig;result['energy']=[dict(mode=i,**energies(v,layout)) for i,v in enumerate(eig['vectors'].T)]
    return result


def profiles(root,digest,cfg,item,reference,geometry_result,guard=None,progress=None):
    context=Context(root,digest,item,reference,guard,progress);layout=context.layout;x=layout.pack(reference)
    jvp=context.analytic();scale=layout.scales(reference);results=[];grows=[];solverrows=[];validationrows=[]
    for level in range(6):
        if guard:guard()
        if progress:progress(f'{name(item)} local profile {NAMES[level]}')
        mask=layout.subset(level);s=np.zeros(layout.dimension);response=None;gconsistent=True
        validation_pass=True
        if level>0:
            if level<5:
                validation=context.memo.get('RESTRICTED_VALID'+str(level),[x],lambda:validate_jvp(x,layout,lambda v:context.map(v,level=level),lambda v:jvp(v,level),cfg,level,2))
                validationrows.extend(validation['rows']);validation_pass=validation['passed']
            else:validation_pass=geometry_result['jvp_validated']
            derivatives=[]
            for h in cfg['alpha_steps']:
                plus,a=context.map(x,item['alpha']+h,level);minus,b=context.map(x,item['alpha']-h,level)
                derivatives.append((plus-minus)/(2*h));gconsistent &=a['smooth_branch'] and b['smooth_branch']
            chosen=derivatives[0];errors=[float(np.linalg.norm(d-chosen)/max(np.linalg.norm(chosen),1e-14)) for d in derivatives]
            gconsistent &=max(errors)<=cfg['fd_agreement']
            for h,error,derivative in zip(cfg['alpha_steps'],errors,derivatives):
                grows.extend(dict(alpha=item['alpha'],level=level,h=h,relative_disagreement=error,
                    consistent=bool(gconsistent),coordinate=i,map_derivative=float(v)) for i,v in enumerate(derivative))
            if gconsistent and validation_pass:
                def operation(v):
                    full=np.zeros(layout.dimension);full[mask]=v*scale[mask]
                    return (jvp(full,level)/scale)[mask]
                response=context.memo.get('GMRES'+str(level),[x],lambda:implicit_response(operation,(chosen/scale)[mask],cfg))
                solverrows.append(dict(level=level,**{k:v for k,v in response.items() if k not in ('solution','residual_history')}))
                if response['passed']:s[mask]=response['solution']*scale[mask]
            else:solverrows.append(dict(level=level,passed=False,status='JVP_OR_ALPHA_DERIVATIVE_INVALID'))
        if level>0 and (response is None or not response['passed']):
            results.append(dict(level=level,name=NAMES[level],reliable=False,reason='PROFILE_SENSITIVITY_ILL_CONDITIONED',response=None,rows=[],checks=[]));continue
        value=context.memo.get('CURVE'+str(level),[x,s],lambda:curvature(context.data,reference,layout,context.edge0,context.direction,
            item['alpha'],s,context.evaluate,context.map,cfg,level,True))
        value.update(level=level,name=NAMES[level],response=s,energy=energies(s/scale,layout))
        results.append(value)
    complete=complete_curvature(context.data,item['target'],item['source'],context.anchor['A'],item['alpha'])
    overlaps=[];eigen=geometry_result['eigen'];full=results[-1]
    if eigen is not None and eigen['complete'] and full.get('response') is not None:
        for i,v in enumerate(eigen['vectors'].T):
            overlaps.append(dict(mode=i,overlap=overlap(v,full['response']/scale),near_unit=abs(eigen['values'][i])>=.99))
        slow=np.abs(eigen['values'])>=.99
        if np.any(slow):
            overlaps.append(dict(mode='REAL_SLOW_SUBSPACE',overlap=overlap(eigen['vectors'][:,slow],full['response']/scale),near_unit=True))
    return dict(completed=True,item=item,levels=results,complete_curvature=complete,alpha_derivative=grows,
        solvers=solverrows,restricted_validation=validationrows,overlaps=overlaps)

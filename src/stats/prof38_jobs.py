"""One stationary endpoint or directly optimized profile point per work unit."""
import copy
import hashlib
from pathlib import Path
import numpy as np
from src.ssm.prof38_model import likelihood,sweep,assess,nuisance_mask,NAMES
from src.ssm.geom38_map import Layout,valid
from src.ssm.end38_continuation import continue_endpoint
from src.stats.prof38_support import unit,name,endpoint,center,predecessor
from src.utils.geom38_cache import Memo,state_path


class Context:
    def __init__(self,root,digest,item,template,guard=None,progress=None):
        self.root,self.digest,self.item=root,digest,item
        self.template=copy.deepcopy(template);self.guard,self.progress=guard,progress
        bundle=unit(root,digest,'DATA');self.data,self.anchor=bundle['data'],bundle['anchor']
        self.initial=unit(root,digest,'FIXED_INITIAL');self.layout=Layout(template,item['target'],item['source'])
        self.mask=nuisance_mask(self.layout,item['level']);self.base=self.layout.pack(template)
        target,source=item['target'],item['source']
        self.fixed=self.anchor['A'][:,target,source]+item['alpha']*(self.data['A'][:,target,source]-self.anchor['A'][:,target,source])
        context=hashlib.sha256(self.base.tobytes()+self.fixed.tobytes()+self.initial['mean'].tobytes()+self.initial['covariance'].tobytes()).hexdigest()
        self.memo=Memo(Path(root)/'_work'/name(item),digest,context,guard)
        self.last_map=None

    def at(self,x):
        full=self.base.copy();full[self.mask]=x
        param=self.layout.unpack(full,self.template);param['A'][:,self.item['target'],self.item['source']]=self.fixed
        return param

    def evaluate(self,x):
        def calculate():
            param=self.at(x);okay,meta=valid(param,self.layout,self.fixed)
            if not okay:return False,dict(meta,reason='INVALID_PARAMETER_CONSTRAINT')
            try:ll=likelihood(self.data,param,self.initial,self.guard)
            except (np.linalg.LinAlgError,FloatingPointError):return False,dict(meta,reason='NO_JITTER_NOT_NUMERICALLY_AVAILABLE')
            if not np.isfinite(ll):return False,dict(meta,reason='NO_JITTER_NOT_NUMERICALLY_AVAILABLE')
            return True,dict(meta,observed_loglik=ll)
        return self.memo.get('LL',[x],calculate)

    def ordinary(self,x):
        def calculate():
            if self.progress:self.progress(name(self.item)+' ordinary aligned EM')
            result,meta=sweep(self.data,self.at(x),self.initial,self.layout,self.item['level'],self.guard)
            return self.layout.pack(result)[self.mask],meta
        y,self.last_map=self.memo.get('MAP',[x],calculate)
        return y,self.last_map

    def assess(self,x,y,a,b):
        return assess(self.at(x),self.at(y),self.layout,a,b,self.fixed,self.last_map['undamped_ordinary'])


def starting_state(root,digest,item):
    if item['kind']=='ENDPOINT':
        if item['start_label']!='S0_IND':raise ValueError('Primary S2 endpoints must be imported, never refitted')
        seed=unit(root,digest,'SEED_S0_a'+str(int(item['alpha'])))
        if seed is None:raise ValueError('Missing exact final 38P S0 seed')
        return seed['param'],'EXACT_FINAL_38P_S0'
    reference=endpoint(1.) if item['kind']=='CENTER' or item['level']==0 else predecessor(item)
    saved=unit(root,digest,name(reference))
    if saved is None or not saved['summary']['stationary']:raise ValueError('Required stationary branch predecessor missing: '+name(reference))
    return saved['param'],name(reference)


def assessment(context,x,y,oldll,newll):
    record=context.assess(x,y,oldll,newll)
    record.update({k:context.last_map[k] for k in ('spectral_radius','Q_min')})
    record['passed']=bool(record['passed'] and record['spectral_radius']<.995 and record['Q_min']>0)
    return record


def candidate_evaluation(context,x):
    okay,record=context.evaluate(x)
    return okay,dict(record,model_evaluated=record.get('observed_loglik') is not None or record.get('reason')=='NO_JITTER_NOT_NUMERICALLY_AVAILABLE')


def fit(root,digest,cfg,item,guard=None,progress=None):
    template,source=starting_state(root,digest,item)
    context=Context(root,digest,item,template,guard,progress);x=context.base[context.mask]
    okay,meta=context.evaluate(x)
    if not okay:raise FloatingPointError('Aligned initial state invalid: '+meta['reason'])
    basic=dict(item,profile_name=NAMES[item['level']],warm_start=source,initial_loglik=meta['observed_loglik'])
    if item['level']==0:
        return dict(completed=True,item=item,param=context.at(x),state=None,
            summary=dict(basic,stationary=True,status='FIXED_NUISANCE_EVALUATED',
                stationarity_definition='NO_FREE_NUISANCE_COORDINATES',observed_loglik=meta['observed_loglik'],
                charged_evaluations=0,ordinary_map_evaluations=0,proposals=0,verification_streak=0,final_residual=0.,
                **{k:meta[k] for k in ('tested_edge_constraint_error','spectral_radius','Q_min')}))
    if item['kind']=='CENTER':
        y,step=context.ordinary(x);diagnostic=assessment(context,x,y,meta['observed_loglik'],step['observed_loglik'])
        if diagnostic['passed']:
            # The map tests the imported center; do not replace it with its image.
            return dict(completed=True,item=item,param=context.at(x),state=None,
                summary=dict(basic,stationary=True,status='RESTRICTED_CENTER_DIAGNOSTIC_PASSED',
                    observed_loglik=meta['observed_loglik'],charged_evaluations=1,ordinary_map_evaluations=1,
                    proposals=0,verification_streak=0,center_diagnostic=diagnostic,
                    final_residual=diagnostic['fixed_point_residual'],**{k:meta[k] for k in ('tested_edge_constraint_error','spectral_radius','Q_min')}))
        budget=cfg['center_budget']
    else:
        budget=cfg['profile_budgets'][str(item['level'])] if item['kind']=='PROFILE' else cfg['acceleration_budget']
    state=continue_endpoint(x,meta['observed_loglik'],context.ordinary,lambda a:candidate_evaluation(context,a),
        lambda a,b,c,d:assessment(context,a,b,c,d),state_path(root,name(item)),digest,
        dict(item=item,budget=budget,source=source,initial_reference='REF_IND',jitter='NO_JITTER'),budget,True,guard,(lambda message:progress(message.replace("38S ","38R ",1))) if progress else None)
    if state.status=='NUMERICAL_FAILURE':raise FloatingPointError(state.history_[-1].get('numerical_failure','Aligned map failed'))
    param=context.at(state.x);okay,final=context.evaluate(state.x)
    if not okay or abs(final['observed_loglik']-state.ll)>=1e-8:raise ValueError('Committed aligned fit likelihood mismatch')
    if state.used!=state.map_evaluations+state.anderson_evaluations or state.used>budget:raise ValueError('Charged evaluation accounting failed')
    last=state.history_[-1]
    summary=dict(basic,stationary=state.stationary,status=state.status,
        observed_loglik=state.ll,gain=state.ll-state.initial_ll,
        charged_evaluations=state.used,ordinary_map_evaluations=state.map_evaluations,proposals=state.proposals,
        Anderson_charged_evaluations=state.anderson_evaluations,
        accepted=state.accepted,rejected=state.rejected,memory=state.memory,verification_streak=state.verification_streak,
        final_residual=last['fixed_point_residual'],A_change=last['A_change'],B_change=last['B_change'],Q_change=last['Q_change'],
        relative_loglik_change=last['relative_loglik_change'],tested_edge_constraint_error=final['tested_edge_constraint_error'],
        spectral_radius=final['spectral_radius'],Q_min=final['Q_min'],wall_seconds=state.fit_wall_seconds_,CPU_seconds=state.fit_CPU_seconds_)
    return dict(completed=True,item=item,param=param,state=state,summary=summary)

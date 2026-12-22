"""Restricted high-basin profiles with a fixed H1 complement."""
import copy
import numpy as np
from src.stats.prof38_jobs import Context,assessment,candidate_evaluation
from src.ssm.end38_continuation import continue_endpoint
from src.utils.geom38_cache import state_path
from src.stats.bas38_checkpoints import export_stationary,evidence
from src.stats.hb39_support import unit,name
from src.utils.hb39_environment import configure
configure()


def context(root,digest,item,guard=None,progress=None):
    center=unit(root,digest,'H1');seed=unit(root,digest,item['seed_key'])
    if seed is None or not seed['summary']['stationary']:raise ValueError('Warm start is not stationary')
    if item['seed_key']!='H1':
        r=seed['summary']
        if r['level']!=item['level'] or r['branch']!=item['branch']:raise ValueError('Cross-level/branch warm start refused')
    ctx=Context(root,digest,item,copy.deepcopy(center['param']),guard,progress)
    # Transfer only free coordinates; frozen parameters always remain exactly H1.
    x=ctx.layout.pack(seed['param'])[ctx.mask]
    return ctx,x


def fit(root,digest,cfg,item,guard=None,progress=None):
    if item['level'] not in (0,1,2):raise ValueError('N3 must be imported, never fitted')
    ctx,x=context(root,digest,item,guard,progress);okay,initial=ctx.evaluate(x)
    basic=dict(item,initial_loglik=initial.get('observed_loglik'))
    if not okay:
        return dict(completed=True,param=None,state=None,summary=dict(basic,stationary=False,valid=False,
            status='INVALID_INITIAL_CONSTRAINT',observed_loglik=None,charged_evaluations=0,verification_streak=0))
    if item['level']==0:
        return dict(completed=True,param=ctx.at(x),state=None,summary=dict(basic,stationary=True,valid=True,
            status='FIXED_NUISANCE_EVALUATED',observed_loglik=initial['observed_loglik'],charged_evaluations=0,
            verification_streak=0,stationarity_definition='NO_FREE_COORDINATES',**{k:initial[k] for k in ('spectral_radius','Q_min','tested_edge_constraint_error')}))
    budget=cfg['profile_budgets'][str(item['level'])]
    state=continue_endpoint(x,initial['observed_loglik'],ctx.ordinary,lambda a:candidate_evaluation(ctx,a),
        lambda a,b,c,d:assessment(ctx,a,b,c,d),state_path(root,name(item['level'],item['alpha'])),digest,
        dict(item=item,budget=budget,initial_reference='REF_IND',jitter='NO_JITTER',frozen_complement='H1'),budget,True,guard,
        (lambda message:progress(message.replace('38S ','39B ',1))) if progress else None)
    okay,final=ctx.evaluate(state.x)
    if not okay or abs(final['observed_loglik']-state.ll)>=1e-8:raise ValueError('Committed profile state replay failed')
    if state.used>budget or state.used!=state.map_evaluations+state.anderson_evaluations:raise ValueError('Charged evaluation accounting failed')
    param=ctx.at(state.x)
    np.testing.assert_array_equal(ctx.layout.pack(param)[~ctx.mask],ctx.base[~ctx.mask])
    last=state.history_[-1]
    summary=dict(basic,stationary=state.stationary,valid=state.stationary,status=state.status,observed_loglik=state.ll,
        charged_evaluations=state.used,ordinary_evaluations=state.map_evaluations,Anderson_charged_evaluations=state.anderson_evaluations,
        verification_streak=state.verification_streak,wall_seconds=state.fit_wall_seconds_,CPU_seconds=state.fit_CPU_seconds_,
        **{k:last.get(k) for k in ('fixed_point_residual','A_change','B_change','Q_change','relative_loglik_change','numerical_failure')},
        **{k:final[k] for k in ('spectral_radius','Q_min','tested_edge_constraint_error')})
    value=dict(completed=True,item=item,param=param,state=state,summary=summary)
    if state.stationary:
        evidence(state)
        value['stationary_checkpoint']=export_stationary(root,digest,'N'+str(item['level'])+'_'+item['branch'],item['alpha'],value,ctx.initial)
    return value

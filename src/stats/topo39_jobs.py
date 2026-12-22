"""39A predictor initialization plus the unchanged 38S constrained corrector."""
from src.stats.prof38_jobs import Context,assessment,candidate_evaluation
from src.ssm.end38_continuation import continue_endpoint
from src.ssm.topo39_predictor import predict
from src.utils.geom38_cache import state_path
from src.stats.topo39_support import unit,name
from src.stats.topo39_checkpoints import export_stationary
from src.utils.topo39_environment import configure
configure()


def fit(root,digest,cfg,item,guard=None,progress=None):
    seed=unit(root,digest,item['seed_key']);older=unit(root,digest,item['older_key']) if item['older_key'] else None
    if seed is None or (item['older_key'] and older is None):raise ValueError('Missing predictor lineage')
    if seed['summary']['branch']!=item['branch']:raise ValueError('Cross-branch warm start refused')
    if not (0<=item['alpha']<=1) and not item['branch'].startswith('LOCAL_TRUTH_'):raise ValueError('Nonlocal alpha outside [0,1]')
    bundle=unit(root,digest,'DATA');target,source=item['target'],item['source']
    edge=bundle['anchor']['A'][:,target,source];direction=bundle['data']['A'][:,target,source]-edge
    template,prediction=predict(seed,older,item['alpha'],edge,direction,target,source)
    basic=dict(item,from_alpha=seed['summary']['alpha'],step_size=abs(item['alpha']-seed['summary']['alpha']),prediction=prediction)
    if not prediction['initial_constraints_valid']:
        return dict(completed=True,item=item,param=None,state=None,summary=dict(basic,stationary=False,status='INVALID_INITIAL_CONSTRAINT',
            observed_loglik=None,charged_evaluations=0,verification_streak=0))
    ctx=Context(root,digest,item,template,guard,progress);x=ctx.base[ctx.mask];okay,initial=ctx.evaluate(x)
    if not okay:raise FloatingPointError('Aligned initial likelihood unavailable')
    callback=(lambda message:progress(message.replace('38S ','39A ',1))) if progress else None
    state=continue_endpoint(x,initial['observed_loglik'],ctx.ordinary,lambda a:candidate_evaluation(ctx,a),
        lambda a,b,c,d:assessment(ctx,a,b,c,d),state_path(root,name(item)),digest,
        dict(item=item,seed_key=item['seed_key'],older_key=item['older_key'],initial_reference='REF_IND',jitter='NO_JITTER'),item['budget'],True,guard,callback)
    okay,final=ctx.evaluate(state.x)
    if not okay or abs(final['observed_loglik']-state.ll)>=1e-8:raise ValueError('Committed corrector state replay failed')
    if state.used>item['budget'] or state.used!=state.map_evaluations+state.anderson_evaluations:raise ValueError('Budget accounting mismatch')
    last=state.history_[-1]
    summary=dict(basic,stationary=state.stationary,status=state.status,observed_loglik=state.ll,initial_loglik=state.initial_ll,
        charged_evaluations=state.used,ordinary_evaluations=state.map_evaluations,Anderson_proposals=state.proposals,
        Anderson_charged_evaluations=state.anderson_evaluations,Anderson_accepted=state.accepted,Anderson_rejected=state.rejected,
        verification_streak=state.verification_streak,memory=state.memory,wall_seconds=state.fit_wall_seconds_,CPU_seconds=state.fit_CPU_seconds_,
        **{k:last.get(k) for k in ('fixed_point_residual','A_change','B_change','Q_change','relative_loglik_change','numerical_failure')},
        **{k:final[k] for k in ('spectral_radius','Q_min','tested_edge_constraint_error')})
    value=dict(completed=True,item=item,state=state,param=ctx.at(state.x),summary=summary,
        provenance=dict(work_unit=name(item),seed_key=item['seed_key'],older_key=item['older_key'],configuration_digest=digest))
    value['stationary_checkpoint']=export_stationary(root,digest,item['branch'],item['alpha'],value,ctx.initial)
    return value

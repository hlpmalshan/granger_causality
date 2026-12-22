"""One 38T constrained full-map continuation, with atomic trajectory resume."""
from src.stats.prof38_jobs import Context,assessment,candidate_evaluation
from src.ssm.end38_continuation import continue_endpoint
from src.utils.geom38_cache import state_path
from src.stats.bas38_support import unit,name
from src.stats.bas38_checkpoints import export_stationary
from src.utils.bas38_environment import configure
configure()


class NumericalFailure(FloatingPointError):
    category='NUMERICAL_FAILURE'


def fit(root,digest,cfg,item,guard=None,progress=None):
    seed=unit(root,digest,item['seed_key'])
    if seed is None:raise ValueError('Missing seed '+item['seed_key'])
    if item['kind']!='DIRECT':
        if not seed['summary']['stationary']:raise ValueError('Continuation requires a stationary predecessor')
        if seed['summary']['branch']!=item['branch'] or seed['summary']['alpha']!=item['from_alpha']:
            raise ValueError('Cross-branch or non-adjacent warm start refused')
    context=Context(root,digest,item,seed['param'],guard,progress);x=context.base[context.mask]
    okay,initial=context.evaluate(x)
    if not okay:raise NumericalFailure('Initial aligned continuation state invalid: '+initial.get('reason','UNKNOWN'))
    callback=(lambda message:progress(message.replace('38S ','38T ',1))) if progress else None
    state=continue_endpoint(x,initial['observed_loglik'],context.ordinary,lambda a:candidate_evaluation(context,a),
        lambda a,b,c,d:assessment(context,a,b,c,d),state_path(root,name(item)),digest,
        dict(item=item,seed_key=item['seed_key'],initial_reference='REF_IND',jitter='NO_JITTER'),item['budget'],True,guard,callback)
    if state.status=='NUMERICAL_FAILURE':raise NumericalFailure(state.history_[-1]['numerical_failure'])
    okay,final=context.evaluate(state.x)
    if not okay or abs(final['observed_loglik']-state.ll)>=1e-8:raise NumericalFailure('Committed state failed likelihood replay')
    if state.used>item['budget'] or state.used!=state.map_evaluations+state.anderson_evaluations:
        raise ValueError('Evaluation accounting mismatch')
    last=state.history_[-1]
    summary=dict(item,stationary=state.stationary,status=state.status,observed_loglik=state.ll,
        initial_loglik=state.initial_ll,charged_evaluations=state.used,ordinary_evaluations=state.map_evaluations,
        Anderson_proposals=state.proposals,Anderson_charged_evaluations=state.anderson_evaluations,
        Anderson_accepted=state.accepted,Anderson_rejected=state.rejected,verification_streak=state.verification_streak,
        memory=state.memory,wall_seconds=state.fit_wall_seconds_,CPU_seconds=state.fit_CPU_seconds_,
        **{k:last[k] for k in ('fixed_point_residual','A_change','B_change','Q_change','relative_loglik_change')},
        **{k:final[k] for k in ('spectral_radius','Q_min','tested_edge_constraint_error')})
    value=dict(completed=True,item=item,param=context.at(state.x),state=state,summary=summary,
        provenance=dict(seed_key=item['seed_key'],work_unit=name(item),configuration_digest=digest))
    value['stationary_checkpoint']=export_stationary(root,digest,'DIRECT' if item['kind']=='DIRECT' else item['branch'],item['alpha'],value,context.initial)
    return value

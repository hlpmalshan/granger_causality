"""Endpoint-only continuation jobs and verified stationary parameter exports."""
import json
import os
import uuid
from pathlib import Path
import numpy as np
from src.stats.prof38_jobs import Context
from src.stats.end38_support import unit,key,endpoint,file_hash,atomic_json
from src.ssm.end38_continuation import continue_endpoint,CheckpointValidationFailure
from src.ssm.plik38_likelihood import B
from src.utils.geom38_cache import state_path
from src.utils.gp_nonvar_io import _commit


def summary(seed,state):
    last=state.history_[-1] if state.history_ else {};source=seed['provenance']
    row=dict(alpha=seed['item']['alpha'],start_label='S2_TRUTH',source_experiment=source['source_experiment'],
        source_iteration_or_counter=source['source_iteration_or_counter'],initial_loglik=state.initial_ll,final_loglik=state.ll,
        likelihood_gain=state.ll-state.initial_ll,stationary=state.stationary,status=state.status,finished=state.finished,
        charged_evaluations=state.used,ordinary_evaluations=state.map_evaluations,Anderson_proposals=state.proposals,
        Anderson_charged_evaluations=state.anderson_evaluations,
        Anderson_accepted=state.accepted,Anderson_rejected=state.rejected,verification_streak=state.verification_streak,
        memory=state.memory,mode=state.mode,wall_seconds=state.fit_wall_seconds_,CPU_seconds=state.fit_CPU_seconds_)
    for k in ('fixed_point_residual','A_change','B_change','Q_change','relative_loglik_change','spectral_radius','Q_min','tested_edge_constraint_error'):
        row[k]=last.get(k)
    for k in ('local_likelihood_contraction_rate','local_residual_contraction_rate','projected_ordinary_sweeps','EXTREME_LOCAL_SLOWDOWN'):
        row[k]=last.get(k)
    return row


def export_stationary(root,digest,alpha,param,initial,state,provenance):
    if not state.stationary:return None
    tail=state.history_[-5:]
    if len(tail)!=5 or state.verification_streak!=5 or not all(r.get('is_verification_sweep') and r.get('passed') and not r.get('accelerated_proposal') for r in tail):
        raise CheckpointValidationFailure('Stationary export lacks five dedicated ordinary verification sweeps')
    path=Path(root)/'checkpoints'/f'alpha{int(alpha)}_stationary.npz';path.parent.mkdir(parents=True,exist_ok=True)
    fields=('fixed_point_residual','A_change','B_change','Q_change','relative_loglik_change','tested_edge_constraint_error','spectral_radius','Q_min')
    values=dict(A=param['A'],Theta=param['Theta'],B=B(param),Q=param['Q'],alpha=np.array(alpha),
        initial_mean=initial['mean'],initial_covariance=initial['covariance'],aligned_loglik=np.array(state.ll),
        configuration_digest=np.array(digest),initial_state_reference=np.array('REF_IND'),likelihood_jitter=np.array('NO_JITTER'),
        verification_columns=np.array(fields),verification_values=np.array([[r[k] for k in fields] for r in tail]),
        provenance_json=np.array(json.dumps(provenance,default=str)),charged_evaluations=np.array(state.used))
    if path.exists():
        with np.load(path,allow_pickle=False) as saved:
            if set(saved.files)!=set(values) or any(not np.array_equal(saved[k],v) for k,v in values.items()):
                raise CheckpointValidationFailure('Existing stationary export differs from validated endpoint')
    else:
        temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
        try:
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,**values);stream.flush();os.fsync(stream.fileno())
            _commit(temporary,path)
        finally:temporary.unlink(missing_ok=True)
    atomic_json(dict(configuration_digest=digest,SHA256=file_hash(path),stationary=True,verification_sweeps=5),path.with_suffix('.sha256.json'))
    return str(path)


def fit(root,digest,cfg,item,guard=None,progress=None):
    alpha=item['alpha']
    if alpha not in (0.,1.) or item!=endpoint(alpha):raise ValueError('38S permits only the two frozen S2 endpoints')
    seed=unit(root,digest,'SEED_'+key(alpha));ctx=Context(root,digest,item,seed['param'],guard,progress)
    x=ctx.base[ctx.mask];okay,initial=ctx.evaluate(x)
    if not okay or abs(initial['observed_loglik']-seed['observed_loglik'])>=1e-8:
        raise CheckpointValidationFailure('Imported aligned seed no longer replays')
    def assessment(a,b,oldll,newll):
        record=ctx.assess(a,b,oldll,newll)
        record.update({k:ctx.last_map[k] for k in ('spectral_radius','Q_min')})
        record['passed']=bool(record['passed'] and record['spectral_radius']<.995 and record['Q_min']>0)
        return record
    def candidate_evaluation(candidate):
        okay,record=ctx.evaluate(candidate)
        # A rejected constraint-only proposal never calls the likelihood. A
        # failed no-jitter factorization does, and must consume the charge.
        return okay,dict(record,model_evaluated=record.get('observed_loglik') is not None or record.get('reason')=='NO_JITTER_NOT_NUMERICALLY_AVAILABLE')
    budget=cfg['alpha0_budget'] if alpha==0 else cfg['alpha1_budget']
    state=continue_endpoint(x,initial['observed_loglik'],ctx.ordinary,candidate_evaluation,assessment,
        state_path(root,key(alpha)),digest,dict(item=item,budget=budget,anderson=True,source=seed['provenance']),
        budget,True,guard,progress,rate_seed=seed.get('rate_seed',[]))
    param=ctx.at(state.x);okay,final=ctx.evaluate(state.x)
    if not okay or abs(final['observed_loglik']-state.ll)>=1e-8:raise CheckpointValidationFailure('Final continuation state replay failed')
    row=summary(seed,state);row.update({k:final[k] for k in ('spectral_radius','Q_min','tested_edge_constraint_error')})
    exported=export_stationary(root,digest,alpha,param,ctx.initial,state,seed['provenance'])
    return dict(completed=True,item=item,state=state,param=param,summary=row,stationary_checkpoint=exported)

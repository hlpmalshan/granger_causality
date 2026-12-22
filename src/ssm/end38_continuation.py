"""38S bounded ordinary/Anderson continuation with dedicated verification."""
import copy
import time
from types import SimpleNamespace
import numpy as np
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model
from src.stats.end38_rates import rolling_rates,retained_history


class CheckpointValidationFailure(ValueError):
    category='CHECKPOINT_VALIDATION_FAILURE'


def anderson_candidate(xs,rs,y,r):
    DX=np.column_stack([b-a for a,b in zip(xs,xs[1:])])
    DR=np.column_stack([b-a for a,b in zip(rs,rs[1:])])
    gamma,_,rank,singular=np.linalg.lstsq(DR,r,rcond=1e-12)
    if rank<DR.shape[1] or not np.all(np.isfinite(gamma)):
        raise np.linalg.LinAlgError('Anderson least-squares rank/conditioning failed at relative cutoff 1e-12')
    return y-(DX+DR)@gamma


def continue_endpoint(initial,initial_ll,ordinary,evaluate,assess,path,digest,identity,budget,anderson,guard=None,progress=None,rate_seed=None):
    try:state=load_model(path,digest)
    except (ValueError,OSError) as error:raise CheckpointValidationFailure(str(error)) from error
    if state is None:
        state=SimpleNamespace(identity=identity,x=initial.copy(),ll=float(initial_ll),initial_ll=float(initial_ll),
            history_=[],fit_wall_seconds_=0.,fit_CPU_seconds_=0.,used=0,map_evaluations=0,proposals=0,
            accepted=0,rejected=0,anderson_evaluations=0,memory=3,memory_retry=False,mode='CONTINUATION',verification_streak=0,verified=[],
            xs=[],rs=[],rate_history=copy.deepcopy(rate_seed or []),finished=False,stationary=False,status='IN_PROGRESS')
    if state.identity!=identity:raise CheckpointValidationFailure('38S continuation identity changed')
    if state.used>budget or state.used!=state.map_evaluations+state.anderson_evaluations:
        raise CheckpointValidationFailure('38S continuation budget accounting invalid')
    if not anderson and state.proposals:raise CheckpointValidationFailure('Ordinary endpoint contains Anderson proposals')
    if state.finished:return state
    while state.used<budget:
        if guard:guard()
        started=time.perf_counter();cpu=time.process_time();trial=copy.deepcopy(state)
        x,oldll=state.x,state.ll;mode_before=state.mode
        trial.used+=1;trial.map_evaluations+=1
        try:
            y,meta=ordinary(x);ll=meta['observed_loglik'];residual=assess(x,y,oldll,ll)
        except (np.linalg.LinAlgError,FloatingPointError) as error:
            trial.finished=True;trial.status='NUMERICAL_FAILURE'
            trial.history_.append(dict(evaluation_budget_used=trial.used,ordinary_evaluation_counter=trial.used,mode_before=mode_before,
                numerical_failure=str(error),observed_loglik=trial.ll,verification_streak=trial.verification_streak))
            trial.fit_wall_seconds_+=time.perf_counter()-started;trial.fit_CPU_seconds_+=time.process_time()-cpu
            save_model(trial,path,digest);return trial
        r=y-x;trial.x,trial.ll=y,ll
        rates=rolling_rates(state.rate_history,residual)
        trial.rate_history=retained_history(state.rate_history,residual)
        row=dict(evaluation_budget_used=trial.used,ordinary_evaluation_counter=trial.used,anderson_evaluation_counter=None,
            anderson_model_evaluated=False,mode_before=mode_before,old_loglik=oldll,
            ordinary_loglik=ll,accelerated_proposal=False,accelerated_accepted=False,rejection_reason=None,
            verification_trigger=False,is_verification_sweep=mode_before=='ORDINARY_VERIFICATION',memory=trial.memory,
            ordinary_diagnostics_at='PRE_UPDATE_CURRENT_STATE',**residual,**rates)
        for field in ('spectral_radius','Q_min','tested_edge_constraint_error'):
            row['ordinary_'+field]=residual.get(field)
        if mode_before=='ORDINARY_VERIFICATION':
            if residual['passed']:
                trial.verification_streak+=1
                trial.verified.append(dict(residual,sweep=trial.verification_streak))
            else:
                trial.mode='CONTINUATION';trial.verification_streak=0;trial.verified=[];trial.xs=[];trial.rs=[]
        elif residual['passed']:
            # The qualifying continuation sweep triggers, but is not one of,
            # the five subsequent dedicated ordinary verification sweeps.
            trial.mode='ORDINARY_VERIFICATION';trial.verification_streak=0;trial.verified=[];trial.xs=[];trial.rs=[]
            row['verification_trigger']=True
        elif anderson:
            trial.xs.append(x.copy());trial.rs.append(r.copy())
            trial.xs=trial.xs[-trial.memory-1:];trial.rs=trial.rs[-trial.memory-1:]
            if len(trial.rs)>1 and trial.used<budget:
                trial.proposals+=1;row['accelerated_proposal']=True
                try:candidate=anderson_candidate(trial.xs,trial.rs,y,r)
                except np.linalg.LinAlgError as error:
                    trial.rejected+=1;row['rejection_reason']='NUMERICAL_ANDERSON_SOLVE: '+str(error)
                    if not trial.memory_retry:
                        trial.memory=5;trial.memory_retry=True;trial.xs=[];trial.rs=[]
                else:
                    okay,record=evaluate(candidate)
                    model_evaluated=record.get('model_evaluated',record.get('observed_loglik') is not None)
                    row['anderson_model_evaluated']=bool(model_evaluated)
                    if model_evaluated:
                        trial.used+=1;trial.anderson_evaluations+=1;row['anderson_evaluation_counter']=trial.used
                    row['candidate_valid']=okay;row['accelerated_loglik']=record.get('observed_loglik')
                    if okay and record['observed_loglik']>=ll-1e-8*max(1,abs(ll)):
                        trial.x,trial.ll=candidate,record['observed_loglik'];trial.accepted+=1
                        row['accelerated_accepted']=True
                        for field in ('tested_edge_constraint_error','spectral_radius','Q_min'):
                            if field in record:row[field]=record[field]
                    else:
                        trial.rejected+=1;row['rejection_reason']=record.get('reason','BELOW_ORDINARY_CANDIDATE')
        trial.stationary=trial.verification_streak==5
        trial.finished=trial.stationary or trial.used>=budget
        trial.status='REFERENCE_STATIONARY' if trial.stationary else ('BUDGET_EXHAUSTED_NOT_STATIONARY' if trial.finished else 'IN_PROGRESS')
        row.update(evaluation_budget_used=trial.used,observed_loglik=trial.ll,mode_after=trial.mode,
            verification_streak=trial.verification_streak,stationary=trial.stationary,map_evaluations=trial.map_evaluations,
            proposals=trial.proposals,anderson_evaluations=trial.anderson_evaluations,memory_after=trial.memory)
        trial.history_.append(row);trial.fit_wall_seconds_+=time.perf_counter()-started;trial.fit_CPU_seconds_+=time.process_time()-cpu
        save_model(trial,path,digest);state=trial
        if progress:progress(f'38S {state.used}/{budget}; {state.mode}; verification {state.verification_streak}/5; loglik {state.ll:.6f}')
        if state.finished:break
    return state

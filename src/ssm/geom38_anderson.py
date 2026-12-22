"""Budgeted full-vector Anderson-II; every proposal pays for its safeguard.

The ordinary candidate always comes from the same current point. The final
five verification sweeps are ordinary, consecutive and included in the budget.
"""
import copy
import time
from types import SimpleNamespace
import numpy as np
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model


def accelerate(initial,initial_ll,ordinary,evaluate,assess,path,digest,identity,budget=250,guard=None,progress=None):
    state=load_model(path,digest)
    if state is None:
        state=SimpleNamespace(identity=identity,x=initial.copy(),ll=float(initial_ll),initial_ll=float(initial_ll),
            history_=[],fit_wall_seconds_=0.,fit_CPU_seconds_=0.,used=0,map_evaluations=0,proposals=0,
            accepted=0,rejected=0,memory=3,memory_retry=False,verification_streak=0,verified=[],
            xs=[],rs=[],finished=False,stationary=False,status='IN_PROGRESS')
    if state.identity!=identity:raise ValueError('Anderson checkpoint identity mismatch')
    if state.finished:return state
    while state.used<budget:
        if guard:guard()
        started=time.perf_counter();cpu=time.process_time()
        # Only immutable accepted states are published. An interrupted operation
        # reuses content-addressed map/likelihood results on the next attempt.
        trial=copy.deepcopy(state);x=state.x;oldll=state.ll
        y,meta=ordinary(x);ll=meta['observed_loglik'];r=y-x
        trial.used+=1;trial.map_evaluations+=1
        residual=assess(x,y,oldll,ll)
        row=dict(evaluation_budget_used=trial.used,ordinary_loglik=ll,ordinary_residual=residual['fixed_point_residual'],
                 old_loglik=oldll,accelerated_proposal=False,accelerated_accepted=False,rejection_reason=None,
                 memory=trial.memory,**residual)
        if residual['passed']:
            trial.verification_streak+=1;trial.verified.append(dict(residual,sweep=trial.verification_streak))
        else:
            trial.verification_streak=0;trial.verified=[]
        trial.x,trial.ll=y,ll
        if not residual['passed']:
            trial.xs.append(x.copy());trial.rs.append(r.copy())
            trial.xs=trial.xs[-trial.memory-1:];trial.rs=trial.rs[-trial.memory-1:]
            if len(trial.rs)>1 and trial.used<budget:
                trial.used+=1;trial.proposals+=1;row['accelerated_proposal']=True
                try:
                    DX=np.column_stack([b-a for a,b in zip(trial.xs,trial.xs[1:])])
                    DR=np.column_stack([b-a for a,b in zip(trial.rs,trial.rs[1:])])
                    gamma=np.linalg.lstsq(DR,r,rcond=1e-12)[0]
                    candidate=y-(DX+DR)@gamma
                    valid,record=evaluate(candidate)
                    row['accelerated_loglik']=record.get('observed_loglik');row['candidate_valid']=valid
                    if valid and record['observed_loglik']>=ll-1e-8*max(1,abs(ll)):
                        trial.x,trial.ll=candidate,record['observed_loglik'];trial.accepted+=1
                        row['accelerated_accepted']=True
                    else:
                        trial.rejected+=1;row['rejection_reason']=record.get('reason','BELOW_ORDINARY_CANDIDATE')
                except np.linalg.LinAlgError as error:
                    trial.rejected+=1;row['rejection_reason']='NUMERICAL_ANDERSON_SOLVE: '+str(error)
                    if not trial.memory_retry:
                        trial.memory=5;trial.memory_retry=True;trial.xs=[];trial.rs=[]
        trial.stationary=trial.verification_streak>=5
        trial.finished=trial.stationary or trial.used>=budget
        trial.status='REFERENCE_STATIONARY' if trial.stationary else ('REFERENCE_STATIONARITY_FAILURE' if trial.finished else 'IN_PROGRESS')
        row.update(evaluation_budget_used=trial.used,observed_loglik=trial.ll,verification_streak=trial.verification_streak,
                   stationary=trial.stationary,map_evaluations=trial.map_evaluations,proposals=trial.proposals)
        trial.history_.append(row);trial.fit_wall_seconds_+=time.perf_counter()-started;trial.fit_CPU_seconds_+=time.process_time()-cpu
        save_model(trial,path,digest);state=trial
        if progress:progress(f'Anderson {state.used}/{budget}; verify {state.verification_streak}/5; loglik {state.ll:.6f}')
        if state.finished:break
    return state

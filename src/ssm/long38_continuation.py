"""Direct 38M optimizer reuse with a process-local checkpoint/diagnostic adapter."""
import copy
from contextlib import contextmanager
import numpy as np
from src.ssm import plik38_profile as original
from src.stats.ridge38_metrics import movement,row_from_history
from src.stats.long38_metrics import augment,contraction
from src.stats.long38_support import MAJOR
from src.stats.gp_moment_meg_support import filesystem_path
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model
from src.utils.qshrink38_io import unit


class TestBoundary(Exception):
    """Qualification-only safe stop after a requested number of accepted steps."""


@contextmanager
def checkpoint_adapter(callback):
    # One optimizer per isolated worker. Only Python's IO callback is replaced;
    # the original numerical function and all historical files are unchanged.
    previous=original.save_model
    original.save_model=callback
    try:yield
    finally:original.save_model=previous


def run(data,seed,item,cfg,path,digest,identity,guard=None,progress=None,test_steps=None):
    path=filesystem_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    state=load_model(path,digest)
    if state is None:
        if len(seed.history_)!=300:raise ValueError('ITER300_CHECKPOINT_VALIDATION_FAILURE')
        state=copy.deepcopy(seed)
        state.source_identity=copy.deepcopy(seed.identity);state.identity=identity
        state.origin300_param=copy.deepcopy(seed.param);state.origin300_ll=seed.observed_loglik
        state.finished=bool(seed.converged);state.status='CONVERGED_LOCAL_PROFILE' if seed.converged else None
        state.long_diagnostics=copy.deepcopy(seed.diagnostic_history)
        state.long_history=[augment(seed.diagnostic_history[-1],seed.diagnostic_history)]
        state.long_history[0]['stability_adjustment_used']=seed.history_[-1]['unconstrained_Mstep_spectral_radius']>=.995
        state.major_summaries=[];state.fit_wall_seconds_=0.;state.fit_CPU_seconds_=0.
        save_model(state,path,digest)
    if state.identity!=identity:raise ValueError('38O continuation identity changed')
    if len(state.history_)>1600:raise ValueError('38O absolute iteration cap exceeded')
    if state.finished:return dict(completed=True,state=state)
    start_iteration=len(state.history_);last=copy.deepcopy(state)
    target,source=item['target'],item['source'];fixed=seed.param['A'][:,target,source].copy()
    def capture(current,checkpoint,numerical_digest):
        nonlocal last
        iteration=len(current.history_);previous_iteration=len(last.history_)
        if iteration not in (previous_iteration,previous_iteration+1):
            raise ValueError('Nonsequential accepted optimizer state')
        if iteration==previous_iteration+1:
            h=current.history_[-1]
            block=movement(last.param,current.param,target,source)
            row=row_from_history(h,current.long_diagnostics,current.consecutive,block)
            current.long_diagnostics.append(row)
            row=augment(row,current.long_diagnostics)
            row['stability_adjustment_used']=h['unconstrained_Mstep_spectral_radius']>=.995
            current.long_history.append(row)
            if iteration in cfg['major_checkpoints']:
                baseline=current.major_summaries[-1]['observed_loglik'] if current.major_summaries else current.origin300_ll
                summary=dict(row,gain_since_previous_major_checkpoint=current.observed_loglik-baseline,
                             **contraction(current.long_diagnostics,cfg['contraction_window']))
                current.major_summaries.append(summary)
        last=copy.deepcopy(current)
        if iteration in cfg['major_checkpoints'] and (iteration<cfg['absolute_maximum_iteration'] or current.finished):
            saved=unit(path.parent/'analysis_checkpoints',digest,f'ITER_{iteration:04d}',lambda:copy.deepcopy(current))
            if any(not np.array_equal(saved.param[k],current.param[k]) for k in ('A','Theta','Q')):
                raise ValueError('Durable analysis checkpoint differs on deterministic resume')
        if iteration%cfg['checkpoint_interval']==0 or current.finished:
            save_model(current,checkpoint,numerical_digest)
        if test_steps is not None and iteration-start_iteration>=test_steps:
            save_model(current,checkpoint,numerical_digest)
            raise TestBoundary()
    try:
        with checkpoint_adapter(capture):
            original.optimize(data,state.param,target,source,fixed,3,
                dict(profile_max_iterations=cfg['absolute_maximum_iteration']),path,digest,identity,guard,progress)
    except TestBoundary:
        pass
    except BaseException:
        # The callback owns an immutable copy of the most recent accepted
        # iterate, so an interrupted E-step/line search cannot leak into it.
        save_model(last,path,digest)
        raise
    finally:
        save_model(last,path,digest)
    return dict(completed=last.finished,state=last)

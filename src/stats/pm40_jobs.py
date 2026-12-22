"""One atomic resumed 40A fit, followed by a separate evaluation artifact."""
from pathlib import Path
from src.stats.pm40_support import unit,name
from src.ssm.pm40_initialization import for_stage
from src.ssm.pm40_group import candidate
from src.ssm.pm40_moments import smooth,nuisance_update
from src.ssm.pm40_iteration import iterate
from src.stats.pm40_metrics import evaluate
from src.utils.pm40_environment import configure
configure()


def fit(root,digest,cfg,item,guard=None,progress=None):
    numeric=cfg['numerical'];key=name(item)
    starts=unit(root,digest,'STARTS')['starts']
    oracle=unit(root,digest,'ORACLE_NUISANCE') if item['stage']=='I' else None
    initial=for_stage(starts,item['stage'],item['start'],oracle)
    def solve(param,moments,target,arm,guard):return candidate(param,moments,target,arm,numeric,guard)
    def estimate():
        # No true recurrent coefficients, true states or support in this API.
        state=iterate(unit(root,digest,'OBSERVED'),initial,item,numeric,Path(root)/'checkpoints'/(key+'.pkl'),digest,
            solve,smooth,nuisance_update,guard,progress)
        return dict(completed=True,param=state.param,posterior=state.posterior,history=state.history_,updates=state.updates,
            nuisance_trace=state.nuisance_trace,summary=dict(converged=state.converged,sweeps=state.sweep,
                status='CONVERGED' if state.converged else 'SWEEP_LIMIT_NOT_CONVERGED',smoother_calls=state.smoother_calls,
                runtime_seconds=state.fit_wall_seconds_,CPU_seconds=state.fit_CPU_seconds_))
    value=unit(root,digest,key+'_ESTIMATE',estimate)
    if guard:guard()
    result=evaluate(value,unit(root,digest,'DATA')['data'],unit(root,digest,'EVALUATION_REFERENCE'),item)
    result['nuisance_trace']=value['nuisance_trace'];return result

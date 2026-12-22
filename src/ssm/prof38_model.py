"""38R exact fixed-initial/no-jitter ordinary EM with nested nuisance blocks."""
import numpy as np
from src.ssm.align38_model import evaluate
from src.ssm.geom38_map import Layout, conditional_propose, valid, stationarity

NAMES=('N0_FIXED','N1_TARGET_RECURRENT','N2_TARGET_FULL','N3_FULL_MODEL')
PARENT_LEVELS=(0,1,3,5)


def nuisance_mask(layout,level):
    return layout.subset(PARENT_LEVELS[level])


def likelihood(data,param,initial,guard=None):
    return evaluate(data,param,initial=initial,jitter=False,guard=guard)


def sweep(data,param,initial,layout,level=3,guard=None):
    """Frozen initial distribution; exact conditional regression for each level."""
    if level==0:raise ValueError('N0 has no nuisance map')
    post=evaluate(data,param,initial=initial,jitter=False,smooth=True,guard=guard)
    proposal=conditional_propose(post,param,layout,PARENT_LEVELS[level])
    fixed=param['A'][:,layout.target,layout.source].copy()
    oldll=post['observed_loglik'];mask=nuisance_mask(layout,level)
    for power in range(13):
        gamma=2.**-power
        trial={k:param[k]+gamma*(proposal[k]-param[k]) for k in param}
        trial['A'][:,layout.target,layout.source]=fixed
        if not np.array_equal(layout.pack(trial)[~mask],layout.pack(param)[~mask]):
            raise ValueError('Restricted map changed a frozen nuisance coordinate')
        okay,record=valid(trial,layout,fixed)
        if not okay:continue
        try:ll=likelihood(data,trial,initial,guard)
        except (np.linalg.LinAlgError,FloatingPointError):continue
        if ll>=oldll-1e-8*max(1,abs(oldll)):
            return trial,dict(record,observed_loglik=ll,previous_observed_loglik=oldll,gamma=gamma,
                Q_floor_active=bool(np.any(np.diag(proposal['Q'])<=1e-8)),undamped_ordinary=gamma==1.)
    raise FloatingPointError('No aligned ordinary EM step passed the existing safeguard')


def assess(before,after,layout,oldll,newll,fixed,undamped=True):
    record=stationarity(before,after,layout,oldll,newll)
    error=float(np.max(abs(after['A'][:,layout.target,layout.source]-fixed)))
    record.update(tested_edge_constraint_error=error,undamped_ordinary=undamped)
    record['passed']=bool(record['passed'] and error<1e-12 and undamped)
    return record

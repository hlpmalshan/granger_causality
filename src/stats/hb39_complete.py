"""Unchanged conditional complete-data profile, recomputed on the 39B grid."""
from src.stats.geom38_profile import complete_curvature
from src.ssm.plik38_profile import complete_profile
from src.stats.hb39_metrics import curvature,summarize
from src.stats.hb39_support import STEPS


def calculate(bundle,cfg):
    data,anchor=bundle['data'],bundle['anchor'];edge=anchor['A'][:,15,0];direction=data['A'][:,15,0]-edge
    def at(a):return complete_profile(data,15,0,edge+a*direction)['observed_loglik']
    center=at(1.);rows=[]
    for h in STEPS:
        minus,plus=at(1-h),at(1+h)
        rows.append(dict(level=-1,name='COMPLETE',h=h,curvature=curvature(minus,center,plus,h),valid=True,
            minus_loglik=minus,center_loglik=center,plus_loglik=plus,N_eff=995,observed_transition_count=999,
            definition='CONDITIONAL_COMPLETE_DATA_PROFILE_FIRST_P_STATES_FIXED'))
    summary=summarize(rows,-1,cfg);analytic=complete_curvature(data,15,0,anchor['A'],1.)
    if not summary['reliable'] or summary['median_curvature']<=0:raise ValueError('Complete-data curvature is not positive and stable')
    return dict(completed=True,rows=rows,summary=summary,analytic=analytic)

"""Same-grid finite differences of the historical exact complete-data profile."""
from src.stats.prof38_metrics import summarize_curvature
from src.stats.geom38_profile import complete_curvature
from src.ssm.plik38_profile import complete_profile


def calculate(data,anchor,cfg,historical):
    target,source=15,0
    analytic=complete_curvature(data,target,source,anchor['A'],1.)
    if abs(analytic['curvature']-historical['curvature'])>1e-8*max(1,abs(analytic['curvature'])):
        raise ValueError('Historical complete-data curvature reproduction failed')
    edge=anchor['A'][:,target,source];direction=data['A'][:,target,source]-edge
    def at(alpha):return complete_profile(data,target,source,edge+alpha*direction)['observed_loglik']
    center=at(1.);rows=[]
    for h in cfg['curvature_steps']:
        minus,plus=at(1-h),at(1+h)
        rows.append(dict(level=-1,name='COMPLETE_DATA',h=h,curvature=-(plus-2*center+minus)/h**2,valid=True,
            minus_loglik=minus,plus_loglik=plus,center_loglik=center,definition='LOCAL_PROFILE_CURVATURE',
            N_eff=analytic['N_eff'],conditions_on_first_p_states=5,stability_constraint_enforced=False))
    return dict(summarize_curvature(rows,-1,cfg),historical_analytic=historical['curvature'],
        reproduced_analytic=analytic['curvature'],N_eff=analytic['N_eff'],observed_transition_count=999)

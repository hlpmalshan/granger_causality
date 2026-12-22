"""Secant initialization only; the historical aligned corrector is unchanged."""
import copy
import numpy as np
from src.ssm.geom38_map import Layout,valid


def predict(last,older,alpha,edge_anchor,edge_direction,target=15,source=0):
    if not last['summary']['stationary']:raise ValueError('Predictor requires a stationary predecessor')
    template=last['param'];layout=Layout(template,target,source);fixed=edge_anchor+alpha*edge_direction
    fallback=copy.deepcopy(template);fallback['A'][:,target,source]=fixed
    info=dict(predictor='PREVIOUS_STATIONARY',predictor_fallback=False,secant_scale=None,fallback_reason=None)
    candidate=fallback
    if older is not None:
        if not older['summary']['stationary'] or older['summary']['branch']!=last['summary']['branch']:
            raise ValueError('Cross-family secant predictor refused')
        delta=last['summary']['alpha']-older['summary']['alpha']
        if delta==0:raise ValueError('Secant predictor needs distinct predecessor alphas')
        scale=(alpha-last['summary']['alpha'])/delta
        x=layout.pack(template);before=layout.pack(older['param'])
        candidate=layout.unpack(x+scale*(x-before),template);candidate['A'][:,target,source]=fixed
        okay,check=valid(candidate,layout,fixed)
        info.update(predictor='SECANT',secant_scale=float(scale))
        if not okay:
            candidate=fallback;info.update(predictor='PREVIOUS_STATIONARY',predictor_fallback=True,
                fallback_reason='INVALID_SECANT_PARAMETER_OR_STABILITY',secant_checks=check)
    okay,check=valid(candidate,layout,fixed);info.update(initial_constraints_valid=okay,initial_checks=check)
    return candidate,info

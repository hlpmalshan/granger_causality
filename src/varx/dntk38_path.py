"""Truth-free bounded adaptive path and historical cardinality matching."""
import time
import numpy as np
from src.varx.dntk38_solvers import solve,maximum,support,norms,OLS

FRACTIONS=tuple(2.**(-k) for k in range(9))


def refinement(points,K):
    ordered=sorted(points,key=lambda r:-r['fraction']); brackets=[]
    for a,b in zip(ordered,ordered[1:]):
        if min(a['support_size'],b['support_size'])<=K<=max(a['support_size'],b['support_size']):
            if a['support_size']==b['support_size']:
                continue
            score=(min(abs(a['support_size']-K),abs(b['support_size']-K)),
                abs(a['support_size']-K)+abs(b['support_size']-K),-a['fraction'],-b['fraction'])
            brackets.append((score,a,b))
    if not brackets:
        return None
    _,a,b=min(brackets,key=lambda r:r[0])
    return float(np.sqrt(a['fraction']*b['fraction']))


def path(G,h,groups,method,K,options,cache=None,guard=None):
    started=time.perf_counter(); upper=maximum(h,groups,method); points=[]
    def at(fraction):
        if guard:
            guard()
        previous=min(points,key=lambda r:(abs(np.log(fraction/r['fraction'])),-r['fraction'])) if points else None
        def calculate():
            recovered=cache.initial_for(fraction) if cache is not None and hasattr(cache,'initial_for') else None
            initial=recovered['theta'] if recovered is not None else None if previous is None else previous['theta']
            return solve(G,h,groups,method,fraction*upper,options,initial)
        value=calculate() if cache is None else cache(fraction,calculate)
        chosen,epsilon=support(value['theta'],groups)
        points.append(dict(fraction=float(fraction),regularization=float(fraction*upper),theta=value['theta'],
            active=chosen,support_size=int(chosen.sum()),support_epsilon=epsilon,coefficient_norm=float(np.linalg.norm(value['theta'])),
            row=value['row']))
    if method==OLS:
        value=solve(G,h,groups,OLS,0.,options); chosen,epsilon=support(value['theta'],groups)
        return dict(selected=dict(theta=value['theta'],row=value['row'],fraction=np.nan,regularization=0.,active=chosen,
            support_size=int(chosen.sum()),support_epsilon=epsilon),regularization_max=np.nan,points=[],
            path_entry_score=np.full(len(groups),np.nan),support_nonmonotonicity_count=0,runtime=time.perf_counter()-started)
    for f in FRACTIONS:
        at(f)
    for _ in range(options['additional_refinement_points']):
        f=refinement(points,K)
        if f is None or any(r['fraction']==f for r in points):
            break
        at(f)
    selected=min(points,key=lambda r:(abs(r['support_size']-K),-r['fraction'],r['coefficient_norm'],r['row']['solver_name']))
    scores=np.zeros(len(groups))
    for point in points:
        scores[point['active']]=np.maximum(scores[point['active']],point['fraction'])
    ordered=sorted(points,key=lambda r:-r['fraction'])
    removals=sum(int(np.sum(a['active']&~b['active'])) for a,b in zip(ordered,ordered[1:]))
    return dict(selected=selected,regularization_max=upper,points=points,path_entry_score=scores,
        support_nonmonotonicity_count=removals,runtime=time.perf_counter()-started)

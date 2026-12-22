"""Rolling ordinary-map diagnostics; these values never control optimization."""
import math
import numpy as np


def rolling_rates(history,current):
    """Use the latest 20 finite positive values separately for each residual."""
    record=dict(diagnostic_label='DESCRIPTIVE_LOCAL_PROJECTION_ONLY',rate_window=20)
    for source,destination in (('relative_loglik_change','local_likelihood_contraction_rate'),
                               ('fixed_point_residual','local_residual_contraction_rate')):
        values=[float(r[source]) for r in [*history,current] if r.get(source) is not None and np.isfinite(r[source]) and r[source]>0][-20:]
        rate=float(np.median(np.asarray(values[1:])/values[:-1])) if len(values)==20 else None
        if rate is not None and not np.isfinite(rate):rate=None
        record[destination]=rate;record[destination+'_valid_values']=len(values)
    rho=record['local_likelihood_contraction_rate'];r=current.get('relative_loglik_change')
    projected=None
    if rho is not None and 0<rho<1 and r is not None and np.isfinite(r) and r>0:
        projected=int(math.ceil(math.log(1e-8/r)/math.log(rho)))
    record['projected_ordinary_sweeps_raw_formula']=projected
    record['projected_ordinary_sweeps']=max(0,projected) if projected is not None else None
    record['EXTREME_LOCAL_SLOWDOWN']=bool(rho>=.9999) if rho is not None else None
    return record


def retained_history(history,current):
    # A union of the last 20 valid indices for either series retains exactly
    # the input needed by the next diagnostic, including sparse invalid rows.
    combined=[*history,current];keep=set()
    for field in ('relative_loglik_change','fixed_point_residual'):
        indices=[i for i,r in enumerate(combined) if r.get(field) is not None and np.isfinite(r[field]) and r[field]>0]
        keep.update(indices[-20:])
    return [{k:combined[i].get(k) for k in ('relative_loglik_change','fixed_point_residual')} for i in sorted(keep)]

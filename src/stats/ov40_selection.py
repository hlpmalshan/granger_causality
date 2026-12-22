"""Selection accepts only explicit observable score records."""
import numpy as np

FIELDS={'sweep','likelihood_mean','likelihood_se','whiteness_mean'}

def choose(rows,tie):
    if not rows or any(set(row)!=FIELDS or not all(np.isfinite(v) for v in row.values()) for row in rows):
        raise ValueError('Selector requires an observable-only score schema')
    best=max(rows,key=lambda r:(r['likelihood_mean'],-r['sweep']))
    eligible=[r for r in rows if r['likelihood_mean']>=best['likelihood_mean']-best['likelihood_se']]
    minimum=min(r['whiteness_mean'] for r in eligible)
    selected=min((r for r in eligible if r['whiteness_mean']<=minimum+tie),key=lambda r:r['sweep'])
    return selected,best

def extend(rows,best,limit):
    return best['sweep']==limit and len(rows)>1 and rows[-1]['likelihood_mean']>rows[-2]['likelihood_mean']

def select_lambda(results,penalties,tie):
    rows=[]
    for penalty in penalties:
        group=[r['selected'] for r in results if r['penalty']==penalty]
        if len(group)!=6 or any(set(r)!=FIELDS for r in group):
            raise ValueError('Lambda selection requires six observable development scores per candidate')
        scores=[r['likelihood_mean'] for r in group]
        rows.append(dict(sweep=penalty,likelihood_mean=float(np.mean(scores)),likelihood_se=float(np.std(scores,ddof=1)/np.sqrt(6)),
                         whiteness_mean=float(np.mean([r['whiteness_mean'] for r in group]))))
    selected,best=choose(rows,tie)
    return selected['sweep'],[dict(lambda_fraction=r['sweep'],mean_validation_likelihood=r['likelihood_mean'],
        validation_SE=r['likelihood_se'],mean_whiteness=r['whiteness_mean'],selected=r is selected,
        eligible=r['likelihood_mean']>=best['likelihood_mean']-best['likelihood_se']) for r in rows]

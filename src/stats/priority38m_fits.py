"""Priority fits use the original 38M optimizer and reusable original fit IDs."""
import copy
from pathlib import Path

from src.stats.plik38_support import edge_key, unit, metadata
from src.stats.plik38_profiles import context, fixed_edge, point_row
from src.ssm.plik38_profile import optimize
from src.ssm.hybrid_gp_refit import array_hash

STARTS = ('S0_IND', 'S2_TRUTH')


def fit_name(item, alpha, label):
    return f'FIT_{edge_key(item)}_T1000_PRIMARY_L3_a{round(alpha*1000):04d}_{label}'


def job(item, alpha, label, warm_name=None):
    return fit_name(item, alpha, label), dict(kind='PRIORITY_FIT', item=item, alpha=alpha,
        label=label, warm_name=warm_name, meta=metadata(item, scope='PRIORITY'))


def endpoint_jobs(panel):
    # Duplicate control instances share a physical fit while retaining both
    # pair labels in scientific tables.
    jobs = {}
    for item in panel:
        for alpha in (0., 1.):
            for label in STARTS:
                name, spec = job(item, alpha, label)
                jobs.setdefault(name, spec)
    return list(jobs.items())


def run_fit(root, digest, spec, cfg, guard=None, progress=None):
    item, alpha, label = spec['item'], spec['alpha'], spec['label']
    data, base = context(root, digest, item, 1000, 'PRIMARY')
    if not base['converged']:
        raise ValueError('Priority endpoints require the converged historical IND anchor')
    ind = base['param']
    source_identity = 'IND'
    if label == 'S0_IND':
        initial = ind
    elif label == 'S2_TRUTH':
        initial = dict(A=data['A'], Theta=data['Theta_true'], Q=data['Q'])
        source_identity = 'synthetic truth-near'
    else:
        warm = unit(root, digest, spec['warm_name'])
        if warm is None or not warm['row']['converged']:
            raise ValueError('Refinement warm start must be a saved converged endpoint')
        initial = warm['result']['param']
        source_identity = dict(priority_warm_start=spec['warm_name'])
    param = copy.deepcopy(initial)
    i, j = int(item['target']), int(item['source'])
    fixed = fixed_edge(data, ind, item, alpha)
    param['A'][:, i, j] = fixed
    # Identical to historical run_profile.at identity for S0/S2, allowing reuse
    # in BOTH directions between priority and full schedules.
    identity = dict(input_SHA256={k:array_hash(v) for k,v in param.items()},
                    fixed=fixed.tolist(), alpha=alpha, level=3, T=1000,
                    source=source_identity, iteration_cap=cfg['profile_max_iterations'])
    result = optimize(data, param, i, j, fixed, 3, cfg,
        Path(root)/'checkpoints'/fit_name(item,alpha,label)/'model.pkl',
        digest, identity, guard, progress)
    row = point_row(result, item, data, ind, 1000, 3, alpha, label, 'PRIMARY')
    return dict(completed=True, result=result, row=row)

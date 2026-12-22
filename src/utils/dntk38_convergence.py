"""Per-solve atomic convergence diagnostics; numerical evidence only."""
import hashlib
import json
from pathlib import Path
import numpy as np
from src.stats.gp_moment_meg_support import filesystem_path
from src.utils.qshrink38_io import atomic_json,atomic_csv


def record(root,digest,meta,target,method,fraction,row):
    if not row.get('coefficient_change_only_stops_rejected',0) and not row.get('previous_iterations',0):
        return
    token=hashlib.sha256((str(meta['network_seed'])+str(meta['replicate'])+str(meta['rho_u'])+
        str(meta['posterior_regime'])+str(target)+method+float(fraction).hex()).encode()).hexdigest()[:20]
    value=dict(meta,target=target,target_one_based=target+1,method=method,regularization_fraction=float(fraction),
        configuration_digest=digest,solver_diagnostics=row)
    atomic_json(value,filesystem_path(root)/'logs'/'extended_convergence'/(token+'.json'))


def save_csv(root):
    rows=[]
    for p in sorted((Path(root)/'logs'/'extended_convergence').glob('*.json')):
        value=json.loads(p.read_text()); details=value.pop('solver_diagnostics')
        trace=details.get('convergence_trace') or [[details.get('iterations'),details.get('coefficient_change'),details.get('KKT_residual')]]
        for iteration,delta,kkt in trace:
            rows.append(dict(value,iteration=iteration,coefficient_change=delta,KKT_residual=kkt,
                iteration_at_first_change_convergence=details.get('iteration_at_first_change_convergence'),
                KKT_at_first_change_convergence=details.get('KKT_at_first_change_convergence'),
                final_iteration=details.get('final_iteration',details.get('iterations')),final_KKT=details.get('final_KKT',details.get('KKT_residual')),
                extra_iterations_after_change_convergence=details.get('extra_iterations_after_change_convergence'),
                KKT_progress_trend=details.get('KKT_progress_trend','UNASSESSED'),KKT_stalled=details.get('KKT_stalled',False)))
    atomic_csv(rows,Path(root)/'extended_solver_convergence.csv')
    return rows

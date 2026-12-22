"""Stationary-only 39A exports, with the inherited five-sweep evidence gate."""
import json
import os
import uuid
from pathlib import Path
import numpy as np
from src.stats.prof38_imports import verification_evidence
from src.ssm.plik38_likelihood import B
from src.stats.topo39_support import atomic_json,file_hash
from src.utils.gp_nonvar_io import _commit
from src.utils.topo39_environment import configure
configure()

FIELDS=('fixed_point_residual','A_change','B_change','Q_change','relative_loglik_change',
        'tested_edge_constraint_error','spectral_radius','Q_min')


def evidence(state):
    values=np.array([[r.get(k,np.nan) for k in FIELDS] for r in state.history_[-5:]])
    verification_evidence(state,FIELDS,values)
    return values


def export_stationary(root,digest,branch,alpha,value,initial):
    if not value['summary']['stationary']:return None
    state=value['state'];values=evidence(state);param=value['param']
    label=f'{alpha:.5f}'
    if label.endswith('0'):label=label[:-1]
    path=Path(root)/'checkpoints'/branch.lower()/value['item'].get('phase','REFERENCE').lower()/('alpha_'+label.replace('.','p')+'.npz')
    path.parent.mkdir(parents=True,exist_ok=True)
    content=dict(A=param['A'],Theta=param['Theta'],B=B(param),Q=param['Q'],alpha=np.array(alpha),branch=np.array(branch),
        aligned_loglik=np.array(value['summary']['observed_loglik']),configuration_digest=np.array(digest),
        initial_mean=initial['mean'],initial_covariance=initial['covariance'],
        initial_state_reference=np.array('REF_IND'),likelihood_jitter=np.array('NO_JITTER'),
        verification_streak=np.array(5),verification_columns=np.array(FIELDS),verification_values=values,
        provenance_json=np.array(json.dumps(value.get('provenance',value['item']),sort_keys=True)),
        charged_evaluations=np.array(value['summary'].get('charged_evaluations',0)))
    if path.exists():
        with np.load(path,allow_pickle=False) as saved:
            if set(saved.files)!=set(content) or any(not np.array_equal(saved[k],v) for k,v in content.items()):
                raise ValueError('Stationary export differs from saved branch: '+str(path))
    else:
        pending=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
        try:
            with pending.open('wb') as stream:
                np.savez_compressed(stream,**content);stream.flush();os.fsync(stream.fileno())
            _commit(pending,path)
        finally:pending.unlink(missing_ok=True)
    atomic_json(dict(configuration_digest=digest,SHA256=file_hash(path),stationary=True,verification_sweeps=5),path.with_suffix('.sha256.json'))
    return str(path)

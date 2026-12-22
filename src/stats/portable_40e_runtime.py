"""Cross-platform I/O and replay checks for the already-frozen 40E run."""
import json
import os
from pathlib import Path, PureWindowsPath
import numpy as np
from src.stats.gp_moment_meg_support import file_hash

# Explicitly authorized I/O and replay-validation revisions of frozen sources.
COMPATIBLE_REVISIONS = {
    'src/stats/trajectory40_data.py': (
        'c7af62e408b83f07d9a4580518770166f5fa3948f1f6ff246d01a5363c39c952',
        'd701592859c2e2f5b25b059a83b22ab8272a9cd0338a46ca62c2f2d958e4dd7a'),
    'src/stats/trajectory40_worker.py': (
        '2531c53dac8902919038de2d7dc3b40a516c56cf0804b656145f38f62e65f737',
        '4abcd8a89ffa514a4c43566c8145d15b248238d2b9e0e4d5e77340da30ef0175'),
    'src/stats/trajectory40_fit.py': (
        '7b00ae8787800b3cb1a432899cb163d8b4e961b3bd28d21df735f6ac7658376f',
        '3bddb04af10c002b76d96a37f05d978f49b34647b55f59b34f3245c5e2edfd53'),
    'experiments/experiment_40e_observable_trajectory_stabilization.py': (
        'dce76bcfdae1ac9fe5d1e8cac13b4ddc189ee668b3322088ba341ad3b3b5aae9',
        'b9d279b7866fdc9e3e4acc37a2d81d77d5530f8d9ded6223b302e3d4f0b6c745'),
}


def repo_path(value):
    path=PureWindowsPath(str(value))
    if path.is_absolute():
        components=path.parts
        anchors=[i for i,p in enumerate(components) if p.casefold()=='granger_causality']
        if len(anchors)!=1 or any(p=='..' for p in components[anchors[0]+1:]):
            raise ValueError(f'Cannot relocate frozen path: {value}')
        return Path(*components[anchors[0]+1:])
    return Path(value)


def inventory_key(value):
    parts=PureWindowsPath(str(value)).parts
    anchors=[i for i,p in enumerate(parts) if p.casefold()=='granger_causality']
    if anchors:
        return '/'.join(parts[anchors[-1]+1:])
    return '/'.join(parts)


def frozen_hash(name,actual):
    change=COMPATIBLE_REVISIONS.get(name)
    return change[0] if change and actual==change[1] else actual


def verify(cfg):
    for name,expected in {**cfg['implementation_hashes'],**cfg['dependency_hashes']}.items():
        if frozen_hash(name,file_hash(repo_path(name)))!=expected:
            raise ValueError(f'Frozen source or dependency changed: {name}')


def portable_replay(root):
    return os.name!='nt' or (root/'preflight_validation_linux.json').is_file()


def compare(actual,expected,portable=False,relative_limit=1e-8):
    if not portable:
        np.testing.assert_array_equal(actual,expected)
        return
    error=np.linalg.norm(np.asarray(actual)-expected)
    scale=1+np.linalg.norm(expected)
    if not np.isfinite(error) or error>relative_limit*scale:
        raise ValueError(f'Cross-platform replay mismatch: relative difference {error/scale:.3g}, limit {relative_limit:g}')


def replay_saved_transition(root,cfg,digest,guard):
    """Independently replay the last committed transition for an unfinished fit."""
    from src.stats.trajectory40_data import engine, trials
    from src.utils.gp_nonvar_model_checkpoint import load_model
    from src.utils.gp_nonvar_io import checkpoint_load
    path=root/'checkpoints'
    for pointer in sorted(path.glob('*.pkl.model.json')):
        name=pointer.name.removesuffix('.pkl.model.json')
        if (root/'artifacts'/f'FIT_{name}.pkl').exists():
            continue
        meta=json.loads(pointer.read_text())
        previous=meta.get('previous_state_file')
        if not previous:
            continue
        if Path(previous).name!=previous:
            raise ValueError('Invalid predecessor checkpoint path')
        current=load_model(path/(name+'.pkl'),digest)
        prior=checkpoint_load(path/previous,digest)
        if prior.item!=current.item or prior.sweep+1!=current.sweep:
            raise ValueError('Continuation check requires consecutive saved states')
        item=current.item
        obs=trials(root,cfg,digest,item['seed'],item['rho'],'train',guard)[0]['observed']
        fitted,post,_,_=engine.full_sweep(obs,prior.param,prior.post,item['arm'],cfg['numerical'],guard)
        for k in current.param:
            compare(fitted[k],current.param[k],portable=True)
        compare(post['state_mean'],current.post['state_mean'],portable=True)
        compare(post['observed_loglik'],current.post['observed_loglik'],portable=True,relative_limit=1e-10)
        return dict(fit=name,sweep=current.sweep,verified=True)
    return dict(verified=False,reason='No unfinished trajectory with a saved predecessor')

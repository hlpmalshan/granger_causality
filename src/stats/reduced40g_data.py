"""Checkpoint lineage and eligibility for the resource-efficient 40G continuation."""
import json
from pathlib import Path
from src.stats import step40g_data as original
from src.stats.gp_moment_meg_support import file_hash
from src.utils.qshrink38_io import unit,atomic_json
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model

SOURCE=original.ROOT
ROOT=SOURCE/'reduced'
CACHE=ROOT/'_cache'
PROPOSED={'0.0625':[15,30,50],'0.125':[10,20,30,50],'0.25':[5,10,15,20,30,50],
          '0.5':[3,5,8,10,20],'1.0':[3,5,8,15],'LINESEARCH':[3,5,10,20,50]}


def parent():
    cfg=json.loads((SOURCE/'experiment_config.json').read_text())
    original.verify(cfg)
    if original.configuration()!=cfg:
        raise ValueError('40G original implementation or numerical configuration differs')
    return cfg,original.configuration_digest(cfg)


def config(cfg,old_digest,grid):
    own=list(Path('src/stats').glob('reduced40g_*.py'))+[Path('experiments/resume_40g_reduced.py')]
    if any(set(grid[p])-set(cfg['anchor_sweeps']) for p in original.TRAJECTORIES):
        raise ValueError('Reduced refits must come from the original grid')
    return dict(cfg,original_digest=old_digest,reduced_grid=grid,
                reduced_sources={p.as_posix():file_hash(p) for p in own},
                migration_basis='Exact original data identities, solver and numerical settings; only refit eligibility and readout scheduling change.',
                cross_trajectory_order=['cumulative_A_displacement','total_E_steps','sweep','trajectory_id'],
                uncertainty='Paired SE across three independent trials, with a conservative within-trial component using contiguous paired blocks of length 100.',
                saturation='DEFERRED',extra_SE_multipliers='DEFERRED')


def verify(cfg):
    old,digest=parent()
    if digest!=cfg['original_digest'] or config(old,digest,cfg['reduced_grid'])!=cfg:
        raise ValueError('Reduced 40G configuration or compatible source changed')


def old_unit(cfg,name):
    return unit(SOURCE,cfg['original_digest'],name)


def reusable(root,cfg,digest,name,calculate=None):
    """Read a verified original artifact of a compatible, named work unit."""
    saved=unit(root,digest,name)
    if saved is not None:
        return saved
    allowed=name.startswith(('STATE_','FIT_','NUISANCE_','SCORES_','CBASE_','CONF_'))
    if allowed:
        saved=old_unit(cfg,name)
        if saved is not None:
            return saved
    return unit(root,digest,name,calculate)


def migrate_model(root,cfg,digest,name,check):
    """Re-encode a verified logical checkpoint for the revised digest."""
    from_path=SOURCE/'checkpoints'/(name+'.pkl')
    to_path=root/'checkpoints'/(name+'.pkl')
    pointer=from_path.with_suffix('.pkl.model.json')
    if not pointer.exists() or to_path.with_suffix('.pkl.model.json').exists():
        return
    state=load_model(from_path,cfg['original_digest'])
    check(state)
    save_model(state,to_path,digest)
    atomic_json(dict(name=name,from_digest=cfg['original_digest'],to_digest=digest,
                     original_pointer=json.loads(pointer.read_text()),sweep=state.sweep),
                root/'migration'/f'{name}.json')


def datasets(root,cfg,digest,item,role,guard=None):
    if role=='test':
        return original.trials(root,cfg,digest,item,role,guard)
    if item['scope']=='CONF':
        name=f'TRIAL_{original.legacy.system_key(item["seed"],item["rho"])}_{role}'
        return reusable_trial(root,cfg,digest,name,item,role,guard)
    return original.trials(root,cfg,digest,item,role,guard)


def reusable_trial(root,cfg,digest,name,item,role,guard):
    saved=old_unit(cfg,name)
    if saved is not None:
        for rec in saved:
            m=rec['manifest']
            if (int(m['seed']),float(m['rho']),m['role'])!=(item['seed'],item['rho'],role):
                raise ValueError('Original trial identity mismatch')
        return saved
    return original.trials(root,cfg,digest,item,role,guard)

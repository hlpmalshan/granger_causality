"""40B frozen numerical settings and read-only 40A input lineage."""
import copy
import json
from pathlib import Path
from src.utils.cv40_environment import ROOT, P40, configure
configure()
from src.utils.qshrink38_io import unit, atomic_json, atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash

MILESTONES = (0, 25, 50, 75, 100, 150, 200, 300, 400, 500, 600)
SENSITIVITY = ((.10, .10), (.25, .05), (.25, .10), (.25, .20), (.50, .10))
INPUTS = ('DATA', 'OBSERVED', 'STARTS', 'ORACLE_NUISANCE', 'EVALUATION_REFERENCE', 'MODEL_IDENTITY')

def name(item):
    if 'eta' in item:
        return f"SENS_e{round(item['eta']*100):02d}_g{round(item['gamma']*100):02d}"
    return f"FIT_{item['stage']}_{item['arm']}_s{item['start']}"

def jobs():
    stage1 = [dict(stage='I', arm=a, start=s) for a in 'AC' for s in range(3)]
    sensitivity = [dict(stage='I', arm='C', start=0, eta=e, gamma=g) for e,g in SENSITIVITY if (e,g) != (.25,.10)]
    stage2 = [dict(stage='II', arm=a, start=s) for a in 'AC' for s in range(3)]
    return stage1 + sensitivity + stage2

def inventory():
    return {str(p.relative_to(P40)): [p.stat().st_size, p.stat().st_mtime_ns, file_hash(p)]
            for p in P40.rglob('*') if p.is_file()}

def snapshot(root):
    for folder in ('artifacts','checkpoints','plots','logs','resources','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True, exist_ok=True)
    path = root/'historical_file_inventory.json'
    if path.exists():
        verify_parents(root)
    else:
        atomic_json(inventory(), path)

def verify_parents(root):
    if json.loads((root/'historical_file_inventory.json').read_text()) != inventory():
        raise ValueError('40A historical output inventory changed')

def configuration(root):
    parent = json.loads((P40/'experiment_config.json').read_text())
    numeric = copy.deepcopy(parent['numerical'])
    numeric['maximum_sweeps'] = {'I':500, 'II':600}
    numeric['nuisance_period']['C'] = 1
    own = list(Path('src').rglob('cv40_*.py')) + list(Path('experiments').glob('experiment_40b_*.py'))
    inherited = {p:h for p,h in parent['implementation_hashes'].items() if p.startswith(('src/','experiments/'))}
    return dict(case=parent['case'], numerical=numeric, parent_numerical=parent['numerical'],
        parent_digest=configuration_digest(parent), milestones=list(MILESTONES), sensitivity=[list(x) for x in SENSITIVITY],
        latent_NMSE_tolerance=.05, material_support_jaccard=.20, material_relative_A_gain=.05, material_AP_gain=.02,
        likelihood_recovery_conflict_rule='Net likelihood gain with net worsening A error or GC AUPRC, corroborated by same-direction nonzero trajectory correlation',
        penalized_objective='Refreshed expected transition negative log likelihood plus historical standardized ridge and group penalty scaled by N/Q; excludes step-specific proximal term',
        workers=1, inner_threads=1, limits=parent['limits'], aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],
        implementation_hashes={**inherited, **{p.as_posix():file_hash(p) for p in own}},
        dependency_hashes={**parent['dependency_hashes'], str(ROOT/'_dependencies/threadpoolctl.py'):file_hash(ROOT/'_dependencies/threadpoolctl.py')})

def initialize(root,cfg):
    path = root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError('40B configuration changed. Prior checkpoints preserved.')
    atomic_json(cfg,path)
    return configuration_digest(cfg)

def import_states(root,cfg,digest):
    for key in INPUTS:
        value = unit(P40,cfg['parent_digest'],key)
        if value is None:
            raise ValueError(f'Missing 40A input {key}')
        unit(root,digest,key,lambda: value)

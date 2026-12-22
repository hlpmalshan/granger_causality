"""40E provenance, data roles and isolated numerical environment."""
import json
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

if sys.platform.startswith('linux'):
    # Inherited environment setup prepends a Windows-only psutil wheel.
    # Resolve the native module before that setup in the coordinator and worker.
    import psutil as _native_psutil

import src.utils.fwl40_environment as oldenv

ROOT=oldenv.native('results/experiment_40e_observable_trajectory_stabilization')
PARENT=oldenv.ROOT
parent_environment=oldenv.configure
CACHE=ROOT/'_cache'
DEV=(370109,370110,370111)
STARTS=(0,101,202)


def configure():
    parent_environment()
    cache_name='numba' if os.name=='nt' else 'numba_linux'
    os.environ['NUMBA_CACHE_DIR']=str(CACHE/cache_name)
    os.environ['MPLCONFIGDIR']=str(CACHE/'matplotlib')
    if 'numba.core.config' in sys.modules:
        sys.modules['numba.core.config'].CACHE_DIR=str(CACHE/cache_name)


configure()
with patch.object(oldenv,'configure',configure):
    from src.stats import fwl40_jobs as engine
configure()
from src.stats.fwl40_support import inventory, system_key, file_hash, configuration_digest
from src.stats.fwl40_data import generated, historical_parameters, trials as old_trials
from src.utils.qshrink38_io import unit, atomic_json
from src.stats.portable_40e_runtime import frozen_hash, inventory_key, verify


def configuration():
    parent=json.loads((PARENT/'experiment_config.json').read_text())
    digest=configuration_digest(parent)
    status=json.loads((PARENT/'terminal_status.json').read_text())
    if status['execution_status']!='COMPLETED' or status['configuration_digest']!=digest:
        raise ValueError('A completed matching 40D run is required')
    own=list(Path('src').rglob('trajectory40_*.py'))+list(Path('experiments').glob('experiment_40e_*.py'))
    hashes={**parent['implementation_hashes'],**{p.as_posix():frozen_hash(p.as_posix(),file_hash(p)) for p in own}}
    return dict(parent, experiment='40E', fwl_parent_digest=digest, trial_master_seed=400505,
                implementation_hashes=hashes, reference_grid=10, selector_horizon=100,
                dimensions=dict(Mx=20,My=40,T=1000,p=5,q=20),start_seeds=list(STARTS),
                weak_thresholds=[.001,.01,.05], activity_tolerance=1e-12,
                nuisance_limit=100, nuisance_tolerance=1e-5,
                selector_priority='Worst paired AP change, relative A error, rho=0 non-regression, oracle regret, rule order')


def verify_sources(cfg):
    verify(cfg)


def historical(name):
    return unit(PARENT,configuration_digest(json.loads((PARENT/'experiment_config.json').read_text())),name)


def snapshot(cfg):
    record=inventory()
    # Pin manifests and hashes for each archived input/checkpoint subsequently read.
    for p in (PARENT/'artifacts').glob('*.sha256.json'):
        if '_EVAL_' not in p.name and '_test.' not in p.name:
            record[str(p)]=file_hash(p)
    for p in (PARENT/'experiment_config.json',PARENT/'terminal_status.json'):
        record[str(p)]=file_hash(p)
    path=ROOT/'historical_file_inventory.json'
    canonical=lambda entries:{inventory_key(p):sha for p,sha in entries.items()}
    if path.exists() and canonical(json.loads(path.read_text()))!=canonical(record):
        raise ValueError('40E historical inventory changed')
    if not path.exists():
        atomic_json(record,path)


def network_inventory():
    """Scan local historical run names, configuration and dataset manifests."""
    pattern=re.compile(r'(?<!\d)370\d{3}(?!\d)')
    names=('experiment_config.json','dataset_manifest.csv','network_manifest.csv','network_seeds.csv',
           'prospective_network_manifest.csv','frozen_panels.json')
    evidence={}
    for root in (Path('results'),Path('G:/Learning Materials/results')):
        for run in sorted(root.glob('experiment_*')):
            if run.name.startswith('experiment_40e_'):
                continue
            paths=[p for folder in ('artifacts','checkpoints','logs') for p in (run/folder).glob('*')]
            used={int(s) for p in paths for s in pattern.findall(p.name)}
            for name in names:
                p=run/name
                if p.is_file():
                    used.update(map(int,pattern.findall(p.read_text(encoding='utf-8-sig',errors='replace'))))
            if used:
                evidence[run.name]=sorted(used)
    return evidence


def networks(cfg):
    audit=network_inventory()
    used={s for values in audit.values() for s in values}|set(DEV)
    systems={}; seed=370112
    template=historical_parameters(cfg,370102)
    for _ in range(3):
        while seed in used:
            seed+=1
        data,creation=generated(seed,template)
        systems[str(seed)]=dict(data=data,audit=creation)
        seed+=1
    return dict(systems=systems,seeds=[int(s) for s in systems],audit=audit)


def trials(root,cfg,digest,seed,rho,role,guard=None):
    if seed in DEV:
        if role=='test':
            raise ValueError('40E development uses training and validation only')
        value=historical(f'TRIAL_{system_key(seed,rho)}_{role}')
        if value is None:
            raise ValueError('Missing archived 40D trial')
        return value
    if role=='test':
        frozen=unit(root,digest,'CONFIRMATION_FREEZE')
        if not frozen or len(frozen['choices'])!=18 or not unit(root,digest,'SELECTOR_FREEZE'):
            raise ValueError('40E test access requires all confirmation checkpoint choices')
    # Use the same data generator. The legacy test authorization is delegated
    # to the stricter 40E check above through its read-only unit callback.
    from src.stats import fwl40_data
    def read(path,signature,name,calculate=None):
        if name=='CONFIRMATION_FREEZE' and role=='test':
            return dict(selections={str(i):0 for i in range(54)})
        return unit(path,signature,name,calculate)
    with patch.object(fwl40_data,'unit',read):
        return old_trials(root,cfg,digest,seed,rho,role,guard)

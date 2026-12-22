"""40F data lineage and frozen design."""
import json
import os
from pathlib import Path
from unittest.mock import patch
import src.utils.fwl40_environment as environment

ROOT=environment.native('results/experiment_40f')
PARENT=environment.native('results/experiment_40e_observable_trajectory_stabilization')
CACHE=ROOT/'_cache'
ANCHORS=(5,10,15,20,30,50)
C_EARLY=10

# Bind imported 40E numerical helpers to the active cache before Numba creates
# its dispatchers. The completed 40E results are opened via PARENT only.
native=environment.native
with patch.object(environment,'native',lambda p: ROOT if str(p).endswith(PARENT.name) else native(p)):
    from src.stats import trajectory40_data as legacy
from src.stats.fwl40_data import generated, historical_parameters, trials as generate_trials
from src.stats.trajectory40_fit import token, label
from src.utils.qshrink38_io import unit, atomic_json
from src.stats.gp_moment_meg_support import file_hash
from src.utils.edge_uq_experiment_support import configuration_digest


def cases(seeds,scope):
    return [dict(seed=s,rho=r,start=i,scope=scope,penalty=.012)
            for s in seeds for r in (0.,.95) for i in range(3)]


def key(item):
    return token(dict(item,arm='FWL')).replace('_FWL_','_')


def historical(cfg,name):
    return unit(PARENT,cfg['source_digest'],name)


def configuration():
    parent=json.loads((PARENT/'experiment_config.json').read_text())
    digest=configuration_digest(parent)
    status=json.loads((PARENT/'terminal_status.json').read_text())
    if status['execution_status']!='COMPLETED' or status['configuration_digest']!=digest:
        raise ValueError('40F requires a matching completed 40E run')
    legacy.verify_sources(parent)
    dev=unit(PARENT,digest,'NETWORKS')['seeds']
    files=list(Path('src/stats').glob('anchor40f_*.py'))+list(Path('experiments').glob('experiment_40f_*.py'))
    return dict(parent,experiment='40F',source_digest=digest,development_seeds=dev,trial_master_seed=400606,
        anchor_sweeps=list(ANCHORS),C_early_sweep=C_EARLY,anchor_selection='Max mean validation likelihood per time, earliest sweep on exact tie',
        nuisance_selection='40E: one-SE likelihood, then lowest innovation whiteness, then earliest sweep; score every five sweeps',
        FWL_VAL='Max pre-refinement mean validation likelihood per time on the same six anchors, earliest sweep on exact tie',
        decisions=dict(AP_margin=.02,causal_relative_A=.10,control_relative_A=.05,control_state=.05,
                       required_networks=2),
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in files}},
        archives={name:file_hash(PARENT/name) for name in ('experiment_config.json','terminal_status.json',
                  'decision_details.json','dataset_manifest.csv','confirmation_freeze.json')})


def verify(cfg):
    legacy.verify_sources(cfg)
    for name,sha in cfg['archives'].items():
        if file_hash(PARENT/name)!=sha:
            raise ValueError(f'40E archive changed: {name}')


def networks(cfg):
    audit=legacy.network_inventory()
    import csv
    with (PARENT/'dataset_manifest.csv').open(newline='',encoding='utf8') as stream:
        used={int(r['seed']) for r in csv.DictReader(stream)}
    audit['experiment_40e_observable_trajectory_stabilization']=sorted(used)
    used.update(s for ss in audit.values() for s in ss)
    template=historical_parameters(cfg,370102)
    new={};seed=max(cfg['development_seeds'])+1
    while len(new)<3:
        if seed not in used:
            data,record=generated(seed,template)
            new[str(seed)]=dict(data=data,audit=record)
        seed+=1
    return dict(seeds=[int(s) for s in new],systems=new,audit=audit)


def trials(root,cfg,digest,item,role,guard=None):
    s,r=item['seed'],item['rho']
    if role=='test':
        freeze=unit(root,digest,item['scope']+'_FREEZE')
        if not freeze or len(freeze['choices'])!=18 or key(item) not in freeze['choices']:
            raise ValueError('Test access requires all choices in this stage to be frozen')
    if item['scope']=='DEV':
        result=historical(cfg,f'TRIAL_{legacy.system_key(s,r)}_{role}')
        if result is None:
            raise ValueError('Missing 40E development trial')
        return result
    from src.stats import fwl40_data
    def access(path,signature,name,calculate=None):
        if name=='CONFIRMATION_FREEZE' and role=='test':
            return dict(selections={i:0 for i in range(54)})
        return unit(path,signature,name,calculate)
    with patch.object(fwl40_data,'unit',access):
        return generate_trials(root,cfg,digest,s,r,role,guard)


def initialize(root,cfg,digest):
    unit(root,digest,'STARTS',lambda:historical(cfg,'STARTS'))
    fresh=unit(root,digest,'NETWORKS',lambda:networks(cfg))
    assert not set(fresh['seeds'])&set(cfg['development_seeds'])
    atomic_json(dict(seeds=fresh['seeds'],history=fresh['audit']),root/'network_seed_audit.json')
    return fresh

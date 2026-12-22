"""Frozen 40G design and verified reuse of completed 40F inputs."""
import csv
import json
from pathlib import Path
from unittest.mock import patch
import src.utils.fwl40_environment as env

ROOT=env.native('results/experiment_40g')
SOURCE=env.native('results/experiment_40f')
CACHE=ROOT/'_cache'
native=env.native
with patch.object(env,'native',lambda p: ROOT if str(p).endswith('experiment_40e_observable_trajectory_stabilization') else native(p)):
    from src.stats import trajectory40_data as legacy
from src.stats import anchor40f_data as previous
from src.utils.qshrink38_io import unit,atomic_json
from src.stats.fwl40_data import generated,historical_parameters,trials as generate
from src.stats.gp_moment_meg_support import file_hash
from src.utils.edge_uq_experiment_support import configuration_digest

GRID=(3,5,8,10,15,20,30,50)
ETAS=(.0625,.125,.25,.5,1.)
TRAJECTORIES=tuple(str(v) for v in ETAS)+('LINESEARCH',)
BASE='0.25'
REFERENCE='0.25_REFERENCE_40F'
engine=previous.legacy.engine
cases=previous.cases
key=previous.key
token=previous.token
label=previous.label


def archived(cfg,name):
    return unit(SOURCE,cfg['source40f_digest'],name)


def configuration():
    parent=json.loads((SOURCE/'experiment_config.json').read_text())
    digest=configuration_digest(parent)
    status=json.loads((SOURCE/'terminal_status.json').read_text())
    if status.get('execution_status')!='COMPLETED' or status.get('configuration_digest')!=digest:
        raise ValueError('40G requires the matching completed 40F run')
    previous.verify(parent)
    dev=unit(SOURCE,digest,'NETWORKS')['seeds']
    own=list(Path('src/stats').glob('step40g_*.py'))+list(Path('experiments').glob('experiment_40g_*.py'))
    return dict(parent,experiment='40G',source40f_digest=digest,development_seeds=dev,trial_master_seed=400707,
        n_frequencies=128,anchor_sweeps=list(GRID),step_sizes=list(ETAS),features_at_every_sweep=True,
        beta=.5,armijo=1e-4,minimum_absolute_eta=.015625,diagnostic_support=[1e-4,1e-3,1e-2],
        saturation_candidates=dict(tolerance_fraction=[.005,.01,.02],patience=[2,3]),
        paired_SE_multipliers=[.5,1.,2.],validation_block_length=100,trajectory_materiality=.05,
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own}},
        archive40f={n:file_hash(SOURCE/n) for n in ('experiment_config.json','terminal_status.json',
            'dataset_manifest.csv','decision_details.json','method_metrics.csv','conf_selection_freeze.json')})


def verify(cfg):
    previous.verify(cfg)
    for n,h in cfg['archive40f'].items():
        if file_hash(SOURCE/n)!=h:
            raise ValueError(f'Frozen 40F file changed: {n}')


def initialize(root,cfg,digest):
    unit(root,digest,'STARTS',lambda:archived(cfg,'STARTS'))
    def prospective():
        audit=legacy.network_inventory()
        with (SOURCE/'dataset_manifest.csv').open(newline='',encoding='utf8') as handle:
            used={int(r['seed']) for r in csv.DictReader(handle)}
        used.update(s for values in audit.values() for s in values)
        template=historical_parameters(cfg,370102)
        systems={};seed=max(cfg['development_seeds'])+1
        while len(systems)<3:
            if seed not in used:
                data,meta=generated(seed,template)
                systems[str(seed)]=dict(data=data,audit=meta)
            seed+=1
        return dict(seeds=list(map(int,systems)),systems=systems,historical_seeds=sorted(used))
    fresh=unit(root,digest,'NETWORKS',prospective)
    atomic_json({k:fresh[k] for k in ('seeds','historical_seeds')},root/'seed_audit.json')
    return fresh


def trials(root,cfg,digest,item,role,guard=None):
    s,r=item['seed'],item['rho']
    if role=='test':
        freeze=unit(root,digest,item['scope']+'_FREEZE')
        if not freeze or key(item) not in freeze['choices']:
            raise ValueError('40G test access requires committed observable choices')
    if s in cfg['development_seeds']:
        value=archived(cfg,f'TRIAL_{legacy.system_key(s,r)}_{role}')
        if value is None:
            raise ValueError('Missing archived 40F trial')
        return value
    from src.stats import fwl40_data
    def access(path,signature,name,calculate=None):
        if name=='CONFIRMATION_FREEZE' and role=='test':
            return dict(selections={i:0 for i in range(54)})
        return unit(path,signature,name,calculate)
    with patch.object(fwl40_data,'unit',access):
        return generate(root,cfg,digest,s,r,role,guard)

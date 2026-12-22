"""Frozen design, archive validation and observation-only trial access."""
import csv
import json
from pathlib import Path
from unittest.mock import patch
import src.utils.fwl40_environment as env

ROOT=env.native('results/experiment_40h')
CACHE=ROOT/'_cache'
native=env.native
with patch.object(env,'native',lambda p:ROOT if str(p).endswith('experiment_40e_observable_trajectory_stabilization') else native(p)):
    from src.stats import trajectory40_data as legacy
from src.stats import reduced40g_data as old
from src.stats.step40g_data import engine,token,label,BASE
from src.stats.fwl40_data import generated,historical_parameters,trials as generate_trials
from src.stats.gp_moment_meg_support import file_hash
from src.utils.qshrink38_io import unit,atomic_json
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.h40_checkpoint_compatibility import compatible_hash

FIXED=('0.0625','0.125','0.25','0.5','1.0')
RESTRICTED={'0.0625':[50],'0.125':[20,30],'0.25':[5,10,15],'0.5':[5,8],'1.0':[3,5]}
GRID=(3,5,8,10,12,15,20,30)
BLOCK=dict(zip((f'BLOCK-S{i}' for i in range(1,7)),((.5,.25),(.25,.5),(.25,.125),(.125,.25),(.5,.125),(.125,.5))))
FREEZE={'FREEZE-CROSS':(.25,0.),'FREEZE-SELF':(0.,.25)}
DYNAMIC=('SCALAR-FAST-SLOW','SCALAR-SLOW-FAST')
NEW=tuple(BLOCK)+tuple(FREEZE)+DYNAMIC
ACTIONS={'BASE':(.25,.25),'BOTH-SLOW':(.125,.125),'BOTH-FAST':(.5,.5),'SELF-FAST':(.5,.25),
         'CROSS-FAST':(.25,.5),'SELF-SLOW':(.125,.25),'CROSS-SLOW':(.25,.125),**FREEZE}


def configuration():
    base=json.loads((old.ROOT/'experiment_config.json').read_text())
    old.verify(base)
    d=configuration_digest(base)
    status=json.loads((old.ROOT/'_COMPLETED.json').read_text())
    if status.get('configuration_digest')!=d:
        raise ValueError('Completed reduced 40G archive does not match its configuration')
    assert (base['n_frequencies'],base['burn_in'],base['nuisance_limit'])==(128,300,100)
    numeric=base['numerical']
    assert numeric['lambda_fraction']==.012 and numeric['ridge_A']==1e-4 and numeric['trust_radius']==.05
    files=list(Path('src/stats').glob('structured40h_*.py'))+list(Path('src/ssm').glob('structured40h_*.py'))
    files.append(Path('experiments/experiment_40h_structured_recurrent_adaptation.py'))
    manifests=('experiment_config.json','decision_details.json','method_metrics.csv','candidate_eligibility_summary.csv',
               'oracle_opportunity_summary.csv','trajectory_similarity_summary.csv','observable_optimization_features.csv',
               'supervised_recovery_targets.csv','runtime_summary.csv','conf_selection_freeze.json')
    return dict(base,experiment='40H',parent40g=d,source40g={n:file_hash(old.ROOT/n) for n in manifests},
        own_hashes={p.as_posix():compatible_hash(p.as_posix(),file_hash(p)) for p in files},
        development_seeds=list(range(370115,370121)),
        trial_master_seed=400808,spectral_steps=list(GRID)+[0,50],matching_relative_tolerance=.10,
        spectral_margin=.10,confirmation_scalar_anchors=RESTRICTED)


def verify(cfg):
    legacy.verify_sources(cfg)
    for p,h in cfg['own_hashes'].items():
        if compatible_hash(p,file_hash(p))!=h: raise ValueError(f'40H implementation changed: {p}')
    for p,h in cfg['source40g'].items():
        if file_hash(old.ROOT/p)!=h: raise ValueError(f'40G source changed: {p}')


def archive_cfg(cfg):
    return json.loads((old.ROOT/'experiment_config.json').read_text())


def cases(cfg,seeds,scope):
    return [dict(seed=s,rho=r,start=k,scope=scope,penalty=.012)
            for s in seeds for r in (0.,.95) for k in (range(1) if scope=='DEV' else range(2))]


def key(item):
    return token(dict(item,arm='FWL')).replace('_FWL_','_')


def archived(cfg,name):
    rec=unit(old.ROOT,cfg['parent40g'],name)
    return rec if rec is not None else unit(old.SOURCE,cfg['original_digest'],name)


def initialize(root,cfg,digest):
    unit(root,digest,'STARTS',lambda:archived(cfg,'STARTS'))
    def new():
        seen={s for v in legacy.network_inventory().values() for s in v}
        seen.update(cfg['development_seeds'])
        seen.update(archived(cfg,'NETWORKS')['seeds'])
        ref=historical_parameters(cfg,370102);seed=370121;data={}
        while len(data)<3:
            if seed not in seen:
                model,metadata=generated(seed,ref)
                data[str(seed)]=dict(data=model,audit=metadata)
            seed+=1
        return dict(seeds=list(map(int,data)),systems=data,historical_used=sorted(seen))
    return unit(root,digest,'NETWORKS',new)


def trials(root,cfg,digest,item,role,guard=None):
    if role=='test':
        freeze=unit(root,digest,item['scope']+'_SCORE_FREEZE')
        if not freeze or len(freeze['choices'])!=12 or key(item) not in freeze['choices']:
            raise ValueError('40H test data require the stage-wide observable selection freeze')
    s,r=item['seed'],item['rho']
    if item['scope']=='DEV':
        if s<=370117:
            from src.stats.step40g_data import archived as from40f
            return from40f(cfg,f'TRIAL_{legacy.system_key(s,r)}_{role}')
        result=archived(cfg,f'TRIAL_{legacy.system_key(s,r)}_{role}')
        if result is None:
            raise ValueError('Missing dev trial in verified 40G archive')
        return result
    from src.stats import fwl40_data
    def access(path,signature,name,calculate=None):
        if role=='test' and name=='CONFIRMATION_FREEZE':
            return dict(selections={i:0 for i in range(54)})
        return unit(path,signature,name,calculate)
    with patch.object(fwl40_data,'unit',access):
        return generate_trials(root,cfg,digest,s,r,role,guard)

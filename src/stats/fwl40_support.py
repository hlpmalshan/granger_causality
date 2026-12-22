"""40D settings, fitted-arm enumeration and historical provenance."""
import copy
import json
from pathlib import Path
from src.utils.fwl40_environment import ROOT, PC, configure
configure()
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.stats.gp_moment_meg_support import file_hash
from src.utils.edge_uq_experiment_support import configuration_digest

DEV=(370100,370101,370102)
RET=(370106,370107,370108)
REQUESTED=(370109,370110,370111)
ROOT37=Path('results/experiment_37a_gp_structured_group_ard')
ROOT38=Path('results/experiment_38b_trf_b')
ARMS=('C','FWL','TRUEB')
RHOS=(0.,.95)

def parent_config():
    return json.loads((PC/'experiment_config.json').read_text())

def inventory():
    # Pin the 40C scientific files and all binary trial/checkpoint inputs;
    # Numba caches are checked separately against the active 40D cache.
    paths=[PC/'experiment_config.json',PC/'terminal_status.json',ROOT37/'experiment_config.json',ROOT38/'experiment_config.json']
    paths.extend(p for p in (PC/'artifacts').glob('TRIAL_*.pkl') if not p.name.endswith('_test.pkl'))
    paths.extend([PC/'artifacts/STARTS.pkl', PC/'checkpoints/DEV_370100_r095_C_s0_l03.pkl.model.json'])
    pointer=json.loads(paths[-1].read_text())
    paths.append(PC/'checkpoints'/pointer['state_file'])
    return {str(p):file_hash(p) for p in paths}

def snapshot(root):
    for folder in ('artifacts','checkpoints','plots','logs','resources','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    path=root/'historical_file_inventory.json'
    if path.exists():
        verify_parents(root)
    else:
        atomic_json(inventory(),path)

def verify_parents(root):
    if json.loads((root/'historical_file_inventory.json').read_text())!=inventory():
        raise ValueError('Frozen historical inputs changed')

def configuration(root):
    parent=parent_config()
    if json.loads((PC/'terminal_status.json').read_text())['execution_status']!='COMPLETED':
        raise ValueError('40D requires completed 40C')
    numeric=copy.deepcopy(parent['numerical'])
    numeric['lambda_fraction']=.012
    assert numeric['eta']['C']==.25 and numeric['gamma_fraction']==.10 and numeric['ridge_A']==1e-4 and numeric['trust_radius']==.05
    own=list(Path('src').rglob('fwl40_*.py'))+list(Path('experiments').glob('experiment_40d_*.py'))
    additional=[Path('src/ssm/gp_ard_simulation.py'),Path('src/stats/trfb38_data.py')]
    common=('sweeps','stride','extension','whiteness_tie','stimulus_variance','burn_in','n_frequencies','workers',
            'inner_threads','limits','aggregate_RAM_limit_bytes','state_tolerance')
    return dict(**{k:parent[k] for k in common}, numerical=numeric, parent_digest=configuration_digest(parent),
        trial_master_seed=400400,requested_networks=list(REQUESTED),relative_eigen_tolerance=1e-12,
        trueB_selection='Oracle VAL uses paired C-VAL sweep, no independent selection. FINAL uses paired C budget.',
        diagnostic_thresholds=dict(near_one=.95,small_excitation=.20,low_entropy_rank_fraction=.20,bad_condition=1e6,
                                   material_oracle_AP=.02,material_oracle_coefficient=.10),
        aggregation='Across all nine paired network/start fits at each rho; differences of arm medians.',
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own+additional}},
        dependency_hashes={**parent['dependency_hashes'],str(ROOT/'_dependencies/threadpoolctl.py'):file_hash(ROOT/'_dependencies/threadpoolctl.py')})

def initialize(root,cfg):
    path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError('40D frozen configuration changed')
    atomic_json(cfg,path)
    return configuration_digest(cfg)

def import_states(root,cfg,digest):
    from src.stats.fwl40_data import parent,prospective
    unit(root,digest,'STARTS',lambda:parent(cfg,'STARTS'))
    unit(root,digest,'NETWORKS',lambda:prospective(cfg))

def system_key(seed,rho):
    return f'{seed}_r{round(rho*100):03d}'

def name(item):
    return f"{item['scope']}_{system_key(item['seed'],item['rho'])}_{item['arm']}_s{item['start']}"

def jobs(scope,networks=None):
    if scope=='RET':
        cells=[(seed,rho,0) for seed in DEV+RET for rho in ((0.,.5,.8,.95) if seed in DEV else RHOS)]
    else:
        cells=[(seed,rho,start) for seed in networks for rho in RHOS for start in range(3)]
    return [dict(scope=scope,seed=seed,rho=rho,arm=arm,start=start,penalty=.012)
            for seed,rho,start in cells for arm in ARMS]

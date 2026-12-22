"""Frozen 40C design and hash-pinned historical inputs."""
import copy
import json
from pathlib import Path
from src.utils.ov40_environment import ROOT, P40, configure
configure()
from src.utils.qshrink38_io import unit as stored_unit, atomic_csv, atomic_json
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash

DEV=(370100,370101,370102)
CONF=(370106,370107,370108)
LAMBDAS=(.003,.006,.012)
RHOS=(0.,.95)
HIST_C=Path('results/experiment_38c_identifiability_rho_u')
HIST_F=Path('results/experiment_38f_sparse_tempered_gp_varx')
PB=Path('results/experiment_40b_converged_proximal_two_timescale')
LEGACY_DIGEST='c554db20130eaf8730a082f23200a78c4a7b16dc69b5d943f0e87038eeaf5ed8'
FAILED='DEV_370100_r095_C_s0_l03'
COMPLETED=tuple(f'DEV_370100_r000_C_s0_l{i:02d}' for i in (3,6,12))
RESCUE=dict(pg_tolerance=1e-6,objective_tolerance=1e-10,soft_iterations=5000,hard_iterations=20000,
            polish_pg_tolerance=1e-8,polish_objective_tolerance=1e-12)

def legacy_inventory(root):
    path=root/'legacy_solver_manifest.json'
    return json.loads(path.read_text()) if path.exists() else {}

def unit(root,digest,name,calculate=None):
    expected=legacy_inventory(root).get('artifacts',{}).get(name)
    if expected is not None:
        path=root/'artifacts'/f'{name}.pkl'
        if file_hash(path)!=expected:
            raise ValueError(f'Legacy 40C artifact changed: {name}')
        return stored_unit(root,LEGACY_DIGEST,name)
    return stored_unit(root,digest,name,calculate)

def system(seed):
    if seed==370102:
        return P40,'DATA'
    parent=HIST_F if seed in DEV else HIST_C
    return parent,f'DATA_{seed}r1_r095'

def source_paths():
    paths=[PB/'experiment_config.json']
    for root,key in [system(seed) for seed in DEV+CONF]+[(P40,'STARTS'),(P40,'OBSERVED')]:
        paths.extend((root/'experiment_config.json',root/'artifacts'/f'{key}.pkl',root/'artifacts'/f'{key}.sha256.json'))
    return sorted(set(paths))

def snapshot(root):
    for folder in ('artifacts','checkpoints','plots','logs','resources','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    path=root/'historical_file_inventory.json'
    if path.exists():
        verify_parents(root)
    else:
        atomic_json({str(p):file_hash(p) for p in source_paths()},path)

def verify_parents(root):
    for path,expected in json.loads((root/'historical_file_inventory.json').read_text()).items():
        if file_hash(path)!=expected:
            raise ValueError(f'Historical input changed: {path}')

def configuration(root):
    parent=json.loads((PB/'experiment_config.json').read_text())
    cfg=copy.deepcopy(parent['numerical'])
    cfg['inner_rescue']=RESCUE.copy()
    controls=json.loads((HIST_C/'experiment_config.json').read_text())
    own=list(Path('src').rglob('ov40_*.py'))+list(Path('experiments').glob('experiment_40c_*.py'))
    extra=['src/stats/rhoc38_data.py','src/ssm/ssm_varx_p_simulator.py','src/ssm/plik38_likelihood.py']
    return dict(numerical=cfg,development=list(DEV),confirmation=list(CONF),rho=list(RHOS),lambdas=list(LAMBDAS),
        trial_master_seed=400300,stimulus_variance=controls['stimulus_target_variance'],burn_in=controls['inherited']['burn_in'] if 'inherited' in controls and 'burn_in' in controls['inherited'] else 300,
        sweeps=300,extension=500,stride=10,whiteness_tie=1e-12,state_tolerance=.05,material_AP=.02,material_A=.05,
        n_frequencies=128,workers=1,inner_threads=1,limits=parent['limits'],aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],
        trial_policy='One training, three validation, three test. Test generation requires complete confirmation freeze.',
        selection_policy='One SE of best likelihood, then minimum whiteness. Lambda uses paired system means and SE of best across six systems.',
        heldout_policy='Generalization requires median C-VAL test likelihood at least C-FINAL minus C-FINAL validation SE in each rho.',
        historical_inputs=json.loads((root/'historical_file_inventory.json').read_text()),
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own},**{p:file_hash(p) for p in extra}},
        dependency_hashes={**parent['dependency_hashes'],str(ROOT/'_dependencies/threadpoolctl.py'):file_hash(ROOT/'_dependencies/threadpoolctl.py')})

def initialize(root,cfg):
    path=root/'experiment_config.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old!=cfg:
            if configuration_digest(old)!=LEGACY_DIGEST:
                raise ValueError('40C numerical/source configuration changed')
            prepare_legacy(root,old,cfg)
    atomic_json(cfg,path)
    return configuration_digest(cfg)

def prepare_legacy(root,old,cfg):
    """Preserve legacy bytes and explicitly authorize only the known prior run."""
    current=copy.deepcopy(cfg)
    current['implementation_hashes']=old['implementation_hashes']
    current['numerical'].pop('inner_rescue')
    if current!=old:
        raise ValueError('Rescue differs from the frozen scientific settings')
    from src.utils.gp_nonvar_model_checkpoint import load_model
    for key in COMPLETED:
        if stored_unit(root,LEGACY_DIGEST,key) is None:
            raise ValueError(f'Completed development fit missing: {key}')
    state=load_model(root/'checkpoints'/f'{FAILED}.pkl',LEGACY_DIGEST)
    if state.sweep!=0:
        raise ValueError('Expected the original failed sweep-0 checkpoint')
    paths=list((root/'artifacts').glob('*.pkl'))
    for path in paths:
        if stored_unit(root,LEGACY_DIGEST,path.stem) is None:
            raise ValueError(f'Invalid legacy unit: {path}')
    checkpoint=root/'checkpoints'/f'{FAILED}.pkl.model.json'
    manifest=dict(artifacts={p.stem:file_hash(p) for p in paths},
        checkpoint_pointer_hash=file_hash(checkpoint),completed=list(COMPLETED))
    saved=legacy_inventory(root)
    if saved and saved!=manifest:
        raise ValueError('Legacy 40C manifest changed')
    atomic_json(old,root/'experiment_config.before_inner_rescue.json')
    atomic_json(manifest,root/'legacy_solver_manifest.json')

def historical(root,key):
    return unit(root,configuration_digest(json.loads((root/'experiment_config.json').read_text())),key)

def import_states(root,cfg,digest):
    unit(root,digest,'STARTS',lambda:historical(P40,'STARTS'))

def system_key(seed,rho):
    return f'{seed}_r{round(rho*100):03d}'

def name(item):
    return f"{item['scope']}_{system_key(item['seed'],item['rho'])}_{item['arm']}_s{item['start']}_l{round(item['penalty']*1000):02d}"

def jobs(scope,penalty=None):
    if scope=='DEV':
        combinations=[(seed,rho,'C',0,lam) for seed in DEV for rho in RHOS for lam in LAMBDAS]
    else:
        combinations=[(seed,rho,arm,start,.003 if arm=='A' else penalty)
                      for seed in CONF for rho in RHOS for start in range(3) for arm in 'AC']
    return [dict(scope=scope,seed=seed,rho=rho,arm=arm,start=start,penalty=lam) for seed,rho,arm,start,lam in combinations]

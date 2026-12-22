"""Frozen 38T work identities, lineage and reproducibility checks."""
from src.utils.bas38_environment import configure,ROOT,RROOT,PARENTS
configure()
import json
from pathlib import Path
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash

GRID=(0.,.25,.5,.75,1.)


def name(item):return f"{item['kind']}_{item['branch']}_a{round(1000*item['alpha']):04d}"


def point_key(branch,alpha):return f'BRANCH_{branch}_a{round(1000*alpha):04d}'


def reference_key(branch,alpha):return f'REF_{branch}_a{round(1000*alpha):04d}'


def job(kind,branch,alpha,seed_key,from_alpha,budget,interval_target=None):
    return dict(kind=kind,branch=branch,start_label=branch,alpha=float(alpha),level=3,
        seed_key=seed_key,from_alpha=float(from_alpha),budget=int(budget),interval_target=interval_target,
        network_seed=370102,replicate=1,rho_u=0.,target=15,source=0,T=1000)


def direct_job():return job('DIRECT','S0',1.,'SEED_DIRECT_A1',1.,650)


def inventory():
    result={}
    for label,parent in PARENTS.items():
        rows={}
        for path in parent.rglob('*'):
            if path.is_file():
                info=path.stat()
                rows[str(path.relative_to(parent))]=dict(size=info.st_size,mtime_ns=info.st_mtime_ns,SHA256=file_hash(path))
        result[label]=rows
    return result


def snapshot(root):
    root=Path(root)
    for folder in ('artifacts','checkpoints','logs','plots','resources','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    path=root/'historical_file_inventory.json'
    if not path.exists():atomic_json(inventory(),path)
    else:verify_parents(root)


def verify_parents(root):
    saved=json.loads((Path(root)/'historical_file_inventory.json').read_text())
    actual=inventory()
    for label in PARENTS:
        if actual[label]!=saved[label]:raise ValueError(label+' historical output contents or metadata changed')


def configuration(root):
    parent=json.loads((RROOT/'experiment_config.json').read_text())
    own=[p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and (p.name.startswith(('bas38_','test_bas38_')) or p.name=='experiment_38t_aligned_stationary_basin_mapping.py')]
    return dict(experiment='38T_aligned_stationary_basin_mapping',case=dict(network_seed=370102,replicate=1,rho_u=0.,target=15,source=0,T=1000,p=5),
        initial_reference='REF_IND',jitter='NO_JITTER',alpha_grid=list(GRID),direct_budget=650,continuation_budget=400,
        midpoint_budget=300,retry_budget=300,midpoint_levels=1,anderson_memory=3,numerical_failure_retry_memory=5,
        verification_sweeps=5,reference_residual=1e-5,reference_block_change=1e-5,reference_loglik=1e-8,
        edge_tolerance=1e-12,spectral_radius_limit=.995,basin_gap=2.,merge_gap=.5,merge_distance=1e-3,
        closure_gap=.1,closure_distance=1e-3,replay_tolerance=1e-8,
        distance_coordinates='Historical Layout.pack: free physical A, nonredundant Theta, diagQ; block B is physical TRF B',
        closure_reference='Imported HIGH for high closure; direct S0 for low closure; reference in distance denominator',
        precedence='reference failure; validated additional basin candidates; incomplete direct/branches; persistent merge; equivalent parameter-distinct; persistent families; inconclusive',
        disappearance_rule='Never infer disappearance from nonconvergence; verified common branches take merge precedence',
        high_endpoint='Always continue 0.75 to 1; imported H1 is independent closure reference, not a substitute',
        prohibited=['profile_curvature','information_retention','nuisance_curvature_decomposition','compensator_ranking'],
        workers=1,inner_threads=1,limits=parent['limits'],aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],
        R_digest=configuration_digest(parent),P_digest=parent['P_digest'],S_digest=parent['S_digest'],Q_digest=parent['parent_digest'],
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own}},
        dependency_hashes={**parent['dependency_hashes'],str(ROOT/'_dependencies/threadpoolctl.py'):file_hash(ROOT/'_dependencies/threadpoolctl.py')})


def initialize(root,cfg):
    root=Path(root);path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError('38T numerical/source configuration changed; saved work preserved')
    digest=configuration_digest(cfg);atomic_json(cfg,path)
    atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes'],
        likelihood='Unchanged prof38_model / align38_model, REF_IND / NO_JITTER',
        optimizer='Unchanged end38_continuation; trigger plus five dedicated ordinary sweeps',
        distances=cfg['distance_coordinates'],no_profile_curvature=True),root/'implementation_manifest.json')
    return digest


def import_states(root,cfg,digest):
    from src.stats.bas38_imports import import_states as load
    return load(root,cfg,digest)

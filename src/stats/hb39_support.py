"""Frozen 39B design, source identity, and historical isolation."""
from src.utils.hb39_environment import configure,ROOT,AROOT,PARENTS
configure()
import json
from pathlib import Path
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash

GRID=(.92,.96,.98,1.,1.02,1.04,1.08)
STEPS=(.02,.04,.08)
BRANCHES={'LOWER':(.98,.96,.92),'UPPER':(1.02,1.04,1.08)}


def name(level,alpha):return f'PROFILE_N{level}_a{round(alpha*10000):05d}'


def job(level,alpha,branch,seed):
    return dict(kind='PROFILE',level=level,alpha=float(alpha),branch=branch,start_label='H1_'+branch,
        seed_key=seed,target=15,source=0,network_seed=370102,replicate=1,rho_u=0.,T=1000)


def inventory():
    return {label:{str(p.relative_to(parent)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,SHA256=file_hash(p))
        for p in parent.rglob('*') if p.is_file()} for label,parent in PARENTS.items()}


def snapshot(root):
    root=Path(root)
    for folder in ('artifacts','checkpoints','plots','logs','resources','_cache/logs','_cache/resources'):(root/folder).mkdir(parents=True,exist_ok=True)
    path=root/'historical_file_inventory.json'
    if path.exists():verify_parents(root)
    else:atomic_json(inventory(),path)


def verify_parents(root):
    if json.loads((Path(root)/'historical_file_inventory.json').read_text())!=inventory():
        raise ValueError('Historical 38P-39A outputs or metadata changed')


def configuration(root):
    parent=json.loads((AROOT/'experiment_config.json').read_text())
    own=[p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*') if p.is_file() and p.suffix in ('.py','.md')
        and (p.name.startswith(('hb39_','test_hb39_')) or p.name=='experiment_39b_high_basin_profile_information_geometry.py')]
    return dict(experiment='39B_high_basin_profile_information_geometry',case=parent['case'],grid=list(GRID),curvature_steps=list(STEPS),
        initial_reference='REF_IND',jitter='NO_JITTER',profile_budgets={'1':200,'2':250},verification_sweeps=5,
        anderson_memory=3,numerical_failure_retry_memory=5,reference_residual=1e-5,reference_block_change=1e-5,
        reference_loglik=1e-8,edge_tolerance=1e-12,spectral_radius_limit=.995,nesting_tolerance=.01,curvature_spread=.25,
        collapse_ratio=.1,strong_loss=.1,moderate_loss=.3,zero_rule='Exact zero is flat; all-zero spread=0; retention not applicable',
        center_rule='Exact H1 shared across levels; inherited five full sweeps plus restricted ordinary-map diagnostics; no center refit',
        warm_start='Nearest stationary point on same level and side; frozen complement always H1; no retries or inserted points',
        N3_selection='Exact H1 at center; 39A LOCAL_TRUTH_LOWER/UPPER OUT checkpoints at other grid points',
        precedence='implementation failure; nesting inconsistency; stationarity failure; mixed signs/spread; reliable N3 sign/retention',
        workers=1,inner_threads=1,limits=parent['limits'],aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],
        A_digest=configuration_digest(parent),T_digest=parent['T_digest'],
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own}},
        dependency_hashes={**parent['dependency_hashes'],str(ROOT/'_dependencies/threadpoolctl.py'):file_hash(ROOT/'_dependencies/threadpoolctl.py')})


def initialize(root,cfg):
    path=Path(root)/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError('39B frozen source/numerical configuration changed; work preserved')
    atomic_json(cfg,path);digest=configuration_digest(cfg)
    atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes'],optimizer='Unchanged 38S/39A safeguarded Anderson',
        map='Unchanged prof38_model conditional nuisance EM',N3='Imported 39A, never refitted',new_estimator=False),Path(root)/'implementation_manifest.json')
    return digest


def import_states(root,cfg,digest):
    from src.stats.hb39_imports import import_states as load
    return load(root,cfg,digest)

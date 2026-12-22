"""Frozen 37I design, historical lineage, atomic immutable scientific work units."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import numpy as np
import pandas as pd
import scipy
import psutil
from src.stats.gp_moment_meg_support import unit,file_hash,filesystem_path
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest

ROOT=Path('results/experiment_37i_oracle_dynamic_observability_boundary')
HROOT=Path('results/experiment_37h_nlgc_scale_84x155')
GROOT=Path('results/experiment_37g_kernel_tempered_hybrid_gp')
PHASES=('phase_0_reproducibility','phase_1_exact_84x155_oracle','phase_2_source_count_boundary',
        'phase_3_boundary_confirmation','phase_4_random_mixing_control','phase_5_geometry_potential_audit')
GRID=(20,28,36,44,52,60,68,76,84)
GATES={'global_correlation':.85,'median_source_correlation':.80,'q10_source_correlation':.50}
SELECTORS=('CURRENT_SELECTOR','RRQR_SELECTOR','LOGDET_SELECTOR')


def own_path(path):
    return Path(path).name.startswith(('oracle_boundary_','test_oracle_boundary','experiment_37i_'))


def historical_hashes():
    hcfg=json.loads((HROOT/'experiment_config.json').read_text())
    hashes=dict(hcfg['implementation_hashes'])
    hashes.update(json.loads((HROOT/'input_hashes.json').read_text()))
    names=('C_synthetic_meg.npy','geometry_summary.csv','geometry_hashes.json','experiment_config.json',
        'stage0_validation.json','resource_monitor_config.json','software_versions.json','execution_report.md',
        '_COMPLETED.json','artifacts/geometry.pkl','artifacts/geometry.sha256.json')
    hashes.update({str(HROOT/name):file_hash(HROOT/name) for name in names})
    for path,expected in hashes.items():
        if file_hash(path)!=expected:
            raise ValueError(f'Historical source/input changed: {path}')
    return hashes


def configuration():
    hcfg=json.loads((HROOT/'experiment_config.json').read_text())
    numerical={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__}
    if numerical!=hcfg['software']:
        raise ValueError('37I requires the recorded 37G/37H numerical environment')
    files={p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
        if p.suffix in ('.py','.md') and own_path(p)}
    limits=dict(hcfg['limits'])
    total=psutil.virtual_memory().total
    limits.update(physical_RAM_bytes=total,RAM_bytes=min(32*2**30,int(.85*total)))
    return {'experiment':'37I_oracle_dynamic_observability_boundary','p':5,'T':1000,'M_y':155,'nb':3,
        'Q_scalar':.5,'R_scalar':.6,'inherited':hcfg['inherited'],'exact_networks':[380100,380101,380102],
        'exact_observation_seeds':hcfg['observation_seeds'],'grid':list(GRID),'gates':GATES,'robust_replicates':2,
        'network_seed_formula':'3900000 + 1000*Mx + n','observation_seed_formula':'3950000 + 1000*Mx + 100*n + r',
        'gain_reference':1.262740501157872,'gaussian_seed':3984155,'master_source_seed':3990301,
        'master_pool':'original 37H 336 candidates followed by 2352 new candidates generated once with seeds base,base+1,base+2; pool sizes are prefixes',
        'pools':[336,672,1344,2688],'selectors':list(SELECTORS),'coherence_thresholds':[.85,.90],
        'RRQR':'column-pivoted modified Gram-Schmidt with two reorthogonalization passes; exact ties use ascending index',
        'LOGDET_lambda_factor':1e-8,'shortlist_limit':4,
        'shortlist_order':['condition_number ascending','entropy_effective_rank descending','stable_rank descending',
            'max_abs_coherence ascending','pool ascending','CURRENT_SELECTOR,RRQR_SELECTOR,LOGDET_SELECTOR'],
        'weak_subspace':'bottom ceil(0.20*Mx) right singular vectors; computed on original C',
        'gramian_horizons':[1,5,10,25,50],'eigenvalue_relative_cutoff':1e-10,'logdet_relative_ridge':1e-10,'logdet_min_ridge':1e-14,
        'confirm_pass_minus_one':True,'nonmonotone_policy':'report every reversal, bisect largest pass and next larger fail, report largest tested robustly confirmed dimension',
        'status_priority':['exact84 qualifies','alternative84 qualifies','Gaussian robust criterion fails',
            'all shortlisted alternative84 confirmations fail despite Gaussian robust pass','confirmed sub84 boundary'],
        'Gaussian_success_criterion':'same robust pooled thresholds and at least 2/3 passing replicates in every network; user approved',
        'state_estimator':'true-parameter Kalman filter and exact RTS; inherited 10I companion prior and time-zero convention',
        'storage':'retain full predicted/filtered companion covariances during each pass; RTS streams its backward covariance; save full current-state filtered/smoothed covariance blocks and means; no lag-one covariances',
        'simulation_pairing':'one fixed x/u trajectory per network, unchanged inherited simulator; independent observation noise per replicate; same noise array across paired geometries',
        'limits':limits,'workers':1,'inner_threads':1,
        'monitor':{'sampling_interval':1.,'heartbeat_seconds':30.,'psutil_version':psutil.__version__},
        'software':numerical,'implementation_hashes':{p.as_posix():file_hash(p) for p in sorted(files)}}


def inventory(root):
    sources={'AGENTS.md':file_hash('AGENTS.md')}
    for folder in ('src','experiments','tests','docs'):
        sources.update({p.as_posix():file_hash(p) for p in Path(folder).rglob('*')
            if p.suffix in ('.py','.md') and not own_path(p)})
    results={}
    walk=filesystem_path('results')
    excluded=os.path.normcase(str(filesystem_path(root)))
    for parent,dirs,files in os.walk(walk):
        if os.path.normcase(str(parent))==excluded:
            dirs[:]=[]
            continue
        for name in files:
            path=Path(parent)/name
            stat=path.stat()
            results[(Path('results')/os.path.relpath(path,walk)).as_posix()]=[stat.st_size,stat.st_mtime_ns]
    return {'source_SHA256':sources,'result_size_mtime_ns':results}


def initialize(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    for name in PHASES+('plots','logs','resources','artifacts','checkpoints'):
        (root/name).mkdir(exist_ok=True)
    cfg=configuration()
    path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError('37I frozen configuration/source mismatch; completed work preserved')
    atomic_json(cfg,path)
    hashes=historical_hashes()
    path=root/'historical_input_hashes.json'
    if path.exists() and json.loads(path.read_text())!=hashes:
        raise ValueError('37I historical input lineage mismatch')
    atomic_json(hashes,path)
    if not (root/'historical_inventory.json').exists():
        atomic_json(inventory(root),root/'historical_inventory.json')
    atomic_csv([{'path':p,'SHA256':sha} for p,sha in cfg['implementation_hashes'].items()],root/'source_manifest.csv')
    from src.utils.pipeline_resource_monitor import gpu_snapshot
    atomic_json({'numerical':cfg['software'],'psutil':psutil.__version__,'platform':platform.platform(),
        'CPU':platform.processor(),'logical_CPUs':psutil.cpu_count(),'physical_CPUs':psutil.cpu_count(logical=False),
        'physical_RAM_bytes':psutil.virtual_memory().total,'GPU':gpu_snapshot()},root/'software_versions.json')
    return cfg,configuration_digest(cfg)


@contextmanager
def exclusive_run(path):
    handle=Path(path).open('a+b')
    if handle.seek(0,2)==0:
        handle.write(b'0')
        handle.flush()
    handle.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError('37I work unit is already running; saved work preserved')
    try:
        yield
    finally:
        handle.seek(0)
        if os.name=='nt':
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        else:
            fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
        handle.close()

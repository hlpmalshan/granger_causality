"""37K immutable method/data lineage, atomic artifacts and frozen configuration."""
import json
import os
import platform
from pathlib import Path
import numpy as np
import psutil
import pandas as pd
import scipy
from src.stats.scale84_support import frozen_inputs,software_versions,SCREEN_SHA,KERNEL_SHA,METHODS,NETWORKS
from src.stats.oracle_boundary_support import HROOT,ROOT as IROOT
from src.stats.gp_moment_meg_support import unit,file_hash,filesystem_path
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.hybrid_gp_refit import array_hash

ROOT=Path('results/experiment_37k_compute_equivalent_84x155')
C_SHA='1a12ef48e54b25e75f910efcf8843ea9d67f54b555c3c4a30b42bda64a1495c2'
SUPPLIED_KERNEL_SHA='05647e0729b9cefa004aaa34b8ba12e33a264da39a2e8e69426a03d38a5a250b'
STAGES=('stage_0_integrity','stage_1_pilot','stage_2_full_scale','stage_3_aggregation')


class IntegrityFailure(RuntimeError):
    pass


def own_path(path):
    return Path(path).name.startswith(('compact84_','test_compact84_','experiment_37k_'))


def configuration():
    hcfg=json.loads((HROOT/'experiment_config.json').read_text())
    _,_,_,selected=frozen_inputs()
    actual={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__}
    if actual!=hcfg['software']:
        raise IntegrityFailure('Use the frozen 37G/37H numerical environment')
    total=psutil.virtual_memory().total
    core_keys=('M_x','M_y','p','T','nb','known','a0','b0','self_precision','posterior_jitter','Q_scalar','R_scalar',
        'initial_iteration_budget','maximum_iterations','tolerance','n_frequencies','inherited','stability','software')
    files={p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
        if p.suffix in ('.py','.md') and own_path(p)}
    return {**{k:hcfg[k] for k in core_keys},'experiment':'37K_compute_equivalent_84x155',
        'methods':list(METHODS),'networks':list(NETWORKS),'observation_seeds':hcfg['observation_seeds'],
        'C_SHA256':C_SHA,'screen_SHA256':SCREEN_SHA,'kernel_SHA256':KERNEL_SHA,'kernel_matrix':selected['core_kernel'],
        'kernel_hash_resolution':'exact archived 37G matrix; supplied text has a one-character hash difference, recorded rather than substituted',
        'bootstrap_samples':5000,'bootstrap_seed':4079000,'bootstrap_unit':'true network, retaining all three observation replicates',
        'checkpoint_every_iterations':10,'checkpoint_first_iterations':10,'workers':1,'inner_threads':1,
        'computational_variant':'storage_exact',
        'equivalence':{'rtol':1e-10,'atol':1e-11,'require_bitwise_storage_equivalence':True,
            'require_same_support_and_convergence':True,'full84_iterations':2,
            'scope':'converged small cases for all three methods; two full84 IND-DENSE updates; not a completed full84 convergence comparison'},
        'limits':{'wall_seconds':86400,'RAM_bytes':min(32*2**30,int(.85*total)),'physical_RAM_bytes':total,
            'warning_wall_seconds':43200,'warning_RAM_bytes':16*2**30,'disk_reserve_bytes':2*2**30},
        'monitor':{'sampling_interval':1.,'heartbeat_seconds':30.,'psutil_version':psutil.__version__},
        'runtime_projection_iterations':[5,10,20,50,100],
        'active_group_count_definition':'historical 37H count of retained groups with finite positive alpha; no new shrinkage threshold',
        'status_precedence':['original screen failure','GP incremental value lost','absolute estimator degradation','mixed degradation','validated if every requirement passes'],
        'status_precedence_user_approved':True,'geometry_static_gate':'descriptive only; exact C hash and historical oracle reproducibility govern integrity',
        'data_policy':'load exact immutable Phase-1 37I observations and oracle outputs; no regeneration or oracle rerun',
        'estimator_policy':'unchanged 37J arithmetic, updates, tolerances, seeds and full posterior sufficient statistics; in-place RTS buffers and compact content-keyed moment cache',
        'implementation_hashes':{p.as_posix():file_hash(p) for p in sorted(files)}}


def lineage():
    imarker=json.loads((IROOT/'_COMPLETED.json').read_text())
    if imarker['primary_status']!='EXACT_84_DYNAMICALLY_QUALIFIED' or not imarker['all_requested_phases_completed'] or not imarker['historical_noninterference_passed']:
        raise IntegrityFailure('37K requires the completed, dynamically qualified 37I result')
    _,screen,kernel,selected=frozen_inputs()
    hashes=json.loads((IROOT/'historical_input_hashes.json').read_text())
    icfg=json.loads((IROOT/'experiment_config.json').read_text())
    hashes.update(icfg['implementation_hashes'])
    # Pin the original implementation and stopped 37J record as read-only evidence.
    jroot=Path('results/experiment_37j_full_production_84x155')
    jcfg=json.loads((jroot/'experiment_config.json').read_text())
    hashes.update(jcfg['implementation_hashes'])
    for name in ('experiment_config.json','terminal_status.json','progress_status.json'):
        hashes[str(jroot/name)]=file_hash(jroot/name)
    for name in ('_COMPLETED.json','experiment_config.json','phase_1_exact_84x155_oracle/oracle_smoothed_recovery.csv',
        'phase_1_exact_84x155_oracle/exact84_gate.json','execution_report.md','work_unit_resources.csv'):
        path=IROOT/name
        hashes[str(path)]=file_hash(path)
    for n in NETWORKS:
        for rep in range(3):
            prefix=f'oracle_CURRENT_SELECTOR_336_84_{n}_{rep}'
            for name in (prefix,prefix+'_observations'):
                path=IROOT/'artifacts'/(name+'.pkl')
                expected=json.loads(path.with_suffix('.sha256.json').read_text())['SHA256']
                hashes[str(path)]=expected
                hashes[str(path.with_suffix('.sha256.json'))]=file_hash(path.with_suffix('.sha256.json'))
    if file_hash(HROOT/'C_synthetic_meg.npy')!=C_SHA:
        raise IntegrityFailure('Exact 37H C hash changed')
    for path,expected in hashes.items():
        if file_hash(path)!=expected:
            raise IntegrityFailure(f'Historical source or input changed: {path}')
    return hashes,screen,kernel,selected


def inventory(root):
    sources={'AGENTS.md':file_hash('AGENTS.md')}
    for folder in ('src','experiments','tests','docs'):
        sources.update({p.as_posix():file_hash(p) for p in Path(folder).rglob('*')
            if p.suffix in ('.py','.md') and not own_path(p)})
    walk=filesystem_path('results')
    excluded=os.path.normcase(str(filesystem_path(root)))
    results={}
    for parent,dirs,files in os.walk(walk):
        if os.path.normcase(str(parent))==excluded:
            dirs[:]=[]
            continue
        for name in files:
            p=Path(parent)/name
            stat=p.stat()
            results[(Path('results')/os.path.relpath(p,walk)).as_posix()]=[stat.st_size,stat.st_mtime_ns]
    return {'source_SHA256':sources,'result_size_mtime_ns':results}


def initialize(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    for name in STAGES+('artifacts','checkpoints','logs','resources','plots'):
        (root/name).mkdir(exist_ok=True)
    cfg=configuration()
    path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise IntegrityFailure('37K numerical/source configuration mismatch; completed work preserved')
    hashes,screen,kernel,selected=lineage()
    path_hashes=root/'input_hashes.json'
    if path_hashes.exists() and json.loads(path_hashes.read_text())!=hashes:
        raise IntegrityFailure('37K historical lineage changed')
    atomic_json(cfg,path)
    atomic_json(hashes,path_hashes)
    if not (root/'historical_inventory.json').exists():
        atomic_json(inventory(root),root/'historical_inventory.json')
    for source,name in ((screen,'frozen_screen_rule.json'),(kernel,'frozen_kernel.json')):
        target=root/name
        if target.exists() and file_hash(target)!=file_hash(source):
            raise IntegrityFailure('Copied frozen method artifact changed')
        if not target.exists():
            target.write_bytes(source.read_bytes())
    atomic_json({'C_npy_SHA256':C_SHA,'path':str(HROOT/'C_synthetic_meg.npy'),'static_gates_descriptive_only':True},root/'geometry_hash.json')
    atomic_json({'screen_SHA256':SCREEN_SHA,'source':str(screen)},root/'screen_hash.json')
    atomic_json({'kernel_SHA256':KERNEL_SHA,'supplied_hash':SUPPLIED_KERNEL_SHA,'supplied_hash_matches':SUPPLIED_KERNEL_SHA==KERNEL_SHA,
        'resolution':'exact archived matrix checked against 37G configuration and artifact','matrix':selected['core_kernel']},root/'kernel_hash.json')
    atomic_json(software_versions(),root/'software_versions.json')
    atomic_csv([{'path':p,'SHA256':h} for p,h in cfg['implementation_hashes'].items()],root/'source_manifest.csv')
    return cfg,configuration_digest(cfg)


def historical_data(config,network,replicate):
    """Read committed 37I data and oracle output; never simulate or smooth again."""
    icfg=json.loads((IROOT/'_COMPLETED.json').read_text())
    name=f'oracle_CURRENT_SELECTOR_336_84_{network}_{replicate}'
    saved=unit(IROOT,icfg['configuration_digest'],name+'_observations')
    oracle=unit(IROOT,icfg['configuration_digest'],name)
    if oracle['observation_data_SHA256']!=file_hash(IROOT/'artifacts'/(name+'_observations.pkl')):
        raise IntegrityFailure('37I oracle and observation artifact hashes disagree')
    data={key:saved[key] for key in ('A','B','Q','C','R','x','u','y','mask')}
    if data['C'].shape!=(155,84) or data['x'].shape!=(1000,84) or data['y'].shape!=(1000,155):
        raise IntegrityFailure('37I dataset dimensions do not match frozen 37K dimensions')
    if not np.array_equal(data['C'],np.load(HROOT/'C_synthetic_meg.npy',allow_pickle=False)):
        raise IntegrityFailure('37I dataset uses a different observation matrix')
    if not np.array_equal(data['Q'],.5*np.eye(84)) or not np.array_equal(data['R'],.6*np.eye(155)):
        raise IntegrityFailure('Frozen Q/R changed')
    if len(data['A'])!=5 or len(data['B'])!=3 or len(data['u'])!=1000 or saved['observation_seed']!=config['observation_seeds'][str(network)][replicate]:
        raise IntegrityFailure('Frozen lag/input/observation-seed setting changed')
    meta={'network':network,'replicate':replicate,'observation_seed':saved['observation_seed']}
    if saved['audit']['network']!=network:
        raise IntegrityFailure('Historical network seed changed')
    from src.stats.oracle_boundary_metrics import recovery
    reproduced,_,_=recovery(oracle['arrays']['smoothed_mean'],data['x'])
    frame=pd.read_csv(IROOT/'phase_1_exact_84x155_oracle/oracle_smoothed_recovery.csv')
    reference=frame[(frame.network==network)&(frame.replicate==replicate)]
    if len(reference)!=1:
        raise IntegrityFailure('Missing unique per-dataset oracle reference')
    for key,value in reproduced.items():
        if not np.isclose(value,oracle['evaluation']['smoothed'][key],rtol=1e-12,atol=1e-12) or not np.isclose(value,float(reference.iloc[0][key]),rtol=1e-12,atol=1e-12):
            raise IntegrityFailure(f'Loaded data/oracle do not reproduce 37I: {key}')
    values={key:array_hash(np.asarray(data[key])) for key in ('A','B','Q','C','R','x','u','y','mask')}
    return {'data':data,'oracle':oracle['evaluation'],'array_hashes':values,'meta':meta,
        'historical_observation_SHA256':oracle['observation_data_SHA256']}

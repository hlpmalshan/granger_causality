"""Frozen eight-trajectory lineage and strictly read-only 38M inputs."""
from src.utils.ridge38_environment import configure,ROOT,PARENT,CACHE,native
configure()
import copy
import json
from pathlib import Path
from src.stats.gp_moment_meg_support import file_hash
from src.utils.qshrink38_io import atomic_json,atomic_csv,unit
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_io import checkpoint_load
from src.utils.gp_nonvar_model_checkpoint import load_model

ID=('edge_kind','network_seed','replicate','rho_u','target','source','alpha','start_label')


def panel():
    return [dict(edge_kind=kind,network_seed=370102,replicate=1,rho_u=0.,target=15,source=source,
                 alpha=alpha,start_label=start)
            for kind,source in (('MISSED',0),('RETAINED',1))
            for alpha in (0.,1.) for start in ('S0_IND','S2_TRUTH')]


def name(item):
    return f"{item['edge_kind']}_a{round(item['alpha']*1000):04d}_{item['start_label']}"


def historical_name(item):
    return f"FIT_370102r1_r000_{item['edge_kind']}_15_{item['source']:02d}_T1000_PRIMARY_L3_a{round(item['alpha']*1000):04d}_{item['start_label']}"


def read_parent(name_):
    p=PARENT/'artifacts'/(name_+'.pkl')
    if file_hash(p)!=json.loads(p.with_suffix('.sha256.json').read_text())['SHA256']:
        raise ValueError('Historical artifact checksum failed: '+name_)
    cfg=json.loads((PARENT/'experiment_config.json').read_text())
    from src.stats.plik38_resume import unit as historical_unit
    return historical_unit(PARENT,configuration_digest(cfg),name_)


def parent_state(item):
    digest=configuration_digest(json.loads((PARENT/'experiment_config.json').read_text()))
    return load_model(PARENT/'checkpoints'/historical_name(item)/'model.pkl',digest)


def data_and_anchor():
    # DATA/IND were committed during the current 38M numerical revision for
    # this case. Their old digest is verified, never silently migrated.
    return read_parent('DATA_370102r1_r000')['data'],read_parent('IND_370102r1_r000')['param']


def snapshot(root=ROOT):
    root=Path(root)
    for folder in ('artifacts','checkpoints','logs','plots','resources','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    path=root/'historical_38M_hashes.json'
    if not path.exists():
        from src.stats.oracle_boundary_support import exclusive_run
        with exclusive_run(PARENT/'_RUNNING.lock'):
            # The marker is an advisory lock; do not remove or rewrite it.
            saved=json.loads((PARENT/'terminal_status.json').read_text())
            if saved['execution_status']!='PRIORITY_SCREEN_COMPLETE':
                raise ValueError('38N requires the completed 38M priority screen')
            hashes={str(p.relative_to(PARENT)):file_hash(p) for p in PARENT.rglob('*')
                    if p.is_file() and p.name!='_RUNNING.lock'}
            atomic_json(hashes,path)
    verify_parent(root)
    prior=json.loads((PARENT/'priority_execution_config.json').read_text())['priority_panel_members']
    median=[r for r in prior if r['priority_label']=='MEDIAN']
    if {(r['edge_kind'],r['network_seed'],r['replicate'],r['rho_u'],r['target'],r['source']) for r in median}!={
        ('MISSED',370102,1,0.,15,0),('RETAINED',370102,1,0.,15,1)}:
        raise ValueError('Frozen median pair differs from 38N specification')
    for item in panel():
        fit=read_parent(historical_name(item)); state=parent_state(item)
        if fit['row']['n_iterations']!=100 or len(state.history_)!=100:
            raise ValueError('38N requires each exact iteration-100 state')
        # State history includes actual final values; best_accepted may differ.
        if state.history_!=fit['result']['history']:
            raise ValueError('Saved checkpoint history differs from committed fit')
    atomic_csv(panel(),root/'selected_edge_pair.csv')


def verify_parent(root=ROOT):
    expected=json.loads((Path(root)/'historical_38M_hashes.json').read_text())
    actual={str(p.relative_to(PARENT)) for p in PARENT.rglob('*') if p.is_file() and p.name!='_RUNNING.lock'}
    if actual!=set(expected):
        raise ValueError('Historical 38M file inventory changed')
    for relative,sha in expected.items():
        if file_hash(PARENT/relative)!=sha:
            raise ValueError('Historical 38M modified: '+relative)


def configuration(root=ROOT):
    parent=json.loads((PARENT/'experiment_config.json').read_text())
    execution=json.loads((PARENT/'priority_implementation_manifest.json').read_text())
    files=[p for directory in ('src','tests','experiments','docs') for p in Path(directory).rglob('*')
           if p.is_file() and p.suffix in ('.py','.md') and
           (p.name.startswith(('ridge38_','test_ridge38_')) or p.name=='experiment_38n_l3_convergence_geometry.py')]
    return dict(experiment='38N_L3_convergence_geometry',panel=panel(),T=1000,
        max_total_iterations=300,minimum_drift_continuation=50,
        likelihood_window=20,plateau_rolling_threshold=1e-6,plateau_step_threshold=1e-7,
        persistent_drift_threshold=1e-6,confirmation_window=30,confirmation_threshold=1e-7,
        confirmation_consecutive=30,iter100_value_stability_threshold=1e-6,
        original_likelihood_tolerance=1e-7,original_parameter_tolerance=1e-6,original_consecutive=3,
        monotonicity_allowance=1e-8,stability_limit=.995,Q_floor=1e-8,edge_tolerance=1e-12,
        oscillation_sign_reversals=4,oscillation_sign_tolerance='38M 1e-8*max(1,abs(previous likelihood))',
        damping_fraction_threshold=.25,near_stability_radius=.9945,near_stability_count=5,
        numerical_stall_movement=1e-12,
        drift_dominance='largest median normalized A/B/Q; numerical ties rtol=1e-8,atol=1e-15 -> MIXED',
        curvature_steps=[1e-3,3e-3,1e-2],curvature_max_halvings=20,control_seed=38138,
        curvature_coordinates='free A + physical basis-constrained B + diagonal Q; orthonormal TRF basis for random directions',
        descriptive_ridge_ratio_max=.1,curvature_comparison='all three paired valid scales; ratio of median absolute curvatures; control curvature >1e-12; descriptive only',
        parameter_nonuniqueness_threshold=.05,basin_tolerance=2.,
        stageA_missing_blocks='NaN with explicit availability; no replay and no proxy for d_theta',
        primary_precedence='implementation failure > distinct reliable basin > majority oscillation > majority ridge > majority continued ascent > mixed > inconclusive',
        primary_majority='strict majority of eight with evidence in both edge kinds',
        endpoint_reliability='distinct settled basins override reliability; otherwise any original convergence, or two confirmed agreeing plateaus; exactly one plateau provisional',
        permitted_work='Stage A offline; selected saved-state continuation; gated drift/control probes only',
        workers=1,inner_threads=1,aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],limits=parent['limits'],
        parent_config_SHA256=file_hash(PARENT/'experiment_config.json'),
        historical_manifest_SHA256=file_hash(Path(root)/'historical_38M_hashes.json'),
        implementation_hashes={**execution['implementation_hashes'],**{p.as_posix():file_hash(p) for p in files}},
        dependency_hashes=parent['dependency_hashes'])


def initialize(cfg,root=ROOT):
    path=Path(root)/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError('38N numerical/source configuration changed; saved work preserved')
    digest=configuration_digest(cfg)
    atomic_json(cfg,path)
    atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes']),Path(root)/'implementation_manifest.json')
    return digest

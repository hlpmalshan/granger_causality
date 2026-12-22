"""Frozen 38R design and read-only historical lineage."""
from src.utils.prof38_environment import configure,ROOT,PROOT,QROOT,SROOT,PARENTS
configure()
import copy
import json
from pathlib import Path
import numpy as np
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash
from src.ssm.geom38_map import Layout,valid
from src.ssm.prof38_model import likelihood


def endpoint(alpha,start='S2_TRUTH'):
    return dict(kind='ENDPOINT',alpha=float(alpha),start_label=start,level=3,
        network_seed=370102,replicate=1,rho_u=0.,target=15,source=0,T=1000)


STEPS=(.02,.04,.08)


def center(level):
    return dict(endpoint(1.),kind='CENTER',level=level)


def profiles():
    return [dict(endpoint(1+sign*h),kind='PROFILE',level=level,h=h,sign=sign)
        for level in range(4) for sign in (1,-1) for h in STEPS]


def predecessor(item):
    """Only the nearest completed point on the same level and signed branch."""
    i=STEPS.index(item['h'])
    return center(item['level']) if i==0 else dict(item,h=STEPS[i-1],alpha=1+item['sign']*STEPS[i-1])


def name(item):
    return f"{item['kind']}_{item['start_label']}_a{round(item['alpha']*10000):05d}_N{item['level']}"


def snapshot(root):
    root=Path(root)
    for folder in ('artifacts','checkpoints','plots','logs','resources','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    path=root/'historical_file_inventory.json'
    if not path.exists():
        atomic_json({label:{str(p.relative_to(parent)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,SHA256=file_hash(p))
            for p in parent.rglob('*') if p.is_file()} for label,parent in PARENTS.items()},path)
    verify_parents(root)


def verify_parents(root):
    saved=json.loads((Path(root)/'historical_file_inventory.json').read_text())
    for label,parent in PARENTS.items():
        actual={str(p.relative_to(parent)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,SHA256=file_hash(p))
            for p in parent.rglob('*') if p.is_file()}
        if actual!=saved[label]:raise ValueError(label+' historical inventory/metadata changed')
    manifest=Path(root)/'historical_state_manifest.json'
    if manifest.exists():
        for r in json.loads(manifest.read_text())['source_files']:
            if file_hash(r['path'])!=r['SHA256']:raise ValueError('Historical input content changed: '+r['path'])


def configuration(root):
    parent=json.loads((QROOT/'experiment_config.json').read_text())
    own=[p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and (p.name.startswith(('prof38_','test_prof38_')) or p.name=='experiment_38r_aligned_profile_information_geometry.py')]
    return dict(experiment='38R_aligned_profile_information_geometry_rerun',case=endpoint(1.),p=5,
        initial_reference='REF_IND',jitter='NO_JITTER',acceleration_budget=650,profile_budgets={"1":200,"2":250,"3":400},center_budget=50,
        anderson_memory=3,numerical_failure_retry_memory=5,verification_sweeps=5,
        reference_residual=1e-5,reference_block_change=1e-5,reference_loglik=1e-8,edge_tolerance=1e-12,
        curvature_steps=list(STEPS),nesting_tolerance=.01,curvature_spread=.10,curvature_spread_definition='(max-min)/abs(median); all three positive and spread <=0.10; nonpositive estimates retained',
        curvature_estimator='median across all three validated steps',endpoint_tolerance=2.,strong_loss=.1,moderate_loss=.3,
        basin_gate='Imported stationary 38S S2 pair; exact final 38P S0 states; never replace S2',
        compensation_reporting='Signed observation and sequential nuisance losses / complete curvature; largest positive fraction, ties inconclusive; B vs Q not separately identified',
        precedence='checkpoint failure; stationary multiple basins; basin incomplete; nesting failure; complete unreliability; consistent full nonpositive curvature; required profile unreliability; retention classification',
        workers=1,inner_threads=1,limits=parent['limits'],aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],
        parent_digest=configuration_digest(parent),P_digest=parent['parent_digest'],S_digest=configuration_digest(json.loads((SROOT/'experiment_config.json').read_text())),
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own},**{p:file_hash(p) for p in ('src/ssm/end38_continuation.py','src/stats/end38_rates.py')}},dependency_hashes={**parent['dependency_hashes'],str(ROOT/'_dependencies/threadpoolctl.py'):file_hash(ROOT/'_dependencies/threadpoolctl.py')})


def initialize(root,cfg):
    root=Path(root);path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError('38R frozen numerical/source configuration changed; work preserved')
    atomic_json(cfg,path);digest=configuration_digest(cfg)
    atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes'],
        likelihood='38Q evaluate: fixed REF_IND, NO_JITTER',map='Exact posterior moments plus existing conditional normal-equation M-step',
        stationary_verification='Five consecutive undamped ordinary sweeps; physical A/Theta/diagQ residual and physical B changes',
        complete_reference='Historical conditional complete-data profile, 995 transitions; observed EM uses 999 transitions',
        profile_levels=['N0_FIXED','N1_TARGET_RECURRENT','N2_TARGET_FULL','N3_FULL_MODEL']),root/'implementation_manifest.json')
    return digest


def import_states(root,cfg,digest):
    from src.stats.prof38_imports import import_states as load
    return load(root,cfg,digest)

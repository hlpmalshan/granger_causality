"""Frozen 39A identities, approved budgets and immutable historical lineage."""
from src.utils.topo39_environment import configure,ROOT,TROOT,PARENTS
configure()
import json
from pathlib import Path
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash

FORWARD=(.3125,.375,.4375,.5,.625,.75,.875,1.)
BACKWARD=(.875,.75,.625,.5,.4375,.375,.3125,.25)
DIRECT=(.875,.75,.625,.5,.375,.25,.125,0.)
LOCAL={'LOCAL_TRUTH_LOWER':(.98,.96,.92),'LOCAL_TRUTH_UPPER':(1.02,1.04,1.08)}


def alpha_code(alpha):return f'{round(alpha*100000):06d}'
def point_key(branch,phase,alpha):return f'POINT_{branch}_{phase}_a{alpha_code(alpha)}'
def name(item):return f"FIT_{item['branch']}_{item['phase']}_{item['sequence']:04d}_a{alpha_code(item['alpha'])}"


def job(branch,phase,alpha,seed,older,sequence,budget,role):
    return dict(kind='SOLVE_'+str(sequence),branch=branch,start_label=branch+'_'+phase,phase=phase,alpha=float(alpha),
        seed_key=seed,older_key=older,sequence=sequence,budget=budget,role=role,level=3,
        network_seed=370102,replicate=1,rho_u=0.,target=15,source=0,T=1000)


def inventory():
    records={}
    for label,parent in PARENTS.items():
        rows={}
        for p in parent.rglob('*'):
            if p.is_file():
                info=p.stat();rows[str(p.relative_to(parent))]=dict(size=info.st_size,mtime_ns=info.st_mtime_ns,SHA256=file_hash(p))
        records[label]=rows
    return records


def snapshot(root):
    root=Path(root)
    for folder in ('artifacts','checkpoints','plots','logs','resources','_cache/logs','_cache/resources'):(root/folder).mkdir(parents=True,exist_ok=True)
    path=root/'historical_file_inventory.json'
    if path.exists():verify_parents(root)
    else:atomic_json(inventory(),path)


def verify_parents(root):
    saved=json.loads((Path(root)/'historical_file_inventory.json').read_text());actual=inventory()
    for label in PARENTS:
        if actual[label]!=saved[label]:raise ValueError(label+' historical output contents or metadata changed')


def configuration(root):
    parent=json.loads((TROOT/'experiment_config.json').read_text())
    own=[p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*') if p.is_file() and p.suffix in ('.py','.md')
        and (p.name.startswith(('topo39_','test_topo39_')) or p.name=='experiment_39a_high_likelihood_multibasin_structure.py')]
    return dict(experiment='39A_high_likelihood_multibasin_structure',case=dict(parent['case'],M_x=20,M_y=40,q=20,TRF_basis_functions=4),
        initial_reference='REF_IND',jitter='NO_JITTER',forward_targets=list(FORWARD),backward_targets=list(BACKWARD),direct_targets=list(DIRECT),
        local_targets={k:list(v) for k,v in LOCAL.items()},high_budget=500,direct_budget=400,inserted_budget=400,retry_budget=400,
        local_budget=350,local_helper_budget=350,local_retry_budget=350,minimum_global_step=.03125,local_helper_step=.01,
        anderson_memory=3,numerical_failure_retry_memory=5,verification_sweeps=5,reference_residual=1e-5,
        reference_block_change=1e-5,reference_loglik=1e-8,edge_tolerance=1e-12,spectral_radius_limit=.995,
        same_solution_loglik=.1,same_solution_distance=1e-3,material_basin_gap=2.,
        clustering='Descending likelihood then immutable solution id; first completely compatible cluster; max of both directional 38T distances',
        direct_persistence='D1 plus at least one lower alpha in a cluster separate from every other available same-alpha family',
        local_jump='Same-alpha complete-link cluster co-membership with known lower solutions; unavailable comparisons explicitly unassessed',
        connectivity='Contiguous endpoint-anchored paths overlap at a common alpha and ALL overlaps satisfy same-solution criteria',
        precedence='reference/config failure; high connected and locally safe; high hysteresis; opposing minimum-step gap; persistent direct branch; inconclusive',
        workers=1,inner_threads=1,limits=parent['limits'],aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],
        T_digest=configuration_digest(parent),S_digest=parent['S_digest'],
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own}},
        dependency_hashes={**parent['dependency_hashes'],str(ROOT/'_dependencies/threadpoolctl.py'):file_hash(ROOT/'_dependencies/threadpoolctl.py')})


def initialize(root,cfg):
    root=Path(root);path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError('39A frozen source/numerical configuration changed; checkpoints preserved')
    digest=configuration_digest(cfg);atomic_json(cfg,path)
    atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes'],optimizer='Unchanged 38S end38_continuation',
        likelihood='Unchanged prof38_model / align38_model REF_IND / NO_JITTER',new_operation='Secant initialization and adaptive branch continuation',
        no_new_estimator=True,no_downstream_inference=True),root/'implementation_manifest.json')
    return digest


def import_states(root,cfg,digest):
    from src.stats.topo39_imports import import_states as load
    return load(root,cfg,digest)

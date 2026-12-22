"""38A-R provenance, exact parent reuse and immutable experiment configuration."""
import json
from pathlib import Path
import numpy as np
import psutil
from src.utils.restart38_environment import ROOT,CACHE,PARENT,OPT_PARENT
from src.stats.opt38_support import parent_configuration,parent_unit,identify_hard_case
from src.stats.bq38_support import CELLS,CELL_CODES,METHODS,NETWORKS,REGRESSION
from src.ssm.restart38_model import strict_converged,extension_gate
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.stats.gp_moment_meg_support import file_hash,unit
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.utils.restart38_paging import POLICY

STAGES=('stage_0_inventory','stage_1_kalman_rts_validation','stage_2_solver_benchmark',
    'stage_3_parallelism_benchmark','stage_4_production_completion','stage_5_aggregation')
LEGACY_STAGES=('stage_0_regression','stage_1_pilot','stage_2_full_ablation','stage_3_aggregation')


def own_path(path):
    return Path(path).name.startswith(('restart38_','test_restart38_','experiment_38a_r_'))


def configuration():
    old=parent_configuration()
    import threadpoolctl
    if threadpoolctl.__version__!='3.6.0':
        raise ValueError('38A-R requires its pinned threadpoolctl 3.6.0 helper')
    files=[p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
        if p.suffix in ('.py','.md') and own_path(p)]
    physical=psutil.virtual_memory().total
    return {**old,'experiment':'38A_R_optimized_restart','implementation_hashes':{p.as_posix():file_hash(p) for p in sorted(files)},
        'parent_38A_digest':configuration_digest(old),
        'parent_38A_config_SHA256':file_hash(PARENT/'experiment_config.json'),
        'parent_OPT_completion_SHA256':file_hash(OPT_PARENT/'_COMPLETED.json'),
        'parent_OPT_config_SHA256':file_hash(OPT_PARENT/'experiment_config.json'),
        'parent_OPT_decision_SHA256':file_hash(OPT_PARENT/'decision_summary.json'),
        'convergence':dict(A=1e-4,alpha=1e-4,estimated_B=1e-4,estimated_Q=1e-4,observed_likelihood=1e-6),
        'standard_max_iterations':1200,'extended_max_iterations':1600,
        'extension':dict(window=50,endpoint_reduction=.05,log_slope_negative=True,excursion_window=20,excursion_ratio=1.25),
        'solvers':['DENSE_HISTORICAL','BLOCK_FILTER_DENSE_RTS','BLOCK_FILTER_STRUCTURED_RTS'],
        'solver_validation':dict(rtol=1e-9,atol=1e-10,statistics_relative=1e-9,likelihood_absolute=1e-8,
            one_iteration_relative=1e-9,multi_iterations=20,multi_relative=1e-8),
        'benchmark':dict(warmup_E_steps=5,timed_E_steps=20,minimum_solver_speedup=1.10,worker_candidates=[1,2,4],
            parallel_task_target_seconds=30.,parallel_efficiency_min=.65,material_throughput_speedup=1.10,
            safety_sample_seconds=5.,paging_warmup_seconds=10.,sustained_paging_samples=3),
        'aggregate_RAM_limit_bytes':int(.70*physical),'checkpoint_every_iterations':10,
        'resource_safety':dict(POLICY),
        'monitor':dict(sample_interval=5.,heartbeat_seconds=60.,independent_safety_interval=.5),
        'inner_threads':1,'threadpoolctl_version':threadpoolctl.__version__,
        'production_forbidden_optimizers':['relaxed_alpha','rank_patience','INNER5','INNER10','SQUAREM','Anderson','warm_BQ'],
        'historical_innovation_jitter_correction_user_approved':True,
        'q20_infrastructure_only':True}


def initialize(root=ROOT,cache=CACHE):
    root,cache=Path(root),Path(cache)
    if any(root.resolve().is_relative_to(p.resolve()) or cache.resolve().is_relative_to(p.resolve()) for p in (PARENT,OPT_PARENT)):
        raise ValueError('Restart outputs/cache must not modify either parent experiment')
    config=configuration()
    digest=configuration_digest(config)
    for directory in (*STAGES,*LEGACY_STAGES,'resources','checkpoints','logs','plots','artifacts'):
        (root/directory).mkdir(parents=True,exist_ok=True)
        (cache/digest[:16]/directory).mkdir(parents=True,exist_ok=True)
    path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError('38A-R source/numerical configuration mismatch; checkpoints preserved')
    atomic_json(config,path)
    historical=json.loads((PARENT/'historical_input_hashes.json').read_text())
    for path,sha in historical.items():
        if file_hash(path)!=sha:
            raise ValueError('Frozen historical input changed: '+path)
    atomic_json(historical,root/'historical_input_hashes.json')
    atomic_csv([dict(path=p,SHA256=h) for p,h in config['implementation_hashes'].items()],root/'source_manifest.csv')
    for name in ('frozen_screen_rule.json','frozen_kernel.json'):
        source=PARENT/name
        target=root/name
        if target.exists() and file_hash(target)!=file_hash(source):
            raise ValueError('Frozen method artifact changed')
        if not target.exists():
            target.write_bytes(source.read_bytes())
    ledger=root/'parent_lineage.json'
    if not ledger.exists():
        paths=[]
        for parent in (PARENT,OPT_PARENT):
            for path in parent.rglob('*'):
                if path.is_file() and not path.name.endswith('.lock'):
                    paths.append(dict(path=str(path),SHA256=file_hash(path)))
        atomic_json(dict(parents=[str(PARENT),str(OPT_PARENT)],files=paths),ledger)
    return config,digest,cache/digest[:16]


def verify_parents(root):
    ledger=json.loads((Path(root)/'parent_lineage.json').read_text())
    for row in ledger['files']:
        if file_hash(row['path'])!=row['SHA256']:
            raise ValueError('Read-only parent changed: '+row['path'])
    return True


def parent_prefix(cell,network,replicate,scope='primary'):
    if cell=='BKNOWN_QKNOWN':
        scope='regression' if (network,replicate)==REGRESSION else 'historical'
    return f'{scope}_{CELL_CODES[cell]}_{network}_{replicate}'


def eligible_parent(name,cell,q_start=.5):
    if q_start!=.5:
        return None
    path=PARENT/'artifacts'/(name+'.pkl')
    if not path.exists():
        return None
    fit=parent_unit(name)
    if not fit.get('converged') or not strict_converged(fit['last_iteration'],cell.startswith('BEST_'),cell.endswith('QEST')):
        return None
    for key in ('A','B','Q','state_mean','filtered_state_mean'):
        if not np.all(np.isfinite(fit[key])):
            raise ValueError('Invalid historical scientific fit: '+name)
    if not np.all(np.diag(fit['Q'])>0) or not np.array_equal(fit['Q'],np.diag(np.diag(fit['Q']))):
        raise ValueError('Invalid historical diagonal Q: '+name)
    return fit


def inventory(root):
    rows=[]
    for n in NETWORKS:
        for rep in range(3):
            for cell in CELLS:
                prefix=parent_prefix(cell,n,rep)
                for method in METHODS:
                    name=prefix+'_'+method+'_fit'
                    fit=eligible_parent(name,cell)
                    pointer=PARENT/'checkpoints'/(name+'.pkl.model.json')
                    rows.append(dict(network=n,replicate=rep,cell=cell,method=method,name=name,
                        disposition='REUSE_VALID_FIT' if fit else 'RESUME_PARENT_CHECKPOINT' if pointer.exists() else 'NEW_FIT',
                        parent_path=str(PARENT/'artifacts'/(name+'.pkl')) if fit else str(pointer) if pointer.exists() else '',
                        parent_hash=file_hash(PARENT/'artifacts'/(name+'.pkl')) if fit else file_hash(pointer) if pointer.exists() else '',
                        configuration_digest=configuration_digest(parent_configuration()),n_iter=fit['n_iter'] if fit else None))
    atomic_csv(rows,Path(root)/STAGES[0]/'fit_inventory.csv')
    hard=identify_hard_case()
    declared=json.loads((OPT_PARENT/'hard_case_identification.json').read_text())
    if hard['state_SHA256']!=declared['state_SHA256'] or hard['meta']!=declared['meta']:
        raise ValueError('Parent hard-case identities disagree')
    point=load_model(PARENT/'checkpoints'/(hard['name']+'.pkl'),configuration_digest(parent_configuration()))
    hard['adaptive_extension_gate']=extension_gate(point.history_,point.estimate_B_,point.estimate_Q_)
    hard['authoritative_start_iteration']=1200
    atomic_json(hard,Path(root)/STAGES[0]/'hard_case.json')
    return rows,hard

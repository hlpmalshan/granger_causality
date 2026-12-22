"""Frozen scientific settings, three read-only parents and the common RAW state."""
import json
from pathlib import Path
import numpy as np
from src.utils.qshrink38_environment import ROOT,CACHE,RESTART
from src.utils.restart38_environment import PARENT,OPT_PARENT
from src.stats.opt38_support import parent_configuration,parent_unit
from src.stats.gp_moment_meg_support import file_hash,unit as read_unit
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.gp_nonvar_model_checkpoint import load_model,save_model
from src.utils.qshrink38_io import atomic_json,atomic_csv
from src.ssm.qshrink38_covariance import CANDIDATES

GEOMETRY_ROOT=Path('results/experiment_37i_oracle_dynamic_observability_boundary')
STAGES=('stage_0_inventory','stage_1_shrinkage_unit_tests','stage_2_hard_case_screen',
    'stage_3_from_scratch_validation','stage_4_untouched_confirmation','stage_5_current_38A_completion',
    'stage_6_covariance_scaling','stage_7_latent_scale_proxy','stage_8_trf_readiness','stage_9_aggregation')
PARENTS=(PARENT,OPT_PARENT,RESTART)
HARD_NAME='primary_C11_370106_0_IND-DENSE_fit'


def common_checkpoint():
    paths=[]
    for path in (RESTART/'checkpoints').glob(HARD_NAME+'.iteration_*.pkl'):
        iteration=int(path.name.split('.iteration_')[1].split('_')[0])
        if 550<=iteration<=650:
            paths.append((abs(iteration-600),iteration,path.name,path))
    if not paths:
        raise ValueError('No verified common RAW checkpoint in iterations 550..650')
    return min(paths)[-1]


def parent_record(folder):
    cfg=json.loads((Path(folder)/'experiment_config.json').read_text())
    if folder==OPT_PARENT:
        # The completed pilot retained its original config and installed an
        # audited loader-only operational manifest. Honor that existing API.
        from src.stats.opt38_support import configuration as optimization_configuration
        if optimization_configuration(folder)!=cfg:
            raise ValueError('Optimization-pilot lineage mismatch')
        return cfg
    for path,sha in cfg.get('implementation_hashes',{}).items():
        # The 38A operational repair supplies its exact current manifest.
        if folder==PARENT:
            break
        if file_hash(path)!=sha:
            raise ValueError('Read-only parent implementation changed: '+path)
    return cfg


def parent_inventory():
    rows=[]
    for parent in PARENTS:
        for path in sorted(parent.rglob('*')):
            if path.is_file() and not path.name.endswith('.lock'):
                stat=path.stat()
                rows.append(dict(path=str(path),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns))
    return rows


def configuration():
    old=parent_configuration()
    r=parent_record(RESTART); parent_record(OPT_PARENT)
    import threadpoolctl
    if threadpoolctl.__version__!=r['threadpoolctl_version']:
        raise ValueError('QSHRINK requires the validated parent threadpoolctl version')
    from src.stats.qshrink38_scaling import proxy_inventory
    selected=json.loads((RESTART/'selected_solver.json').read_text())
    workers=json.loads((RESTART/'selected_worker_count.json').read_text())
    if selected['solver']!='BLOCK_FILTER_STRUCTURED_RTS' or workers['workers']!=2:
        raise ValueError('38A-QSHRINK requires the already validated structured solver / two-worker selection')
    source=common_checkpoint()
    files=[p for directory in ('src','experiments','tests','docs') for p in Path(directory).rglob('*')
        if p.suffix in ('.py','.md') and (p.name.startswith(('qshrink38_','test_qshrink38_')) or p.name=='experiment_38a_qshrink.py')]
    return {**old,'experiment':'38A_QSHRINK','maximum_iterations':1600,
        'implementation_hashes':{p.as_posix():file_hash(p) for p in sorted(files)},
        'parent_configs':{str(p):file_hash(p/'experiment_config.json') for p in PARENTS},
        'parent_R_digest':configuration_digest(r),'common_start_source':str(source),'common_start_SHA256':file_hash(source),
        'solver':'BLOCK_FILTER_STRUCTURED_RTS','workers':2,'inner_threads':1,'checkpoint_every_iterations':10,
        'threadpoolctl_version':threadpoolctl.__version__,'proxy_inputs':proxy_inventory(),
        'aggregate_RAM_limit_bytes':r['aggregate_RAM_limit_bytes'],'resource_safety':r['resource_safety'],
        'candidates':list(CANDIDATES),'N_eff_policy':'historical T-1 transitions; user-approved 999 at T=1000',
        'likelihood_stop':'historical relative observed-likelihood change <1e-6; absolute change also reported',
        'selection':dict(recovery_relative_limit=.05,AUPRC_absolute_limit=.02,gross_likelihood_relative_decline=.01,
            reference_order=['active_RMSE','B_RMSE','smoothed_state_MSE','active_spectral_gc_NRMSE'],
            preference='comparable adaptive methods first, then least median lambda, then OAS, RBLW, fixed IDs',
            collapse_pathology='repeated floor, or 25-iteration ratio warning plus final ratio<0.05 and final Q change>=1e-4; user approved',
            confirmation='one primary frozen before confirmation; no post-confirmation reselection',
            confirmation_replicates=[0,1,2],confirmation_strictly_lower_convergence_failure_rate=True),
        'scale':dict(dimensions=[20,40,60,84],samples=[250,500,1000],scenarios=['S0','S1','S2'],replicates=200,
            base_seed=3883000,permutation_seed=3883100,relative_comparable=.05,minimum_comparable_fraction=2/3,
            S2_max_relative_degradation=.10,S2_lambda_saturation_fraction=.90,overshrink_spread_limit=.75),
        'proxy':dict(requested_dimensions=[20,40,60,84],caps=[400,200,50,10],geometry_tie='smaller frozen dimension',
            one_preexisting_37I_network_per_dimension=True,large_dimensions_serial=True),
        'numerical_sphericity':'D <= 64*float64-epsilon*max(s2,s1^2/d), evaluated after scaling S by max abs entry',
        'Q_update':'full posterior innovation covariance; exact requested finite-d OAS/RBLW; final model diagonal only',
        'Q_floor':1e-8,'trace_policy':'preserve before the historical numerical floor; report every floor-induced trace increment',
        'source_lineage':{'36B_finite_p_OAS':file_hash('src/stats/joint_edge_geometry.py'),
            '31G_fixed_shrinkage':file_hash('src/ssm/em_varx_p_known_c_shrinkage.py')}}


def initialize(root=ROOT,cache=CACHE):
    root,cache=Path(root),Path(cache)
    if any(root.resolve().is_relative_to(p.resolve()) or cache.resolve().is_relative_to(p.resolve()) for p in PARENTS):
        raise ValueError('Shrinkage outputs/cache must be outside all read-only parents')
    cfg=configuration(); digest=configuration_digest(cfg)
    path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError('38A-QSHRINK source/numerical configuration mismatch; existing checkpoints preserved')
    for name in (*STAGES,'resources','checkpoints','logs','plots','artifacts',
                 'stage_0_regression','stage_1_pilot','stage_2_full_ablation','stage_3_aggregation'):
        (root/name).mkdir(parents=True,exist_ok=True)
        (cache/digest[:16]/name).mkdir(parents=True,exist_ok=True)
    atomic_json(cfg,path)
    atomic_csv([dict(path=p,SHA256=h) for p,h in cfg['implementation_hashes'].items()],root/'source_manifest.csv')
    if not (root/'parent_inventory.json').exists():
        atomic_json(parent_inventory(),root/'parent_inventory.json')
    for name in ('frozen_screen_rule.json','frozen_kernel.json'):
        target=root/name; source=PARENT/name
        if target.exists() and file_hash(target)!=file_hash(source):
            raise ValueError('Frozen kernel/screen changed')
        if not target.exists():
            target.write_bytes(source.read_bytes())
    historical=root/'historical_input_hashes.json'
    if not historical.exists():
        historical.write_bytes((PARENT/'historical_input_hashes.json').read_bytes())
    pointer=root/'checkpoints/COMMON_START.pkl.model.json'
    if not pointer.exists():
        model=load_model(cfg['common_start_source'],cfg['parent_R_digest'])
        if not 550<=model.n_iter_<=650 or model.cell_!='BEST_QEST' or model.active_sources is not None:
            raise ValueError('Incorrect RAW common-start identity')
        save_model(model,root/'checkpoints/COMMON_START.pkl',digest)
        atomic_json(dict(source=cfg['common_start_source'],SHA256=cfg['common_start_SHA256'],iteration=model.n_iter_,
            source_configuration_digest=cfg['parent_R_digest'],N_eff=model.history_[-1]['N_eff']),root/STAGES[0]/'common_start.json')
    atomic_csv([dict(parent=str(p),configuration_SHA256=file_hash(p/'experiment_config.json')) for p in PARENTS],root/STAGES[0]/'parent_lineage.csv')
    return cfg,digest,cache/digest[:16]


def verify_parents(root):
    if json.loads((Path(root)/'parent_inventory.json').read_text())!=parent_inventory():
        raise ValueError('Read-only parent artifact metadata changed')
    return True


def load_parent(name,root=PARENT):
    cfg=json.loads((Path(root)/'experiment_config.json').read_text())
    return read_unit(root,configuration_digest(cfg),name)

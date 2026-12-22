"""38A frozen 37G lineage, configuration and immutable work units."""
import json
import os
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import psutil
import scipy
from src.stats.scale84_support import frozen_inputs,SCREEN_SHA,KERNEL_SHA
from src.stats.gp_moment_meg_support import unit,file_hash,filesystem_path
from src.utils.gp_nonvar_io import atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.hybrid_gp_refit import array_hash
from src.utils.bq38_environment import RESULTS_ROOT
from src.utils.bq38_relocation import compatible_configuration

ROOT=RESULTS_ROOT
GROOT=Path('results/experiment_37g_kernel_tempered_hybrid_gp')
STAGES=('stage_0_regression','stage_1_pilot','stage_2_full_ablation','stage_3_aggregation')
CELLS=('BKNOWN_QKNOWN','BEST_QKNOWN','BKNOWN_QEST','BEST_QEST')
CELL_CODES=dict(zip(CELLS,('C00','C10','C01','C11')))
METHODS=('IND-DENSE','IND-HARD-REFIT','G2_TDC_025')
NETWORKS=(370106,370107,370108)
REGRESSION=(370106,0)


class IntegrityFailure(RuntimeError):
    pass


def own_path(path):
    return Path(path).name.startswith(('bq38_','test_bq38_','experiment_38a_'))


def configuration(root=ROOT):
    return compatible_configuration(_current_configuration(),root)


def _current_configuration():
    old,_,_,kernel=frozen_inputs()
    actual=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__)
    if actual!=old['software']:
        raise IntegrityFailure('38A requires the frozen 37G numerical software versions')
    files={p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
           if p.suffix in ('.py','.md') and own_path(p)}
    total=psutil.virtual_memory().total
    inherited=('M_x','M_y','T','p','nb','a0','b0','self_precision','posterior_jitter','Q_scalar','R_scalar',
        'inherited','initial_iteration_budget','maximum_iterations','tolerance','n_frequencies','stability','software')
    return {**{k:old[k] for k in inherited},'experiment':'38A_gpA_estimated_BQ',
        'methods':list(METHODS),'cells':list(CELLS),'cell_codes':CELL_CODES,'networks':list(NETWORKS),
        'observation_seeds':{str(n):old['C1_noise'][str(n)] for n in NETWORKS},
        'known_all_cells':['C','R'],'kernel_matrix':kernel['core_kernel'],'kernel_SHA256':KERNEL_SHA,'screen_SHA256':SCREEN_SHA,
        'B_initialization':'zero in every estimated-B fit, including restricted refits',
        'Q_initialization':.5,'B_update':'one conditional Gaussian moment solve; no B prior or tuning',
        'B_machine_ridge':'only if Cholesky fails or condition >= 1/float64 epsilon; 1e-10*trace(S_UU)/d_U',
        'Q_update':'section 22 point-A/B expected residual; full latent second moments; no extra q(A) trace',
        'Q_floor':1e-8,'repeated_floor_definition':'floor active in at least two outer iterations; flag only',
        'Q_source_SD_ddof':0,'update_order':'estimated cells: A,alpha,B,Q,stability,conditional objective,final smoother,convergence',
        'C00_order':'exact inherited 37G A,stability,alpha,conditional objective,final smoother,convergence',
        'convergence':{'A':1e-4,'alpha':1e-4,'observed_likelihood':1e-4,'estimated_B':1e-4,'estimated_Q':1e-4},
        'regression_dataset':list(REGRESSION),'regression_tolerance':{'rtol':1e-10,'atol':1e-11,'discrete_decisions_exact':True},
        'initialization_diagnostic':{'dataset':list(REGRESSION),'cell':'BEST_QEST','Q_starts':[.25,1.],
            'methods':'complete three-method pipeline and cell-specific screen for each start','relative_limit':.05,
            'failure_policy':'report sensitivity failure; primary pilot continuation uses only primary fits; no start replaces primary'},
        'new_production_fits':81,'regression_fits':3,'initialization_diagnostic_fits':6,'progress_total_new_fits':90,
        'production_results':108,'workers':1,'inner_threads':1,'checkpoint_every_iterations':1,
        'bootstrap_samples':5000,'bootstrap_seed':3881000,'bootstrap_unit':'network cluster; retain all three observation replicates',
        'bootstrap_interpretation':'descriptive paired metric intervals only; no parameter covariance inference',
        'status_precedence':['numerical failure','screen failure','lost GP incremental value','robust','B/Q/interaction attribution','mixed'],
        'material_degradation':{'active_RMSE_ratio':1.25,'lag_shape_ratio':1.25,'spectral_NRMSE_ratio':1.25,'correlation_loss':.03},
        'effect_dominance':'adverse B or Q main effect at least the other metric by metric across active/lag/spectral/correlation; at least one strict',
        'interaction_attribution':'both single-estimation cells within absolute limits; adverse interaction makes at least one primary metric cross its fixed limit although additive prediction passes',
        'protocol_clarifications_user_approved':True,
        'limits':{'wall_seconds':old['limits']['wall_seconds'],'RAM_bytes':min(old['limits']['RAM_bytes'],int(.85*total)),
            'historical_RAM_bytes':old['limits']['RAM_bytes'],'physical_RAM_bytes':total,'disk_reserve_bytes':2*2**30},
        'monitor':{'sample_interval':1.,'heartbeat_seconds':30.,'psutil_version':psutil.__version__,'safety':'fresh process-tree measurements independent of telemetry'},
        'implementation_hashes':{p.as_posix():file_hash(p) for p in sorted(files)}}


def historical_lineage():
    old,screen,kernel,selected=frozen_inputs()
    digest=configuration_digest(old)
    hashes=dict(old['implementation_hashes'])
    for name in ('experiment_config.json','_COMPLETED.json','execution_report.md','frozen_37f_screen_rule.json',
                 'phase_1b_full_development/selected_kernel.json','phase_2_confirmation/config.json',
                 'phase_2_confirmation/fit_summary.csv','phase_2_confirmation/support_recall.csv'):
        path=GROOT/name
        hashes[str(path)]=file_hash(path)
    for network in NETWORKS:
        for rep in range(3):
            names=[f'CONF_data_{network}_{rep}',f'CONF_support_{network}_{rep}',
                f'CONF_{network}_{rep}_IND-DENSE',f'CONF_{network}_{rep}_IND-DENSE_evaluation',
                f'CONF_{network}_{rep}_IND-HARD-REFIT',f'CONF_{network}_{rep}_WINNING-KERNEL-HYBRID',
                f'CONF_truth_spectrum_{network}']
            for name in names:
                path=GROOT/'artifacts'/(name+'.pkl')
                sha=json.loads(path.with_suffix('.sha256.json').read_text())['SHA256']
                hashes[str(path)]=sha
                hashes[str(path.with_suffix('.sha256.json'))]=file_hash(path.with_suffix('.sha256.json'))
    for path,expected in hashes.items():
        if file_hash(path)!=expected:
            raise IntegrityFailure('Historical source/input changed: '+path)
    return hashes,old,digest,screen,kernel


def load_historical_data(network,rep):
    old=json.loads((GROOT/'experiment_config.json').read_text())
    value=unit(GROOT,configuration_digest(old),f'CONF_data_{network}_{rep}')
    data=value['data']
    if data['C'].shape!=(40,20) or data['x'].shape!=(1000,20) or data['y'].shape!=(1000,40):
        raise IntegrityFailure('Historical confirmation dimensions changed')
    if not np.array_equal(data['Q'],.5*np.eye(20)) or not np.array_equal(data['R'],.6*np.eye(40)):
        raise IntegrityFailure('Frozen true Q/R changed')
    if value['audit']['observation_seed']!=old['C1_noise'][str(network)][rep]:
        raise IntegrityFailure('Observation seed does not match historical manifest')
    return value


def historical_fit(network,rep,method):
    old=json.loads((GROOT/'experiment_config.json').read_text())
    digest=configuration_digest(old)
    label='WINNING-KERNEL-HYBRID' if method=='G2_TDC_025' else method
    fit=unit(GROOT,digest,f'CONF_{network}_{rep}_{label}')
    if not fit['converged']:
        raise IntegrityFailure('Historical C00 fit was not converged')
    if method=='G2_TDC_025' and fit['model'].kernel_method_!='G2_TDC_025':
        raise IntegrityFailure('Historical winning-kernel mapping changed')
    return fit


def historical_snapshot():
    """Hash old sources and record old result paths; future additions are allowed.

    Noninterference concerns pre-existing historical records. Legitimate new
    experiments must not make an older paused study fail merely by existing.
    """
    source={'AGENTS.md':file_hash('AGENTS.md')}
    for folder in ('src','experiments','tests','docs'):
        source.update({p.as_posix():file_hash(p) for p in Path(folder).rglob('*')
            if p.suffix in ('.py','.md') and not own_path(p)})
    result={}
    target=os.path.normcase(str(filesystem_path(ROOT)))
    for parent,dirs,files in os.walk(filesystem_path('results')):
        if os.path.normcase(str(parent))==target:
            dirs[:]=[]
            continue
        for name in files:
            path=Path(parent)/name
            stat=path.stat()
            key=(Path('results')/os.path.relpath(path,filesystem_path('results'))).as_posix()
            result[key]=[stat.st_size,stat.st_mtime_ns]
    return dict(source_SHA256=source,result_size_mtime_ns=result)


def verify_noninterference(root):
    record=json.loads((Path(root)/'historical_inventory.json').read_text())
    failures=[]
    for path,sha in record['source_SHA256'].items():
        if not Path(path).exists() or file_hash(path)!=sha:
            failures.append(path)
    for path,expected in record['result_size_mtime_ns'].items():
        target=filesystem_path(path)
        if not target.exists() or [target.stat().st_size,target.stat().st_mtime_ns]!=expected:
            failures.append(path)
    if failures:
        raise IntegrityFailure('Historical noninterference failed: '+str(failures[:12]))
    return True


def initialize(root=ROOT):
    root=Path(root)
    for directory in STAGES+('resources','checkpoints','logs','plots','artifacts'):
        (root/directory).mkdir(parents=True,exist_ok=True)
    cfg=configuration(root)
    path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise IntegrityFailure('38A source/numerical configuration mismatch; existing work preserved')
    hashes,_,_,screen,kernel=historical_lineage()
    guard=root/'historical_input_hashes.json'
    if guard.exists() and json.loads(guard.read_text())!=hashes:
        raise IntegrityFailure('38A historical inputs changed')
    atomic_json(cfg,path)
    atomic_json(hashes,guard)
    if not (root/'historical_inventory.json').exists():
        atomic_json(historical_snapshot(),root/'historical_inventory.json')
    for source,name in ((screen,'frozen_screen_rule.json'),(kernel,'frozen_kernel.json')):
        destination=root/name
        if destination.exists() and file_hash(destination)!=file_hash(source):
            raise IntegrityFailure('Frozen method copy changed')
        if not destination.exists():
            destination.write_bytes(source.read_bytes())
    atomic_csv([dict(path=p,SHA256=sha) for p,sha in cfg['implementation_hashes'].items()],root/'source_manifest.csv')
    return cfg,configuration_digest(cfg)

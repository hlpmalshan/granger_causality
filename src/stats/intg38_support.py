"""Read-only 38C/38D endpoint lineage and a frozen single-change 38E protocol."""
from src.utils.intg38_environment import configure
configure()
import json
from pathlib import Path
import platform
import sys
import numpy as np
import scipy
import pandas as pd
from src.stats.gp_moment_meg_support import file_hash,unit
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.ssm.gp_group_ard import lag_kernel,kernel_mixture
from src.ssm.hybrid_gp_refit import array_hash
from src.utils.intg38_environment import ROOT

CROOT=Path('results/experiment_38c_identifiability_rho_u').resolve()
DROOT=Path('results/experiment_38d_oracle_smoother_bridge').resolve()
BROOT=Path('results/experiment_38b_trf_b').resolve()
M0='BASELINE_IND_TRF_Q010'
M1='GP_TRF_Q010'


def cases():
    return [(n,rep,rho) for rho in (0.,.95) for n in (370106,370107,370108) for rep in range(3)]


def key(n,rep,rho):
    return f'{n}r{rep}_r{round(rho*100):03d}'


def config_at(root):
    return json.loads((root/'experiment_config.json').read_text())


def read_parent(root,name):
    return unit(root,configuration_digest(config_at(root)),name)


def data(n,rep,rho):
    return read_parent(CROOT,'DATA_'+key(n,rep,rho))


def core(n,rep,rho,branch='LATENT'):
    return read_parent(CROOT,f'C_{key(n,rep,rho)}_{branch}_fit')


def baseline_checkpoint(n,rep,rho):
    if rho==.95:
        return BROOT/'checkpoints'/f'MATCHED_{n}r{rep}_Q_FIX_010_IND-DENSE_fit.pkl'
    return CROOT/'checkpoints'/f'C_{key(n,rep,rho)}_LATENT_fit.pkl'


def checkpoint_record(path):
    return json.loads(path.with_suffix('.pkl.model.json').read_text())


def snapshot_paths(path):
    record=checkpoint_record(path); final=int(record['iteration'])
    versions={}
    for candidate in path.parent.glob(path.stem+'.iteration_*.pkl'):
        iteration=int(candidate.name.split('.iteration_')[1].split('_')[0])
        versions.setdefault(iteration,[]).append(candidate)
    chosen={final:path.parent/record['state_file']}
    for target in (0,10,25,50,100,250,500):
        available=[i for i in versions if i<=final]
        iteration=min(available,key=lambda i:(abs(i-target),i))
        if iteration==final:
            continue
        matches=versions[iteration]
        if len(matches)>1:
            # Multiple serializations of a completed iteration are equivalent;
            # use a deterministic one and verify its identity against final history.
            matches=sorted(matches)
        chosen[iteration]=matches[0]
    previous=max(i for i in versions if i<final)
    chosen[previous]=sorted(versions[previous])[0]
    return chosen


def inventory(root=ROOT):
    for folder in ('artifacts','checkpoints','logs','plots','_cache/logs','_cache/resources','stage_0_inventory','stage_1_validation'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    if (root/'historical_input_hashes.json').exists():
        verify_history(root); return
    for parent in (CROOT,DROOT):
        completion=json.loads((parent/'_COMPLETED.json').read_text())
        if completion['configuration_digest']!=configuration_digest(config_at(parent)):
            raise ValueError('Historical completion/configuration mismatch')
    files=[]; snapshots={}
    for parent in (CROOT,DROOT,BROOT):
        files += [parent/name for name in ('experiment_config.json','_COMPLETED.json','frozen_screen_rule.json')]
    files += [CROOT/'basis_config.json',DROOT/'principal_branch_summary.csv']
    for n,rep,rho in cases():
        names=['DATA_'+key(n,rep,rho)]+[f'C_{key(n,rep,rho)}_{branch}_fit' for branch in ('ORACLE','LATENT')]
        for name in names:
            path=CROOT/'artifacts'/(name+'.pkl'); files += [path,path.with_suffix('.sha256.json')]
        path=DROOT/'artifacts'/f'M_{key(n,rep,rho)}_TP.pkl'; files += [path,path.with_suffix('.sha256.json')]
        checkpoint=baseline_checkpoint(n,rep,rho); record=checkpoint_record(checkpoint)
        files.append(checkpoint.with_suffix('.pkl.model.json'))
        selected=snapshot_paths(checkpoint); files += list(selected.values())
        snapshots[key(n,rep,rho)]={str(i):str(path) for i,path in selected.items()}
    sources={p.as_posix():file_hash(p) for p in Path('src').rglob('*.py') if not p.name.startswith('intg38_')}
    sources.update(config_at(CROOT)['implementation_hashes']); sources.update(config_at(DROOT)['implementation_hashes'])
    for path,sha in sources.items():
        if file_hash(path)!=sha:
            raise ValueError('Frozen historical source changed: '+path)
    atomic_json({str(path):file_hash(path) for path in sorted(set(files))},root/'historical_input_hashes.json')
    atomic_json(sources,root/'historical_source_hashes.json')
    atomic_json(snapshots,root/'stage_0_inventory'/'baseline_snapshots.json')
    atomic_json(dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
        platform=platform.platform(),inner_threads=1),root/'environment.json')


def verify_history(root=ROOT):
    for name in ('historical_input_hashes.json','historical_source_hashes.json'):
        for path,sha in json.loads((root/name).read_text()).items():
            if file_hash(path)!=sha:
                raise ValueError('Historical artifact/source changed: '+path)
    atomic_json(dict(passed=True),root/'historical_noninterference.json')


def configuration(root=ROOT):
    previous=config_at(CROOT)
    files=[p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and
        (p.name.startswith(('intg38_','test_intg38_')) or p.name=='experiment_38e_integrated_structured_varx.py')]
    cfg={k:v for k,v in previous.items() if k not in ('experiment','implementation_hashes','decision_rules','branches',
        'rho_u_values','required_fits_per_branch','historical_input_manifest_SHA256','historical_source_manifest_SHA256')}
    cfg.update(experiment='38E_integrated_structured_VARX',rho_u_values=[0.,.95],primary_methods=[M0,M1],
        scientific_change='offdiagonal GP lag covariance only; dense support; historical self precision 1e-4',
        GP_kernel=lag_kernel(5,4.,.6).tolist(),ell_A=4.,rho_A=.6,
        Q_FIX_010_status='provisional covariance stabilizer',GC_primary='ENDTOEND; AONLY separately scored',
        coverage_label='NATIVE_POSTERIOR_DIAGNOSTIC_ONLY',coverage_z=1.96,coverage_SD_ddof=1,
        group_all_definition='all m*m ordered groups including self; offdiagonal cross and self also separately saved',
        active_coverage_definition='true-active offdiagonal edges AND truly nonzero individual lag coefficients',
        zero_coverage_definition='all truly zero offdiagonal coefficients, including any zero lags on active edges',
        covariance_source='actual last A/Theta update covariance, before final Q/E; never recompute or calibrate',
        trajectory_checkpoint_interval=10,spectral_checkpoint_targets=[0,10,20,50,100,250,500],
        baseline_trajectory='reuse native checkpoint metrics and hash-pinned sparse snapshots; unavailable initial state metrics are NA',
        optional_posterior_moment_distance='SKIPPED; retain narrow integration scope',
        criteria=dict(min_converged_per_rho=8,relative_material_reduction=.10,absolute_GC_AUPRC_gain=.05,
            B_max_increase=.10,Hu_max_increase=.10,GC_AUPRC_max_loss=.02,state_MSE_max_increase=.05,
            minimum_gap_closed=.30,strong_gap_closed=.50,all_network_directions=True,
            coverage_change=.02,coverage_width_ratio=.90,severe_coverage=.50,severe_z_SD=2.),
        decision_precedence=['INCONCLUSIVE before complete finite evidence',
            'DESTABILIZES if safety/convergence or compensation gates fail',
            'SUPPORTED if both rho conditions satisfy material benefit, compensation and gap closure',
            'PARTIAL_SUCCESS if at least one material consistent benefit with compensation preserved',
            'NO_MATERIAL_GAIN when converged and no material consistent benefit'],
        historical_input_manifest_SHA256=file_hash(root/'historical_input_hashes.json'),
        implementation_hashes={**json.loads((root/'historical_source_hashes.json').read_text()),
            **{p.as_posix():file_hash(p) for p in sorted(files)}})
    return cfg


def initialize(root=ROOT):
    inventory(root); cfg=configuration(root); digest=configuration_digest(cfg)
    path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError('38E source/numerical configuration changed; saved work preserved')
    atomic_json(cfg,path)
    atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes']),root/'implementation_manifest.json')
    for name in ('basis_config.json','frozen_screen_rule.json'):
        atomic_json(json.loads((CROOT/name).read_text()),root/name)
    kernel=np.asarray(cfg['GP_kernel']); eigen=np.linalg.eigvalsh(kernel)
    atomic_json(dict(ell_A=4.,rho_A=.6,kernel=kernel.tolist(),eigenvalues=eigen.tolist(),
        condition_number=float(eigen[-1]/eigen[0]),trace=float(np.trace(kernel)),positive_definite=bool(eigen[0]>0),
        SHA256=array_hash(kernel),normalization='trace 5 before 1e-8 I jitter',self_precision=1e-4,
        offdiagonal_only=True),root/'gp_kernel_config.json')
    return cfg,digest

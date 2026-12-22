"""Frozen 38F lineage and design; held-out confirmation never selects eta."""
from src.utils.spgp38_environment import configure
configure()
import json
from pathlib import Path
import platform
import sys
import numpy as np
from src.stats.intg38_support import CROOT,BROOT,config_at,read_parent,key,baseline_checkpoint,checkpoint_record
from src.utils.spgp38_environment import ROOT,PREVIOUS_ROOT
from src.stats.gp_moment_meg_support import file_hash
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.ssm.spgp38_model import ETAS,kernel
from src.ssm.hybrid_gp_refit import array_hash
from src.stats.tempered_support import parent_digests,PARENT as FROOT

EROOT=Path('results/experiment_38e_integrated_structured_varx').resolve()
M0='BASELINE_IND_TRF_Q010'; M1='DENSE_GP_TRF_Q010'; M2='SPARSE_TGP_TRF_Q010'
DEV=(370100,370101,370102); CONF=(370106,370107,370108)


def cases(scope,anchor=False):
    networks=DEV if scope=='DEV' else CONF
    return [(n,r,rho) for rho in (0.,.95) for n in networks for r in ((0,) if anchor else range(3))]


def eta_code(eta):
    return f'e{round(100*eta):03d}'


def candidate_name(n,rep,rho,eta):
    return 'T_'+key(n,rep,rho)+'_'+eta_code(eta)


def metadata(n,rep,rho,method,eta=None):
    return dict(network_seed=n,network=n,replicate=rep,rho_u=rho,method=method,
        scope='DEV' if n in DEV else 'CONF',eta=eta,
        confirmation_label='' if n in DEV else '38F_HELD_OUT_FROM_TUNING_CONFIRMATION',data_seed=n,
        input_seed=n+200,process_seed=n+300,observation_seed=noise_seed(n,rep))


def noise_seed(n,rep):
    old=config_at(FROOT)
    return old['C1_noise'][str(n)][rep]


def legacy_record(n,rep):
    _,_,digest=parent_digests()
    return dict(root=str(FROOT.resolve()),digest=digest,name=f'DEV_data_{n}_{rep}',network=n,replicate=rep)


def inventory(root=ROOT):
    for folder in ('artifacts','checkpoints','logs','plots','stage_0_inventory','stage_1_validation','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    if (root/'historical_input_hashes.json').exists():
        verify_history(root); return
    completion=json.loads((EROOT/'_COMPLETED.json').read_text())
    if completion['configuration_digest']!=configuration_digest(config_at(EROOT)):
        raise ValueError('Completed 38E lineage is required')
    files=[EROOT/name for name in ('experiment_config.json','_COMPLETED.json','frozen_screen_rule.json','basis_config.json','decision_details.json')]
    # Pin the previous protocol and all reused data/results/checkpoints. Its
    # completed files remain read-only under the explicitly revised protocol.
    files += [PREVIOUS_ROOT/name for name in ('experiment_config.json','implementation_manifest.json',
        'selected_kernel.json','kernel_triage_summary.csv','terminal_status.json','_GATE_CLOSED.json')]
    files += list((PREVIOUS_ROOT/'artifacts').glob('*.pkl'))
    files=[p for p in files if not p.name.startswith('LC_')]
    files += [p.with_suffix('.sha256.json') for p in files if p.suffix=='.pkl']
    for pointer in (PREVIOUS_ROOT/'checkpoints').glob('*.model.json'):
        record=json.loads(pointer.read_text()); files += [pointer,pointer.parent/record['state_file']]
    files += list((PREVIOUS_ROOT/'logs').glob('*_cost.json'))
    archive=root/'previous_protocol'/'source_archive.json'
    if archive.exists():
        files.append(archive)
        files += [Path(v['archived_path']) for v in json.loads(archive.read_text()).values()]
    files += [CROOT/'experiment_config.json',BROOT/'experiment_config.json',FROOT/'experiment_config.json']
    for n,rep,rho in cases('CONF'):
        k=key(n,rep,rho)
        for parent,names in ((CROOT,['DATA_'+k,'C_'+k+'_LATENT_fit']),(EROOT,['GP_'+k])):
            for name in names:
                p=parent/'artifacts'/(name+'.pkl'); files += [p,p.with_suffix('.sha256.json')]
        p=baseline_checkpoint(n,rep,rho); record=checkpoint_record(p)
        files += [p.with_suffix('.pkl.model.json'),p.parent/record['state_file']]
    for n in DEV:
        for rep in range(3):
            p=FROOT/'artifacts'/f'DEV_data_{n}_{rep}.pkl'; files += [p,p.with_suffix('.sha256.json')]
    sources={p.as_posix():file_hash(p) for p in Path('src').rglob('*.py') if not p.name.startswith('spgp38_')}
    for path,sha in config_at(EROOT)['implementation_hashes'].items():
        if file_hash(path)!=sha:
            raise ValueError('Historical implementation changed: '+path)
        sources[path]=sha
    atomic_json({str(p):file_hash(p) for p in sorted(set(files))},root/'historical_input_hashes.json')
    atomic_json(sources,root/'historical_source_hashes.json')
    atomic_json(dict(python=sys.version,platform=platform.platform(),inner_threads=1),root/'environment.json')


def verify_history(root=ROOT):
    for name in ('historical_input_hashes.json','historical_source_hashes.json'):
        for path,sha in json.loads((root/name).read_text()).items():
            if file_hash(path)!=sha:
                raise ValueError('Historical input/source changed: '+path)
    atomic_json(dict(passed=True),root/'historical_noninterference.json')


def configuration(root=ROOT):
    cfg={k:v for k,v in config_at(CROOT).items() if k not in ('experiment','implementation_hashes','decision_rules','branches',
        'primary_networks','rho_u_values','primary_methods','required_fits_per_branch') and 'manifest' not in k}
    files=[p for directory in ('src','experiments','tests','docs') for p in Path(directory).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and (p.name.startswith(('spgp38_','test_spgp38_')) or p.name=='experiment_38f_sparse_tempered_gp_varx.py')]
    cfg.update(experiment='38F_sparse_tempered_GP_integrated_VARX',development_networks=list(DEV),confirmation_networks=list(CONF),
        primary_methods=[M0,M1,M2],rho_u_values=[0.,.95],etas=list(ETAS),kernel_matrices={str(e):kernel(e).tolist() for e in ETAS},
        stage_caps=[300,300],initialization='converged IND baseline; hard-mask A, keep retained alpha, Theta and Q',
        stage_convergence='A/alpha then A/alpha/B/Theta then A/alpha/B/Theta/Q <1e-4; observed LL relative <1e-6',
        total_iteration_budget=1600,self_precision=1e-4,GC_primary='ENDTOEND; no screen masking of indirect production transfer GC',
        screen='frozen TOP8(-log alpha) union TOP8(moment); no fill; ascending source tie break',
        protocol_revision='2026-11-07 user instruction: skip new LGC evaluations and remove every LGC gate',
        lgc_enabled=False,lgc_used_in_gates=False,progress_total=132,
        previous_38f_digest=configuration_digest(config_at(PREVIOUS_ROOT)),
        lgc_lambda_fraction=.003,lgc_policy='historical nonzero LASSO fraction; no internal lambda selection; no intercept, RMS scaling, 5000 steps, tol1e-8; clipped ranking and raw losses saved',
        lgc_boundary='t=5..999; all 100 recurrent columns and identical 4 q20 TRF columns in full/reduced; observed input prehistory retained',
        coverage_policy='native selected conditional covariance; excluded point masses counted separately, z undefined; missed active support D2 infinity; no calibrated UQ',
        criteria=dict(min_converged_per_rho=8,triage_all_six_converged=True,triage_null_max=1.15,triage_B_max=1.15,
            state_max=1.05,triage_active_gain=.08,triage_GC_gain=.075,final_active_gain=.10,final_null_max=1.10,final_B_max=1.10,
            GC_AUPRC_loss_max=.02,FP_mean_q95_max=1.10,
            screen_pooled_min=.95,screen_network_min=.90,coverage_change=.02,severe_coverage=.50,severe_z_SD=2.),
        triage_selection='all safety AND benefit; per-rho paired means; sort pooled FP mass, null RMSE, -GC AP, GC NRMSE, active RMSE, B RMSE, eta; exact ties',
        confirmation_gate='frozen eta plus full development technical validity, >=8/9 converged per rho, finite native covariance/GC, stable, no Q pathology; LGC excluded',
        diagnosis_precedence=['INCONCLUSIVE if incomplete/technical failure','SUPPORT_TRANSFER_FAILURE',
            'SUPPORTED if every final gate in both rho conditions and scopes','Q_FEEDBACK_PERSISTS if stage B passes but C fails',
            'A_B_COMPENSATION_PERSISTS if stage A passes but B fails','TEMPERING_FAILS_TO_CONTROL_NULL_LEAKAGE',
            'PARTIAL_SUCCESS if material gains with some gates unmet','SPARSE_GP_NO_MATERIAL_GAIN'],
        Q_FIX_010_status='provisional covariance stabilizer',
        historical_input_manifest_SHA256=file_hash(root/'historical_input_hashes.json'),
        implementation_hashes={**json.loads((root/'historical_source_hashes.json').read_text()),**{p.as_posix():file_hash(p) for p in sorted(files)}})
    return cfg


def initialize(root=ROOT):
    inventory(root); cfg=configuration(root); digest=configuration_digest(cfg)
    p=root/'experiment_config.json'
    if p.exists() and json.loads(p.read_text())!=cfg:
        raise ValueError('38F source/numerical configuration changed; existing work preserved')
    atomic_json(cfg,p); atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes']),root/'implementation_manifest.json')
    rule=json.loads((EROOT/'frozen_screen_rule.json').read_text())
    if rule['scores']!=['ALPHA','MOMENT'] or rule['budgets']!=[8,8] or rule['fill_union']:
        raise ValueError('Screen definition mismatch')
    atomic_json(rule,root/'frozen_screen_rule.json'); atomic_json(rule,root/'support_rule.json')
    atomic_json(json.loads((EROOT/'basis_config.json').read_text()),root/'basis_config.json')
    atomic_csv([dict(eta=e,kernel=json.dumps(kernel(e).tolist()),SHA256=array_hash(kernel(e)),
        trace=float(np.trace(kernel(e))),condition_number=float(np.linalg.cond(kernel(e))),
        minimum_eigenvalue=float(np.linalg.eigvalsh(kernel(e)).min())) for e in ETAS],root/'kernel_candidate_config.csv')
    return cfg,digest

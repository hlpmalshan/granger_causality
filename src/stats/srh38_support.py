"""Frozen 38H lineage, prospective decisions and immutable per-case inputs."""
from src.utils.srh38_environment import configure
configure()
import json
from pathlib import Path
import platform
import sys
import numpy as np
from src.ssm.srh38_priors import KAPPAS,METHODS,method
from src.ssm.spgp38_model import kernel
from src.stats.spgp38_support import cases,key,config_at,metadata as old_metadata
from src.stats.gp_moment_meg_support import file_hash,unit as parent_unit
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import unit,atomic_json
from src.utils.srh38_environment import ROOT

PARENT=Path('results/experiment_38f_sparse_tempered_gp_varx_no_lgc').resolve()
GROOT=Path('results/experiment_38g_three_score_hfd_support').resolve()
BASE='BASELINE_IND_TRF_Q010'; HARD='HARD_TGP_Q010_38F'
DIAGNOSES=('SOFT_RESCUE_VALIDATED','SOFT_RESCUE_PARTIAL_SUCCESS',
    'SOFT_RESCUE_RECOVERS_MISSED_ACTIVES_BUT_FP_TAIL_PERSISTS',
    'SOFT_RESCUE_REDUCES_FP_TAIL_BUT_DOES_NOT_RECOVER_MISSED_ACTIVES',
    'SOFT_RESCUE_REOPENS_NULL_LEAKAGE','SOFT_RESCUE_CAUSES_A_B_COMPENSATION',
    'SOFT_RESCUE_NO_SAFE_OPERATING_POINT','SOFT_RESCUE_DEVELOPMENT_GATE_FAILED',
    'SOFT_RESCUE_LOCAL_OPTIMUM_SENSITIVE','SOFT_RESCUE_NO_MATERIAL_GAIN','INCONCLUSIVE')
Q_POLICY_RECORD=dict(policy='FULL_CONDITIONAL_A_ROW_COVARIANCE',
    authorization='User explicitly approved full A-row uncertainty in 38H Q on 2026-11-08',
    formula='tr(S_zz Cov(A_i))/N_eff added to residual diagonal before unchanged Q_FIX010; includes all core/rescue/self and cross-predictor terms',
    historical_38F_changed=False)


def metadata(n,r,rho,label,kappa=None,initialization='IND_INIT_RESCUE'):
    row=old_metadata(n,r,rho,label,.25 if label!=BASE else None)
    row.update(kappa=kappa,initialization=initialization,
        confirmation_label='' if row['scope']=='DEV' else '38H_FROZEN_SOFT_RESCUE_CONFIRMATION')
    return row


def fit_name(n,r,rho,kappa,initialization='IND_INIT_RESCUE'):
    return 'F_'+key(n,r,rho)+'_'+method(kappa).removeprefix('SOFT_RESCUE_')+('_ZERO' if initialization=='ZERO_INIT_RESCUE' else '')


def read_parent(name):
    return parent_unit(PARENT,configuration_digest(config_at(PARENT)),name)


def inventory(root=ROOT):
    for folder in ('artifacts','checkpoints','logs','plots','resources','stage_0_inventory','stage_1_validation','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    if (root/'historical_input_hashes.json').exists():
        verify_history(root); return
    cfg=config_at(PARENT)
    if json.loads((PARENT/'_COMPLETED.json').read_text())['configuration_digest']!=configuration_digest(cfg):
        raise ValueError('38H requires the completed exact 38F reference')
    if json.loads((PARENT/'selected_kernel.json').read_text())['eta']!=.25:
        raise ValueError('38F selected kernel is not eta=.25')
    g=json.loads((GROOT/'terminal_status.json').read_text())
    if g['execution_status']!='HFD_SCORE_NO_INCREMENTAL_SUPPORT_VALUE':
        raise ValueError('Verify the historical 38G disposition before starting 38H')
    files=[PARENT/name for name in ('experiment_config.json','implementation_manifest.json','_COMPLETED.json',
        'selected_kernel.json','frozen_screen_rule.json','basis_config.json','decision_details.json')]
    files += [GROOT/name for name in ('experiment_config.json','implementation_manifest.json','terminal_status.json',
        '_GATE_CLOSED.json','phase_1_incremental_gate.json','phase_1_technical.json','implementation_validation.json')]
    # Inventory hashes only: confirmation outcomes are not loaded or analyzed.
    for scope in ('DEV','CONF'):
        for n,r,rho in cases(scope):
            k=key(n,r,rho)
            for name in ('DATA_'+k,'S_'+k,'B_'+k,'T_'+k+'_e025'):
                p=PARENT/'artifacts'/(name+'.pkl'); files += [p,p.with_suffix('.sha256.json')]
            p=PARENT/'checkpoints'/('B_'+k+'.pkl.model.json'); record=json.loads(p.read_text())
            files += [p,p.parent/record['state_file']]
    sources={p.as_posix():file_hash(p) for p in Path('src').rglob('*.py') if not p.name.startswith('srh38_')}
    for old in (cfg,config_at(GROOT)):
        for p,sha in old['implementation_hashes'].items():
            if file_hash(p)!=sha:
                raise ValueError('Historical implementation changed: '+p)
            sources[p]=sha
    atomic_json({str(p):file_hash(p) for p in sorted(set(files))},root/'historical_input_hashes.json')
    atomic_json(sources,root/'historical_source_hashes.json')
    atomic_json(dict(python=sys.version,platform=platform.platform(),inner_threads=1),root/'environment.json')


def verify_history(root=ROOT):
    for name in ('historical_input_hashes.json','historical_source_hashes.json'):
        for p,sha in json.loads((root/name).read_text()).items():
            if file_hash(p)!=sha:
                raise ValueError('38H historical noninterference failed: '+p)
    atomic_json(dict(passed=True),root/'historical_noninterference.json')


def configuration(root=ROOT):
    old=config_at(PARENT)
    remove={'experiment','implementation_hashes','primary_methods','protocol_revision','previous_38f_digest',
        'historical_input_manifest_SHA256','criteria','triage_selection','confirmation_gate','diagnosis_precedence',
        'progress_total','etas','kernel_matrices','initialization','coverage_policy'}
    cfg={k:v for k,v in old.items() if k not in remove}
    # The user explicitly resolved the historical/specification conflict.
    # Persist that approved decision for a fresh checkout as well as this PC.
    decision=root/'Q_moment_policy.json'
    if not decision.exists():
        atomic_json(Q_POLICY_RECORD,decision)
    files=[p for directory in ('src','experiments','tests','docs') for p in Path(directory).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and (p.name.startswith(('srh38_','test_srh38_')) or p.name=='experiment_38h_soft_rescue_tempered_gp.py')]
    cfg.update(experiment='38H_soft_rescue_tempered_GP',primary_methods=[BASE,HARD,*METHODS],kappas=list(KAPPAS),
        hard_reference_kappa='infinity; reuse 38F; never refit',eta=.25,kernel_matrix=kernel(.25).tolist(),workers=1,
        initialization='exact converged IND A/Theta/Q; rescue A NOT zeroed; core alpha from IND; rescue alpha NA',
        rescue_prior='FIXED_INDEPENDENT_GAUSSIAN_RESCUE',rescue_scale='max(1e-12, trace(S_zz[g,g]/Q_ii)/5) from converged IND; frozen throughout fit',
        Q_moment_policy=json.loads(decision.read_text()),core_ARD=dict(a0=.001,b0=.001),rescue_ARD=False,
        posterior='exact full A-row covariance conditional on point-estimated Theta; include cross-predictor covariance',
        triage_rule='all six converged; paired pooled six-case safety; pooled missed-edge root mean squared vector norm <=.85 hard and improved fraction >=.50',
        kappa_selection='lexicographic prescribed seven metrics; among candidates less than 2% above best missed-edge RMSE prefer largest kappa',
        development_rule='pooled rescue RMSE ratio <=.90; improved fraction >=.60; network rescue nonnegative; paired pooled safety; >=8/9 converged per rho',
        confirmation_rule='same frozen candidate, rescue and safety at both rho; network consistency; no post-confirmation retuning',
        numerical_rule='triage 6/6 converged; full >=8/9 per rho; finite full native covariance, spectra and parameters; stable final radius; no Q collapse',
        instability_rule='historical final raw unstable-fit count must not increase; final radius<1; full projection trajectory recorded separately',
        initialization_diagnostic=dict(network=370102,replicate=0,rhos=[0.,.95],relative_parameter_difference=.05,relative_error_difference=.05,AUPRC_difference=.02,secondary_only=True),
        FP95='per-dataset 38F null END_TO_END energy >= null Q95; include ties; freeze before evaluating soft candidates',
        network_consistency='rescue error nonincreasing in each network/rho with missed edges; GC bounds per network/rho; FP Q95 nonincreasing per network/rho for strong validation',
        compensation_rule='each network/rho with missed edges: coefficient error and AONLY curve error improve; original FP95 retained-null total decreases; descriptive only',
        effective_sparsity_thresholds=[.01,.02,.05],HFD_enabled=False,lgc_enabled=False,posthoc_lgc_default=True,lgc_used_in_gates=False,
        diagnoses=list(DIAGNOSES),scale_ready_rule='true only for strong validated label; partial remains false absent a separate scientific decision',
        diagnosis_precedence='incomplete/numerical -> explicit early gate closure -> null leakage -> A/B compensation -> initialization sensitivity -> validated -> recovered-but-tail-persists -> tail-only -> partial -> no material gain',
        attribution_limits=dict(B_or_Hu_error_ratio=1.05,strong_A_movement_from_38F=.05,approximately_unchanged_FP_Q95_ratio=1.05),
        parent_configuration_digest=configuration_digest(old),historical_input_manifest_SHA256=file_hash(root/'historical_input_hashes.json'),
        implementation_hashes={**json.loads((root/'historical_source_hashes.json').read_text()),**{p.as_posix():file_hash(p) for p in sorted(files)}})
    return cfg


def initialize(root=ROOT):
    inventory(root); cfg=configuration(root); digest=configuration_digest(cfg)
    p=root/'experiment_config.json'
    if p.exists() and json.loads(p.read_text())!=cfg:
        raise ValueError('38H numerical/source configuration changed; existing checkpoints preserved')
    atomic_json(cfg,p); atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes']),root/'implementation_manifest.json')
    for name in ('frozen_screen_rule.json','basis_config.json'):
        atomic_json(json.loads((PARENT/name).read_text()),root/name)
    atomic_json({k:cfg[k] for k in ('kappas','rescue_prior','rescue_scale','rescue_ARD','posterior','Q_moment_policy','core_ARD','eta','self_precision')},root/'rescue_prior_config.json')
    return cfg,digest


def prepare_case(root,digest,n,r,rho):
    k=key(n,r,rho)
    for name in ('DATA_'+k,'S_'+k,'B_'+k,'T_'+k+'_e025'):
        unit(root,digest,name,lambda name=name:read_parent(name))
    from src.stats.srh38_metrics import frozen_populations
    unit(root,digest,'EVAL_'+k,lambda:frozen_populations(unit(root,digest,'DATA_'+k)['data'],
        unit(root,digest,'T_'+k+'_e025'),unit(root,digest,'S_'+k)['support']['retained']))
    return k

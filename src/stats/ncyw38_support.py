"""38I protocol, approved boundary decisions and read-only historical lineage."""
from src.utils.ncyw38_environment import configure
configure()
import json
from pathlib import Path
import platform
import sys
import numpy as np
from src.varx.ncyw38_moments import METHODS,ORACLE,NAIVE,NC,HOYW
from src.stats.spgp38_support import cases,key,config_at,metadata as old_metadata
from src.stats.gp_moment_meg_support import file_hash,unit as parent_unit
from src.utils.qshrink38_io import unit,atomic_json
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.ncyw38_environment import ROOT

PARENT=Path('results/experiment_38f_sparse_tempered_gp_varx_no_lgc').resolve()
GROOT=Path('results/experiment_38g_three_score_hfd_support').resolve()
HROOT=Path('results/experiment_38h_soft_rescue_tempered_gp').resolve()
DROOT=Path('results/experiment_38d_oracle_smoother_bridge').resolve()
D_PARENT=Path('results/experiment_38c_identifiability_rho_u').resolve()
IND='IND_TRF_Q010'; HARD='HARD_TGP_Q010_38F'
ALL_METHODS=(*METHODS,IND,HARD)
ALIASES={ORACLE:'ORACLE',NAIVE:'NAIVE',NC:'NC',HOYW:'HOYW',IND:'IND',HARD:'38F'}
DIAGNOSES=('INDEPENDENT_NC_EDGE_IDENTIFIER_STRONGLY_VALIDATED','INDEPENDENT_NC_EDGE_IDENTIFIER_VALIDATED',
    'NC_CORRECTION_IMPROVES_ESTIMATION_BUT_NOT_MISSED_EDGES','NC_RECOVERS_MISSED_EDGES_BUT_IS_TOO_NOISY_GLOBALLY',
    'HOYW_ONLY_EDGE_SIGNAL','PARAMETER_FEEDBACK_FIXED_POINT_SUPPRESSION_SUPPORTED',
    'OBSERVED_LIKELIHOOD_EDGE_IDENTIFIABILITY_WEAK','OBSERVATION_PROJECTION_INFORMATION_LOSS',
    'CORRECTED_GRAM_GEOMETRY_WEAK','NC_VARX_NO_INCREMENTAL_VALUE','NC_VARX_IMPLEMENTATION_FAILURE','INCONCLUSIVE')


def metadata(n,r,rho,method):
    row=old_metadata(n,r,rho,method)
    row.update(confirmation_label='' if row['scope']=='DEV' else '38I_FROZEN_INDEPENDENT_MOMENT_CONFIRMATION',
        original_historical_fit_N_eff=999,common_new_moment_N_eff=990,historical_training_window_differs=True)
    return row


def read_parent(name):
    return parent_unit(PARENT,configuration_digest(config_at(PARENT)),name)


def inventory(root=ROOT):
    for folder in ('artifacts','checkpoints','logs','plots','resources','stage_0_inventory','stage_1_validation','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    if (root/'historical_input_hashes.json').exists():
        verify_history(root); return
    cfg=config_at(PARENT)
    if json.loads((PARENT/'_COMPLETED.json').read_text())['configuration_digest']!=configuration_digest(cfg):
        raise ValueError('38I requires exact completed 38F references')
    if json.loads((HROOT/'terminal_status.json').read_text())['execution_status']!='SOFT_RESCUE_NO_SAFE_OPERATING_POINT':
        raise ValueError('Verify the completed 38H triage disposition before starting 38I')
    files=[PARENT/name for name in ('experiment_config.json','implementation_manifest.json','_COMPLETED.json','frozen_screen_rule.json','basis_config.json','selected_kernel.json')]
    files += [HROOT/name for name in ('experiment_config.json','implementation_manifest.json','terminal_status.json','_GATE_CLOSED.json','triage_summary.csv')]
    files += [GROOT/name for name in ('terminal_status.json','phase_1_incremental_gate.json','missed_active_rescue_summary.csv')]
    for scope in ('DEV','CONF'):
        for n,r,rho in cases(scope):
            k=key(n,r,rho)
            for name in ('DATA_'+k,'S_'+k,'B_'+k,'T_'+k+'_e025'):
                p=PARENT/'artifacts'/(name+'.pkl'); files += [p,p.with_suffix('.sha256.json')]
            for name in ('B_'+k,'T_'+k+'_e025'):
                p=PARENT/'logs'/(name+'_cost.json')
                if p.exists():
                    files.append(p)
    # 38D is contextual only, and is joined later only after exact array hashes
    # match a case whose scope has already opened. No unmatched ceiling is pooled.
    for name in ('experiment_config.json','terminal_status.json','dataset_manifest.csv','tp_posterior_moment_metrics.csv','true_parameter_smoother_metrics.csv'):
        p=DROOT/name
        if p.exists():
            files.append(p)
    if (DROOT/'dataset_manifest.csv').exists():
        files.append(D_PARENT/'experiment_config.json')
        for n,r,rho in cases('CONF'):
            p=D_PARENT/'artifacts'/('DATA_'+key(n,r,rho)+'.pkl')
            files += [p,p.with_suffix('.sha256.json')]
    sources={p.as_posix():file_hash(p) for p in Path('src').rglob('*.py') if not p.name.startswith('ncyw38_')}
    for prior in (cfg,config_at(HROOT)):
        for p,sha in prior['implementation_hashes'].items():
            if file_hash(p)!=sha:
                raise ValueError('Historical source changed: '+p)
            sources[p]=sha
    atomic_json({str(p):file_hash(p) for p in sorted(set(files))},root/'historical_input_hashes.json')
    atomic_json(sources,root/'historical_source_hashes.json')
    atomic_json(dict(python=sys.version,platform=platform.platform(),inner_threads=1),root/'environment.json')


def verify_history(root=ROOT):
    for name in ('historical_input_hashes.json','historical_source_hashes.json'):
        for p,sha in json.loads((root/name).read_text()).items():
            if file_hash(p)!=sha:
                raise ValueError('38I historical noninterference failed: '+p)
    atomic_json(dict(passed=True),root/'historical_noninterference.json')


def configuration(root=ROOT):
    old=config_at(PARENT)
    files=[p for directory in ('src','experiments','tests','docs') for p in Path(directory).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and (p.name.startswith(('ncyw38_','test_ncyw38_')) or p.name=='experiment_38i_noise_corrected_yule_walker.py')]
    return dict(experiment='38I_independent_noise_corrected_Yule_Walker_VARX',M_x=20,M_y=40,p=5,T=1000,K_B=4,
        basis_centers=[0.,2.,7.,15.],basis_widths=[1.25,2.,4.,6.],basis_normalization='independent L2; no orthogonalization',
        primary_methods=list(METHODS),historical_methods=[IND,HARD],development_networks=[370100,370101,370102],
        confirmation_networks=[370106,370107,370108],rho_u_values=[0.,.95],observation_replicates=[0,1,2],n_frequencies=128,
        first_valid_t=10,last_valid_t=999,N_eff=990,mean_intercept='uncentered raw moments; no intercept',
        boundary_authorization='User approved common observed-data t=10..999 on 2026-11-09; no observed sensor prehistory exists',
        historical_reference_policy='reuse saved A/B/Q/support unchanged; original EM training N_eff=999; explicitly unmatched training windows',
        input_boundary='exact saved 20-sample input prehistory; no invented sensor/latent ghost observations',
        GLS_solver='known C/R Cholesky solves; whitened QR fallback; full column rank required; R=0 SVD only in controlled tests',
        gram_floor_absolute=1e-10,gram_condition_limit=1e8,gram_geometry_weak_fraction=.10,gram_geometry_weak_repair=.05,
        symmetric_solver_policy='same deterministic eigen-floor/Cholesky convention for oracle, naive and NC; only NC subtracts D_V',
        HOYW_lags=[6,7,8,9,10],HOYW_SVD_relative_cutoff=1e-10,
        Q_policy='same GLS-proxy residual for each method; subtract V+sum A_k V A_k.T; literal Q_FIX010 mapping, then historical 1e-8 floor',
        historical_likelihood_Q_policy='38F_POINT_A_Q_POLICY; fixed saved hard-38F Q; never 38H posterior-A uncertainty',
        score='raw unprojected five-lag coefficient norm; no ARD, HFD, shrinkage selection, or truth in score',
        ranking='within target all 19 offdiag sources; descending norm; ascending source ties; self outside budgets',
        support='exact saved 38F offdiag K_i per target, plus self; evaluation only; no 38F refitting',escape_budget=2,
        development_gate=dict(pooled_recall_gain=.02,min_network_recall_gain=.03,escape2_rescue=.50,correction_value='AUPRC_NC>NAIVE OR missed_RMSE_NC<NAIVE'),
        confirmation_limits=dict(min_network_recall_loss=.03,missed_rank_gain_over_IND=2.,escape2_rescue=.30,strong_escape2_rescue=.50),
        network_consistency_rule='at least 2/3 networks per rho show correction value; every network recall loss <=.03; all rho-level primary criteria must pass',
        qualitative_rules_authorization='User approved these fixed confirmation/profile rules on 2026-11-09 before outcomes',
        profile_scope='DEV_ONLY; explicitly approved by user 2026-11-09',profile_gate='development independent-edge signal only',
        profile_candidates='truth-free TOP2 among 38F-excluded sources per target; fixed historical six replicate-0 missed instances added as TRUTH_DIAGNOSTIC_ONLY',
        profile_Q_B='fixed exact saved 38F B and Q; all other A fixed; no A stability projection',
        profile_optimizer=dict(method='bounded',xatol=1e-6,maxiter=96,initial_upper='2*max(norm_NC_edge,.05)',maximum_upper_expansions=4,
            rejection_rule='finite worse-than-null optimizer penalty; rejected points never eligible as best; success requires a feasible optimizer point',
            endpoint_rule='evaluate endpoints explicitly; expand by 2 only if best amplitude equals stable upper endpoint',
            flat_relative_likelihood_tolerance=1e-8,likelihood_window='all 1000 historical innovations, with original initial/ghost convention'),
        profile_matched_null_rule='report-only matching among already profiled truth-free null candidates: same dataset/target first, then dataset; nearest NC norm, source/target tie',
        five_dimensional_refinement=False,profile_p_values=False,
        projection_validation=dict(WC_identity_absolute=1e-8,V_equivalence_relative=1e-8,Gaussian_empirical_RMS_multiplier=5.),
        controlled_qualification=dict(M_x=4,M_y=8,p=2,T=20000,seeds=[380900,380901,380902],noise_variances=[0.,.5,2.]),
        weak_geometry_policy='record warning; continue all methods/confirmation if finite repaired solves are valid; no outcome-based repair tuning',
        unstable_coefficient_policy='retain raw estimator and rank; flag raw algebraic GC stationarity; overflowing response diagnostics NA with recorded reason',
        confirmation_opening='implementation passed, all 18 DEV independent cases complete, finite NC/projection geometry, numerical/profile rules frozen; no signal gate for cheap confirmation',
        diagnosis_precedence='implementation/incomplete; strong validated; validated; fixed-point support; observation weak/loss; HOYW-only; NC missed-edge/noisy; correction-only; weak Gram; no incremental value',
        finite_sample_localization='FINITE_SAMPLE_VARX_IDENTIFIABILITY_LIMIT is a secondary localization label, not an extra primary diagnosis',
        diagnoses=list(DIAGNOSES),workers=1,inner_threads=1,aggregate_RAM_limit_bytes=old['aggregate_RAM_limit_bytes'],limits=old['limits'],
        parent_configuration_digest=configuration_digest(old),historical_input_manifest_SHA256=file_hash(root/'historical_input_hashes.json'),
        implementation_hashes={**json.loads((root/'historical_source_hashes.json').read_text()),**{p.as_posix():file_hash(p) for p in sorted(files)}})


def initialize(root=ROOT):
    inventory(root); cfg=configuration(root); digest=configuration_digest(cfg)
    p=root/'experiment_config.json'
    if p.exists() and json.loads(p.read_text())!=cfg:
        raise ValueError('38I source/numerical configuration changed; existing artifacts preserved')
    atomic_json(cfg,p); atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes']),root/'implementation_manifest.json')
    names=('first_valid_t','last_valid_t','N_eff','mean_intercept','boundary_authorization','input_boundary','GLS_solver','gram_floor_absolute',
        'gram_condition_limit','HOYW_lags','HOYW_SVD_relative_cutoff','Q_policy','profile_scope','profile_optimizer','confirmation_limits')
    atomic_json({k:cfg[k] for k in names},root/'moment_estimator_config.json')
    return cfg,digest


def prepare_case(root,digest,n,r,rho):
    k=key(n,r,rho)
    for name in ('DATA_'+k,'S_'+k,'B_'+k,'T_'+k+'_e025'):
        unit(root,digest,name,lambda name=name:read_parent(name))
    return k

"""Frozen 38J protocol and checksum-pinned, read-only 38I references."""
from src.utils.psdj38_environment import configure
configure()
import json
from pathlib import Path
import numpy as np
from src.varx.psdj38_covariance import METHODS,PSD,OAS,RBLW,ISO,DIAG
from src.varx.ncyw38_moments import ORACLE,NAIVE,HOYW,NC
from src.stats.ncyw38_support import PARENT,IND,HARD,cases,key,config_at,metadata as old_metadata
from src.stats.gp_moment_meg_support import file_hash,unit as historical_unit
from src.utils.qshrink38_io import unit,atomic_json
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.psdj38_environment import ROOT

IROOT=Path('results/experiment_38i_noise_corrected_yule_walker').resolve()
RAW='RAW_NC_38I'
REFERENCES=(ORACLE,NAIVE,RAW,HOYW,IND,HARD)
ALIASES={ORACLE:'ORACLE',NAIVE:'NAIVE',RAW:'RAW_NC',HOYW:'HOYW',IND:'IND',HARD:'38F',
    PSD:'PSD',OAS:'OAS',RBLW:'RBLW',ISO:'BCV_ISO',DIAG:'BCV_DIAG'}


def metadata(n,r,rho,method):
    row=old_metadata(n,r,rho,method)
    row['confirmation_label']='38J_FROZEN_COVARIANCE_CONFIRMATION' if row['scope']=='CONF' else ''
    return row


def inventory(root=ROOT):
    for folder in ('artifacts','checkpoints','logs','plots','resources','stage_0_inventory','stage_1_validation','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    if (root/'historical_input_hashes.json').exists():
        verify_history(root); return
    old=config_at(IROOT); digest=configuration_digest(old)
    if json.loads((IROOT/'_COMPLETED.json').read_text())['configuration_digest']!=digest:
        raise ValueError('38J requires the exact completed 38I study')
    files=[IROOT/name for name in ('experiment_config.json','implementation_manifest.json','_COMPLETED.json','implementation_validation.json')]
    for scope in ('DEV','CONF'):
        for c in cases(scope):
            k=key(*c)
            for base,names in ((IROOT,('CASE_'+k,)),(PARENT,('DATA_'+k,'S_'+k,'B_'+k,'T_'+k+'_e025'))):
                for name in names:
                    path=base/'artifacts'/(name+'.pkl'); files.extend((path,path.with_suffix('.sha256.json')))
    sources={p.as_posix():file_hash(p) for p in Path('src').rglob('*.py') if not p.name.startswith('psdj38_')}
    for p,sha in old['implementation_hashes'].items():
        if file_hash(p)!=sha:
            raise ValueError('Historical 38I implementation changed: '+p)
        sources[p]=sha
    atomic_json({str(p):file_hash(p) for p in sorted(set(files))},root/'historical_input_hashes.json')
    atomic_json(sources,root/'historical_source_hashes.json')


def verify_history(root=ROOT):
    for name in ('historical_input_hashes.json','historical_source_hashes.json'):
        for p,sha in json.loads((root/name).read_text()).items():
            if file_hash(p)!=sha:
                raise ValueError('38J historical noninterference failed: '+p)
    atomic_json(dict(passed=True),root/'historical_noninterference.json')


def configuration(root=ROOT):
    old=config_at(IROOT)
    files=[p for directory in ('src','experiments','tests','docs') for p in Path(directory).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and (p.name.startswith(('psdj38_','test_psdj38_')) or p.name=='experiment_38j_noise_aware_psd_shrinkage.py')]
    return dict(experiment='38J_noise_aware_PSD_shrinkage',M_x=20,M_y=40,p=5,T=1000,K_B=4,
        first_valid_t=10,last_valid_t=999,N_eff=990,n_frequencies=128,
        primary_methods=list(METHODS),historical_methods=list(REFERENCES),
        development_networks=[370100,370101,370102],confirmation_networks=[370106,370107,370108],
        observation_replicates=[0,1,2],rho_u_values=[0.,.95],
        basis_centers=[0.,2.,7.,15.],basis_widths=[1.25,2.,4.,6.],basis_normalization='independent L2; no orthogonalization',
        moments='uncentered 1/N; no intercept; exact 38I q20 input prehistory; no sensor/latent prehistory',
        condition_limit=1e4,development_condition_sensitivity=[1e3,1e4,1e5],CV_folds=5,CV_guard=25,
        CV_grid=np.arange(101).tolist(),CV_grid_divisor=100,
        CV_SE='sample standard deviation ddof=1 / sqrt(5); descriptive for dependent folds',
        CV_selection='largest globally admissible rho within SE of minimum; minimum ties use smaller rho',
        full_geometry_failure='mark BCV_FULL_GEOMETRY_FAILURE; never repair full-data BCV or change rho',
        OAS='Chen et al Eq23 exact finite-d, 1/N, no centering; standard 2/d terms retained',
        RBLW='Chen et al Eq19; formula references only because lag vectors are dependent',
        coefficient_explosion_RMSE_limit=1.,technical_condition_roundoff_rtol=1e-8,
        development_limits=dict(AUPRC_gain=.02,recall_loss=.02,strong_escape=.50),
        confirmation_limits=dict(AUPRC_gain=0.,recall_loss=.02,escape=.50,escape_improvement_over_RAW=.10,strong_AUPRC_gain=.05),
        selection_tie_relative=.02,diagnostic_limits=dict(RMSE_relative=.10,AUPRC_absolute=.02),overregularization_escape_loss=.10,
        approved_decisions='User approved relative 2% ISO/DIAG tie, >=.10 absolute escape gain, 10%/.02 decomposition and explicit diagnosis precedence before outcomes',
        technical_gate='all 18 cases finite coefficients, whitened latent condition<=1e4, active/zero RMSE<=1; instability alone not failure',
        selection='lexicographic AUPRC, pooled recall, missed median rank, missed topK, active RMSE, zero RMSE, AONLY NRMSE; ISO/DIAG near-tie preference',
        selection_aggregation='paired arithmetic means of dataset scalar recovery; pooled edge-instance missed metrics; count-pooled support; network seeds separate clusters',
        diagnostic_when_no_selection='BCV_ISO fixed prospective diagnostic reference; not a selected winner and cannot open confirmation/profiles',
        optional_crossrep=False,crossrep_policy='optional diagnostic disabled; CSV records NOT_RUN_OPTIONAL, never selection',
        controlled_covariance_qualification=dict(d=20,seeds=[381000,381001,381002],sample_sizes=[100,300,1000,5000],
            policy='report stochastic risk curves; finite available matrices and positive shrinkage geometry required; inadmissible BCV stays NA'),
        Q_policy=old['Q_policy'],A_stability_projection=False,edge_score='unprojected five-lag coefficient norm; original within-target source tie order',
        profile_scope='DEV_ONLY',profile_candidates='truth-free top2 excluded per target under frozen selected method; no truth-added candidates',
        profile_optimizer=dict(method='bounded',xatol=1e-6,maxiter=96,maximum_upper_expansions=0,
            flat_relative_likelihood_tolerance=1e-8,bounds='[0,2*max(norm(selected edge),.05)]'),
        profile_Q_B='fixed saved 38F B/Q; exact 38I innovations filter, no stability projection, no p-values',
        diagnosis_precedence='implementation; strong confirmation; confirmation; no technical stability; no dev edge value/overregularization; decomposition bottleneck; profile support; stabilization only; inconclusive',
        scale_ready=False,integrate_with_38F=False,workers=1,inner_threads=1,
        aggregate_RAM_limit_bytes=old['aggregate_RAM_limit_bytes'],limits=old['limits'],
        parent_configuration_digest=configuration_digest(old),historical_input_manifest_SHA256=file_hash(root/'historical_input_hashes.json'),
        implementation_hashes={**json.loads((root/'historical_source_hashes.json').read_text()),**{p.as_posix():file_hash(p) for p in sorted(files)}})


def initialize(root=ROOT):
    inventory(root); cfg=configuration(root); digest=configuration_digest(cfg); path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:
        raise ValueError('38J source/numerical configuration changed; prior results preserved')
    atomic_json(cfg,path); atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes']),root/'implementation_manifest.json')
    return cfg,digest


def prepare_case(root,digest,n,r,rho):
    k=key(n,r,rho); fd=configuration_digest(config_at(PARENT)); iid=configuration_digest(config_at(IROOT))
    for name in ('DATA_'+k,'S_'+k,'B_'+k,'T_'+k+'_e025'):
        unit(root,digest,name,lambda name=name:historical_unit(PARENT,fd,name))
    unit(root,digest,'HIST_'+k,lambda:historical_unit(IROOT,iid,'CASE_'+k))
    return k

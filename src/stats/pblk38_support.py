"""Frozen 38L design and read-only, checksummed 38K inputs."""
from src.utils.pblk38_environment import configure,ROOT,CACHE
configure()
import json
from pathlib import Path
import numpy as np
from src.utils.qshrink38_io import atomic_json,unit as base_unit
from src.utils.dntk38_io import unit as historical_unit
from src.utils.brdg38_io import posterior_unit as compressed
from src.stats.gp_moment_meg_support import file_hash,filesystem_path
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.dntk38_support import cases,key,metadata,IND,OPTIONS

KROOT=Path('results/experiment_38k_frozen_posterior_dantzig').resolve()
REGIMES=('TTT','ITT','TIT','TTI','IIT','ITI','TII','III')
LABELS=dict(TTT='TRUE_POST',ITT='A_IND_ONLY',TIT='B_IND_ONLY',TTI='Q_IND_ONLY',
    IIT='A_B_IND',ITI='A_Q_IND',TII='B_Q_IND',III='IND_POST')
LEVELS=(0.,.25,.5,.75,1.)


class ImplementationFailure(RuntimeError):
    category='38L_IMPLEMENTATION_FAILURE'


class ReplayFailure(ImplementationFailure):
    category='38L_POSTERIOR_REPLAY_FAILURE'


def unit(root,digest,name,calculate=None):
    return base_unit(filesystem_path(root),digest,name,calculate)


def old_digest():
    return configuration_digest(json.loads((KROOT/'experiment_config.json').read_text()))


def old(name):
    value=historical_unit(KROOT,old_digest(),name)
    if value is None:
        raise ImplementationFailure('Missing completed 38K input '+name)
    return value


def old_posterior(k,code):
    name='LAT_'+k+'_'+code
    pointer=json.loads((KROOT/'artifacts'/(name+'.npz.json')).read_text())
    return compressed(filesystem_path(KROOT),pointer['configuration_digest'],name)


def meta(case,regime=None,phase='PHASE_A'):
    n,r,rho=case
    value=metadata(n,r,rho,'POSTERIOR_RESPONSE_MAP',regime)
    value.update(experiment='38L',scope='DEV',phase=phase,regime=regime,
        confirmation_label='NOT_OPENED_IN_38L',truth_only_diagnostic=True)
    return value


def inventory(root=ROOT):
    root=Path(root)
    for folder in ('artifacts','checkpoints','logs','plots','resources','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    target=root/'historical_input_hashes.json'
    if target.exists():
        verify_history(root); return
    status=json.loads((KROOT/'progress_status.json').read_text())
    if not status['complete'] or status['completed_posterior_comparisons']!=54:
        raise ImplementationFailure('38L requires completed 38K with all54 comparisons')
    files=[KROOT/n for n in ('experiment_config.json','implementation_manifest.json','_COMPLETED.json','progress_status.json')]
    for case in cases():
        k=key(*case)
        names=['DATA_'+k,'HIST_'+k,'B_'+k,'S_'+k]
        names += [prefix+k+'_'+code for prefix in ('POST_','FIT_') for code in ('T','I')]
        for name in names:
            p=KROOT/'artifacts'/(name+'.pkl'); files.extend((p,p.with_suffix('.sha256.json')))
        for code in ('T','I'):
            p=KROOT/'artifacts'/('LAT_'+k+'_'+code+'.npz.json')
            rec=json.loads(p.read_text()); files.extend((p,p.parent/rec['file']))
    cfg=json.loads((KROOT/'experiment_config.json').read_text())
    sources={**cfg['implementation_hashes'],**cfg['dependency_hashes']}
    for name,sha in sources.items():
        if file_hash(name)!=sha:
            raise ImplementationFailure('38K implementation/dependency changed: '+name)
    atomic_json({str(p):file_hash(p) for p in sorted(set(files))},target)
    atomic_json(sources,root/'historical_source_hashes.json')


def verify_history(root=ROOT):
    for manifest in ('historical_input_hashes.json','historical_source_hashes.json'):
        for name,sha in json.loads((Path(root)/manifest).read_text()).items():
            if file_hash(name)!=sha:
                raise ImplementationFailure('Historical noninterference failed: '+name)
    atomic_json(dict(passed=True),Path(root)/'historical_noninterference.json')


def configuration(include_null=False,root=ROOT):
    previous=json.loads((KROOT/'experiment_config.json').read_text())
    files=[p for directory in ('src','experiments','tests','docs') for p in Path(directory).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and
        (p.name.startswith(('pblk38_','test_pblk38_')) or p.name=='experiment_38l_posterior_parameter_block_attribution.py')]
    return dict(experiment='38L_posterior_parameter_block_attribution',M_x=20,M_y=40,p=5,T=1000,
        historical_N_eff=999,n_frequencies=128,solver='BLOCK_FILTER_STRUCTURED_RTS',replay_tolerance=1e-9,
        replay_minimum_tolerance=1e-8,replay_policy='strict1e-9 on full float64 arrays; no relaxed fallback',
        moment_boundary_rule=previous['moment_boundary_rule'],regimes=list(REGIMES),
        cases=[list(c) for c in cases()],basis_centers=[0,2,7,15],basis_widths=[1.25,2,4,6],
        basis_normalization='independent L2; no orthogonalization',solver_options=OPTIONS,
        methods=['PM_OLS','PM_GROUP_LASSO'],primary_method='PM_OLS',one_E_step=True,no_parameter_feedback=True,
        secondary_policy='exact38K MATCHED_K; completed TTT/III group estimates reused after replay; never determines attribution alone',
        primary_pressure_reference='PRESSURE_AT_ZERO',pressure_standardization='exact38K Gs/hs; no reference coefficient at zero',
        decomposition=['TTT_G_TTT_H','TTT_G_HYBRID_H','HYBRID_G_TTT_H','HYBRID_G_HYBRID_H'],
        normalization='signed, unclipped; denominator<=1e-12*max(1,abs(TTT),abs(III)) flagged; nonpositive loss excluded from dominance',
        attribution_metrics=['A_norm_AUPRC','fixedK_pooled_recall','MISSED_ACTIVE_TOPK_FRACTION','MISSED_ACTIVE_RANK_MEDIAN',
            'MISSED_ACTIVE_NORM_RATIO','A_active_RMSE','GC_AONLY_AUPRC','state_NRMSE'],
        shapley='exact all subsets; signed unbounded shares; efficiency checked1e-10 scale',
        factorial='orthogonal effect=sum(product codes * metric)/4; regression coefficient=effect/2; signed loss effects also saved',
        dominance=dict(share=.50,metrics=4,median_pairwise_share_gap=.15),
        interaction_material=dict(absolute_effect_fraction=.25,metrics=3),
        interpretation=dict(moment_TRUE_like=.25,moment_IND_like=.75,moment_metrics=4,
            substantial_share=.20,substantial_metrics=3,interaction_dominant=.50,interaction_metrics=3,
            ties='INCONCLUSIVE',likelihood_flat_relative=1e-8),
        phaseB_gate=['A_POSTERIOR_FEEDBACK_DOMINANT','AB_INTERACTION_MATERIAL','AQ_INTERACTION_MATERIAL'],
        intervention_levels=list(LEVELS),include_null_controls=bool(include_null),null_levels=[0.,.5,1.],
        control_selection='same dataset/target; closest true group norm then source index; unavailable recorded; deduplicate identical interventions',
        null_selection='one per missed dataset/target; greatest IND null norm then source; match smallest missed source for injected truth shape',
        phaseB_support=dict(output0_max=.25,output1_min=.60,median_gain_min=.35,pressure_rank_gain_min=5.),
        self_reinforcement=dict(median_slope_min=.5,require_output0_below_input1=True),
        response_map_name='POSTERIOR_RESPONSE_MAP',stable_projection=False,Q_updated=False,confirmation_opened=False,
        FULL_DANTZIG_EM_RECOMMENDED=False,LYU_INFERENCE_EXTENSION_WORTH_DERIVING=False,
        NOISE_AWARE_INDEPENDENT_YW_BRANCH='closed',NEW_SPARSE_OPTIMIZER_SEARCH=False,SCALE_READY=False,
        workers=1,inner_threads=1,aggregate_RAM_limit_bytes=previous['aggregate_RAM_limit_bytes'],limits=previous['limits'],
        numerical_versions=previous['numerical_versions'],historical_38K_digest=old_digest(),
        historical_input_manifest_SHA256=file_hash(Path(root)/'historical_input_hashes.json'),
        implementation_hashes={**json.loads((Path(root)/'historical_source_hashes.json').read_text()),**{p.as_posix():file_hash(p) for p in sorted(files)}},
        dependency_hashes=previous['dependency_hashes'])


def initialize(config,root=ROOT):
    digest=configuration_digest(config); path=Path(root)/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=config:
        raise ImplementationFailure('38L configuration changed; completed work preserved, use original options/source')
    atomic_json(config,path)
    atomic_json(dict(configuration_digest=digest,files=config['implementation_hashes'],dependencies=config['dependency_hashes']),Path(root)/'implementation_manifest.json')
    return digest


def prepare_case(root,digest,case):
    k=key(*case)
    for name in ('DATA_'+k,'HIST_'+k,'B_'+k,'S_'+k):
        unit(root,digest,name,lambda name=name:old(name))
    return k

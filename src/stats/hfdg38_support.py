"""Frozen 38G protocol and read-only completed 38F lineage."""
from src.utils.hfdg38_environment import configure
configure()
import json
from pathlib import Path
import platform
import sys
import numpy as np
from src.stats.gp_moment_meg_support import file_hash,unit as parent_unit
from src.stats.spgp38_support import cases,key,config_at,metadata as parent_metadata
from src.utils.hfdg38_environment import ROOT
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import unit,atomic_json
from src.stats.hfdg38_geometry import PRIMARY_EPS,AUDIT_EPS,SVD_RTOL,GRADIENT_TOLERANCE,STABILITY_TOLERANCE

PARENT=Path('results/experiment_38f_sparse_tempered_gp_varx_no_lgc').resolve()
BASE='BASELINE_IND_TRF_Q010'; TWO='TWO_SCORE_38F'; THREE='THREE_SCORE_HFD_TGP_Q010'


def metadata(n,rep,rho,method):
    row=parent_metadata(n,rep,rho,method,.25 if method!=BASE else None)
    row['confirmation_label']='' if row['scope']=='DEV' else '38G_HELD_OUT_FROM_SCORE_RULE_TUNING; 38G_FROZEN_THREE_SCORE_CONFIRMATION'
    return row


def read_parent(name):
    return parent_unit(PARENT,configuration_digest(config_at(PARENT)),name)


def inventory(root=ROOT):
    for folder in ('artifacts','checkpoints','logs','plots','stage_0_inventory','stage_1_validation','_cache/logs','_cache/resources'):
        (root/folder).mkdir(parents=True,exist_ok=True)
    if (root/'historical_input_hashes.json').exists():
        verify_history(root); return
    cfg=config_at(PARENT); completion=json.loads((PARENT/'_COMPLETED.json').read_text())
    if completion['configuration_digest']!=configuration_digest(cfg) or json.loads((PARENT/'selected_kernel.json').read_text())['eta']!=.25:
        raise ValueError('Completed frozen eta=.25 38F results are required')
    files=[PARENT/name for name in ('experiment_config.json','implementation_manifest.json','_COMPLETED.json',
        'selected_kernel.json','frozen_screen_rule.json','support_rule.json','basis_config.json','decision_details.json')]
    for scope in ('DEV','CONF'):
        for n,r,rho in cases(scope):
            k=key(n,r,rho)
            for name in ('DATA_'+k,'S_'+k,'B_'+k,'T_'+k+'_e025'):
                p=PARENT/'artifacts'/(name+'.pkl'); files += [p,p.with_suffix('.sha256.json')]
            p=PARENT/'checkpoints'/('B_'+k+'.pkl.model.json'); rec=json.loads(p.read_text())
            files += [p,p.parent/rec['state_file']]
    sources={p.as_posix():file_hash(p) for p in Path('src').rglob('*.py') if not p.name.startswith('hfdg38_')}
    for p,sha in cfg['implementation_hashes'].items():
        if file_hash(p)!=sha:
            raise ValueError('Frozen 38F implementation changed: '+p)
        sources[p]=sha
    atomic_json({str(p):file_hash(p) for p in sorted(set(files))},root/'historical_input_hashes.json')
    atomic_json(sources,root/'historical_source_hashes.json')
    atomic_json(dict(python=sys.version,platform=platform.platform(),inner_threads=1),root/'environment.json')


def verify_history(root=ROOT):
    for name in ('historical_input_hashes.json','historical_source_hashes.json'):
        for p,sha in json.loads((root/name).read_text()).items():
            if file_hash(p)!=sha:
                raise ValueError('38G historical noninterference failed: '+p)
    atomic_json(dict(passed=True),root/'historical_noninterference.json')


def configuration(root=ROOT):
    old=config_at(PARENT)
    remove={'experiment','implementation_hashes','primary_methods','protocol_revision','previous_38f_digest',
        'historical_input_manifest_SHA256','criteria','triage_selection','confirmation_gate','diagnosis_precedence','progress_total','etas','kernel_matrices'}
    cfg={k:v for k,v in old.items() if k not in remove}
    files=[p for directory in ('src','experiments','tests','docs') for p in Path(directory).rglob('*') if p.is_file() and
        p.suffix in ('.py','.md') and (p.name.startswith(('hfdg38_','test_hfdg38_')) or p.name=='experiment_38g_three_score_hfd_support.py')]
    cfg.update(experiment='38G_three_score_HFD_support',primary_methods=[BASE,TWO,THREE],eta=.25,workers=1,
        score_label='OBSERVED_SCORE_HFD_SUPPORT_DIAGNOSTIC_ONLY',score_interpretation='OBSERVED_LIKELIHOOD_SUPPORT_EVIDENCE',
        primary_HFD_epsilon=PRIMARY_EPS,audit_HFD_epsilon=AUDIT_EPS,SVD_relative_cutoff=SVD_RTOL,
        HAC_bandwidth=10,HAC_kernel='uncentered Bartlett/Newey-West; include t=0; truncated available lags; no centering',
        HAC_implementation='src.stats.edge_orthogonal_uq.hac_meat; SUM output divided by T for J; sandwich Hmean+ J Hmean+T / T',
        score_implementation='36B canonical innovations finite differences; total Fisher identity recomputed by Kalman/RTS validates gradient and differentiates observed bread',
        backend='qualified BLOCK_FILTER_STRUCTURED_RTS full-moment drive interface; canonical pinv filter/RTS bridge required before production',
        q20_score_adapter='observed 20-sample prehistory -> same 4 TRF features, B=Theta at nb=1; no loss of deterministic drive',
        audit_panel='fixed edge target=0 source=1 on each dataset; primary/audit eps before fusion; small validation also tests active and null fixed edges',
        invalid_rank_policy='raw HFD invalid scores stay NA; rank after every valid source, ties by ascending source; no raw zero imputation',
        fusion='equal weights of within-target normalized ranks; self excluded; exactly same offdiagonal K_i as 38F',
        numerical_limits=dict(gradient_relative=GRADIENT_TOLERANCE,epsilon_H_relative=STABILITY_TOLERANCE,valid_edge_fraction=.95),
        support_gates=dict(increment_pooled_recall=.02,increment_min_network_recall=.03,rescue_fraction=.30,
            demoted_active_not_exceed_rescued=True,development_recall=.95,development_min_network=.90,
            confirmation_recall=.95,confirmation_min_network_preferred=.90),
        final_limits=dict(active_A_ratio=1.05,zero_A_ratio=1.05,B_ratio=1.05,state_MSE_ratio=1.03,
            GC_AUPRC_loss=.01,GC_NRMSE_ratio=1.03,FP_mean_vs_two_ratio=1.05,FP_q95_vs_two_strict_reduction=True,
            FP_q95_vs_baseline_strong_ratio=1.10,min_converged_per_rho=8),
        network_consistency='pooled support recall nondecreasing in each network; GC preservation bounds hold per network/rho; raw improvement signs reported',
        FP95_definition='all true-null offdiagonal edges whose saved 38F integrated GC is >= its per-dataset null Q95; tied boundary included',
        diagnoses=['THREE_SCORE_HFD_SUPPORT_VALIDATED','THREE_SCORE_HFD_SUPPORT_PARTIAL_SUCCESS','HFD_SCORE_NO_INCREMENTAL_SUPPORT_VALUE',
            'HFD_SCORE_NUMERICALLY_UNRELIABLE','HFD_RESCUES_ACTIVES_BUT_INCREASES_FP_TAIL','HFD_REDUCES_FP_TAIL_BUT_LOSES_ACTIVES',
            'THREE_SCORE_SUPPORT_DOES_NOT_TRANSFER','THREE_SCORE_SUPPORT_IMPROVES_SELECTION_BUT_NOT_FINAL_ESTIMATOR','INCONCLUSIVE'],
        lgc_enabled=False,lgc_used_in_gates=False,posthoc_lgc_default=True,
        LGC_status='isolated secondary phase after main completion; never changes main gates; failures remain NA; separately resumable',
        historical_input_manifest_SHA256=file_hash(root/'historical_input_hashes.json'),parent_configuration_digest=configuration_digest(old),
        implementation_hashes={**json.loads((root/'historical_source_hashes.json').read_text()),**{p.as_posix():file_hash(p) for p in sorted(files)}})
    return cfg


def initialize(root=ROOT):
    inventory(root); cfg=configuration(root); digest=configuration_digest(cfg)
    p=root/'experiment_config.json'
    if p.exists() and json.loads(p.read_text())!=cfg:
        raise ValueError('38G implementation/numerical configuration changed; checkpoints preserved')
    atomic_json(cfg,p); atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes']),root/'implementation_manifest.json')
    for name in ('frozen_screen_rule.json','basis_config.json'):
        atomic_json(json.loads((PARENT/name).read_text()),root/name)
    atomic_json({k:cfg[k] for k in ('score_label','score_interpretation','primary_HFD_epsilon','audit_HFD_epsilon','SVD_relative_cutoff',
        'HAC_bandwidth','HAC_kernel','HAC_implementation','score_implementation','backend','q20_score_adapter','audit_panel','numerical_limits')},root/'hfd_hac_config.json')
    return cfg,digest


def prepare_case(root,digest,n,r,rho):
    k=key(n,r,rho)
    for name in ('DATA_'+k,'S_'+k,'B_'+k,'T_'+k+'_e025'):
        unit(root,digest,name,lambda name=name:read_parent(name))
    return k

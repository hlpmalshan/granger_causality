"""Frozen approved 40A design and isolated historical lineage."""
from src.utils.pm40_environment import configure,ROOT,BROOT,AROOT,TROOT,PARENTS
configure()
import json
from pathlib import Path
from src.utils.qshrink38_io import unit,atomic_json,atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash


def name(spec):return f"FIT_{spec['stage']}_{spec['arm']}_s{spec['start']}"


def jobs():return [dict(stage=stage,arm=arm,start=start) for stage,arms in [('I','ABCD'),('II','AD')] for arm in arms for start in range(3)]


def inventory():
    return {label:{str(p.relative_to(parent)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,SHA256=file_hash(p))
        for p in parent.rglob('*') if p.is_file()} for label,parent in PARENTS.items()}


def snapshot(root):
    root=Path(root)
    for folder in ('artifacts','checkpoints','plots','logs','resources','_cache/logs','_cache/resources'):(root/folder).mkdir(parents=True,exist_ok=True)
    path=root/'historical_file_inventory.json'
    if path.exists():verify_parents(root)
    else:atomic_json(inventory(),path)


def verify_parents(root):
    if json.loads((Path(root)/'historical_file_inventory.json').read_text())!=inventory():raise ValueError('Historical outputs or metadata changed')


def numerical():
    return dict(maximum_sweeps={'I':50,'II':75},eta=dict(A=1.,B=.25,C=.25,D=.25),minimum_relative_step=1/64,
        nuisance_period=dict(A=1,B=4,C=4,D=1),lambda_fraction=.003,ridge_A=1e-4,
        solver_max_iter=5000,solver_tolerance=1e-7,gamma_fraction=.1,trust_radius=.05,maximum_trust_doublings=60,
        convergence_parameter_tolerance=1e-5,convergence_likelihood_tolerance=1e-8,consecutive_full_sweeps=3)


def configuration(root):
    parent=json.loads((BROOT/'experiment_config.json').read_text())
    own=[p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*') if p.is_file() and p.suffix in ('.py','.md')
        and (p.name.startswith(('pm40_','test_pm40_')) or p.name=='experiment_40a_posterior_moment_blockwise_two_timescale.py')]
    extra=['src/ssm/em_varx_p_known_c_group_lasso_posterior_moments.py','src/ssm/em_varx_p_known_c_group_lasso_controlled.py',
        'src/ssm/em_varx_p_known_c_l1_mstep_posterior_moments.py','src/ssm/bq38_moments.py','src/ssm/qshrink38_covariance.py',
        'src/ssm/trfb38_joint_mstep.py','src/ssm/restart38_kalman.py']
    return dict(experiment='40A_posterior_moment_blockwise_two_timescale',case=parent['case'],numerical=numerical(),jobs=jobs(),
        objective='Exact historical standardized group-lasso candidate; lambda_fraction=.003 recomputed from each original standardized conditional cross moment; off-diagonal groups only; self ridge retained',
        proximal='(N/q)*historical standardized objective + gamma/2*physical row displacement squared; gamma standardized diagonal=gamma*q/(N*scale^2)',
        initial_distribution='Historical production TRF smoother, including existing innovation jitter and Joseph-equivalent correction',
        moment_window='t=1,...,999, posterior companion covariance and lag-one cross covariance included',
        B_Q='Existing conditional four-basis Theta and residual Q_FIX_010; point A, no invented A posterior covariance',
        starts='Historical cold A1=.35I, A2=-.05I; perturbation seeds101/202, norm .05; Theta0/Q.5I in Stage II',
        K_definition='True offdiagonal edge count, evaluation only; missed edges from historical IND top-K; stable row-major tie order',
        n_frequencies=128,latent_NMSE_tolerance=.05,promising_requires_all_three_converged=True,
        promising_scope='Separate Stage I/II median comparisons; overall promising only if both pass',
        workers=1,inner_threads=1,limits=parent['limits'],aggregate_RAM_limit_bytes=parent['aggregate_RAM_limit_bytes'],
        B_digest=configuration_digest(parent),A_digest=parent['A_digest'],T_digest=parent['T_digest'],
        implementation_hashes={**parent['implementation_hashes'],**{p.as_posix():file_hash(p) for p in own},**{p:file_hash(p) for p in extra}},
        dependency_hashes={**parent['dependency_hashes'],str(ROOT/'_dependencies/threadpoolctl.py'):file_hash(ROOT/'_dependencies/threadpoolctl.py')})


def initialize(root,cfg):
    path=Path(root)/'experiment_config.json'
    if path.exists() and json.loads(path.read_text())!=cfg:raise ValueError('40A frozen source/numerical configuration changed; existing work preserved')
    atomic_json(cfg,path);digest=configuration_digest(cfg)
    atomic_json(dict(configuration_digest=digest,files=cfg['implementation_hashes'],estimator_only_change='A update architecture',
        approved_objective_override=cfg['objective'],historical_sources_unchanged=True),Path(root)/'implementation_manifest.json')
    return digest


def import_states(root,cfg,digest):
    from src.stats.pm40_imports import import_states as load
    return load(root,cfg,digest)

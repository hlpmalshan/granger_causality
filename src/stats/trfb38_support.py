"""Frozen 38B numerical protocol, lineage and resumable configuration identity."""
from src.utils.trfb38_environment import configure
configure()
import json
from pathlib import Path
import numpy as np
from src.utils.qshrink38_io import atomic_json, atomic_csv
from src.utils.edge_uq_experiment_support import configuration_digest
from src.stats.gp_moment_meg_support import file_hash
from src.stats.trfb38_inventory import inventory, verify_history, PARENT, ROOT, STAGES
from src.ssm.trfb38_basis import gaussian_basis, CENTERS, WIDTHS
from src.ssm.hybrid_gp_refit import array_hash
from src.utils.restart38_environment import verify_threads


def configuration(root=ROOT):
    old = json.loads((PARENT/'experiment_config.json').read_text())
    files = [p for directory in ('src', 'experiments', 'tests', 'docs') for p in Path(directory).rglob('*')
        if p.is_file() and p.suffix in ('.py', '.md') and
        (p.name.startswith(('trfb38_', 'test_trfb38_')) or p.name == 'experiment_38b_trf_b.py')]
    return dict(experiment='38B_q20_TRF_B', M_x=20, M_y=40, T=1000, p=5, nb=21, K_B=4,
        basis_centers=list(CENTERS), basis_widths=list(WIDTHS), basis_normalization='independent column L2; no orthogonalization',
        n_frequencies=128, tolerance=1e-4, observed_likelihood_tolerance=1e-6, maximum_iterations=1600,
        inner_threads=1, workers=2, checkpoint_every_iterations=10, solver='BLOCK_FILTER_STRUCTURED_RTS',
        kernel_matrix=old['kernel_matrix'], inherited=old['inherited'], Q_rules=['Q_RAW', 'Q_FIX_010'],
        Q_FIX_010_status='working shrinkage comparator; not a validated winner', permanent_Q_freeze=False,
        N_eff_policy='latent T-1=999, including ghost-lag posterior moments; oracle conditional T-p=995',
        Theta_covariance='point estimate; historical conditional q(A) covariance retained for ARD',
        input_boundary_policy='historical stress: unchanged zero-padding; matched: save observed 20-sample burn-in prehistory',
        initialization='historical cold A1=.35I A2=-.05I; alpha=a0/b0; Theta=0; Q=.5I; no fitted/truth B initialization',
        update_order=['RTS complete moments', 'joint A/Theta means', 'historical A projection',
                      'one conditional Theta recenter if projection relative change>64eps',
                      'ARD using final A and conditional covariance', 'posterior innovation S_w', 'Q',
                      'observed likelihood', 'strict convergence'],
        A_posterior_jitter=1e-8, Theta_scientific_ridge=0., failure_only_machine_ridge_trace_factor=1e-10,
        Q_floor=1e-8, Theta_truth_seed_offset=3882000, long_lag_energy_numerical_degeneracy_threshold=1e-8,
        identifiability='center posterior/observed moments; standardize variances; whitened cross-covariance CCA',
        comparison=dict(relative_recovery_tolerance=.05, absolute_AUPRC_tolerance=.02,
            convergence_mandatory=True, no_undeclared_scientific_success_cutoffs=True),
        Q_decision='working preference only under lower Q RMSE on every paired dataset, all candidate fits converged and no collapse, recovery preserved within 5% / 0.02; otherwise mixed',
        oracle_prior='same frozen A prior and iterative ARD, same Q rules, fully observed conditional transition likelihood',
        aggregate_RAM_limit_bytes=old['aggregate_RAM_limit_bytes'], limits=old['limits'],
        primary_networks=[370106, 370107, 370108], observation_replicates=[0, 1, 2],
        implementation_hashes={p.as_posix():file_hash(p) for p in sorted(files)},
        historical_input_manifest_SHA256=file_hash(root/'historical_input_hashes.json'),
        original_source_manifest_SHA256=file_hash(root/'source_manifest.csv'),
        parent_configuration_digest=configuration_digest(old))


def initialize(root=ROOT):
    records = inventory(root)
    verify_history(root)
    config = configuration(root); digest = configuration_digest(config)
    path = root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        production = [p for p in (root/'checkpoints').glob('*.model.json') if not p.name.startswith('PREFLIGHT_')]
        production += [p for p in (root/'artifacts').glob('*.pkl') if not p.name.startswith('PREFLIGHT_')]
        if production or (root/'_COMPLETED.json').exists():
            raise ValueError('38B source/numerical configuration mismatch; prior outputs and checkpoints preserved')
        old_config = json.loads(path.read_text())
        atomic_json(old_config, root/'stage_1_unit_tests'/'draft_configs'/
                    (configuration_digest(old_config)[:12]+'.json'))
    atomic_json(config, path)
    atomic_json(dict(configuration_digest=digest, files=config['implementation_hashes']), root/'implementation_manifest.json')
    atomic_json(dict(verified_threadpools=verify_threads(), threads_per_worker=1), root/'stage_0_inventory'/'thread_verification.json')
    for name in ('frozen_screen_rule.json', 'frozen_kernel.json'):
        value = json.loads((PARENT/name).read_text())
        if (root/name).exists() and json.loads((root/name).read_text()) != value:
            raise ValueError('Frozen input changed: '+name)
        atomic_json(value, root/name)
    G = gaussian_basis()
    if np.linalg.matrix_rank(G) != 4:
        raise ValueError('Frozen TRF basis is rank deficient')
    atomic_json(dict(q=20, physical_lags=21, K_B=4, centers=CENTERS, widths=WIDTHS,
        rank=int(np.linalg.matrix_rank(G)), condition_number=float(np.linalg.cond(G)),
        condition_number_Gram=float(np.linalg.cond(G.T@G)), column_norms=list(np.linalg.norm(G, axis=0)),
        basis_SHA256=array_hash(G), normalization='column L2; no orthogonalization'), root/'basis_config.json')
    atomic_csv([dict(lag=i, **{f'G_{r}':G[i, r] for r in range(4)}) for i in range(21)], root/'trf_basis.csv')
    return config, digest, records

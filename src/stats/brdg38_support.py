"""Immutable endpoint inventory and predeclared mechanism-localization protocol."""
from src.utils.brdg38_environment import configure
configure()
import json
from pathlib import Path
import platform
import sys
import numpy as np
import scipy
import pandas as pd
from src.stats.gp_moment_meg_support import file_hash, unit
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json
from src.utils.brdg38_environment import ROOT

PARENT = Path('results/experiment_38c_identifiability_rho_u').resolve()
RHOS = (0., .95)
ALPHAS = (0., .25, .5, .75, 1.)


def parent_config():
    return json.loads((PARENT/'experiment_config.json').read_text())


def parent_unit(name):
    return unit(PARENT, configuration_digest(parent_config()), name)


def case_key(n, rep, rho):
    return f'{n}r{rep}_r{round(100*rho):03d}'


def data_name(n, rep, rho):
    return f'DATA_{case_key(n, rep, rho)}'


def reference_name(n, rep, rho, branch):
    return f'C_{case_key(n, rep, rho)}_{branch}_fit'


def cases():
    return [(n, rep, rho) for rho in RHOS for n in (370106, 370107, 370108) for rep in range(3)]


def inventory(root=ROOT):
    for name in ('artifacts', 'checkpoints', 'logs', 'plots', '_cache/logs', '_cache/resources', 'stage_0_inventory', 'stage_1_validation'):
        (root/name).mkdir(parents=True, exist_ok=True)
    if (root/'historical_input_hashes.json').exists():
        verify_history(root); return
    parent = parent_config()
    terminal = json.loads((PARENT/'_COMPLETED.json').read_text())
    if terminal['configuration_digest'] != configuration_digest(parent):
        raise ValueError('38C completion/configuration mismatch')
    for name, sha in parent['implementation_hashes'].items():
        if file_hash(name) != sha:
            raise ValueError('Frozen 38C implementation changed: '+name)
    files = [PARENT/name for name in ('experiment_config.json', '_COMPLETED.json', 'basis_config.json',
        'frozen_screen_rule.json', 'frozen_kernel.json', 'per_run_metrics.csv', 'rho_group_summary.csv', 'decision_summary.csv')]
    for n, rep, rho in cases():
        names = [data_name(n, rep, rho)]
        for branch in ('ORACLE', 'LATENT'):
            fit = reference_name(n, rep, rho, branch)
            names += [fit, fit.removesuffix('_fit')+'_eval']
            if not parent_unit(fit)['row']['converged']:
                raise ValueError('38D requires a converged 38C endpoint reference: '+fit)
        for name in names:
            path = PARENT/'artifacts'/(name+'.pkl')
            files.extend((path, path.with_suffix('.sha256.json')))
    source = {p.as_posix():file_hash(p) for p in Path('src').rglob('*.py') if not p.name.startswith('brdg38_')}
    source.update(parent['implementation_hashes'])
    atomic_json({str(p):file_hash(p) for p in files}, root/'historical_input_hashes.json')
    atomic_json(source, root/'historical_source_hashes.json')
    atomic_json(dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
        platform=platform.platform(), threads_per_worker=1), root/'environment.json')


def verify_history(root=ROOT):
    for name in ('historical_input_hashes.json', 'historical_source_hashes.json'):
        for path, sha in json.loads((root/name).read_text()).items():
            if file_hash(path) != sha:
                raise ValueError('Historical input/source changed: '+path)
    atomic_json(dict(passed=True), root/'historical_noninterference.json')


def configuration(root=ROOT):
    parent = parent_config()
    files = [p for folder in ('src','experiments','tests','docs') for p in Path(folder).rglob('*')
        if p.is_file() and p.suffix in ('.py','.md') and
        (p.name.startswith(('brdg38_','test_brdg38_')) or p.name == 'experiment_38d_oracle_smoother_bridge.py')]
    old = {k:v for k,v in parent.items() if k not in ('experiment','implementation_hashes','decision_rules',
        'rho_u_values','branches','required_fits_per_branch','historical_input_manifest_SHA256','historical_source_manifest_SHA256')}
    return {**old, 'experiment':'38D_oracle_smoother_bridge', 'rho_u_values':list(RHOS), 'alphas':list(ALPHAS),
        'primary_GC':'AONLY: estimated A with true Q; separately retain END_TO_END with estimated Q',
        'fixed_posterior_policy':'one true-parameter E-step; frozen 999-transition posterior moments throughout A/Theta/ARD/Q optimization; no subsequent E-step',
        'observed_regression_policy':'identical 38C fully observed q20 solver, 995 transitions, cold initialization, no E-step',
        'fixed_statistics_likelihood':'expected complete-data transition log likelihood; not observed sensor likelihood',
        'posterior_PSD_relative_tolerance':1e-10, 'replay_rtol':1e-9, 'replay_atol':1e-10,
        'near_oracle_fraction':.20, 'large_fraction':.70, 'minor_fraction':.30,
        'gap_denominator_epsilon_factor':64., 'gap_fraction_clip':False,
        'decision_precedence':['INCONCLUSIVE if incomplete, nonconverged, invalid or no adverse full gap',
            'STATE_ERROR_NOT_SUFFICIENT when both LP endpoint fractions <=0.30',
            'POSTERIOR_MEAN_APPROXIMATION_DOMINANT when TP mean large and TP moments near oracle',
            'EM_PARAMETER_FEEDBACK_DOMINANT when TP moments near oracle and LP adds >=0.30 gap',
            'INTRINSIC_POSTERIOR_UNCERTAINTY_DOMINANT when TP mean/moments explain >=0.70 and LP adds <=0.30',
            'MIXED_POSTERIOR_AND_EM_FEEDBACK when TP and additional LP each contribute >=0.30',
            'otherwise INCONCLUSIVE'],
        'classification_consistency':'both self-A RMSE and primary AONLY GC AUPRC; require consistent network-cluster category; report rho-specific categories',
        'matched_state_error':'piecewise-linear interpolation inside overlap only, no extrapolation or additional fits',
        'sensitivity_amplification':'5% larger adverse A and GC sensitivity at rho=.95 with consistent network directions; sign reversals flagged',
        'expected_cases':18, 'expected_response_rows':180, 'expected_unique_curve_refits':144,
        'expected_fixed_moment_refits':18, 'expected_single_E_steps':36,
        'parent_configuration_digest':configuration_digest(parent),
        'historical_input_manifest_SHA256':file_hash(root/'historical_input_hashes.json'),
        'implementation_hashes':{**json.loads((root/'historical_source_hashes.json').read_text()),
                                 **{p.as_posix():file_hash(p) for p in sorted(files)}}}


def initialize(root=ROOT):
    inventory(root); cfg=configuration(root); digest=configuration_digest(cfg)
    path=root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError('38D source/numerical configuration mismatch; existing work preserved')
    atomic_json(cfg,path)
    atomic_json(dict(configuration_digest=digest, files=cfg['implementation_hashes']),root/'implementation_manifest.json')
    for name in ('basis_config.json','frozen_screen_rule.json','frozen_kernel.json'):
        atomic_json(json.loads((PARENT/name).read_text()),root/name)
    return cfg,digest

"""Frozen stimulus-persistence protocol and read-only 38B provenance."""
from src.utils.rhoc38_environment import configure
configure()
import json
import platform
from pathlib import Path
import subprocess
import sys
import numpy as np
import scipy
import pandas as pd
from src.stats.gp_moment_meg_support import file_hash, unit
from src.utils.edge_uq_experiment_support import configuration_digest
from src.utils.qshrink38_io import atomic_json, atomic_csv
from src.utils.rhoc38_environment import ROOT, CACHE

PARENT = Path('results/experiment_38b_trf_b').resolve()
RHOS = (0., .5, .8, .95)
STAGES = ('stage_0_inventory', 'stage_1_validation', 'stage_2_oracle', 'stage_3_latent', 'plots',
          'logs', 'checkpoints', 'artifacts', '_cache/logs', '_cache/resources')


def parent_config():
    return json.loads((PARENT/'experiment_config.json').read_text())


def parent_unit(name):
    return unit(PARENT, configuration_digest(parent_config()), name)


def inventory(root=ROOT):
    for folder in STAGES:
        (root/folder).mkdir(parents=True, exist_ok=True)
    if (root/'historical_input_hashes.json').exists():
        verify_history(root)
        return
    if not (PARENT/'_COMPLETED.json').exists():
        raise ValueError('38B must be completed before the frozen 38C sweep')
    files = [PARENT/name for name in ('experiment_config.json', 'basis_config.json', 'frozen_screen_rule.json',
        'frozen_kernel.json', 'environment.json', 'decision_summary.json', '_COMPLETED.json', 'unit_test_summary.json')]
    for n in (370106, 370107, 370108):
        for rep in range(3):
            names = [f'MATCHED_data_{n}_{rep}']
            names += [f'MATCHED_{n}r{rep}_Q_FIX_010_{branch}_fit' for branch in ('ORACLE', 'IND-DENSE')]
            for name in names:
                path = PARENT/'artifacts'/(name+'.pkl')
                files.extend((path, path.with_suffix('.sha256.json')))
    sources = [p for p in Path('src').rglob('*.py') if not p.name.startswith('rhoc38_')]
    atomic_json({str(p):file_hash(p) for p in files}, root/'historical_input_hashes.json')
    atomic_json({p.as_posix():file_hash(p) for p in sources}, root/'historical_source_hashes.json')
    atomic_json(dict(python=sys.version, executable=sys.executable, numpy=np.__version__, scipy=scipy.__version__,
        pandas=pd.__version__, platform=platform.platform(), git_commit=subprocess.run(
            ['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()), root/'environment.json')


def verify_history(root=ROOT):
    for name in ('historical_input_hashes.json', 'historical_source_hashes.json'):
        record = json.loads((root/name).read_text())
        for path, sha in record.items():
            if file_hash(path) != sha:
                raise ValueError('Historical input/source changed: '+path)
    atomic_json(dict(passed=True), root/'historical_noninterference.json')


def configuration(root=ROOT):
    parent = parent_config()
    inherited = parent['inherited']
    target = inherited['input_noise_std']**2/(1-inherited['input_AR_coefficient']**2)
    files = [p for directory in ('src', 'experiments', 'tests', 'docs') for p in Path(directory).rglob('*')
        if p.is_file() and p.suffix in ('.py', '.md') and
        (p.name.startswith(('rhoc38_', 'test_rhoc38_')) or p.name == 'experiment_38c_identifiability_rho_u.py')]
    return {**{k:v for k,v in parent.items() if k not in (
        'implementation_hashes', 'Q_rules', 'comparison', 'Q_decision', 'experiment', 'historical_input_manifest_SHA256',
        'original_source_manifest_SHA256', 'parent_configuration_digest')},
        'experiment':'38C_stimulus_persistence_identifiability', 'rho_u_values':list(RHOS),
        'stimulus_target_variance':target, 'stimulus_innovation_std':'sqrt((1-rho_u^2)*target_variance)',
        'stimulus_boundary':'same generator burn-in=200, state burn-in=300, saved observed input prehistory=20',
        'primary_networks':[370106, 370107, 370108], 'observation_replicates':[0, 1, 2],
        'Q_rules':['Q_FIX_010'], 'Q_FIX_010_status':'diagnostic stabilizer, no permanent Q selection',
        'primary_methods':['IND-DENSE'], 'branches':['ORACLE', 'LATENT'], 'required_fits_per_branch':36,
        'reuse_rho_095':'reuse 38B only after bitwise equality of all model/data inputs and numerical configuration',
        'paired_streams':'original network+200 stimulus, network+300 process, historical observation seed; common base noise',
        'geometry_primary':'centered variance-standardized TRUE states and POSTERIOR SMOOTHED MEANS, t=p..T-1',
        'geometry_secondary':'38B posterior second-moment geometry explicitly labelled; full AR CCA optional secondary',
        'condition_number_definition':'standardized design singular value ratio; Gram condition also saved',
        'stimulus_sanity_standard_errors':6., 'stimulus_sanity_policy':'record finite-sample flags, no rescaling or retries',
        'independence_note':'three observation replicates share x/input/process noise within each network/rho, as in 38B; descriptive nine-pair summaries, three network clusters; no independent-replicate p-values',
        'decision_rules':dict(relative_effect=.05, absolute_AUPRC_effect=.02,
            geometry='at least 5% reduction in median true CCA and median design condition; same CCA direction in every network',
            recovery='5% reduction in self-A/B/GC NRMSE or +0.02 GC AUPRC, consistent network direction, no >5% recovery or >0.02 AUPRC degradation',
            low_rho_gap='self-A/B/H_u latent error >1.05 oracle, or GC AUPRC gap>0.02',
            classification='predeclared endpoint patterns; INCONCLUSIVE when geometry/evidence/completed endpoint convergence is insufficient'),
        'parent_configuration_digest':configuration_digest(parent),
        'historical_input_manifest_SHA256':file_hash(root/'historical_input_hashes.json'),
        'historical_source_manifest_SHA256':file_hash(root/'historical_source_hashes.json'),
        'implementation_hashes':{**json.loads((root/'historical_source_hashes.json').read_text()),
                                 **parent['implementation_hashes'],
                                 **{p.as_posix():file_hash(p) for p in sorted(files)}}}


def initialize(root=ROOT):
    inventory(root)
    cfg = configuration(root); digest = configuration_digest(cfg)
    path = root/'experiment_config.json'
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError('38C configuration/source changed; checkpoints preserved, no silent restart')
    atomic_json(cfg, path)
    atomic_json(dict(configuration_digest=digest, files=cfg['implementation_hashes']), root/'implementation_manifest.json')
    for name in ('basis_config.json', 'frozen_screen_rule.json', 'frozen_kernel.json'):
        value = json.loads((PARENT/name).read_text())
        if (root/name).exists() and json.loads((root/name).read_text()) != value:
            raise ValueError('Frozen 38B input changed: '+name)
        atomic_json(value, root/name)
    return cfg, digest

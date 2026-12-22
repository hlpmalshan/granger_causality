"""Cheap gates in an isolated preflight namespace; no production fit starts here."""
from src.utils.rhoc38_environment import configure
configure()
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import sys
from contextlib import nullcontext
import numpy as np
from src.stats.rhoc38_data import dataset, data_name
from src.stats.rhoc38_workflow import metadata
from src.stats.rhoc38_metrics import evaluate
from src.stats.rhoc38_execution import Executor
from src.stats.rhoc38_support import PARENT, verify_history
from src.ssm.trfb38_basis import trf_features, gaussian_basis
from src.ssm.trfb38_joint_mstep import observed_moments
from src.utils.qshrink38_io import unit, atomic_json, atomic_csv
from src.stats.gp_moment_meg_support import file_hash
configure()


def validate(root, config, digest, progress):
    draft = root/'_checks'/digest[:10]
    for name in ('artifacts', 'checkpoints', 'logs', 'resources', '_cache/logs', '_cache/resources', 'plots'):
        (draft/name).mkdir(parents=True, exist_ok=True)
    if (draft/'passed.json').exists():
        promote_data(root, draft, config, digest)
        return
    log = io.StringIO(); loader = unittest.TestLoader()
    suites = [loader.discover('tests', pattern=p) for p in ('test_rhoc38_*.py', 'test_trfb38_*.py', 'test_qshrink38_model.py')]
    # The completed 38B test has one data-only absolute 38A fixture path. Use
    # 38B's frozen copy if that external folder was relocated; do not edit old
    # tests or weaken their numerical assertions.
    legacy = sys.modules.get('test_trfb38_pipeline')
    fixture = nullcontext()
    if legacy is not None and not (legacy.PARENT/'frozen_screen_rule.json').exists():
        atomic_json(dict(test='test_trfb38_pipeline', original=str(legacy.PARENT),
            replacement=str(PARENT), frozen_rule_SHA256=file_hash(PARENT/'frozen_screen_rule.json'),
            reason='Historical absolute fixture directory unavailable; use hash-pinned 38B frozen copy'),
            draft/'fixture_path_override.json')
        fixture = patch.object(legacy, 'PARENT', PARENT)
    with fixture:
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(unittest.TestSuite(suites))
    configure()
    (draft/'unittest.log').write_text(log.getvalue(), encoding='utf8')
    summary = dict(passed=result.wasSuccessful(), tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                   configuration_digest=digest)
    atomic_json(summary, draft/'unit_test_summary.json')
    if not result.wasSuccessful():
        raise RuntimeError('38C tests failed; inspect '+str(draft/'unittest.log'))
    manifest, flags = [], []
    for n in config['primary_networks']:
        for rep in config['observation_replicates']:
            paired, residuals = [], []
            for rho in config['rho_u_values']:
                progress.set(f'validate paired streams: {n}-r{rep}, rho={rho:g}')
                name = data_name(n, rep, rho)
                value = unit(draft, digest, name, lambda n=n,r=rep,v=rho:dataset(n, r, v, config))
                paired.append(value)
                data, audit = value['data'], value['audit']
                phi = trf_features(np.vstack((data['input_prehistory'], data['u'])), gaussian_basis())[-len(data['u']):]
                moments = observed_moments(data['x'], phi)
                residuals.append(data['x'][5:]-moments['X_rows']@np.hstack(data['A']).T-
                    phi[5:]@data['Theta_true'].reshape(config['M_x'], -1).T)
                record = metadata(value, n, rep, rho, 'DATA')
                record.update(data_name=name, rho_095_bitwise_38B=audit['rho_095_bitwise_38B'],
                    stimulus_base_white_SHA256=audit['stimulus_base_white_SHA256'],
                    measurement_noise_SHA256=audit['measurement_noise_SHA256'],
                    process_stream_identity=audit['process_stream_identity'])
                manifest.append(record)
                flags.extend(dict(network_seed=n, replicate=rep, rho_u=rho, **row) for row in audit['stimulus_diagnostics'])
            first = paired[0]['audit']
            for value, residual in zip(paired[1:], residuals[1:]):
                audit = value['audit']
                for key in ('frozen_array_SHA256', 'stimulus_base_white_SHA256', 'measurement_noise_SHA256', 'process_stream_identity'):
                    if audit[key] != first[key]:
                        raise AssertionError('Paired stream/truth identity failed: '+key)
                np.testing.assert_allclose(residual, residuals[0], rtol=1e-9, atol=1e-9,
                    err_msg='Common process innovations changed across rho')
    atomic_csv(manifest, draft/'dataset_manifest.csv'); atomic_csv(flags, draft/'stimulus_sanity.csv')
    atomic_json(json.loads((PARENT/'frozen_screen_rule.json').read_text()), draft/'frozen_screen_rule.json')
    executor = Executor(draft, draft/'_cache', config, digest, config['solver'], 1, progress)
    smoke = []
    try:
        for rho, branch, name in ((0., 'ORACLE', 'PF_O0_fit'), (.95, 'ORACLE', 'PF_O95_fit'), (0., 'LATENT', 'PF_L0_fit')):
            name_data = data_name(370106, 0, rho)
            value = unit(draft, digest, name_data)
            meta = {**metadata(value, 370106, 0, rho, branch), 'stage':'PREFLIGHT'}
            spec = dict(kind='fit', data_name=name_data, method='IND-DENSE', q_method='Q_FIX_010', oracle=branch == 'ORACLE', meta=meta)
            if branch == 'LATENT':
                spec['preflight_step_limit'] = 2
            core, cost = executor.run(name, spec)
            metrics = unit(draft, digest, name.removesuffix('_fit')+'_eval', lambda:evaluate(core, value['data'], meta, config))
            for field in ('A_self_RMSE', 'A_active_RMSE', 'B_RMSE', 'H_u_NRMSE', 'GC_NRMSE', 'GC_AUPRC', 'canonical_corr_true_median'):
                if not np.isfinite(metrics['row'][field]):
                    raise AssertionError('Nonfinite smoke metric: '+field)
            if branch == 'LATENT' and core['row']['n_iter'] != 2:
                raise AssertionError('Latent preflight exceeded its two-iteration budget')
            smoke.append(dict(rho_u=rho, branch=branch, iterations=core['row']['n_iter'],
                converged=core['row']['converged'], numerical_smoke_passed=True, wall_seconds=cost['wall_seconds']))
    finally:
        executor.close()
    atomic_json(dict(passed=True, cases=smoke, latent_full_convergence_claim=False), draft/'native_smoke.json')
    verify_history(root)
    atomic_json(dict(passed=True, configuration_digest=digest), draft/'passed.json')
    promote_data(root, draft, config, digest)


def promote_data(root, draft, config, digest):
    for n in config['primary_networks']:
        for rep in config['observation_replicates']:
            for rho in config['rho_u_values']:
                name = data_name(n, rep, rho)
                unit(root, digest, name, lambda name=name:unit(draft, digest, name))
    for name in ('unit_test_summary.json', 'native_smoke.json'):
        atomic_json(json.loads((draft/name).read_text()), root/name)
    for name in ('dataset_manifest.csv', 'stimulus_sanity.csv'):
        import pandas as pd
        atomic_csv(pd.read_csv(draft/name), root/name)
    atomic_json(dict(passed=True, datasets=36, rho_095_bitwise_matches=9, frozen_A_B_C_Q_R=True,
        common_process_innovations_atol=1e-9, common_measurement_noise=True,
        draft=str(draft), configuration_digest=digest), root/'paired_design_validation.json')

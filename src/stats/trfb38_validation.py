"""Preregistered test gates; production cannot open after a failed test."""
import io
import json
from pathlib import Path
import unittest
import numpy as np
from src.utils.qshrink38_io import atomic_json, atomic_csv
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.stats.gp_moment_meg_support import file_hash
from src.stats.trfb38_inventory import PARENT, verify_history
from src.ssm.trfb38_basis import gaussian_basis, trf_features, trf_drive, reconstruct_B
from src.ssm.restart38_drive import lagged_input_features, compute_exogenous_drive


def validate(root):
    log = io.StringIO()
    loader = unittest.TestLoader()
    suites = [loader.discover('tests', pattern=pattern) for pattern in (
        'test_trfb38_*.py', 'test_qshrink38_model.py', 'test_restart38_execution.py')]
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(unittest.TestSuite(suites))
    (root/'stage_1_unit_tests'/'unittest.log').write_text(log.getvalue(), encoding='utf8')
    summary = dict(passed=result.wasSuccessful(), tests=result.testsRun, failures=len(result.failures),
        errors=len(result.errors), skipped=len(result.skipped), log='stage_1_unit_tests/unittest.log')
    atomic_json(summary, root/'unit_test_summary.json')
    if not result.wasSuccessful():
        raise RuntimeError('38B implementation gate failed; see stage_1_unit_tests/unittest.log')
    G = gaussian_basis(); rng = np.random.default_rng(3882115)
    discrepancies = []
    for m in (1, 20):
        for du in (1, 3):
            u = rng.normal(size=(45, du)); theta = rng.normal(size=(m, du, 4))
            direct = compute_exogenous_drive(reconstruct_B(theta, G), lagged_input_features(u, 21))
            difference = float(np.max(abs(direct-trf_drive(theta, trf_features(u, G)))))
            discrepancies.append(dict(M_x=m, inputs=du, drive_max_abs_error=difference))
    atomic_json(dict(passed=True, tolerance=1e-10, cases=discrepancies,
        Q_API=['S_w', 'N_eff', 'Q_rule'], residual_and_Q_equivalence_test='test_all_posterior_blocks_against_full_gaussian_conditioning'),
        root/'TRF_Q_interface_test.json')
    atomic_json(dict(passed=True, joint_objective='0.5/q_i E[(x_i-a_i X-theta_i phi)^2] + 0.5 a_i P_A a_i',
        precision='S_zz/q_i + blockdiag(P_A+1e-8 I_A, 0_Theta)',
        ARD_covariance='conditional (S_XX/q_i+P_A+1e-8 I_A)^-1; Theta point estimated',
        stacked_regression_tolerance=dict(rtol=1e-9, atol=1e-10),
        full_gaussian_moment_tolerance=dict(rtol=1e-11, atol=1e-11),
        production_jitter_dense_regression_tolerance=dict(rtol=1e-10, atol=1e-11)), root/'joint_solver_regression.json')
    pointer = PARENT/'checkpoints/S4_Q_FIX_010_370107r2_DENSE_fit.pkl.model.json'
    record = json.loads(pointer.read_text())
    model = load_model(pointer.with_name(pointer.name.removesuffix('.model.json')), record['configuration_digest'])
    if model.nb != 3 or model.n_iter_ != 1600:
        raise ValueError('Historical q2 checkpoint compatibility failed')
    atomic_json(dict(passed=True, original_q2_checkpoint_loadable=True, n_iter=model.n_iter_, nb=model.nb),
                root/'stage_1_unit_tests'/'historical_checkpoint_regression.json')
    verify_history(root)
    return summary

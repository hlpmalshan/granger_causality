"""Only stimulus persistence changes; exact common noise streams and frozen TRF truth."""
import numpy as np
from src.varx.varx_generator import generate_colored_input
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data, var_companion_spectral_radius
from src.ssm.hybrid_gp_refit import array_hash
from src.stats.rhoc38_support import parent_unit
from src.ssm.trfb38_basis import gaussian_basis, trf_features, trf_drive


def paired_input(n_samples, rho, target_variance, seed):
    if not 0 <= rho < 1 or target_variance <= 0:
        raise ValueError('Invalid AR persistence/target variance')
    sigma = float(np.sqrt((1-rho*rho)*target_variance))
    return generate_colored_input(n_samples, ar_coeff=rho, noise_std=sigma, burn_in=200, random_seed=seed)


def stimulus_diagnostics(u, rho, target_variance, errors=6.):
    u = np.asarray(u)
    if u.ndim == 1:
        u = u[:, None]
    rows = []
    for channel in range(u.shape[1]):
        series = u[:, channel]
        variance = float(np.var(series, ddof=0))
        acf = float(np.corrcoef(series[:-1], series[1:])[0, 1])
        variance_se = target_variance*np.sqrt(2*(1+rho*rho)/(len(series)*(1-rho*rho)))
        acf_se = np.sqrt((1-rho*rho)/len(series))
        rows.append(dict(channel=channel, sample_variance=variance, lag1_correlation=acf,
            target_variance=target_variance, target_rho=rho,
            variance_within_sanity_band=bool(abs(variance-target_variance) <= errors*variance_se),
            acf_within_sanity_band=bool(abs(acf-rho) <= errors*acf_se),
            finite=bool(np.isfinite(series).all() and np.isfinite(acf) and variance > 0)))
    return rows


def dataset(n, rep, rho, cfg):
    source = parent_unit(f'MATCHED_data_{n}_{rep}')
    original, audit = source['data'], source['audit']
    burn = cfg['inherited']['burn_in']
    u = paired_input(cfg['T']+burn, rho, cfg['stimulus_target_variance'], audit['input_seed'])
    simulation = generate_ssm_varx_p_data(original['A'], original['B'], u, original['Q'], original['R'],
        C=original['C'], burn_in=burn, random_seed=audit['process_seed'])
    noise = np.random.default_rng(audit['observation_seed']).multivariate_normal(
        np.zeros(cfg['M_y']), original['R'], cfg['T'])
    data = {**original, 'u':simulation['u'], 'x':simulation['x'],
            'y':simulation['x']@original['C'].T+noise, 'input_prehistory':u[burn-20:burn].copy()}
    if not all(np.all(np.isfinite(data[k])) for k in ('u', 'x', 'y')):
        raise FloatingPointError('Nonfinite paired simulation')
    if var_companion_spectral_radius(data['A']) >= 1 or np.min(np.diag(data['Q'])) <= 0 or np.min(np.linalg.eigvalsh(data['R'])) <= 0:
        raise ValueError('Frozen stability/noise check failed')
    reference_equal = None
    if rho == .95:
        for key in ('A', 'B', 'Theta_true', 'C', 'Q', 'R', 'u', 'x', 'y', 'input_prehistory'):
            np.testing.assert_array_equal(data[key], original[key], err_msg='38B rho=.95 reproduction: '+key)
        reference_equal = True
    diagnostics = stimulus_diagnostics(data['u'], rho, cfg['stimulus_target_variance'], cfg['stimulus_sanity_standard_errors'])
    if not all(row['finite'] for row in diagnostics):
        raise ValueError('Invalid stimulus sanity check')
    drive = trf_drive(data['Theta_true'], trf_features(np.vstack((data['input_prehistory'], data['u'])), gaussian_basis())[-cfg['T']:])
    return dict(data=data, audit={**audit, 'rho_u':rho, 'stationary_variance':cfg['stimulus_target_variance'],
        'direct_drive_mean_power':float(np.mean(drive**2)), 'true_state_mean_power':float(np.mean(data['x']**2)),
        'innovation_std':float(np.sqrt((1-rho*rho)*cfg['stimulus_target_variance'])),
        'rho_095_bitwise_38B':reference_equal, 'stimulus_diagnostics':diagnostics,
        'stimulus_base_white_SHA256':array_hash(np.random.default_rng(audit['input_seed']).normal(size=(cfg['T']+burn+200, 1))),
        'frozen_array_SHA256':{key:array_hash(np.asarray(data[key])) for key in ('A', 'B', 'Theta_true', 'C', 'Q', 'R')},
        'measurement_noise_SHA256':array_hash(noise),
        'process_stream_identity':f'numpy.default_rng({audit["process_seed"]}); unchanged 38B simulator/covariance/draw shapes'})


def rho_code(rho):
    return f'r{round(rho*100):03d}'


def data_name(n, rep, rho):
    return f'DATA_{n}r{rep}_{rho_code(rho)}'

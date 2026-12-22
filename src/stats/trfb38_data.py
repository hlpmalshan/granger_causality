"""Immutable historical stress data and matched TRF positive controls."""
import numpy as np
from src.stats.gp_moment_meg_support import unit
from src.ssm.trfb38_basis import gaussian_basis, reconstruct_B
from src.ssm.ssm_varx_p_simulator import generate_ssm_varx_p_data
from src.varx.varx_generator import generate_colored_input


def historical(record):
    return unit(record['root'], record['digest'], record['name'])


def matched(record, config):
    old = historical(record)
    original, audit = old['data'], old['audit']
    n, rep = record['network'], record['replicate']
    G = gaussian_basis()
    m, du = original['B'].shape[1:]
    energy = np.linalg.norm(original['B'], axis=(0, 2))
    theta = np.zeros((m, du, 4))
    seed = n+config['Theta_truth_seed_offset']
    rng = np.random.default_rng(seed)
    redraws = 0
    for source in range(m):
        if energy[source] == 0:
            continue
        while True:
            candidate = rng.normal(size=(1, du, 4))
            response = reconstruct_B(candidate, G)
            norm = np.linalg.norm(response)
            if np.isfinite(norm) and norm >= 1e-8:
                theta[source] = candidate[0]*(energy[source]/norm)
                break
            redraws += 1
    B = reconstruct_B(theta, G)
    tail = np.sum(B[3:]**2, axis=(0, 2))/np.maximum(np.sum(B**2, axis=(0, 2)), 1e-30)
    if np.sum(B[3:]**2)/np.sum(B**2) < 1e-8:
        raise FloatingPointError('Numerically degenerate long-lag truth; preserve seed for diagnosis before fitting')
    inherited = config['inherited']
    burn = inherited['burn_in']
    u = generate_colored_input(config['T']+burn, inherited['input_AR_coefficient'],
        inherited['input_noise_std'], random_seed=n+200)
    simulation = generate_ssm_varx_p_data(original['A'], B, u, original['Q'], original['R'], C=original['C'],
        burn_in=burn, random_seed=n+300)
    np.testing.assert_array_equal(simulation['u'], original['u'])
    observation_seed = audit['observation_seed']
    noise = np.random.default_rng(observation_seed).multivariate_normal(np.zeros(config['M_y']), original['R'], config['T'])
    data = {**original, 'B':B, 'Theta_true':theta, 'x':simulation['x'],
            'y':simulation['x']@original['C'].T+noise, 'input_prehistory':u[burn-20:burn].copy()}
    return dict(data=data, audit=dict(network=n, replicate=rep, Theta_seed=seed, Theta_redraws=redraws,
        input_seed=n+200, process_seed=n+300, observation_seed=observation_seed,
        historical_input_preserved=True, historical_A_C_Q_R_preserved=True,
        source_energy=energy, source_tail_energy_fraction=tail,
        network_tail_energy_fraction=float(np.sum(B[3:]**2)/np.sum(B**2)),
        input_prehistory_policy='retain 20 observed burn-in input samples; no latent-state truth supplied to estimator'))

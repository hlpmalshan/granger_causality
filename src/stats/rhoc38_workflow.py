"""Thirty-six paired datasets, exact 38B baseline reuse and identical core fits."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import threading
import numpy as np
from src.stats.rhoc38_support import PARENT, parent_config, parent_unit
from src.stats.rhoc38_data import data_name, rho_code
from src.stats.rhoc38_metrics import evaluate
from src.utils.qshrink38_io import unit, atomic_json
from src.stats.gp_moment_meg_support import file_hash


def numerical_identity(config):
    parent = parent_config()
    keys = ('M_x', 'M_y', 'T', 'p', 'nb', 'K_B', 'basis_centers', 'basis_widths', 'kernel_matrix',
            'maximum_iterations', 'tolerance', 'observed_likelihood_tolerance', 'A_posterior_jitter',
            'Theta_covariance', 'update_order', 'Q_floor', 'initialization', 'solver', 'inner_threads')
    if any(config[k] != parent[k] for k in keys):
        raise ValueError('38B numerical algorithm/settings differ; exact reuse not allowed')


def metadata(value, n, rep, rho, branch):
    audit = value['audit']
    return dict(experiment='38C', stage='PERSISTENCE', network=n, network_seed=n, replicate=rep,
        rho_u=rho, branch=branch, oracle=branch == 'ORACLE', method='IND-DENSE', q_method='Q_FIX_010',
        cell='BEST_QEST', dataset_id=f'{n}-r{rep}-{rho_code(rho)}', data_seed=audit['observation_seed'],
        input_seed=audit['input_seed'], process_seed=audit['process_seed'], observation_seed=audit['observation_seed'],
        stimulus_sample_variance=float(np.mean([v['sample_variance'] for v in audit['stimulus_diagnostics']])),
        stimulus_lag1_correlation=float(np.mean([v['lag1_correlation'] for v in audit['stimulus_diagnostics']])),
        stimulus_target_variance=audit['stationary_variance'], direct_drive_mean_power=audit['direct_drive_mean_power'],
        true_state_mean_power=audit['true_state_mean_power'])


def reuse_38b(value, n, rep, rho, branch, config):
    if rho != .95 or not value['audit']['rho_095_bitwise_38B']:
        return None
    numerical_identity(config)
    original = parent_unit(f'MATCHED_data_{n}_{rep}')['data']
    for key in ('A', 'B', 'Theta_true', 'Q', 'R', 'C', 'x', 'y', 'u', 'input_prehistory'):
        np.testing.assert_array_equal(value['data'][key], original[key])
    label = 'ORACLE' if branch == 'ORACLE' else 'IND-DENSE'
    name = f'MATCHED_{n}r{rep}_Q_FIX_010_{label}_fit'
    result = copy.deepcopy(parent_unit(name))
    result['row'] = {**result['row'], **metadata(value, n, rep, rho, branch), 'reused_from_38B':True}
    result['meta'] = metadata(value, n, rep, rho, branch)
    result['data_name'] = data_name(n, rep, rho)
    return result, dict(wall_seconds=0., CPU_seconds=0., resource_status='REUSED_EXACT_38B',
        reference_artifact=str(PARENT/'artifacts'/(name+'.pkl')),
        reference_SHA256=file_hash(PARENT/'artifacts'/(name+'.pkl')))


class Study:
    def __init__(self, root, config, digest, executor, progress):
        self.root, self.config, self.digest = root, config, digest
        self.executor, self.progress = executor, progress
        self.lock = threading.RLock()

    def job(self, n, rep, rho, branch):
        name = f'C_{n}r{rep}_{rho_code(rho)}_{branch}_fit'
        name_data = data_name(n, rep, rho)
        value = unit(self.root, self.digest, name_data)
        meta = metadata(value, n, rep, rho, branch)
        existing = unit(self.root, self.digest, name)
        if existing is None:
            reused = reuse_38b(value, n, rep, rho, branch, self.config)
            preflight = self.root/'_checks'/self.digest[:10]
            if reused is None and (n, rep, rho, branch) == (370106, 0, 0., 'ORACLE'):
                cached = unit(preflight, self.digest, 'PF_O0_fit')
                if cached is not None:
                    cached['row'] = {**cached['row'], **meta, 'reused_from_preflight':True}
                    cached['meta'], cached['data_name'] = meta, name_data
                    reused = cached, dict(wall_seconds=0., CPU_seconds=0., resource_status='REUSED_PREFLIGHT',
                        reference_artifact=str(preflight/'artifacts/PF_O0_fit.pkl'))
            if reused:
                core, cost = reused
                atomic_json(dict(**meta, configuration_digest=self.digest, **cost), self.root/'logs'/(name+'_cost.json'))
                unit(self.root, self.digest, name, lambda:core)
            else:
                spec = dict(kind='fit', data_name=name_data, method='IND-DENSE', q_method='Q_FIX_010',
                            oracle=branch == 'ORACLE', meta=meta)
                core, cost = self.executor.run(name, spec)
        else:
            core = existing
        name_eval = name.removesuffix('_fit')+'_eval'
        result = unit(self.root, self.digest, name_eval,
            lambda:evaluate(core, value['data'], meta, self.config))
        with self.lock:
            from src.stats.rhoc38_reporting import save_results
            save_results(self.root, self.config, self.digest, 'RUNNING', plots=False)
            count = len(list((self.root/'artifacts').glob('C_*_eval.pkl')))
            self.progress.set(f'{branch} {n}-r{rep} rho={rho:g} committed', count)
        return result

    def batch(self, branch):
        # Reused high-rho baseline is committed first, then the paired sweep.
        jobs = [(n, rep, rho, branch) for rho in (.95, 0., .5, .8)
                for n in self.config['primary_networks'] for rep in self.config['observation_replicates']]
        with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
            futures = [pool.submit(self.job, *job) for job in jobs]
            for future in as_completed(futures):
                try:
                    future.result()
                except BaseException as error:
                    self.executor.request_stop(str(error), getattr(error, 'category', 'WORKER_FAILURE'))
                    raise

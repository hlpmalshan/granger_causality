"""38B gated historical stress, matched oracle/latent fits and Q comparison."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from src.utils.qshrink38_io import atomic_json, atomic_csv, unit
from src.stats.trfb38_data import historical, matched
from src.stats.trfb38_inventory import PARENT, AUDIT
from src.ssm.trfb38_basis import project_B, gaussian_basis
from src.ssm.tempered_screen import make_support
from src.ssm.hybrid_gp_refit import array_hash


class Study:
    def __init__(self, root, config, digest, records, executor, progress):
        self.root, self.config, self.digest = root, config, digest
        self.records, self.executor, self.progress = records, executor, progress
        self.completed = 0; self.lock = threading.Lock()

    def data(self, scope, n, rep):
        name = f'{scope}_data_{n}_{rep}'
        record = next(r for r in self.records if (r['network'], r['replicate']) == (n, rep))
        unit(self.root, self.digest, name, lambda:historical(record) if scope == 'HARD' else matched(record, self.config))
        return name

    def job(self, scope, n, rep, q_method, oracle=False, method='IND-DENSE', support_name=None):
        name = f'{scope}_{n}r{rep}_{q_method}_{"ORACLE" if oracle else method}_fit'
        spec = dict(data_name=self.data(scope, n, rep), method=method, q_method=q_method, oracle=oracle,
            kind='fit', meta=dict(stage=scope, network=n, replicate=rep, dataset_id=f'{n}-r{rep}',
                method=method, q_method=q_method, cell='BEST_QEST', oracle=oracle))
        if support_name:
            spec['support_name'] = support_name
        result, cost = self.executor.run(name, spec)
        with self.lock:
            self.completed += 1
            atomic_json(dict(completed_work_units=self.completed, current=name,
                execution_status='RUNNING', configuration_digest=self.digest), self.root/'progress_status.json')
        return result

    def batch(self, jobs):
        result = []
        with ThreadPoolExecutor(max_workers=self.executor.workers) as pool:
            futures = [pool.submit(self.job, **job) for job in jobs]
            for future in as_completed(futures):
                try:
                    result.append(future.result())
                except BaseException as error:
                    self.executor.request_stop(str(error), getattr(error, 'category', 'WORKER_FAILURE'))
                    raise
        return result

    def hard_case(self):
        data_name = self.data('HARD', 370107, 2)
        data = unit(self.root, self.digest, data_name)['data']
        theta, padded, projected = project_B(data['B'], gaussian_basis())
        rows = []
        for i in range(20):
            rows.append(dict(source=i, projection_relative_error=float(np.linalg.norm(projected[:, i]-padded[:, i])/
                max(np.linalg.norm(padded[:, i]), 1e-30)), source_energy=float(np.linalg.norm(padded[:, i]))))
        atomic_csv(rows, self.root/'hard_case_B_projection.csv')
        atomic_json(dict(relative_basis_projection_error=float(np.linalg.norm(projected-padded)/np.linalg.norm(padded)),
            diagnostic_only=True, used_for_initialization=False, historical_audit=str(AUDIT)),
            self.root/'stage_2_hard_case'/'basis_projection.json')
        return self.batch([dict(scope='HARD', n=370107, rep=2, q_method=q) for q in self.config['Q_rules']])

    def matched(self):
        records = []
        for n in self.config['primary_networks']:
            for rep in self.config['observation_replicates']:
                name = self.data('MATCHED', n, rep)
                value = unit(self.root, self.digest, name)
                audit = value['audit']
                records.extend(dict(network=n, replicate=rep, source=i, Theta_seed=audit['Theta_seed'],
                    source_energy=float(audit['source_energy'][i]), tail_energy_fraction=float(audit['source_tail_energy_fraction'][i]))
                    for i in range(20))
        atomic_csv(records, self.root/'matched_trf_truth_summary.csv')
        oracle = self.batch([dict(scope='MATCHED', n=n, rep=r, q_method=q, oracle=True)
            for n in self.config['primary_networks'] for r in self.config['observation_replicates'] for q in self.config['Q_rules']])
        latent = self.batch([dict(scope='MATCHED', n=n, rep=r, q_method=q)
            for n in self.config['primary_networks'] for r in self.config['observation_replicates'] for q in self.config['Q_rules']])
        return oracle, latent

    def optional(self, core):
        # A converged dense screen is required; stable ranks cannot rescue it.
        if not all(r['row']['numerically_valid'] and r['row']['converged'] for r in core):
            atomic_json(dict(status='NOT_RUN', reason='Core historical/matched dense fits did not all converge; do not refit a failing screen'),
                        self.root/'stage_5_optional_full_pipeline'/'status.json')
            return []
        jobs = []
        rule = json.loads((self.root/'frozen_screen_rule.json').read_text())
        for dense in core:
            if dense['meta']['stage'] != 'MATCHED':
                continue
            meta = dense['meta']; q = meta['q_method']; n, rep = meta['network'], meta['replicate']
            name = f'MATCHED_{n}r{rep}_{q}_support'
            ranking = dense['last_screen']
            values = dict(scores={k:ranking['scores'][k] for k in ('ALPHA', 'MOMENT')})
            # Rebuild per-target ranks using the historical source-index tie rule.
            values['ranks'] = {}
            for score, matrix in values['scores'].items():
                ranks = np.zeros((20, 20), int)
                for i in range(20):
                    order = sorted((j for j in range(20) if j != i), key=lambda j:(-matrix[i, j], j))
                    ranks[i, order] = np.arange(1, 20)
                values['ranks'][score] = ranks
            support = make_support(dense['alpha'], dense['A'], values, rule,
                array_hash(np.frombuffer(json.dumps(rule, sort_keys=True).encode(), dtype=np.uint8)))
            unit(self.root, self.digest, name, lambda:support)
            jobs.extend(dict(scope='MATCHED', n=n, rep=rep, q_method=q, method=method, support_name=name)
                        for method in ('IND-HARD-REFIT', 'G2_TDC_025'))
        return self.batch(jobs)

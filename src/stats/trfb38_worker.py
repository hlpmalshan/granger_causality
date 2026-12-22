"""Bounded isolated 38B work unit; rollback to a complete iteration on interruption."""
from src.utils.trfb38_environment import configure
configure()
import copy
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import psutil
from src.utils.restart38_environment import verify_threads
from src.utils.qshrink38_io import unit, atomic_json
from src.utils.opt38_io import save_checkpoint, flush_checkpoint, resumed_model, flush_tree
from src.utils.opt38_monitor import OptimizationMonitor
from src.ssm.trfb38_model import make_model
from src.ssm.trfb38_joint_mstep import observed_moments
from src.ssm.trfb38_basis import trf_features
from src.ssm.bq38_moments import centered_statistics
from src.ssm.restart38_model import strict_converged
from src.stats.trfb38_metrics import checkpoint_metrics, evaluate
from src.stats.trfb38_identifiability import local_geometry
from src.stats.gp_moment_meg_support import file_hash
from src.stats.latent_checkpoint_audit import edge_stability, support_stability
configure()


class ResourceStop(RuntimeError):
    pass


def worker(request):
    job = json.loads(Path(request).read_text())
    root, cache, digest, spec, name = Path(job['root']), Path(job['cache']), job['digest'], job['spec'], job['name']
    config = job['config']
    model = safe = None
    progress_path = cache/'logs'/(name+'_progress.json')
    control = cache/'logs'/(name+'_control.json')
    monitor = OptimizationMonitor(cache/'resources'/name, experiment='38B-TRF', sample=False,
        metadata=spec['meta'], status_path=cache/'logs'/(name+'_live.json'))
    started = time.perf_counter()
    pools = []
    historical_rankings = {}
    def guard():
        try:
            process = psutil.Process(job['coordinator_pid'])
            if process.create_time() != job['coordinator_create_time']:
                raise ResourceStop('Coordinator PID changed')
        except psutil.NoSuchProcess:
            raise ResourceStop('Coordinator exited')
        if control.exists():
            raise ResourceStop(json.loads(control.read_text())['reason'])
        if job['elapsed_before']+time.perf_counter()-started > job['remaining_wall_seconds']:
            raise ResourceStop('Hard work-unit wall limit')

    def checkpoint(current, force=False):
        nonlocal safe
        # No smoother cache enters a safe snapshot or a serialized checkpoint.
        safe = copy.deepcopy(current.__getstate__())
        boundary = force or current.n_iter_%10 == 0 or current.converged_
        if boundary:
            if current.n_iter_ and (not current.source_B_trace_ or current.source_B_trace_[-1]['iteration'] != current.n_iter_):
                current.source_B_trace_.extend(current.last_source_B_changes_)
            if current.n_iter_ and (not current.checkpoint_metrics_ or current.checkpoint_metrics_[-1]['iteration'] != current.n_iter_):
                if spec.get('oracle'):
                    row = dict(current.history_[-1], iteration=current.n_iter_)
                else:
                    row, ranking, raw = checkpoint_metrics(current, data, config, rule, current.previous_checkpoint_ranking_)
                    reference_key = f'{spec["q_method"]}_{current.n_iter_}'
                    if reference_key not in historical_rankings and current.converged_:
                        reference_key = f'{spec["q_method"]}_1600'
                    if reference_key in historical_rankings:
                        reference = historical_rankings[reference_key]
                        off = ~np.eye(current.n_states, dtype=bool)
                        row.update({'vs_q2_'+k:v for k,v in support_stability(ranking['screen'], reference['screen'], off).items()})
                        for label in ('A', 'GC'):
                            row.update({'vs_q2_'+label+'_'+k:v for k,v in edge_stability(
                                ranking['scores'][label], reference['scores'][label], off, 20).items()})
                        row['q2_ranking_reference_iteration'] = int(reference_key.rsplit('_', 1)[1])
                    current.previous_checkpoint_ranking_ = ranking
                    moments = raw['sufficient_statistics']['raw_moments']
                    current.identifiability_.extend(dict(iteration=current.n_iter_, **entry) for entry in
                        local_geometry(moments, raw['smoother']['x_smooth'][:-1], moments['U'][1:], current.n_states))
                current.checkpoint_metrics_.append(row)
            safe = copy.deepcopy(current.__getstate__())
            save_checkpoint(current, cache, root, digest, name)
            flush_checkpoint(cache, root, digest, name)
        atomic_json(dict(iteration=current.n_iter_, converged=bool(current.converged_)), progress_path)
        guard()

    try:
        pools = verify_threads()
        for path, sha in config['implementation_hashes'].items():
            if file_hash(path) != sha:
                raise ValueError('38B implementation changed during run: '+path)
        data = unit(root, digest, spec['data_name'])['data']
        rule = json.loads((root/'frozen_screen_rule.json').read_text())
        if spec['meta']['stage'] == 'HARD':
            historical_rankings = unit(root, digest, 'HISTORICAL_q2_reference')['rankings']
        support = unit(root, digest, spec['support_name']) if spec.get('support_name') else None
        model = resumed_model(cache, root, digest, name)
        identity = {key:spec[key] for key in ('data_name', 'method', 'q_method', 'oracle')}
        if model is None:
            model = make_model(data, spec['method'], config, spec['q_method'], monitor, support, guard)
            model.fit_identity_ = identity
            model.checkpoint_metrics_, model.identifiability_ = [], []
            model.previous_checkpoint_ranking_ = None
            model.retained_ = np.ones((model.n_states, model.n_states), bool) if support is None else support['retained']
            phi = trf_features(np.vstack((model.input_prehistory_, data['u'])), model.trf_basis_)[-len(data['u']):]
            truth_moments = observed_moments(data['x'], phi)
            model.identifiability_.extend(dict(iteration=0, **entry) for entry in local_geometry(
                truth_moments, truth_moments['X_rows'], phi[5:], model.n_states, geometry='true_states; T-p'))
        elif model.fit_identity_ != identity:
            raise ValueError('Resumed work-unit identity changed')
        model.attach_monitor(monitor, name, guard)
        monitor.model = model
        if spec.get('oracle'):
            if not hasattr(model, 'history_'):
                model.initialize_regression(); model.A_mean_matrices_ = model._unpack_A(model._beta_means_)
                model.n_iter_ = 0; model.fit_wall_seconds_ = model.fit_CPU_seconds_ = 0.
            extended = np.vstack((model.input_prehistory_, data['u']))
            phi = trf_features(extended, model.trf_basis_)[-len(data['u']):]
            moments = observed_moments(data['x'], phi)
            model.oracle_stats_ = {'S_zz':moments['S_XX'], 'S_zx':moments['S_Xx']}
            model.identifiability_ = [dict(iteration=0, **entry) for entry in
                local_geometry(moments, moments['X_rows'], phi[5:], model.n_states, geometry='true_states')]
            checkpoint(model)
            while model.n_iter_ < config['maximum_iterations'] and not model.converged_:
                row = model.regression_step({'raw_moments':moments})
                # The oracle has fully observed transition likelihood, not observed sensor LL.
                residual = residual_likelihood(moments, model)
                previous = model.history_[-2]['observed_log_likelihood'] if len(model.history_) > 1 else None
                row.update(observed_log_likelihood=residual, observed_log_likelihood_relative_change=
                    abs(residual-previous)/max(abs(previous), 1.) if previous is not None else float('inf'),
                    likelihood_kind='oracle fully observed conditional transition likelihood; T-p=995')
                model.n_iter_ = len(model.history_)
                model.converged_ = strict_converged(row, True, True)
                checkpoint(model)
        else:
            model.fit_latent(data['y'], data['u'], checkpoint, step_limit=spec.get('preflight_step_limit'))
        checkpoint(model, True)
        if spec.get('oracle'):
            model.oracle_stats_ = centered_statistics(moments, model.Theta_.reshape(model.n_states, -1))
        evaluation = evaluate(model, data, config, rule, bool(spec.get('oracle')))
        result = dict(**evaluation, A=np.asarray(model.A_mean_matrices_), Q=model.Q.copy(), alpha=model.alpha_mean_.copy(),
            history=model.history_, q_trace=model.qshrink_trace_, checkpoint_metrics=model.checkpoint_metrics_,
            identifiability=model.identifiability_, source_B_changes=model.source_B_trace_,
            joint_solver_diagnostics=model.joint_solver_trace_, projection_diagnostics=model.projection_trace_,
            last_screen=model.previous_checkpoint_ranking_, retained=model.retained_,
            smoothed_mean=None if spec.get('oracle') else model.smoothed_state_mean_.copy(),
            data_name=spec['data_name'], meta=spec['meta'], oracle=bool(spec.get('oracle')))
        result['row'].update(spec['meta'], oracle=bool(spec.get('oracle')))
        guard()
        atomic_json(dict(**spec['meta'], configuration_digest=digest, wall_seconds=job['elapsed_before']+time.perf_counter()-started,
            CPU_seconds=time.process_time(), peak_RAM_bytes=monitor.peak_self_rss), root/'logs'/(name+'_cost.json'))
        unit(root, digest, name, lambda:result)
    except BaseException as error:
        category = 'RESOURCE_STOP' if isinstance(error, ResourceStop) else 'JOINT_SOLVER_NUMERICAL_FAILURE' if isinstance(
            error, (np.linalg.LinAlgError, FloatingPointError)) else 'CONTROL_FILE_IO_FAILURE' if isinstance(error, OSError) else 'WORKER_FAILURE'
        failure = dict(category=category, reason=str(error), exception=type(error).__name__)
        if model is not None and safe is not None:
            try:
                model.__dict__.clear(); model.__dict__.update(safe); model.attach_monitor(monitor, name, None)
                save_checkpoint(model, cache, root, digest, name); flush_checkpoint(cache, root, digest, name)
            except OSError as secondary:
                failure['secondary_checkpoint_error'] = str(secondary)
        atomic_json(failure, cache/'logs'/(name+'_failure.json'))
        print('TRFB_FAILURE='+json.dumps(failure), file=sys.stderr, flush=True)
        raise
    finally:
        monitor.finalize()
        flush_tree(cache/'resources'/name, root/'resources'/name)
        atomic_json(dict(CPU_seconds=time.process_time(), threadpools=pools), cache/'logs'/(name+'_worker_cost.json'))


def residual_likelihood(moments, model):
    from src.ssm.bq38_moments import residual_covariance
    S = residual_covariance(moments, model._beta_means_, model.Theta_.reshape(model.n_states, -1))
    q = np.diag(model.Q)
    return float(-.5*moments['N_eff']*np.sum(np.log(2*np.pi*q)+np.diag(S)/q))


if __name__ == '__main__':
    worker(sys.argv[1])

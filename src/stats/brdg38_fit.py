"""Existing q20 oracle updates on fixed observed/posterior statistics, no E-steps."""
import numpy as np
from src.ssm.trfb38_model import make_model
from src.ssm.trfb38_basis import trf_features,gaussian_basis
from src.ssm.trfb38_joint_mstep import observed_moments
from src.ssm.bq38_moments import centered_statistics
from src.ssm.restart38_model import strict_converged
from src.stats.trfb38_worker import residual_likelihood
from src.stats.trfb38_metrics import evaluate
from src.ssm.hybrid_gp_refit import array_hash


def moments_hash(moments):
    import hashlib
    value=hashlib.sha256()
    for key in sorted(moments):
        value.update(key.encode()); value.update(array_hash(np.asarray(moments[key])).encode())
    return value.hexdigest()


def fit_fixed(data,trajectory,config,rule,monitor,moments=None,model=None,checkpoint=None,guard=None):
    phi=trf_features(np.vstack((data['input_prehistory'],data['u'])),gaussian_basis())[-len(data['u']):]
    posterior=moments is not None
    moments=observed_moments(trajectory,phi) if moments is None else moments
    # Use only sufficient statistics; no observed rows are needed after construction.
    moments={k:v for k,v in moments.items() if k not in ('X_rows','x_rows')}
    before=moments_hash(moments)
    if model is None:
        model=make_model(data,'IND-DENSE',config,'Q_FIX_010',monitor,guard=guard)
        model.initialize_regression(); model.A_mean_matrices_=model._unpack_A(model._beta_means_)
        model.n_iter_=0; model.fit_wall_seconds_=model.fit_CPU_seconds_=0.
    model.attach_monitor(monitor,'38D_FIXED_STATISTICS',guard)
    if hasattr(model,'frozen_statistics_SHA256_') and model.frozen_statistics_SHA256_ != before:
        raise ValueError('Resumed fixed-statistic work unit changed its regression input')
    model.frozen_statistics_SHA256_=before
    if checkpoint:
        checkpoint(model)
    while model.n_iter_<config['maximum_iterations'] and not model.converged_:
        if guard:
            guard()
        row=model.regression_step({'raw_moments':moments})
        ll=residual_likelihood(moments,model)
        previous=model.history_[-2]['observed_log_likelihood'] if len(model.history_)>1 else None
        row.update(observed_log_likelihood=ll,observed_log_likelihood_relative_change=
            abs(ll-previous)/max(abs(previous),1.) if previous is not None else float('inf'),
            likelihood_kind='fixed-posterior expected complete transition log likelihood' if posterior else
                            'fully observed conditional transition likelihood',
            observed_sensor_likelihood_recomputed=False)
        model.n_iter_=len(model.history_)
        model.converged_=strict_converged(row,True,True)
        if checkpoint:
            checkpoint(model)
    if moments_hash(moments) != before or getattr(model,'actual_smoother_calls_',0) != 0:
        raise AssertionError('Frozen statistics changed or an E-step was performed inside a refit')
    model.oracle_stats_=centered_statistics(moments,model.Theta_.reshape(model.n_states,-1))
    result=evaluate(model,data,config,rule,oracle=True)
    result.update(A=np.asarray(model.A_mean_matrices_),Q=model.Q.copy(),alpha=model.alpha_mean_.copy(),
        history=model.history_,q_trace=model.qshrink_trace_,frozen_statistics_SHA256=before,
        E_steps_in_refit=0,posterior_moments_frozen=posterior)
    return result,model

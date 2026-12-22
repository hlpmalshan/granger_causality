"""Cheap mathematical/interface gates; the validated Kalman/RTS is unchanged."""
import io
import json
from pathlib import Path
import unittest
import numpy as np
from src.ssm.bq38_moments import posterior_moments
from src.ssm.qshrink38_covariance import innovation_covariance,diagonal_shrinkage,CANDIDATES
from src.ssm.restart38_drive import lagged_input_features,basis_filtered_features,compute_exogenous_drive
from src.utils.qshrink38_io import atomic_json,atomic_csv,unit
from src.utils.gp_nonvar_model_checkpoint import load_model
from src.stats.qshrink38_support import STAGES,load_parent
from src.utils.opt38_monitor import OptimizationMonitor


def trf_interface():
    rng=np.random.default_rng(3883900); T,m,p=40,3,2; d=m*p
    u=rng.normal(size=(T,1)); basis=rng.normal(size=(21,4)); theta=rng.normal(size=(m,4))
    B=np.einsum('mr,lr->lm',theta,basis)[:,:,None]
    phi=basis_filtered_features(u,basis)
    direct=compute_exogenous_drive(B,lagged_input_features(u,21)); filtered=compute_exogenous_drive(theta,phi)
    draws=rng.normal(size=(16,T,d)); means=draws.mean(axis=0); centered=draws-means
    covariance=np.einsum('ntd,nte->tde',centered,centered)/16
    lag=np.zeros((T,m,d)); lag[1:]=np.einsum('ntm,ntd->tmd',centered[:,1:,:m],centered[:,:-1])/16
    raw=dict(smoother=dict(x_smooth=means,P_smooth=covariance,P_lag_one=lag))
    A=rng.normal(size=(m,d))*.1
    Sw1=innovation_covariance(posterior_moments(raw,u,21,m),A,np.hstack(B))
    Sw2=innovation_covariance(posterior_moments(raw,phi,1,m),A,theta)
    differences={method:float(np.max(np.abs(diagonal_shrinkage(Sw1,T-1,method)['Q']-
        diagonal_shrinkage(Sw2,T-1,method)['Q']))) for method in CANDIDATES}
    passed=bool(np.allclose(direct,filtered,rtol=1e-12,atol=1e-12) and np.allclose(Sw1,Sw2,rtol=1e-12,atol=1e-12)
        and max(differences.values())<1e-10)
    if not passed:
        raise AssertionError('q20/TRF innovation-covariance interface regression failed')
    return dict(passed=True,q20=True,basis_features=4,TRF_fitted=False,drive_max_abs_error=float(np.max(np.abs(direct-filtered))),
        Sw_max_abs_error=float(np.max(np.abs(Sw1-Sw2))),Q_max_abs_errors=differences,
        Q_API_inputs=['S_w','N_eff','Q_rule'],evidence='interface only; mandatory model revalidation after Experiment 38B')


def gaussian_regression():
    rows=[]
    for scenario,truth in (('S0',np.full(5,.5)),('S2',np.linspace(.1,.9,5))):
        for rep in range(200):
            X=np.random.default_rng(3883500+rep+(1000 if scenario=='S2' else 0)).normal(size=(50,5))*np.sqrt(truth)
            S=X.T@X/50
            for method in ('Q_RAW','Q_RBLW','Q_OAS'):
                result=diagonal_shrinkage(S,50,method)
                rows.append(dict(scenario=scenario,replicate=rep,q_method=method,lambda_value=result['lambda_value'],
                    Q_error=float(np.linalg.norm(np.diag(result['Q'])-truth)/np.linalg.norm(truth))))
    median=lambda method:float(np.median([r['Q_error'] for r in rows if r['scenario']=='S0' and r['q_method']==method]))
    if not all(median(method)<median('Q_RAW') for method in ('Q_RBLW','Q_OAS')):
        raise AssertionError('Spherical Gaussian covariance regression failed')
    return rows


def validate(root,digest,progress):
    saved=unit(root,digest,'unit_validation')
    if saved is not None:
        return saved
    root=Path(root); progress.set('shrinkage formulas, concurrent writers and pipeline regression tests')
    suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.test_qshrink38_model','tests.test_qshrink38_pipeline'])
    output=io.StringIO(); result=unittest.TextTestRunner(stream=output,verbosity=1).run(suite)
    (root/STAGES[1]/'test_log.txt').write_text(output.getvalue(),encoding='utf8')
    if not result.wasSuccessful():
        raise AssertionError('38A-QSHRINK tests failed: '+output.getvalue())
    progress.set('full-size RAW-Q one-iteration regression from saved iteration 600')
    from src.ssm.restart38_model import convert_model as raw_model
    from src.ssm.qshrink38_model import convert_model as shrink_model
    source=load_model(root/'checkpoints/COMMON_START.pkl',digest)
    data=load_parent('data_370106_0')['data']; monitor=OptimizationMonitor(root/'disabled',enabled=False)
    left=raw_model(source,'BLOCK_FILTER_STRUCTURED_RTS',monitor)
    right=shrink_model(source,'Q_RAW',monitor)
    left.fit_latent(data['y'],data['u'],step_limit=1); right.fit_latent(data['y'],data['u'],step_limit=1)
    fields=('A_mean_matrices_','alpha_mean_','B_matrices','Q','smoothed_state_mean_','filtered_state_mean_')
    equal={field:bool(np.array_equal(getattr(left,field),getattr(right,field),equal_nan=True)) for field in fields}
    if not all(equal.values()):
        raise AssertionError('RAW-Q changed historical arithmetic: '+str(equal))
    interface=trf_interface(); gaussian=gaussian_regression()
    atomic_csv(gaussian,root/STAGES[1]/'Gaussian_covariance_regression.csv')
    atomic_json(dict(passed=True,bitwise_equal=equal,N_eff=right.qshrink_trace_[-1]['N_eff']),root/STAGES[1]/'RAW_control_regression.json')
    atomic_json(interface,root/'TRF_Q_interface_test.json')
    validation=dict(passed=True,unit_tests=result.testsRun,full_size_RAW_bitwise_equal=equal,TRF_interface=interface,
        solver_equivalence_repeated=False,reason='Kalman/RTS source unchanged and already validated in 38A-R')
    atomic_json(validation,root/STAGES[1]/'validation.json')
    return unit(root,digest,'unit_validation',lambda:validation)

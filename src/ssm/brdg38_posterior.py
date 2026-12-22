"""A single existing RTS E-step; true latent states are not an input."""
import numpy as np
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.trfb38_basis import gaussian_basis,trf_features,trf_drive,reconstruct_B
from src.ssm.bq38_moments import posterior_moments
from src.ssm.hybrid_gp_refit import array_hash

MOMENT_KEYS=('S_XX','S_Xx','S_xx','S_XU','S_Ux','S_UU','U')


def smooth_parameters(y,u,input_prehistory,A,Theta,B,Q,C,R,config,guard=None):
    """No x_true, state initialization from truth, optimization, or rescaling."""
    G=gaussian_basis(); A,Theta,B,Q,C,R=map(np.asarray,(A,Theta,B,Q,C,R))
    np.testing.assert_array_equal(reconstruct_B(Theta,G),B)
    phi=trf_features(np.vstack((input_prehistory,u)),G)[-len(u):]
    raw=drive_smoother(y,trf_drive(Theta,phi),A,C,Q,R,config['solver'],False,
        guard=guard,prefix='38D_FIXED_POSTERIOR')
    moments=posterior_moments(raw,phi,1,len(Q))
    covariance=raw['smoother']['P_smooth']
    minimum=float('inf'); maximum=0.
    for start in range(0,len(y),25):
        if guard:
            guard()
        eigen=np.linalg.eigvalsh(covariance[start:start+25])
        minimum=min(minimum,float(eigen.min())); maximum=max(maximum,float(eigen.max()))
    tolerance=config['posterior_PSD_relative_tolerance']*max(1.,maximum)
    if not np.isfinite(covariance).all() or minimum < -tolerance:
        raise FloatingPointError(f'RTS posterior covariance not PSD: {minimum}, tolerance {tolerance}')
    m,p=len(Q),len(A)
    mean=raw['smoother']['x_smooth']
    lag=raw['smoother']['P_lag_one'][:,:m,:p*m]
    arrays=dict(state_mean=mean[:,:m].copy(),companion_mean=mean.copy(),
        state_covariance=covariance[:,:m,:m].copy(),
        cross_covariances_1to5=lag.reshape(len(y),m,p,m).transpose(0,2,1,3).copy(),
        phi=phi.copy(),N_eff=np.array(moments['N_eff'],dtype=np.int64),
        **{key:np.array(moments[key],copy=True) for key in MOMENT_KEYS})
    hashes={key:array_hash(np.asarray(value)) for key,value in dict(y=y,u=u,input_prehistory=input_prehistory,
        A=A,Theta=Theta,B=B,Q=Q,C=C,R=R).items()}
    return dict(arrays=arrays,info=dict(parameter_input_SHA256=hashes,
        observed_log_likelihood=float(raw['log_likelihood']),one_E_step=True,
        true_states_supplied_to_smoother=False,minimum_companion_covariance_eigenvalue=minimum,
        maximum_companion_covariance_eigenvalue=maximum,PSD_tolerance=tolerance,
        runtime_fallback=bool(raw.get('runtime_fallback',False)),
        fallback_reason=raw.get('fallback_reason'),N_eff=moments['N_eff']))


def frozen_moments(posterior):
    arrays=posterior['arrays']
    return {**{key:arrays[key] for key in MOMENT_KEYS},'N_eff':int(arrays['N_eff'])}

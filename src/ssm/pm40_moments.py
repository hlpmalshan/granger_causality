"""40A posterior regression moments and unchanged TRF/Q nuisance updates."""
import numpy as np
from src.ssm.bq38_moments import posterior_moments,centered_statistics,residual_covariance
from src.ssm.trfb38_joint_mstep import conditional_theta
from src.ssm.qshrink38_covariance import diagonal_shrinkage
from src.ssm.restart38_kalman import drive_smoother
from src.ssm.trfb38_basis import gaussian_basis,trf_features,trf_drive


def observed_inputs(data):
    """An estimator cannot accidentally access true A, x, support, B or Q."""
    return {key:data[key].copy() for key in ('y','u','C','R','input_prehistory')}


def smooth(observed,param,guard=None):
    phi=trf_features(np.vstack((observed['input_prehistory'],observed['u'])),gaussian_basis())[-len(observed['u']):]
    raw=drive_smoother(observed['y'],trf_drive(param['Theta'],phi),param['A'],observed['C'],param['Q'],observed['R'],guard=guard)
    return from_smoother(raw,phi,len(param['Q']))


def recurrent_statistics(moments,theta):
    """Unnormalized sufficient statistics, including state/lag covariances."""
    stats=centered_statistics(moments,theta.reshape(theta.shape[0],-1))
    return stats['S_zz'],stats['S_zx'].T


def from_smoother(raw,phi,m):
    moments=posterior_moments(raw,phi,1,m)
    return dict(moments=moments,state_mean=raw['smoother']['x_smooth'][:,:m].copy(),
        observed_loglik=float(raw['log_likelihood']))


def nuisance_update(moments,param):
    """Point Theta then historical posterior-residual Q_FIX_010; no A uncertainty."""
    A=np.hstack(param['A']);theta,epsilon=conditional_theta(moments,A)
    covariance=residual_covariance(moments,A,theta)
    shrink=diagonal_shrinkage(covariance,moments['N_eff'],'Q_FIX_010')
    return dict(A=param['A'].copy(),Theta=theta.reshape(param['Theta'].shape),Q=shrink['Q']),dict(
        theta_machine_ridge=epsilon,Q_floor_sources=shrink['floor_sources'],Q_shrinkage=shrink['lambda_value'],
        N_eff=moments['N_eff'])

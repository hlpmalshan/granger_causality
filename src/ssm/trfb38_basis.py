"""Frozen q20 Gaussian temporal basis and input-major TRF parameterization."""
import numpy as np
from src.ssm.restart38_drive import lagged_input_features

CENTERS = (0., 2., 7., 15.)
WIDTHS = (1.25, 2., 4., 6.)


def gaussian_basis():
    lag = np.arange(21, dtype=float)[:, None]
    basis = np.exp(-.5*((lag-np.asarray(CENTERS))/WIDTHS)**2)
    return basis/np.linalg.norm(basis, axis=0)


def trf_features(u, basis):
    """Columns are input-major then basis; unavailable physical lags are zero."""
    u = np.asarray(u, dtype=float)
    if u.ndim == 1:
        u = u[:, None]
    basis = np.asarray(basis, dtype=float)
    lags = lagged_input_features(u, len(basis)).reshape(len(u), len(basis), u.shape[1])
    return np.einsum('tlu,lr->tur', lags, basis).reshape(len(u), -1)


def reconstruct_B(theta, basis):
    """theta=(state,input,basis); output=(physical lag,state,input)."""
    theta, basis = np.asarray(theta), np.asarray(basis)
    if theta.ndim != 3 or theta.shape[-1] != basis.shape[1]:
        raise ValueError('TRF coefficients require (state,input,basis) shape')
    return np.einsum('lr,iur->liu', basis, theta)


def trf_drive(theta, phi):
    theta = np.asarray(theta)
    return np.asarray(phi)@theta.reshape(theta.shape[0], -1).T


def project_B(B, basis):
    B = np.asarray(B)
    if len(B) > len(basis):
        raise ValueError('Physical B support exceeds the frozen basis')
    padded = np.zeros((len(basis), *B.shape[1:]))
    padded[:len(B)] = B
    coefficients = np.linalg.lstsq(basis, padded.reshape(len(basis), -1), rcond=None)[0]
    theta = coefficients.reshape(basis.shape[1], *B.shape[1:]).transpose(1, 2, 0)
    return theta, padded, reconstruct_B(theta, basis)

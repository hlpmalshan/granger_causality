"""Arbitrary observed-input lags/bases; latent-state inference receives only g."""
import numpy as np


def lagged_input_features(u,nb):
    u=np.asarray(u,dtype=np.float64)
    if u.ndim==1:
        u=u[:,None]
    if u.ndim!=2 or nb<1:
        raise ValueError('Expected a time-by-channel input and positive lag count')
    features=np.zeros((len(u),nb,u.shape[1]),dtype=np.float64)
    for lag in range(nb):
        if lag<len(u):
            features[lag:,lag]=u[:len(u)-lag]
    return np.ascontiguousarray(features.reshape(len(u),-1))


def compute_exogenous_drive(B_representation,input_features):
    B=np.asarray(B_representation,dtype=np.float64)
    features=np.asarray(input_features,dtype=np.float64)
    weights=np.hstack(B) if B.ndim==3 else B
    if weights.ndim!=2 or features.ndim!=2 or weights.shape[1]!=features.shape[1]:
        raise ValueError('Exogenous weights/features have incompatible dimensions')
    return np.ascontiguousarray(features@weights.T)


def basis_filtered_features(u,basis):
    basis=np.asarray(basis,dtype=np.float64)
    if basis.ndim!=2 or not len(basis):
        raise ValueError('Basis must be lag-by-feature')
    u=np.asarray(u,dtype=np.float64)
    if u.ndim==1:
        u=u[:,None]
    lagged=lagged_input_features(u,len(basis)).reshape(len(u),len(basis),u.shape[1])
    return np.ascontiguousarray(np.einsum('tlc,lr->trc',lagged,basis).reshape(len(u),-1))

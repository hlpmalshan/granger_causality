"""Exact observed-data tangent of the frozen VB/ARD map on reduced systems.

At fixed eta,C,R,u, Kalman/RTS gains and trajectory covariances do not depend
on y. Their data derivatives are exactly zero. Smoothed-mean derivatives
still enter ALL second moments, posterior A covariance, ARD, B and Q updates.
The authoritative tail primitives remain untouched.
"""
from unittest.mock import patch
import numpy as np
from src.ssm import vb_fixed_point_tangent as fp
from src.ssm.vb_fixed_point_adjoint import LinearizedSweep


class DataLinearization:
    def __init__(self,eta,context,linearization=None):
        if context['m']>4 or fp.layout(context)['dimension']>108:
            raise ValueError('36EC-D data tangents are reduced-system only')
        self.L=LinearizedSweep(eta,context) if linearization is None else linearization
        if self.L.context is not context or not np.array_equal(self.L.eta,eta):
            raise ValueError('Data tangent cache does not match frozen state/context')
        self.context=context;self.eta=self.L.eta
        self.lag=np.zeros_like(self.L.Ps)
        for t in range(1,self.L.T): self.lag[t]=self.L.Ps[t]@self.L.J[t-1].T

    def apply(self,delta_y):
        L,c=self.L,self.context
        delta_y=np.asarray(delta_y,float)
        if delta_y.shape!=c['y'].shape or not np.isfinite(delta_y).all():
            raise ValueError('delta_y must be finite and have the exact observed-data shape')
        predicted=np.zeros_like(L.xp);filtered=np.zeros_like(L.xf)
        for t in range(L.T):
            if t: predicted[t]=L.F@filtered[t-1]
            filtered[t]=predicted[t]+L.K[t]@(delta_y[t]-L.C@predicted[t])
        smoothed=filtered.copy()
        for t in range(L.T-2,-1,-1):
            smoothed[t]+=L.J[t]@(smoothed[t+1]-predicted[t+1])
        def fixed_trajectory(*args,**kwargs):
            return fp.Pair(L.xs,smoothed),fp.Pair(L.Ps),fp.Pair(self.lag),0.
        # This scoped replacement supplies exact cached trajectory values and
        # tangents. It does not replace any update or mutate historical code.
        with patch.object(fp,'trajectory',fixed_trajectory):
            result,_=fp.sweep(fp.unpack(self.eta,c,np.zeros_like(self.eta)),c)
        return fp.pack(result,c,tangent=True)


def jvp_data_T(eta,delta_y,context,linearization=None):
    cache=DataLinearization(eta,context) if linearization is None else linearization
    if cache.context is not context or not np.array_equal(cache.eta,eta):
        raise ValueError('Data tangent cache identity mismatch')
    return cache.apply(delta_y)


def implicit_data_response(delta_y,cache,G_factor):
    from scipy.linalg import lu_solve
    return lu_solve(G_factor,cache.apply(delta_y),check_finite=True)

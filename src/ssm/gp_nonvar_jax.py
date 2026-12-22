"""37B exact Gaussian likelihoods and AD derivatives, in float64 JAX.

The initial law matches 37A: s0 ~ N(G phi0,10 I+Q_aug), and only t>=1
uses the companion transition. No stability truncation or covariance repair.
"""
from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.scipy as jsp
from src.ssm.gp_nonvar_core import A0, B0, SELF_PRECISION


def physical_row(z, alpha_row, target, kernel):
    p, m = kernel.shape[0], len(alpha_row)
    zg = z.reshape(p, m).T
    value = (zg@jnp.linalg.cholesky(kernel).T)/jnp.sqrt(alpha_row[:, None])
    value = value.at[target].set(zg[target]/jnp.sqrt(SELF_PRECISION))
    return value.T.reshape(-1)


def white_row(beta, alpha_row, target, kernel):
    p, m = kernel.shape[0], len(alpha_row)
    value = beta.reshape(p, m).T
    z = jsp.linalg.solve_triangular(jnp.linalg.cholesky(kernel),
        (value*jnp.sqrt(alpha_row[:, None])).T, lower=True).T
    z = z.at[target].set(value[target]*jnp.sqrt(SELF_PRECISION))
    return z.T.reshape(-1)


def physical_beta(z, alpha, kernel):
    m = len(alpha)
    return jax.vmap(physical_row, in_axes=(0, 0, 0, None))(
        z.reshape(m, -1), alpha, jnp.arange(m), kernel)


def white_beta(beta, alpha, kernel):
    return jax.vmap(white_row, in_axes=(0, 0, 0, None))(
        beta, alpha, jnp.arange(len(alpha)), kernel).reshape(-1)


def oracle_row_loglik(beta, gram, rhs, xx, q, n):
    return -.5*(n*jnp.log(2*jnp.pi*q)+(xx-2*beta@rhs+beta@gram@beta)/q)


def oracle_row_potential(z, alpha_row, target, kernel, gram, rhs, q):
    beta = physical_row(z, alpha_row, target, kernel)
    # Constants independent of z are omitted only in the conditional NUTS target.
    return .5*jnp.vdot(z, z)+(.5*beta@gram@beta-beta@rhs)/q


def kalman_loglik(beta, y, offsets, C, Q, R):
    m, d = beta.shape
    identity = jnp.eye(d)
    F = jnp.concatenate((beta, jnp.eye(d-m, d)), axis=0)
    qaug = jnp.zeros((d, d)).at[:m, :m].set(Q)
    Caug = jnp.pad(C, ((0, 0), (0, d-m)))
    ny = y.shape[1]

    def observe(mean, cov, observation):
        error = observation-Caug@mean
        innovation = Caug@cov@Caug.T+R
        chol = jnp.linalg.cholesky((innovation+innovation.T)/2)
        gain = jsp.linalg.cho_solve((chol, True), Caug@cov).T
        mf = mean+gain@error
        residual = identity-gain@Caug
        pf = residual@cov@residual.T+gain@R@gain.T
        pf = (pf+pf.T)/2
        loglik = -.5*(ny*jnp.log(2*jnp.pi)+2*jnp.log(jnp.diag(chol)).sum()
                       +error@jsp.linalg.cho_solve((chol, True), error))
        return mf, pf, loglik

    initial_mean = jnp.pad(offsets[0], (0, d-m))
    mean, cov, first = observe(initial_mean, 10*identity+qaug, y[0])

    def step(carry, item):
        mean, cov = carry
        obs, offset = item
        mp = F@mean+jnp.pad(offset, (0, d-m))
        pp = F@cov@F.T+qaug
        mf, pf, contribution = observe(mp, (pp+pp.T)/2, obs)
        return (mf, pf), contribution

    _, contributions = jax.lax.scan(step, (mean, cov), (y[1:], offsets[1:]))
    return first+jnp.sum(contributions)


def latent_potential(z, alpha, kernel, y, offsets, C, Q, R):
    return .5*jnp.vdot(z, z)-kalman_loglik(physical_beta(z, alpha, kernel), y, offsets, C, Q, R)


def collapsed_row_prior(beta, target, kernel):
    p, m = kernel.shape[0], len(beta)//kernel.shape[0]
    value = beta.reshape(p, m).T
    chol = jnp.linalg.cholesky(kernel)
    white = jsp.linalg.solve_triangular(chol, value.T, lower=True).T
    constant = jsp.special.gammaln(A0+p/2)-jsp.special.gammaln(A0)+A0*jnp.log(B0)
    constant -= p/2*jnp.log(2*jnp.pi)+jnp.log(jnp.diag(chol)).sum()
    terms = constant-(A0+p/2)*jnp.log(B0+.5*jnp.sum(white**2, axis=1))
    terms = terms.at[target].set(.5*p*jnp.log(SELF_PRECISION/(2*jnp.pi))
                                  -.5*SELF_PRECISION*jnp.sum(value[target]**2))
    return jnp.sum(terms)


def collapsed_prior(beta, kernel):
    return jnp.sum(jax.vmap(collapsed_row_prior, in_axes=(0, 0, None))(
        beta, jnp.arange(len(beta)), kernel))

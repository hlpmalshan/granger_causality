"""37B NumPyro NUTS kernels with exact physical-A Gamma/Gibbs blocks.

NumPyro's documented low-level hmc interface permits dynamic conditional
targets and checkpointing. After a hyperparameter update we preserve physical
A, re-whiten, and explicitly refresh cached potential/gradient before NUTS.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from numpyro.infer.hmc import hmc
from src.ssm.gp_nonvar_jax import (
    physical_row, white_row, physical_beta, white_beta, oracle_row_potential, latent_potential)


def _negative_alpha_log_prior(alpha, target=None):
    logp = .001*jnp.log(.001)-jsp.special.gammaln(.001)+(.001-1)*jnp.log(alpha)-.001*alpha
    if target is None:
        return -jnp.sum(jnp.where(jnp.eye(len(alpha), dtype=bool), 0., logp))
    return -jnp.sum(logp.at[target].set(0.))


def _alpha_row(key, beta, target, kernel):
    p, m = kernel.shape[0], len(beta)//kernel.shape[0]
    value = beta.reshape(p, m).T
    white = jsp.linalg.solve_triangular(jnp.linalg.cholesky(kernel), value.T, lower=True).T
    rate = .001+.5*jnp.sum(white**2, axis=1)
    return (jax.random.gamma(key, .001+p/2, shape=(m,))/rate).at[target].set(1.)


def _hyperparameters(key, beta, kernels, index):
    ka, kt = jax.random.split(key)
    m, p = len(beta), kernels.shape[-1]
    keys = jax.random.split(ka, m)
    alpha = jax.vmap(_alpha_row, in_axes=(0, 0, 0, None))(
        keys, beta, jnp.arange(m), kernels[index])
    values = beta.reshape(m, p, m).transpose(0, 2, 1)
    mask = ~jnp.eye(m, dtype=bool)
    def score(kernel):
        chol = jnp.linalg.cholesky(kernel)
        white = jsp.linalg.solve_triangular(chol, values.reshape(-1, p).T, lower=True).T.reshape(m, m, p)
        return -m*(m-1)*jnp.log(jnp.diag(chol)).sum()-.5*jnp.sum(jnp.where(mask, alpha*jnp.sum(white**2, axis=2), 0.))
    new_index = jax.random.categorical(kt, jax.vmap(score)(kernels)) if len(kernels) > 1 else index
    return alpha, new_index


class OracleNUTS:
    """Independent target-row NUTS; batch axes are chain and target row."""
    def __init__(self, warmup=1000, infer_alpha=False):
        self.warmup, self.infer_alpha = warmup, infer_alpha
        generator = lambda *args: lambda z: oracle_row_potential(z, *args)
        self.init_kernel, self.sample_kernel = hmc(potential_fn_gen=generator, algo="NUTS")
        self.value_grad = jax.value_and_grad(oracle_row_potential)
        self.chunk = jax.jit(self._chunk, static_argnames=("count",))

    def initialize(self, z, alpha, targets, kernel, gram, rhs, qdiag, inverse_mass, keys):
        def initialize_one(z, a, target, h, q, metric, key):
            return self.init_kernel(z, self.warmup, inverse_mass_matrix=metric,
                adapt_mass_matrix=False, dense_mass=True, target_accept_prob=.90,
                max_tree_depth=10, model_args=(a, target, kernel, gram, h, q), rng_key=key)
        state = jax.vmap(initialize_one)(z, alpha, targets, rhs, qdiag, inverse_mass, keys)
        return state

    def _chunk(self, state, alpha, hyper_keys, targets, kernel, gram, rhs, qdiag, *, count):
        def transition(carry, unused):
            state, alpha, hyper_keys = carry
            def one(s, a, key, target, h, q):
                args = (a, target, kernel, gram, h, q)
                s = self.sample_kernel(s, args)
                beta = physical_row(s.z, a, target, kernel)
                energy = s.energy+(_negative_alpha_log_prior(a, target) if self.infer_alpha else 0.)
                if self.infer_alpha:
                    key, ka = jax.random.split(key)
                    a = _alpha_row(ka, beta, target, kernel)
                    z = white_row(beta, a, target, kernel)
                    value, gradient = self.value_grad(z, a, target, kernel, gram, h, q)
                    s = s._replace(z=z, potential_energy=value, z_grad=gradient)
                return s, a, key, beta, energy
            new_state, new_alpha, keys, beta, energy = jax.vmap(one)(state, alpha, hyper_keys, targets, rhs, qdiag)
            diagnostics = (energy, new_state.num_steps, new_state.diverging, new_state.accept_prob)
            return (new_state, new_alpha, keys), (beta, new_alpha, diagnostics)
        return jax.lax.scan(transition, (state, alpha, hyper_keys), None, length=count)


class LatentNUTS:
    """Full reduced coefficient block, exact Kalman likelihood, Gibbs hyperparameters."""
    def __init__(self, warmup=1000):
        self.warmup = warmup
        generator = lambda *args: lambda z: latent_potential(z, *args)
        self.init_kernel, self.sample_kernel = hmc(potential_fn_gen=generator, algo="NUTS")
        self.value_grad = jax.value_and_grad(latent_potential)
        self.chunk = jax.jit(self._chunk, static_argnames=("count",))

    def initialize(self, z, alpha, indices, kernels, data_args, metric, keys):
        def one(z, alpha, index, key):
            return self.init_kernel(z, self.warmup, inverse_mass_matrix=metric,
                adapt_mass_matrix=False, dense_mass=True, target_accept_prob=.90,
                max_tree_depth=10, model_args=(alpha, kernels[index], *data_args), rng_key=key)
        return jax.vmap(one)(z, alpha, indices, keys)

    def _chunk(self, state, alpha, indices, hyper_keys, kernels, data_args, *, count):
        def transition(carry, unused):
            state, alpha, indices, hyper_keys = carry
            def one(s, a, index, key):
                s = self.sample_kernel(s, (a, kernels[index], *data_args))
                beta = physical_beta(s.z, a, kernels[index])
                energy = s.energy+_negative_alpha_log_prior(a)
                key, kh = jax.random.split(key)
                a, index = _hyperparameters(kh, beta, kernels, index)
                z = white_beta(beta, a, kernels[index])
                value, gradient = self.value_grad(z, a, kernels[index], *data_args)
                s = s._replace(z=z, potential_energy=value, z_grad=gradient)
                return s, a, index, key, beta, energy
            new_state, alpha, indices, keys, beta, energy = jax.vmap(one)(state, alpha, indices, hyper_keys)
            diagnostics = (energy, new_state.num_steps, new_state.diverging, new_state.accept_prob)
            return (new_state, alpha, indices, keys), (beta, alpha, indices, diagnostics)
        return jax.lax.scan(transition, (state, alpha, indices, hyper_keys), None, length=count)

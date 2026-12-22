"""37B screened coefficient NUTS with dense row blocks and exact Kalman target.

The coefficient model is restricted to the frozen, common source groups.
No trajectory approximation or change to the selected groups' priors is made.
"""
from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp
import jax.scipy as jsp
from numpyro.infer.hmc import hmc
from src.ssm.gp_nonvar_jax import kalman_loglik


class ActiveNUTS:
    def __init__(self, sources, p=5, warmup=1000):
        sources = np.asarray(sources, dtype=int)
        m, groups = sources.shape
        if any(len(np.unique(row)) != groups or np.sum(row == target) != 1 for target, row in enumerate(sources)):
            raise ValueError("Each screened row must contain unique groups and exactly one self group")
        self.sources = jnp.asarray(sources)
        self.m, self.groups, self.p, self.warmup = m, groups, p, warmup
        self.names = tuple(f"row_{i:03d}" for i in range(m))
        self.self_mask = self.sources == jnp.arange(m)[:, None]
        self.columns = (self.sources[:, :, None]+m*jnp.arange(p)[None, None, :]).reshape(m, groups*p)
        generator = lambda *args: lambda z: self.potential(z, *args)
        self.init_kernel, self.sample_kernel = hmc(potential_fn_gen=generator, algo="NUTS")
        self.value_grad = jax.value_and_grad(self.potential)
        self.chunk = jax.jit(self._chunk, static_argnames=("count",))

    def physical_groups(self, z, alpha, kernel):
        normal = jnp.stack([z[name].reshape(self.groups, self.p) for name in self.names])
        value = jnp.einsum("ab,ijb->ija", jnp.linalg.cholesky(kernel), normal)/jnp.sqrt(alpha[:, :, None])
        return jnp.where(self.self_mask[:, :, None], 100.*normal, value)

    def physical_beta(self, groups):
        beta = jnp.zeros((self.m, self.p*self.m))
        return beta.at[jnp.arange(self.m)[:, None], self.columns].set(groups.reshape(self.m, -1))

    def white(self, groups, alpha, kernel):
        value = groups*jnp.sqrt(alpha[:, :, None])
        white = jsp.linalg.solve_triangular(jnp.linalg.cholesky(kernel), value.reshape(-1, self.p).T, lower=True).T
        white = white.reshape(self.m, self.groups, self.p)
        white = jnp.where(self.self_mask[:, :, None], groups/100., white)
        return {name: white[row].reshape(-1) for row, name in enumerate(self.names)}

    def potential(self, z, alpha, kernel, *data_args):
        groups = self.physical_groups(z, alpha, kernel)
        prior = .5*sum(jnp.vdot(z[name], z[name]) for name in self.names)
        return prior-kalman_loglik(self.physical_beta(groups), *data_args)

    def update_alpha(self, key, groups, kernel):
        white = jsp.linalg.solve_triangular(jnp.linalg.cholesky(kernel), groups.reshape(-1, self.p).T, lower=True).T
        rate = .001+.5*jnp.sum(white.reshape(self.m, self.groups, self.p)**2, axis=2)
        sampled = jax.random.gamma(key, .001+self.p/2, shape=rate.shape)/rate
        return jnp.where(self.self_mask, 1., sampled)

    def negative_alpha_logprior(self, alpha):
        logp = .001*jnp.log(.001)-jsp.special.gammaln(.001)+(.001-1)*jnp.log(alpha)-.001*alpha
        return -jnp.sum(jnp.where(self.self_mask, 0., logp))

    def initialize(self, z, alpha, kernel, data_args, metric, keys):
        blocks = [(name,) for name in self.names]
        def one(z, a, key):
            return self.init_kernel(z, self.warmup, inverse_mass_matrix=metric, dense_mass=blocks,
                adapt_mass_matrix=False, target_accept_prob=.90, max_tree_depth=10,
                model_args=(a, kernel, *data_args), rng_key=key)
        return jax.vmap(one)(z, alpha, keys)

    def _chunk(self, state, alpha, hyper_keys, kernel, data_args, *, count):
        def transition(carry, unused):
            state, alpha, keys = carry
            def one(s, a, key):
                s = self.sample_kernel(s, (a, kernel, *data_args))
                physical = self.physical_groups(s.z, a, kernel)
                energy = s.energy+self.negative_alpha_logprior(a)
                key, ka = jax.random.split(key)
                a = self.update_alpha(ka, physical, kernel)
                z = self.white(physical, a, kernel)
                value, gradient = self.value_grad(z, a, kernel, *data_args)
                s = s._replace(z=z, potential_energy=value, z_grad=gradient)
                return s, a, key, physical.reshape(self.m, -1), energy
            state, alpha, keys, physical, energy = jax.vmap(one)(state, alpha, keys)
            diagnostic = (energy, state.num_steps, state.diverging, state.accept_prob)
            return (state, alpha, keys), (physical, alpha, diagnostic)
        return jax.lax.scan(transition, (state, alpha, hyper_keys), None, length=count)


STATIC_METRIC_FIELDS = ("inverse_mass_matrix", "mass_matrix_sqrt", "mass_matrix_sqrt_inv", "mm_state")


def static_metric(state):
    return {name: getattr(state.adapt_state, name) for name in STATIC_METRIC_FIELDS}


def strip_static_metric(state, shared):
    """Deduplicate fixed matrices without changing any sampler-state bits."""
    for name in STATIC_METRIC_FIELDS:
        actual = getattr(state.adapt_state, name)
        if jax.tree.structure(actual) != jax.tree.structure(shared[name]) or any(
                not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(shared[name]))):
            raise ValueError("A supposedly fixed NUTS metric state changed")
    return state._replace(adapt_state=state.adapt_state._replace(**{name: None for name in STATIC_METRIC_FIELDS}))


def restore_static_metric(state, shared):
    return state._replace(adapt_state=state.adapt_state._replace(**shared))

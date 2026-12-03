"""exp1_c0_net.py (experiment 1 round-1 gate, 12-03): the REACH-0 network of mode C0, psi = sgn(S) |S| exp(net(spins)).
ARCH = 'PLACEHOLDER_CNN8' -- PLACEHOLDER ARCHITECTURE.  The 6x6 worker (consol_6x6/reach0_known) names the real one; replace NetModule (and ARCH) and keep the interface:
    C0Net(theta=None, seed=0)    theta: flat float32 vector (None -> init, last layer ZERO so net == 0)
    C0Net.load(path)             path: .npy flat theta
    .net(X)   X (n, 64) +-1 float64 (site = x + 8 y) -> (n,) float64     (what gfmc_b2.P1Guide mode C0 calls at x and at every endpoint)
    .features(X) (n, F) float64  last-layer input (penultimate activations) -- the 'copy-net last-layer features' of the linear-share check (exp1_linshare.py)
    .n_params, .theta (flat float32), .save(path)
Placeholder = the DRAFT arm r0 of the 6x6 worker's reach0_known6.py (not yet the named result): periodic 8x8 lattice, 3 x [3x3 circular conv, 26 ch, GELU], global mean over sites, Dense 64 GELU = features, Dense 1 (zero init).  Translation-invariant by construction (circular convs + global mean); no spin-flip symmetry (net(-X) != net(X)): the placeholder
does NOT fix the symmetry choice (the real architecture must; the guide psi must keep the Z2 x translation structure of S or the copy leaves S's class).
"""
import os, sys, numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import flax.linen as nn
from jax.flatten_util import ravel_pytree

ARCH = 'PLACEHOLDER_CNN8'
L = 8


class NetModule(nn.Module):
    ch: int = 26
    hid: int = 64
    nconv: int = 3
    dt: object = jnp.float32

    @nn.compact
    def __call__(self, X, ret=None):
        h = X.reshape(X.shape[0], L, L, 1)
        for i in range(self.nconv):
            h = jnp.pad(h, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='wrap')
            h = nn.gelu(nn.Conv(self.ch, (3, 3), padding='VALID', dtype=self.dt, param_dtype=self.dt)(h.astype(self.dt)))
        h = h.mean(axis=(1, 2))
        f = nn.gelu(nn.Dense(self.hid, dtype=self.dt, param_dtype=self.dt)(h))
        if ret == 'features': return f
        return nn.Dense(1, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros, dtype=self.dt, param_dtype=self.dt)(f)[:, 0]


class C0Net:
    ARCH = ARCH

    def __init__(self, theta=None, seed=0, chunk=4096):
        self.m = NetModule(); p = self.m.init(jax.random.PRNGKey(seed), jnp.zeros((2, L * L), jnp.float32))['params']
        flat, self.unravel = ravel_pytree(p); self.n_params = int(flat.size); self.chunk = int(chunk)
        if theta is None: self.theta = np.asarray(flat, np.float32)
        else:
            th = np.asarray(theta, np.float32).reshape(-1); assert th.size == self.n_params, (th.size, self.n_params); self.theta = th
        self._f = jax.jit(lambda th, X: self.m.apply({'params': self.unravel(th)}, X))
        self._g = jax.jit(lambda th, X: self.m.apply({'params': self.unravel(th)}, X, ret='features'))

    @classmethod
    def load(cls, path, **kw): return cls(np.load(path), **kw)

    def save(self, path): np.save(path, self.theta)

    def _run(self, fn, X, width):
        X = np.asarray(X, np.float64); n = len(X); out = []
        for i in range(0, n, self.chunk):
            blk = X[i:i + self.chunk]; m = len(blk); pad = (-m) % 256
            if pad: blk = np.concatenate([blk, np.repeat(blk[:1], pad, 0)])
            out.append(np.asarray(fn(jnp.asarray(self.theta), jnp.asarray(blk, jnp.float32)), np.float64)[:m])
        return np.concatenate(out) if out else np.zeros((0,) + width)

    def net(self, X): return self._run(self._f, X, ())

    def features(self, X): return self._run(self._g, X, (NetModule.hid,))

    def with_perturbed(self, idx=None, delta=0.05, seed=1):
        """TEST ONLY (broken version): a copy with ONE weight of the last layer changed by delta (idx None -> the last kernel entry 0)."""
        th = self.theta.copy(); th[-2 if idx is None else idx] += np.float32(delta); return C0Net(th, chunk=self.chunk)

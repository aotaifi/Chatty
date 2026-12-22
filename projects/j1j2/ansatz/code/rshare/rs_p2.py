"""rs_p2.py: row source for P2 = the best 8x8 network (RBM+PP, rb8_prod / K_theorie params_final.npz), no Lanczos step.
Uses the production library experiments/rbmpp_6x6/rbmpp_lib.py unchanged (sampler, eloc, logpsi_ri).  Rows: O = dlogpsi (complex, P = 6176 real params, ravel_pytree order Wim, Wre, bim, bre, f),
E_L complex.  chains: `nchain` independent walkers started from random configs (own seed), burn `burn` sweeps, then one row per walker every `space` sweeps."""
import os, sys, time, numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/rbmpp_6x6')
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax.flatten_util import ravel_pytree
from rbmpp_lib import Lattice, make_fns, make_sampler, random_configs, to32
PARAMS = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/K_theorie/inputs/params_final.npz'


class P2Source:
    def __init__(self, seed, nchain=128, burn=300, space=4, chunk=64):
        self.lat = Lattice(8, 0.5, 'translations'); z = np.load(PARAMS)
        self.p = {k: jnp.asarray(z[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
        self.flat, self.unravel = ravel_pytree(self.p); self.P = int(self.flat.size)
        fns = make_fns(self.lat, jnp.float64, True); self.sw = make_sampler(self.lat, make_fns(self.lat, jnp.float32, True))
        self.ev = jax.jit(jax.vmap(fns['eloc'], in_axes=(None, 0)))
        self.jac = jax.jit(jax.vmap(jax.jacrev(lambda fl, s: fns['logpsi_ri'](self.unravel(fl), s)), in_axes=(None, 0)))
        self.key = jax.random.PRNGKey(10_000 + seed); self.S = random_configs(64, nchain, 7919 * seed + 1); self.nchain = nchain
        self.space = space; self.chunk = chunk; self.p32 = to32(self.p)
        self.key, k = jax.random.split(self.key); self.S, acc = self.sw(self.p32, self.S, k, 64 * burn); self.acc = float(acc)

    def advance(self):
        self.key, k = jax.random.split(self.key); self.S, acc = self.sw(self.p32, self.S, k, 64 * self.space); self.acc = float(acc)

    def rows(self):
        """one advance, then rows of all walkers: yields (O (m,P) complex128, El (m,) complex128) in chunks"""
        self.advance(); S = self.S
        for i in range(0, S.shape[0], self.chunk):
            s = S[i:i + self.chunk]
            El, _ = self.ev(self.p, s); J = self.jac(self.flat, s)
            yield np.asarray(J[:, 0, :] + 1j * J[:, 1, :]), np.asarray(El)

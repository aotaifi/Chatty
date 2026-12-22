"""rs_p2.py: row source for P2 = the best 8x8 network (RBM+PP, rb8_prod / K_theorie params_final.npz), no Lanczos step.
Uses the production library experiments/rbmpp_6x6/rbmpp_lib.py unchanged (sampler, eloc, logpsi_ri).  Rows: O = dlogpsi (complex, P = 6176 real params, ravel_pytree order Wim, Wre, bim, bre, f),
E_L complex.  chains: `nchain` independent walkers started from random configs (own seed), burn `burn` sweeps, then one row per walker every `space` sweeps."""
import os, sys, time, numpy as np
sys.path.insert(0, os.environ.get('RS_RBMPP', '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/experiments/rbmpp_6x6'))
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax.flatten_util import ravel_pytree
from rbmpp_lib import Lattice, make_fns, make_sampler, random_configs, to32
PARAMS = os.environ.get('RS_P2PARAMS', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/K_theorie/inputs/params_final.npz')


class P2Source:
    def __init__(self, seed, nchain=128, burn=300, space=4, chunk=64, extra=True):
        self.extra = extra
        self.lat = Lattice(8, 0.5, 'translations'); z = np.load(PARAMS)
        self.p = {k: jnp.asarray(z[k]) for k in ('f', 'bre', 'bim', 'Wre', 'Wim')}
        self.flat, self.unravel = ravel_pytree(self.p); self.P0 = int(self.flat.size); self.P = self.P0 + (33 if extra else 0)
        fns = make_fns(self.lat, jnp.float64, True); self.sw = make_sampler(self.lat, make_fns(self.lat, jnp.float32, True))
        self.ev = jax.jit(jax.vmap(fns['eloc'], in_axes=(None, 0)))
        self.jac = jax.jit(jax.vmap(jax.jacrev(lambda fl, s: fns['logpsi_ri'](self.unravel(fl), s)), in_axes=(None, 0)))
        self.key = jax.random.PRNGKey(10_000 + seed); self.S = random_configs(64, nchain, 7919 * seed + 1); self.nchain = nchain
        self.space = space; self.chunk = chunk; self.p32 = to32(self.p)
        self.key, k = jax.random.split(self.key); self.S, acc = self.sw(self.p32, self.S, k, 64 * burn); self.acc = float(acc)

    NX_CLASSES = None
    def cd(self, s):
        """two-spin products summed over the lattice by displacement class (translation- and spin-flip-symmetric): C_d(x) = sum_i s_i s_{i+d}, d up to sign: 33 classes on 8x8 (item 117 add-on)"""
        g = s.reshape(-1, 8, 8).astype(np.float64); cols = []
        for dy in range(0, 8):
            for dx in range(0, 8):
                if (dx, dy) == (0, 0): continue
                if (dx, dy) > ((8 - dx) % 8, (8 - dy) % 8): continue
                cols.append((g * np.roll(np.roll(g, -dy, 1), -dx, 2)).sum((1, 2)))
        return np.stack(cols, 1)

    def advance(self):
        self.key, k = jax.random.split(self.key); self.S, acc = self.sw(self.p32, self.S, k, 64 * self.space); self.acc = float(acc)

    def rows(self):
        """one advance, then rows of all walkers: yields (O (m,P) complex128, El (m,) complex128) in chunks"""
        self.advance(); S = self.S
        for i in range(0, S.shape[0], self.chunk):
            s = S[i:i + self.chunk]
            El, _ = self.ev(self.p, s); J = self.jac(self.flat, s)
            O = np.asarray(J[:, 0, :] + 1j * J[:, 1, :])
            if self.extra: O = np.concatenate([O, self.cd(np.asarray(s)).astype(np.complex128)], 1)   # extra columns: real, same channel as Re O
            yield O, np.asarray(El)

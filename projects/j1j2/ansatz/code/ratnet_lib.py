"""ratnet_lib.py: the ratio-input add-on network of arm H at 6x6 (STORAGE_PROBLEM.md 'RATIO-INPUT ADD-ON NETWORK (6x6)').
Imported by consol_fit.py (spec arm 'ratnet') and by ratnet_tests.py.  No import of cx_lib / st6_sector (those run heavy setup); the bond geometry is rebuilt here.

Inputs for the orbit x (rep configuration, orbit index i), for every bond b = 0..143 (b < 72: J1 bonds (x+1,y), (x,y+1) of every site; b >= 72: J2 bonds
(x+1,y+1), (x+1,y-1); the order of st6_sector.bonds() = columns of nb_J1.npy | nb_J2.npy):
  valid_b   : the two spins of the bond are anti-aligned (the bond can flip); equivalently nb[i, b] >= 0
  y_b       : orbit index of the flipped configuration (nb[i, b]; the nb tables of c2_t0b_6x6)
  ln rho_b  : ln A_0(y_b) - ln A_0(x) from the frozen A_0 table (arm H base_table), clipped to [-30, 30]   (0 on invalid bonds)
  sgn_b     : s2(x) s2(y_b) (oracle sign of refresh_17409419)                                             (0 on invalid bonds)
  bond type : (isJ1, isJ2) one-hot (the 4-class NNx/NNy/d1/d2 label is NOT used: a 90 degree rotation exchanges NNx/NNy and d1/d2, which would break the
              lattice symmetry of the sum)
  spins     : s_i, s_j of the two sites of the bond, i = BI[b] < j = BJ[b] in the st6 labelling                  (0 on invalid bonds)
Feature vector per bond (7): [ln rho / 10, valid, sgn, isJ1, isJ2, s_i, s_j]  (+ [h_b sgn_b min(rho_b, rho_cap) / rho_scale] if rho_lin; default off; spec keys rho_cap, rho_scale, defaults RHO_CAP = 1000 / 1000).
Network: psi (7 -> 64 -> 64, GELU) per bond -> sum over valid bonds (x SUM_SCALE = 1/16, a fixed constant) -> MLP 64 -> 64 -> 1 (GELU) -> r.  Output layer (kernel and
bias) initialised to 0 so r = 0 at step 0; everything else flax default (lecun normal).  NO formula skip, NO input standardisation.
spin_mode 'sym' (default for the staged runs): psi is averaged over the exchange of the two spin channels (s_i <-> s_j).  Reason: on a valid bond (s_i, s_j) = +-(1, -1);
the sign flips under a global spin flip and under the reversal of the bond orientation (a lattice symmetry can reverse it), so a psi that sees (s_i, s_j) literally
('raw') is not invariant under the 16 lattice symmetries; averaging over the exchange removes exactly that dependence (the two spin channels then carry no information on
valid bonds).  'raw' = the literal spec, symmetric in everything except those two channels.
pool 'lse' (spec key pool; default 'mean' = the network above, unchanged; STORAGE_PROBLEM.md 'LOG-DOMAIN POOLING FOR THE RATIO NETWORK'): psi's output z (after the sym average)
also feeds a linear head of K = 8 logits g_k(feat_b); P_k = logsumexp over the valid bonds of (ln rho_b + g_k), ln rho UNCLIPPED (an extra last column of F, not seen by psi), masked
bonds at -inf (realised as the finite sentinel NEG = -1e30, exact: exp underflows to 0), stable form m + ln sum exp(z - m); a row with no valid bond gets P_k = -30 (cannot occur for
Sz = 0 rows: a valid J1 bond always exists; counted in the tests).  The outer MLP input is concat(mean-pooled z, P_k / 10, D0 / 10) with D0 = 27 - 0.5 sum_b valid_b JW_b.  Output layer starts at 0.
pool 'lse_lin' (variant D, STORAGE_PROBLEM.md 'CANCELLATION CHECK, RESULT'): everything of 'lse', plus KL = 4 signed linear channels with UNCAPPED rho: c_k = Dense(64 -> 4) on the same sym-averaged per-bond
output z that feeds lse_head; arg_k = b_k + d_k D0 + sum_b valid_b c_k(z_b) rho_b, rho_b = exp(ln rho_b unclipped; ceiling LN_RHO_MAX = 80 only against float32 overflow);
z_k = asinh(arg_k / LIN_S), LIN_S = 10; b_k, d_k learned scalars initialised to 0 (D0 enters as a bias INPUT: its row dependence cannot sit in c, which multiplies rho); the sum is taken in the model dtype
(float32 in production) unless lin_f64 (test/option).  The outer input becomes concat(mean-pool 64, P/10 (8), D0/10, z_k (4)); output layer 0.  Hand-set: c_0 = h_b sgn_b, d_0 = 1, b_0 = -E + 1/alpha gives
alpha LIN_S sinh(z_0) = 1 + alpha (E_L - E) exactly.
shuffle map (broken version): smap[i] = a random orbit of the same decade (a within-decade permutation of all orbits); the features of row i are those of orbit smap[i]
(all channels), the target and the base ln A_0 stay those of i.
"""
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import flax.linen as nn

N = 36
NB = 144
NJ1 = 72
LRS = 10.0                 # ln rho / LRS is the network input
RHO_CAP = 1000.0
SUM_SCALE = 1.0 / 16.0
K_LSE = 8
K_LIN = 4
LIN_S = 10.0
LN_RHO_MAX = 80.0          # only against float32 overflow of exp (observed |ln rho| < 10)
NEG = -1e30                # sentinel for -inf in the masked logsumexp (finite: no NaN gradients)
P_EMPTY = -30.0            # P_k of a row without a valid bond
HW = np.concatenate([np.full(72, 0.5), np.full(72, 0.25)])     # h_b = J_b / 2 (J1 = 1, J2 = 1/2), bond_split.HW
JW = np.concatenate([np.ones(72), np.full(72, 0.5)])


def bond_sites():
    L = 6
    s = lambda x, y: (x % L) + L * (y % L)
    nn_, nnn = [], []
    for y in range(L):
        for x in range(L):
            i = s(x, y)
            nn_ += [(i, s(x + 1, y)), (i, s(x, y + 1))]
            nnn += [(i, s(x + 1, y + 1)), (i, s(x + 1, y - 1))]
    b = nn_ + nnn
    return np.array([q[0] for q in b], np.int32), np.array([q[1] for q in b], np.int32)


BI, BJ = bond_sites()
NF_BASE = 7


def load_nb(path_j1, path_j2, chunk=1 << 20):
    """(D, 144) int32 neighbour orbit table (-1 = invalid bond) in host memory, filled chunkwise from the two memory-mapped (D, 72) files."""
    a = np.load(path_j1, mmap_mode='r'); b = np.load(path_j2, mmap_mode='r')
    assert a.shape == b.shape and a.shape[1] == NJ1 and a.dtype == np.int32 and b.dtype == np.int32, (a.shape, b.shape, a.dtype)
    D = a.shape[0]; out = np.empty((D, NB), np.int32)
    for i0 in range(0, D, chunk):
        i1 = min(D, i0 + chunk); out[i0:i1, :NJ1] = a[i0:i1]; out[i0:i1, NJ1:] = b[i0:i1]
    return out


class NbMM:
    """CPU-test stand-in for load_nb: the two (D, 72) files memory-mapped, rows gathered on demand (same __getitem__ / shape as the (D, 144) array)."""

    def __init__(self, path_j1, path_j2):
        self.a = np.load(path_j1, mmap_mode='r'); self.b = np.load(path_j2, mmap_mode='r'); self.shape = (self.a.shape[0], NB)

    def __getitem__(self, idx):
        idx = np.asarray(idx); u, inv = np.unique(idx, return_inverse=True)
        return np.concatenate([self.a[u], self.b[u]], 1)[inv.reshape(idx.shape)]


def bits_of(x):
    """(M,) uint64 configurations -> (M, 36) float32 +-1 (cx_lib.bits)."""
    return (((x[:, None] >> jnp.arange(N, dtype=jnp.uint64)[None, :]) & jnp.uint64(1)).astype(jnp.float32) * 2 - 1)


def rat_features(src, nb, reps, TAB0, s2, rho_lin=False, dtype=jnp.float32, X=None, rho_cap=RHO_CAP, rho_scale=RHO_CAP, lse=False):
    """src (M,) int orbit indices of the rows, nb (M, 144) int32 neighbour orbit indices (-1 invalid), reps (D,) uint64, TAB0 (D,) float64 ln A_0, s2 (D,) +-1.
    X (M, 36) +-1 spins of the rows if they are not the rep of src (TEST: symmetry images); default the rep.
    lse=True appends a last column: the UNCLIPPED ln rho (0 on invalid bonds), used only by the log-domain pooling.
    Returns F (M, 144, 7 or 8 (+1)) in `dtype` (the arithmetic of ln rho, sgn is float64 before the cast)."""
    valid = nb >= 0
    iy = jnp.where(valid, nb, src[:, None])
    lr_raw = jnp.where(valid, TAB0[iy] - TAB0[src][:, None], 0.0)
    lr = jnp.where(valid, jnp.clip(lr_raw, -30.0, 30.0), 0.0)
    sg = jnp.where(valid, s2[src].astype(jnp.float64)[:, None] * s2[iy].astype(jnp.float64), 0.0)
    X = (bits_of(reps[src]) if X is None else X).astype(jnp.float64)
    v = valid.astype(jnp.float64)
    si = X[:, BI] * v; sj = X[:, BJ] * v
    isj1 = jnp.broadcast_to((jnp.arange(NB) < NJ1).astype(jnp.float64), valid.shape) * v
    isj2 = v - isj1
    cols = [lr / LRS, v, sg, isj1, isj2, si, sj]
    if rho_lin:
        h = jnp.asarray(HW)[None, :]
        cols.append(h * sg * jnp.minimum(jnp.exp(lr), rho_cap) / rho_scale * v)      # = h_b sgn_b min(rho_b, rho_cap) / rho_scale on valid bonds
    if lse:
        cols.append(lr_raw)
    return jnp.stack(cols, -1).astype(dtype)


def el_from_inputs(F):
    """E_L[A_0] (the local energy of s2 A_0 in the sign-rotated basis, as rangelimit_features.Hmag(a)/a) computed from the feature tensor alone, float64:
    E_L = D0 + sum_b valid_b h_b sgn_b rho_b,  D0 = 27 - 0.5 sum_b valid_b JW_b   (sgn = +1 blocked, -1 kept)."""
    F = np.asarray(F, np.float64)
    lr = F[..., 0] * LRS; v = F[..., 1]; sg = F[..., 2]
    D0 = 27.0 - 0.5 * (v * JW[None, :]).sum(1)
    return D0 + (v * HW[None, :] * sg * np.exp(lr)).sum(1)


def lse_pool(lr, g, valid, drop_lnrho=False):
    """P (R, K) = logsumexp over the valid bonds of (lr + g_k), numerically stable, in the dtype of the inputs.  lr (R, B) unclipped ln rho, g (R, B, K), valid (R, B) 0/1.
    Masked bonds -> NEG (-inf); a row with no valid bond -> P_EMPTY.  drop_lnrho: BROKEN VERSION (test only), pools g alone."""
    vb = (valid > 0)[..., None]
    z = (g if drop_lnrho else lr[..., None] + g)
    z = jnp.where(vb, z, jnp.asarray(NEG, z.dtype))
    m = jax.lax.stop_gradient(jnp.max(z, axis=1, keepdims=True))
    P = m[:, 0, :] + jnp.log(jnp.sum(jnp.exp(z - m), axis=1))
    return jnp.where(jnp.any(vb, axis=1), P, jnp.asarray(P_EMPTY, P.dtype))


class Psi(nn.Module):
    width: int = 64
    dt: object = jnp.float32

    @nn.compact
    def __call__(self, f):
        h = nn.gelu(nn.Dense(self.width, dtype=self.dt, param_dtype=self.dt)(f))
        return nn.gelu(nn.Dense(self.width, dtype=self.dt, param_dtype=self.dt)(h))


class RatNet(nn.Module):
    width: int = 64
    spin_mode: str = 'sym'        # 'sym' | 'raw'
    zero_out: bool = True         # False: TEST ONLY (random output layer)
    dt: object = jnp.float32
    pool: str = 'mean'            # 'mean' | 'lse' | 'lse_lin'
    lse_drop_lnrho: bool = False  # TEST ONLY (broken version of the lse pooling)
    lin_rho_cap: float = 0.0      # TEST ONLY (broken version of lse_lin): rho capped at this value inside the linear sum (0 = uncapped)
    lin_f64: bool = False         # sum of the linear channels in float64 (option; production float32)

    @nn.compact
    def __call__(self, F, return_P=False, ret=None):
        """F (R, 144, nf) (+1 last column of unclipped ln rho if pool is lse*) -> r (R,); return_P: the pooled P (R, K) instead (TEST); ret 'Z' / 'ARG': z_k (R, 4) / the linear sums before asinh (TEST)"""
        if self.pool in ('lse', 'lse_lin'):
            lr_raw = F[..., -1]; F = F[..., :-1]
        psi = Psi(self.width, self.dt)
        z = psi(F)
        if self.spin_mode == 'sym':
            perm = list(range(F.shape[-1])); perm[5], perm[6] = 6, 5
            z = 0.5 * (z + psi(F[..., perm]))                       # same parameters (the module instance is called twice)
        s = jnp.sum(z * F[..., 1:2], axis=1) * SUM_SCALE            # masked sum over bonds (channel 1 = valid)
        if self.pool in ('lse', 'lse_lin'):
            g = nn.Dense(K_LSE, dtype=self.dt, param_dtype=self.dt, name='lse_head')(z)        # (R, 144, K) logits, linear head on the per-bond MLP output
            P = lse_pool(lr_raw, g, F[..., 1], self.lse_drop_lnrho)
            if return_P: return P
            D0 = 27.0 - 0.5 * jnp.sum(F[..., 1] * jnp.asarray(JW, F.dtype)[None, :], axis=1)
            s = jnp.concatenate([s, P / 10.0, (D0 / 10.0)[:, None]], axis=1)
            if self.pool == 'lse_lin':
                c = nn.Dense(K_LIN, dtype=self.dt, param_dtype=self.dt, name='lin_head')(z)    # (R, 144, KL) signed per-bond coefficients
                bk = self.param('lin_b', nn.initializers.zeros, (K_LIN,), self.dt); dk = self.param('lin_d', nn.initializers.zeros, (K_LIN,), self.dt)
                rho = jnp.exp(jnp.minimum(lr_raw, jnp.asarray(LN_RHO_MAX, lr_raw.dtype)))
                if self.lin_rho_cap > 0: rho = jnp.minimum(rho, jnp.asarray(self.lin_rho_cap, rho.dtype))
                wv = (F[..., 1] * rho)[..., None]
                if self.lin_f64: tot = jnp.sum(c.astype(jnp.float64) * wv.astype(jnp.float64), axis=1)
                else: tot = jnp.sum(c * wv, axis=1)                                          # model dtype (float32 in production)
                arg = tot + bk[None, :].astype(tot.dtype) + dk[None, :].astype(tot.dtype) * D0[:, None].astype(tot.dtype)
                if ret == 'ARG': return arg
                zk = jnp.arcsinh(arg / LIN_S).astype(s.dtype)
                if ret == 'Z': return zk
                s = jnp.concatenate([s, zk], axis=1)
        h = nn.gelu(nn.Dense(self.width, dtype=self.dt, param_dtype=self.dt)(s))
        h = nn.gelu(nn.Dense(self.width, dtype=self.dt, param_dtype=self.dt)(h))
        ki = nn.initializers.zeros if self.zero_out else nn.initializers.lecun_normal()
        return nn.Dense(1, kernel_init=ki, bias_init=nn.initializers.zeros, dtype=self.dt, param_dtype=self.dt)(h)[:, 0]


def within_decade_perm(dec, seed):
    """smap (D,) int32: for every decade value, a uniformly random permutation of the orbits of that decade (the broken version's feature source)."""
    rng = np.random.default_rng(seed); smap = np.arange(dec.size, dtype=np.int32)
    for d in np.unique(dec):
        ids = np.nonzero(dec == d)[0]; smap[ids] = ids[rng.permutation(ids.size)]
    return smap


class RatCore:
    """frozen-table side of the add-on: feature construction + network application.  reps (D,) uint64 device, TAB0 (D,) float64 device, s2 (D,) device,
    NBT (D, 144) int32 host array, smap (D,) int32 host array or None (shuffle)."""

    def __init__(self, reps, TAB0, s2, NBT, spin_mode='sym', rho_lin=False, smap=None, zero_out=True, dtype=jnp.float32, width=64, rho_cap=RHO_CAP, rho_scale=RHO_CAP, pool='mean', lse_drop_lnrho=False, lin_rho_cap=0.0, lin_f64=False):
        self.reps, self.TAB0, self.s2, self.NBT, self.smap = reps, TAB0, s2, NBT, smap
        self.rho_lin = rho_lin; self.dtype = dtype
        assert pool in ('mean', 'lse', 'lse_lin'), pool
        self.pool = pool
        self.model = RatNet(width=width, spin_mode=spin_mode, zero_out=zero_out, dt=dtype, pool=pool, lse_drop_lnrho=lse_drop_lnrho, lin_rho_cap=lin_rho_cap, lin_f64=lin_f64)
        nf = NF_BASE + (1 if rho_lin else 0)
        self.nf = nf; self.nf_in = nf + (1 if pool in ('lse', 'lse_lin') else 0)
        self.unravel = None

        def feats(src, nb): return rat_features(src, nb, self.reps, self.TAB0, self.s2, rho_lin, dtype, rho_cap=rho_cap, rho_scale=rho_scale, lse=(pool in ('lse', 'lse_lin')))
        self.feats = jax.jit(feats)

        def r_flat(fl, src, nb):
            return self.model.apply({'params': self.unravel(fl)}, feats(src, nb))
        self.r_flat = r_flat                      # traceable (used inside the training loss jit)
        self.r_jit = jax.jit(r_flat)

    def init_params(self, seed):
        from jax.flatten_util import ravel_pytree
        p = self.model.init(jax.random.PRNGKey(seed), jnp.zeros((2, NB, self.nf_in), self.dtype))['params']
        flat, self.unravel = ravel_pytree(p)
        return flat

    def source_idx(self, idx):
        """host: orbit indices whose features the rows use (shuffle map or identity)."""
        idx = np.asarray(idx)
        return idx if self.smap is None else self.smap[idx]

    def gather(self, idx):
        """host -> device: (src (R,) int32, nb (R, 144) int32) for the rows idx."""
        src = self.source_idx(idx).astype(np.int32)
        return jnp.asarray(src), jnp.asarray(self.NBT[src])

    def r_of_idx(self, fl, idx, ch=8192):
        """r (float64, (len(idx),)) at the orbit indices idx, in chunks of ch rows (last chunk padded with the first row)."""
        idx = np.asarray(idx); out = []
        for i in range(0, idx.size, ch):
            q = idx[i:i + ch]; m = q.size
            if m < ch: q = np.concatenate([q, np.repeat(q[:1], ch - m)])
            s_, n_ = self.gather(q)
            out.append(self.r_jit(fl, s_, n_)[:m].astype(jnp.float64))
        return jnp.concatenate(out)

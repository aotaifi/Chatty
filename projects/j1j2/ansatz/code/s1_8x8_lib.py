"""s1_8x8_lib.py: 8x8 'S1' stored copy of the E1 log step (STORAGE_PROBLEM.md '8x8 ROUND 1, DESIGN' + 'STAGE 1 GO'; ratnet class lin_s1 = 'lse_lin' of ratnet_lib 4bd298f, FIX D).

  E1 log step:  c1(x) = ln|u(x)|,  u = 1 + alpha (E_L[g](x) - E),  g = sgn(M1) |B_0|,
      E_L[g](x) = diag(x) + sum_b H_b s(x) s(y_b) |B_0(y_b)/B_0(x)|   (b over the anti-aligned bonds, H_b = J_b/2, diag = 1/4 sum_b J_b sigma_i sigma_j)
      s(x) = sgn Re[w B_s(x)] (gfmc_b2.py l.5-9; pool_x2_fj.M1Sign; B_s = B_0 = rb8_prod), alpha, E, w = M1's consts.json.
  Stored copy: ln S1 = ln|B_0| + r(x),  r = RatNet(spins, per-bond inputs ln|rho_b|, s(x)s(y_b), bond type) from ONE pp2_lemma.one_swap_ratios call at x.
  The network class is ratnet_lib's 'lse_lin' (lse pooling + 4 uncapped signed-linear channels z_k = asinh((b_k + d_k D0 + sum_b valid c_k(psi_b) rho_b)/10)) with the lattice constants
  of the 8x8 (NB = 256 bonds, 128 J1 then 128 J2 = pp2_lemma.Lat order; D0 = 48 - 0.5 sum_valid J_b).  Everything else is the 6x6 spec (psi 8->64->64 GELU per bond, sym spin average,
  SUM_SCALE 1/16, K_LSE 8, K_LIN 4, LIN_S 10, outer 64-64-1, output layer 0 at init, rho_lin input column with cap 20).
  Hand-set weights (c_0 = H_b s s, d_0 = 1, b_0 = -E + 1/alpha) give alpha LIN_S sinh(z_0) = 1 + alpha (E_L - E) exactly (the known case, s1_known_case.py).

EVALUATOR for the FN code (grading worker): class S1Copy (bottom of this file).
  S1Copy(theta_path)              theta_path = out/theta_last.npy of the fit (flat float32 parameter vector, 14741 numbers)
  .r_from_lemma(X, lB, ratios)    X (M, 64) +-1 spins (any real dtype; site = x + 8 y; the walker's), lB (M,) complex ln B_0(X), ratios (M, 256) complex B_0(y_b)/B_0(x) (0 where aligned),
                                  both exactly as pp2_lemma.one_swap_ratios(p, X, 'f64', return_logB=True) returns them  ->  r (M,) float64.   No extra lemma call.
  .r(X)                           does the lemma call itself (B_0 = rb8_prod) ->  r (M,) float64
  ln S1(x) = Re lB(x) + r(x);  ln(S1(y)/S1(x)) = Re ln(B_0(y)/B_0(x)) + r(y) - r(x).   S1 has the sign of g (sgn(M1)): the FN guide is G = sgn(M1) |B_0| exp(r).
  r is evaluated at x AND at every endpoint y_b the walker needs (one lemma call per point, the same 1 + z calls the E1 guide makes; the net adds ~1 ms per 1000 points on a GPU).
"""
import os, sys, json, hashlib, math, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import flax.linen as nn
import pp2_lemma as PL

L = 8; N = 64
PROD8 = os.environ.get('S1_PROD8', '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz')
PROD8_SHA = '0520c5be4a7770d84e1968f3669fbbf8063415388c1b50a47ac043317754cbe9'
CONSTS = os.environ.get('S1_CONSTS', '/scratch/a/A.Otaifi/gfmc_m13b/prod/rb8/V/consts.json')
POOL = os.environ.get('S1_POOL', '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_8x8_r1/pool_x2/comb/pool_s2b/pool.npz')
POOL_SHA = '426487e9909eabf1b1829f056c038659f327213ffb9b6a0066baadbe486903f1'
LN10 = math.log(10.0)

LAT = PL.lattice(L, 'none')
BI = np.asarray(LAT.BI); BJ = np.asarray(LAT.BJ); JB = np.asarray(LAT.JB, float); HW = JB / 2.0; NB = LAT.NB; NJ1 = NB // 2
JW = JB
assert NB == 256 and np.all(JB[:NJ1] == 1.0) and np.all(JB[NJ1:] == 0.5)
D0_CONST = 0.25 * JB.sum()          # 48 : diag(x) = D0_CONST - 0.5 sum_{anti-aligned b} J_b
LRS = 10.0; SUM_SCALE = 1.0 / 16.0; K_LSE = 8; K_LIN = 4; LIN_S = 10.0; LN_RHO_MAX = 80.0; NEG = -1e30; P_EMPTY = -30.0; RHO_CAP_IN = 20.0
NF_BASE = 7


def sha256(path, blk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(blk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def load_consts(path=CONSTS):
    c = json.load(open(path)); return float(c['alpha']), float(c['E']), complex(*c['w'])


def unpack_words(w):
    w = np.asarray(w, np.uint64); return (((w[:, None] >> np.arange(N, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.int8) * 2 - 1)


def load_B0(check_sha=True):
    if check_sha: assert sha256(PROD8) == PROD8_SHA, 'rb8_prod params sha256 mismatch'
    return PL.PP2.from_rbmpp_npz(PROD8)


# ---------------------------------------------------------------------------------------------- inputs from the lemma (host, float64)
class M1SignLocal:
    """s(x) = sgn Re[w e^{i Im lnB(x)}], s(y_b) = sgn Re[w e^{i (Im lnB(x) + arg r_b)}] (v >= 0 -> +1); a margin below GUARD is recomputed from the direct logB of the endpoint (as pool_x2_fj.M1Sign)."""
    GUARD = 1e-8

    def __init__(self, params, w):
        self.p, self.w = params, complex(w); self.n_checked = 0; self.n_fallback = 0

    def sx(self, lB): return np.where(np.real(self.w * np.exp(1j * np.imag(lB))) >= 0, 1, -1).astype(np.int8)

    def sy(self, lB, r, X, valid):
        ph = np.imag(lB)[:, None] + np.angle(r); m = np.real(self.w * np.exp(1j * ph)); small = valid & (np.abs(m) < self.GUARD); self.n_checked += int(valid.sum())
        if small.any():
            mi, bi = np.nonzero(small); Y = X[mi].copy(); ar = np.arange(len(mi)); i_, j_ = BI[bi], BJ[bi]
            Y[ar, i_], Y[ar, j_] = X[mi, j_], X[mi, i_]
            lBy = np.asarray(PL.logB(self.p, Y.astype(np.float64))); m[mi, bi] = np.real(self.w * np.exp(1j * np.imag(lBy))); self.n_fallback += len(mi)
        return np.where(m >= 0, 1, -1).astype(np.int8)


def inputs_from_lemma(X, lB, r, m1):
    """per-row stored inputs from one lemma evaluation: lr (M, 256) float64 = ln|B(y_b)/B(x)| (0 on aligned bonds, clipped to +-LN_RHO_MAX), sg (M, 256) int8 = s(x) s(y_b) (0 on aligned bonds),
    n_clip (rows clipped).  X (M, 64) +-1 float64/int8."""
    X = np.asarray(X); valid = X[:, BI] != X[:, BJ]; lB = np.asarray(lB); r = np.asarray(r)
    with np.errstate(divide='ignore'): lr_raw = np.where(valid, np.log(np.abs(r)), 0.0)
    nclip = int((valid & (np.abs(lr_raw) > LN_RHO_MAX)).sum()); lr = np.clip(lr_raw, -LN_RHO_MAX, LN_RHO_MAX)
    sx = m1.sx(lB); sy = m1.sy(lB, r, X.astype(np.float64), valid)
    sg = np.where(valid, sx[:, None].astype(np.int8) * sy, 0).astype(np.int8)
    return lr, sg, nclip


def D0_of(X):
    X = np.asarray(X); valid = X[:, BI] != X[:, BJ]; return D0_CONST - 0.5 * (valid * JB[None, :]).sum(1)


def c1_from_inputs(lr, sg, D0, alpha, E):
    """E1 log step from the stored inputs alone (float64): c1 = ln|1 + alpha (E_L - E)|, E_L = D0 + sum_b H_b sg_b exp(lr_b)  (sg = 0 on aligned bonds); returns c1, E_L, u."""
    EL = D0 + (HW[None, :] * sg.astype(np.float64) * np.exp(lr)).sum(1); u = 1.0 + alpha * (EL - E)
    with np.errstate(divide='ignore'): c1 = np.log(np.abs(u))
    return c1, EL, u


# ---------------------------------------------------------------------------------------------- features + network (ratnet_lib 'lse_lin', 8x8 constants)
def bits_pm(words):
    """(M,) uint64 words (bit s set iff sigma_s = +1) -> (M, 64) float64 +-1."""
    return (((words[:, None] >> jnp.arange(N, dtype=jnp.uint64)[None, :]) & jnp.uint64(1)).astype(jnp.float64) * 2 - 1)


def features(lr, sg, X, dtype=jnp.float32, rho_cap=RHO_CAP_IN):
    """F (M, 256, 9) = [lr_c/10, valid, sgn, isJ1, isJ2, s_i, s_j, H_b sgn min(rho, cap) (rho_lin col), lr_raw (last; lse/lin pooling)]; valid = anti-aligned (from X).
    lr (M, 256) ln|rho| (0 on aligned bonds), sg (M, 256) +-1/0, X (M, 64) +-1.  Arithmetic of ln rho / sgn in float64 before the cast (as ratnet_lib.rat_features)."""
    X = X.astype(jnp.float64); valid = X[:, BI] != X[:, BJ]; v = valid.astype(jnp.float64); lr = lr.astype(jnp.float64) * v; sgf = sg.astype(jnp.float64) * v
    lrc = jnp.clip(lr, -30.0, 30.0)
    isj1 = jnp.broadcast_to((jnp.arange(NB) < NJ1).astype(jnp.float64), v.shape) * v; isj2 = v - isj1
    si = X[:, BI] * v; sj = X[:, BJ] * v
    hcol = jnp.asarray(HW)[None, :] * sgf * jnp.minimum(jnp.exp(lrc), rho_cap) * v
    cols = [lrc / LRS, v, sgf, isj1, isj2, si, sj, hcol, lr]
    return jnp.stack(cols, -1).astype(dtype)


def lse_pool(lr, g, valid):
    vb = (valid > 0)[..., None]; z = jnp.where(vb, lr[..., None] + g, jnp.asarray(NEG, g.dtype)); m = jax.lax.stop_gradient(jnp.max(z, axis=1, keepdims=True))
    P = m[:, 0, :] + jnp.log(jnp.sum(jnp.exp(z - m), axis=1))
    return jnp.where(jnp.any(vb, axis=1), P, jnp.asarray(P_EMPTY, P.dtype))


class Psi(nn.Module):
    width: int = 64
    dt: object = jnp.float32

    @nn.compact
    def __call__(self, f):
        h = nn.gelu(nn.Dense(self.width, dtype=self.dt, param_dtype=self.dt)(f))
        return nn.gelu(nn.Dense(self.width, dtype=self.dt, param_dtype=self.dt)(h))


class RatNet8(nn.Module):
    width: int = 64
    zero_out: bool = True
    dt: object = jnp.float32
    lin_rho_cap: float = 0.0      # TEST ONLY (broken version): rho capped at this value inside the linear sum
    lin_f64: bool = False

    @nn.compact
    def __call__(self, F, ret=None):
        lr_raw = F[..., -1]; F = F[..., :-1]
        psi = Psi(self.width, self.dt); z = psi(F)
        perm = list(range(F.shape[-1])); perm[5], perm[6] = 6, 5
        z = 0.5 * (z + psi(F[..., perm]))
        s = jnp.sum(z * F[..., 1:2], axis=1) * SUM_SCALE
        g = nn.Dense(K_LSE, dtype=self.dt, param_dtype=self.dt, name='lse_head')(z)
        P = lse_pool(lr_raw, g, F[..., 1])
        D0 = D0_CONST - 0.5 * jnp.sum(F[..., 1] * jnp.asarray(JW, F.dtype)[None, :], axis=1)
        s = jnp.concatenate([s, P / 10.0, (D0 / 10.0)[:, None]], axis=1)
        c = nn.Dense(K_LIN, dtype=self.dt, param_dtype=self.dt, name='lin_head')(z)
        bk = self.param('lin_b', nn.initializers.zeros, (K_LIN,), self.dt); dk = self.param('lin_d', nn.initializers.zeros, (K_LIN,), self.dt)
        rho = jnp.exp(jnp.minimum(lr_raw, jnp.asarray(LN_RHO_MAX, lr_raw.dtype)))
        if self.lin_rho_cap > 0: rho = jnp.minimum(rho, jnp.asarray(self.lin_rho_cap, rho.dtype))
        wv = (F[..., 1] * rho)[..., None]
        if self.lin_f64: tot = jnp.sum(c.astype(jnp.float64) * wv.astype(jnp.float64), axis=1)
        else: tot = jnp.sum(c * wv, axis=1)
        arg = tot + bk[None, :].astype(tot.dtype) + dk[None, :].astype(tot.dtype) * D0[:, None].astype(tot.dtype)
        if ret == 'ARG': return arg
        zk = jnp.arcsinh(arg / LIN_S).astype(s.dtype)
        if ret == 'Z': return zk
        s = jnp.concatenate([s, zk], axis=1)
        h = nn.gelu(nn.Dense(self.width, dtype=self.dt, param_dtype=self.dt)(s))
        h = nn.gelu(nn.Dense(self.width, dtype=self.dt, param_dtype=self.dt)(h))
        ki = nn.initializers.zeros if self.zero_out else nn.initializers.lecun_normal()
        return nn.Dense(1, kernel_init=ki, bias_init=nn.initializers.zeros, dtype=self.dt, param_dtype=self.dt)(h)[:, 0]


NF_IN = NF_BASE + 2          # 7 base + rho_lin col + lr_raw


def init_flat(model, seed):
    from jax.flatten_util import ravel_pytree
    p = model.init(jax.random.PRNGKey(seed), jnp.zeros((2, NB, NF_IN), model.dt))['params']; flat, unravel = ravel_pytree(p); return flat, unravel


def hand_lin_params(model, theta_flat, E, alpha, C=20.0, KK=20.0):
    """hand-set weights (float64), as ratnet_tests.hand_lin_params: c_0 = H_b sgn_b through four relu-like GELU units on (sgn, isJ1, isJ2), d_0 = 1, b_0 = -E + 1/alpha."""
    flat, unravel = init_flat(model, 1); tree = unravel(flat); W = 64
    k1 = np.zeros((NF_BASE + 1, W)); b1 = np.zeros(W)
    for j, (cj, sg) in enumerate(((3, +1), (3, -1), (4, +1), (4, -1))): k1[cj, j] = KK; k1[2, j] = sg * KK; b1[j] = -KK
    k1 = np.concatenate([k1, np.zeros((0, W))], 0)
    k2 = np.zeros((W, W)); b2 = np.zeros(W)
    k2[0, 0] = 0.5 / KK; k2[1, 0] = -0.5 / KK; k2[2, 0] = 0.25 / KK; k2[3, 0] = -0.25 / KK; b2[0] = C
    f = lambda a: jnp.asarray(a, jnp.float64)
    hp = {k: v for k, v in tree.items()}
    hp['Psi_0'] = {'Dense_0': {'kernel': f(k1), 'bias': f(b1)}, 'Dense_1': {'kernel': f(k2), 'bias': f(b2)}}
    kl = np.zeros((W, K_LIN)); kl[0, 0] = 1.0; bl = np.zeros(K_LIN); bl[0] = -C
    hp['lin_head'] = {'kernel': f(kl), 'bias': f(bl)}
    hp['lin_d'] = f([1.0, 0, 0, 0]); hp['lin_b'] = f([-E + 1.0 / alpha, 0, 0, 0])
    return hp


# ---------------------------------------------------------------------------------------------- training weights (FN mixed distribution) and decades
def decades_of(lnB, chain, med=None):
    """pool decade labels: floor((2 lnB - med)/ln10), med = pool_summary med2lnB (median of 2 lnB over the beta = 1 chain)."""
    return np.floor((2.0 * lnB - med) / LN10).astype(np.int64)


def within_decade_perm(dec, seed):
    rng = np.random.default_rng(seed); smap = np.arange(dec.size, dtype=np.int64)
    for d in np.unique(dec):
        ids = np.nonzero(dec == d)[0]; smap[ids] = ids[rng.permutation(ids.size)]
    return smap


def fn_weights(lnB, chain, betas, dec, c1, train_mask, decs_rel):
    """Row weights W_i (summing to 1 over the rows of `train_mask`) that make sum_i W_i f(x_i) estimate the mean of f over the FN mixed distribution pi(x) ~ |B_0(x)|^2 |u(x)| (= |g S1|, the walker
    density of the stored-copy guide: g S1 = sgn(M1) |B_0|^2 |u|), on the decades `decs_rel` of the pool.
    Construction (the pool is a tempered mixture beta = 1, 1/2, 1/4 of |B_0|^{2 beta}; decade d = band of |B_0|^2 of width 10):
      (1) decade mass under |B_0|^2:  m_d = (# beta = 1 rows in decade d) / (# beta = 1 rows in the listed decades)     [beta = 1 rows are |B_0|^2-distributed; all rows of the decade, train and held-out]
      (2) mean step weight in the decade:  ubar_d = mean |u| over the beta = 1 rows of the decade;  FN decade mass  M_d = m_d ubar_d
      (3) within the decade, the pool's own band-uniform self-normalised mixture weights  v_i (pool_fit.pool_weights: per rung exp(-2 beta lnB) normalised, rungs mixed by their ESS; v_i ~ 1/p_mix(x_i) up
          to a decade constant, i.e. a counting measure), times the target density |B_0|^2 |u|:  raw_i = v_i exp(2 (lnB_i - lnB_ref_d)) |u_i|, normalised to 1 over the decade;
      W_i = M_d raw_i / sum_d M_d   on the rows of train_mask (computed separately for train and held-out rows, each normalised to 1, each from its own rows).
    Returns W (len(lnB),) (0 outside train_mask), info dict (per decade m_d, ubar_d, Kish ESS of raw)."""
    q1 = int(np.argmin(np.abs(np.asarray(betas) - 1.0))); u = np.exp(c1); W = np.zeros(lnB.size); info = {}; Md = {}; raws = {}
    for d in decs_rel:
        md = (dec == d); b1 = md & (chain == q1)
        if b1.sum() == 0: continue
        m_d = b1.sum(); ubar = u[b1].mean(); Md[d] = (m_d, ubar)
        tm = md & train_mask
        if tm.sum() == 0: continue
        parts = []; e_ = []
        for q, b in enumerate(betas):
            m = tm & (chain == q)
            if not m.any(): e_.append(0.0); parts.append(None); continue
            lw = -2.0 * b * lnB[m]; w = np.exp(lw - lw.max()); w /= w.sum(); parts.append((m, w)); e_.append(1.0 / np.sum(w * w))
        E = np.asarray(e_); v = np.zeros(lnB.size)
        for q, p in enumerate(parts):
            if p is not None: v[p[0]] += (E[q] / E.sum()) * p[1]
        ref = lnB[tm].max(); raw = np.zeros(lnB.size); raw[tm] = v[tm] * np.exp(2.0 * (lnB[tm] - ref)) * u[tm]; raw /= raw.sum(); raws[d] = raw
        info[str(d)] = dict(n_beta1=int(m_d), ubar=float(ubar), n_rows=int(tm.sum()), kish_ess=float(1.0 / np.sum(raw[tm] ** 2)))
    tot = sum(m * ub for (m, ub) in Md.values())
    for d, raw in raws.items(): W += (Md[d][0] * Md[d][1] / tot) * raw
    W = W / W.sum(); return W, info


# ---------------------------------------------------------------------------------------------- the evaluator
class S1Copy:
    """The stored copy's r(x).  See the module docstring for the contract.  chunk: rows per jitted call (padded)."""
    def __init__(self, theta_path, chunk=2048, params=None, consts=CONSTS):
        self.model = RatNet8(dt=jnp.float32); flat, self.unravel = init_flat(self.model, 0)
        th = np.load(theta_path).astype(np.float32).reshape(-1); assert th.size == flat.size, (th.size, flat.size)
        self.theta = jnp.asarray(th); self.chunk = int(chunk)
        self.alpha, self.E, self.w = load_consts(consts)
        self._p = params; self.m1 = None
        self._f = jax.jit(lambda th_, lr, sg, X: self.model.apply({'params': self.unravel(th_)}, features(lr, sg, X, jnp.float32)))

    @property
    def p(self):
        if self._p is None: self._p = load_B0()
        return self._p

    def r_from_inputs(self, X, lr, sg):
        X = np.asarray(X); M = len(X); out = np.empty(M, np.float64)
        for i in range(0, M, self.chunk):
            j = min(M, i + self.chunk); n = j - i; pad = self.chunk - n
            Xc, lc, sc = X[i:j], lr[i:j], sg[i:j]
            if pad: Xc = np.concatenate([Xc, np.repeat(Xc[:1], pad, 0)]); lc = np.concatenate([lc, np.repeat(lc[:1], pad, 0)]); sc = np.concatenate([sc, np.repeat(sc[:1], pad, 0)])
            out[i:j] = np.asarray(self._f(self.theta, jnp.asarray(lc, jnp.float64), jnp.asarray(sc, jnp.int8), jnp.asarray(Xc, jnp.float64)), np.float64)[:n]
        return out

    def r_from_lemma(self, X, lB, ratios):
        if self.m1 is None: self.m1 = M1SignLocal(self.p, self.w)
        X = np.asarray(X, np.float64); lr, sg, _ = inputs_from_lemma(X, np.asarray(lB), np.asarray(ratios), self.m1)
        return self.r_from_inputs(X, lr, sg)

    def r(self, X, wchunk=256):
        X = np.asarray(X, np.float64); lB, ra = PL.one_swap_ratios(self.p, X, 'f64', walker_chunk=wchunk, return_logB=True)
        return self.r_from_lemma(X, np.asarray(lB), np.asarray(ra))

"""k5lib.py: K5 = the kept factor with TWO strengths, chi(f, b1, b2) = [1 + b1 (H_1 - E_1) + b2 (H_2 - E_2)] D_f, D_f the 1024-image symmetric projected pair product (8x8 PBC, J2 = 0.5).
H_1 / H_2 = the J1 (nearest-neighbour, 128 bonds) / J2 (diagonal, 128 bonds) parts of H.  Built on the k4lib table algebra (per-image tables F^-1, T, S, W, Z; exchange ratio C = -(Z G + T S)[d, u];
two disjoint exchanges = 4x4 determinant), extended in three ways:
  (1) the table core returns the two-exchange sums SPLIT by bond class (hs1, hs2), so that chi at x and at every neighbour y_a, for ANY (b1, b2), is a linear combination (no recompile, no new table pass);
  (2) K5Guide: FN-GFMC guide provider (gfmc_fn_lib interface) with chi(y_a)/chi(x) for b1 != b2 (b1 = b2 = alpha, E_1 + E_2 = E_4 is K4 exactly);
  (3) chi_row / chi_rows / chi_rows_grad: chi(x) and its gradient w.r.t. (f, b1, b2) for pool configurations (JAX reverse mode through the same tables; x only, one exchange: cheap) for the LM refit.
Real f64 throughout.  Conventions as k4lib: H psi(z) = diag(z) psi(z) + sum_{b antiparallel} (J_b/2) psi(z^b), diag = (1/4) sum_b J_b s_i s_j."""
import os, sys, time, functools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'k4'))
import k4lib as K4
from k4lib import jax, jnp, PL, _tables, _det4, GuideBase


def _make_core5(lat, n, dmax, gc, mode):
    """jitted core(f, X (B,N)) -> (m, px, py (B,dA), hs1, hs2 (B,dA), A, Am).  mode 't': two-exchange sums split by class (hs1: J1 bonds as the second exchange, hs2: J2 bonds); mode 'p0': hs1 = hs2 = py.
    Same scaling as k4lib: everything times exp(-m), m = the largest image log|det|."""
    nI = lat.nI; assert nI % gc == 0
    IMG = jnp.asarray(lat.IMG, jnp.int32).reshape(nI // gc, gc, -1); INV = jnp.asarray(lat.INV, jnp.int32).reshape(nI // gc, gc, -1)
    FLv = jnp.asarray(lat.FL, jnp.float64).reshape(nI // gc, gc)
    JB = jnp.asarray(lat.JB, jnp.float64); NNm = jnp.asarray(lat.JB == 1.0, jnp.float64)

    def core(f, X):
        B = X.shape[0]
        if mode == 't':
            A, Am, Bb, bm, ru, rd, kk, upa, dna = PL._two_moves(lat, X, dmax)
            ur = jnp.stack([ru[..., 0], rd[..., 0], ru[..., 1], rd[..., 1]], -1)
            Bc = jnp.maximum(Bb, 0); wt = jnp.where(bm, 0.5 * JB[Bc], 0.0); wt1 = wt * NNm[Bc]; wt2 = wt * (1.0 - NNm[Bc])
        else:
            BI = jnp.asarray(lat.BI); BJ = jnp.asarray(lat.BJ)
            valid = X[:, BI] != X[:, BJ]
            A = jnp.argsort(~valid, axis=1, stable=True)[:, :dmax].astype(jnp.int32); Am = jnp.take_along_axis(valid, A, 1)
            s = BI[A]; t = BJ[A]; xs = jnp.take_along_axis(X, s, 1)
            upa = jnp.where(xs > 0, s, t); dna = jnp.where(xs > 0, t, s)
            ur = wt1 = wt2 = kk = None

        def per_wg(sig, im, fl, iv, ur1, kk1, w1, w2, upa1, dna1):
            z = fl * sig[im]
            sgn, ld, pos, G, T, S, Z, C = _tables(f, z, n, None)
            def slots(Us, Ds):
                iu = jnp.where(fl > 0, iv[Us], iv[Ds]); idn = jnp.where(fl > 0, iv[Ds], iv[Us])
                return pos[idn], pos[iu]
            da, ua = slots(upa1, dna1)
            r1 = C[da, ua]
            if mode != 't': return sgn, ld, r1, r1, r1
            d1, u1 = slots(ur1[..., 0], ur1[..., 1]); d2, u2 = slots(ur1[..., 2], ur1[..., 3])
            c1 = C.reshape(-1)[d1 * n + u1]
            d4 = _det4(Z, T, S, G, d1, d2, u1, u2, n)
            val = jnp.where(kk1 == 2, d4, jnp.where(kk1 == 1, c1, 1.0))
            return sgn, ld, r1, jnp.sum(w1 * val, 1), jnp.sum(w2 * val, 1)

        def per_w(sig, ur1, kk1, w1, w2, upa1, dna1, im, fl, iv):
            return jax.vmap(lambda a, b, c: per_wg(sig, a, b, c, ur1, kk1, w1, w2, upa1, dna1))(im, fl, iv)

        dA = A.shape[1]
        zero = jnp.zeros
        def body(carry, xs):
            m, px, py, h1, h2 = carry
            im, fl, iv = xs
            if mode == 't':
                sg, ld, r1, a1, a2 = jax.vmap(lambda s_, u_, k_, w1_, w2_, a_, d_: per_w(s_, u_, k_, w1_, w2_, a_, d_, im, fl, iv))(X, ur, kk, wt1, wt2, upa, dna)
            else:
                sg, ld, r1, a1, a2 = jax.vmap(lambda s_, a_, d_: per_w(s_, None, None, None, None, a_, d_, im, fl, iv))(X, upa, dna)
            mc = jnp.max(ld, 1); mn = jnp.maximum(m, mc)
            w = sg * jnp.exp(ld - mn[:, None]); sc = jnp.exp(m - mn)
            px = px * sc + jnp.sum(w, 1)
            py = py * sc[:, None] + jnp.einsum('bg,bga->ba', w, r1)
            h1 = h1 * sc[:, None] + jnp.einsum('bg,bga->ba', w, a1)
            h2 = h2 * sc[:, None] + jnp.einsum('bg,bga->ba', w, a2)
            return (mn, px, py, h1, h2), None
        init = (jnp.full((B,), -jnp.inf), zero((B,), jnp.float64), zero((B, dA), jnp.float64), zero((B, dA), jnp.float64), zero((B, dA), jnp.float64))
        (m, px, py, h1, h2), _ = jax.lax.scan(body, init, (IMG, FLv, INV))
        return m, px, py, h1, h2, A, Am
    return jax.jit(core)


class K5Guide(GuideBase):
    """FN guide chi = psi + b1 (H1 - E1) psi + b2 (H2 - E2) psi on the 1024-image pair product f.  rows(X) -> rate, dFN (gfmc_fn_lib).  b1 = b2 = alpha with E1 + E2 = E is K4."""
    def __init__(self, f, L, proj='full', b1=0.0, b2=0.0, E1=0.0, E2=0.0, mode='t', wchunk=64, gc=8, dmax_min=16):
        self.lat = PL.lattice(L, proj); lat = self.lat; self.N = lat.N; self.n = lat.n; self.NB = lat.NB
        self.BI = np.asarray(lat.BI); self.BJ = np.asarray(lat.BJ); self.JB = np.asarray(lat.JB, np.float64); self.nn = (self.JB == 1.0)
        f = np.array(f, np.float64); f = 0.5 * (f + f.T); np.fill_diagonal(f, 0.0)
        self.f = jnp.asarray(f); self.b1, self.b2, self.E1, self.E2 = float(b1), float(b2), float(E1), float(E2); self.mode = mode
        self.wchunk = int(wchunk); self.gc = int(gc); self.dmax_min = int(dmax_min); self._cores = {}
        self.n_rows = 0; self.n_calls = 0; self.n_pairs = 0; self.sec_core = 0.0; self.max_dmax = 0; self.n_core_calls = 0

    def _core(self, dmax):
        if dmax not in self._cores: self._cores[dmax] = _make_core5(self.lat, self.n, dmax, self.gc, self.mode)
        return self._cores[dmax]

    def raw(self, X):
        """per walker (any B): m, px, py (dense NB, 0 for parallel), hs1, hs2 (dense NB), scaled by exp(-m).  Chunked and padded to wchunk."""
        X = np.asarray(X); B = X.shape[0]
        nant = np.sum(X[:, self.BI] != X[:, self.BJ], 1); dmax = int(min(self.NB, self.dmax_min * int(np.ceil(max(int(nant.max()), 1) / self.dmax_min)))); self.max_dmax = max(self.max_dmax, dmax)
        core = self._core(dmax); out = dict(m=np.empty(B), px=np.empty(B), py=np.zeros((B, self.NB)), hs1=np.zeros((B, self.NB)), hs2=np.zeros((B, self.NB)))
        for i in range(0, B, self.wchunk):
            blk = X[i:i + self.wchunk]; mm = len(blk)
            if mm < self.wchunk: blk = np.concatenate([blk, np.repeat(blk[:1], self.wchunk - mm, 0)])
            t0 = time.perf_counter()
            res = core(self.f, jnp.asarray(blk, jnp.float64)); jax.block_until_ready(res[4]); self.sec_core += time.perf_counter() - t0; self.n_core_calls += 1
            m, px, py, h1, h2, A, Am = [np.asarray(a)[:mm] for a in res]
            out['m'][i:i + mm] = m; out['px'][i:i + mm] = px
            wi, ai = np.nonzero(Am); out['py'][i + wi, A[wi, ai]] = py[wi, ai]; out['hs1'][i + wi, A[wi, ai]] = h1[wi, ai]; out['hs2'][i + wi, A[wi, ai]] = h2[wi, ai]
        return out

    def diag2(self, X):
        s = np.asarray(X, np.float64); t = 0.25 * self.JB[None] * s[:, self.BI] * s[:, self.BJ]
        return np.sum(t[:, self.nn], 1), np.sum(t[:, ~self.nn], 1)

    def parts(self, X, r=None):
        """dict at x and (dense over bonds, 0 for parallel) at every neighbour y_a, same scale exp(-m) per walker: psi, H1psi, H2psi (x); psi_y, H1_y, H2_y; anti; and the diagonal/off-diagonal split of H psi(x)."""
        X = np.asarray(X); r = self.raw(X) if r is None else r; s = X.astype(np.float64); B = len(X); K = 0.5 * self.JB
        d1x, d2x = self.diag2(X); px = r['px']
        o1 = np.sum((K * self.nn)[None] * r['py'], 1); o2 = np.sum((K * ~self.nn)[None] * r['py'], 1)
        anti = X[:, self.BI] != X[:, self.BJ]; wi, bi = np.nonzero(anti)
        Y = s[wi].copy(); q = np.arange(len(wi)); Y[q, self.BI[bi]] = s[wi, self.BJ[bi]]; Y[q, self.BJ[bi]] = s[wi, self.BI[bi]]
        t = 0.25 * self.JB[None] * Y[:, self.BI] * Y[:, self.BJ]; d1y = np.zeros((B, self.NB)); d2y = np.zeros((B, self.NB))
        d1y[wi, bi] = np.sum(t[:, self.nn], 1); d2y[wi, bi] = np.sum(t[:, ~self.nn], 1)
        return dict(m=r['m'], psi=px, H1=d1x * px + o1, H2=d2x * px + o2, d1x=d1x, d2x=d2x, off1=o1, off2=o2, psi_y=r['py'], H1_y=d1y * r['py'] + r['hs1'], H2_y=d2y * r['py'] + r['hs2'], anti=anti)

    def chi(self, P, b1=None, b2=None):
        """chi at x and at neighbours from parts()."""
        b1 = self.b1 if b1 is None else b1; b2 = self.b2 if b2 is None else b2; c0 = 1.0 - b1 * self.E1 - b2 * self.E2
        return c0 * P['psi'] + b1 * P['H1'] + b2 * P['H2'], c0 * P['psi_y'] + b1 * P['H1_y'] + b2 * P['H2_y']

    def rows(self, X):
        self.n_calls += 1; B = X.shape[0]; self.n_rows += B
        anti = X[:, self.BI] != X[:, self.BJ]; wi, bi = np.nonzero(anti); self.n_pairs += len(wi)
        P = self.parts(X); cx, cy = self.chi(P); self.last_lb = 2.0 * (P['m'] + np.log(np.abs(P['psi'])))     # as K4Guide: log |psi|^2 of the underlying pair product
        rr = cy[wi, bi] / cx[wi]
        if not (np.all(np.isfinite(rr)) and np.all(rr != 0)): raise FloatingPointError('K5Guide: non-finite or zero ratio')
        return self.finish(X, anti, wi, bi, rr)

    def stats(self):
        return dict(n_rows=self.n_rows, n_calls=self.n_calls, n_pairs=self.n_pairs, mode=self.mode, sec_core=self.sec_core, max_dmax=self.max_dmax, wchunk=self.wchunk, gc=self.gc,
                    n_eval=self.n_rows, n_x=self.n_rows, n_rechk=0, n_flip_caught=0)


# ------------------------------------------------------------------------------------------------- target T = K4 + a (H - E_T) K4 from t-mode parts
def k4_T(P, K, alpha, E4, a, ET, flip=False):
    """K4 and T = (1 + a (H - ET)) K4 at x from K5Guide.parts() (t mode): K4(z) = psi(z)(1 - alpha E4) + alpha H psi(z) at x and every neighbour; HK4(x) = diag K4(x) + sum_a K_a K4(y_a).
    flip=True: the exchange (off-diagonal) part of H changes sign in the T step only (broken target).  Returns dict k4, T, diagK4, offK4 (all in the walker's exp(-m) scale)."""
    Hx = P['H1'] + P['H2']; Hy = P['H1_y'] + P['H2_y']; k4x = P['psi'] * (1.0 - alpha * E4) + alpha * Hx; k4y = P['psi_y'] * (1.0 - alpha * E4) + alpha * Hy
    dx = P['d1x'] + P['d2x']; off = np.sum(0.5 * K.JB[None] * k4y, 1); dg = dx * k4x
    HK = dg - off if flip else dg + off
    return dict(k4=k4x, T=(1.0 - a * ET) * k4x + a * HK, diag=dg, off=off, psi=P['psi'], Hpsi=Hx)


# ------------------------------------------------------------------------------------------------- chi and gradient at pool configurations (x only: one exchange)
_CH = {}


def make_chi(lat, n, gc=8):
    """chi_row(f, x, mref, b1, b2, E1, E2) -> chi(x) exp(-mref), x (N,) +-1 float, mref a fixed per-row scale;  grad via jax.grad wrt (f, b1, b2)."""
    nI = lat.nI
    IMG = jnp.asarray(lat.IMG, jnp.int32).reshape(nI // gc, gc, -1); INV = jnp.asarray(lat.INV, jnp.int32).reshape(nI // gc, gc, -1); FLv = jnp.asarray(lat.FL, jnp.float64).reshape(nI // gc, gc)
    BI = jnp.asarray(lat.BI); BJ = jnp.asarray(lat.BJ); JB = jnp.asarray(lat.JB, jnp.float64); NNm = jnp.asarray(lat.JB == 1.0)

    def chi_row(f, x, mref, b1, b2, E1, E2):
        anti = x[BI] != x[BJ]; xs = x[BI]; upa = jnp.where(xs > 0, BI, BJ); dna = jnp.where(xs > 0, BJ, BI)
        t = 0.25 * JB * x[BI] * x[BJ]; d1 = jnp.sum(jnp.where(NNm, t, 0.0)); d2 = jnp.sum(jnp.where(NNm, 0.0, t))
        c0 = 1.0 - b1 * E1 - b2 * E2 + b1 * d1 + b2 * d2
        wb = jnp.where(anti, jnp.where(NNm, b1, b2) * 0.5 * JB, 0.0)

        def per_g(im, fl, iv):
            z = fl * x[im]
            sgn, ld, pos, G, T, S, Z, C = _tables(f, z, n, None)
            iu = jnp.where(fl > 0, iv[upa], iv[dna]); idn = jnp.where(fl > 0, iv[dna], iv[upa])
            r1 = C[pos[idn], pos[iu]]
            return sgn * jnp.exp(ld - mref) * (c0 + jnp.sum(wb * r1))

        def grp(carry, xs):
            im, fl, iv = xs
            return carry + jnp.sum(jax.vmap(per_g)(im, fl, iv)), None
        tot, _ = jax.lax.scan(jax.checkpoint(grp), jnp.zeros((), jnp.float64), (IMG, FLv, INV))
        return tot
    return chi_row


def _get_chi(lat):
    k = id(lat)
    if k not in _CH:
        c = make_chi(lat, lat.n)
        v = jax.jit(jax.vmap(c, in_axes=(None, 0, 0, None, None, None, None)))
        g = jax.vmap(jax.value_and_grad(c, argnums=(0, 3, 4)), in_axes=(None, 0, 0, None, None, None, None))
        iu, ju = np.triu_indices(lat.N, 1); iu = jnp.asarray(iu); ju = jnp.asarray(ju)
        def vg(f, X, M, b1, b2, E1, E2):
            val, (gf, g1, g2) = g(f, X, M, b1, b2, E1, E2)
            return val, jnp.concatenate([gf[:, iu, ju] + gf[:, ju, iu], g1[:, None], g2[:, None]], 1)
        _CH[k] = (v, jax.jit(vg))
    return _CH[k]


def chi_rows(lat, f, X, M, b1, b2, E1, E2, chunk=64):
    """chi(x_i) exp(-M_i) for rows X (R,N) +-1, f (N,N) symmetric.  Chunked."""
    v, _ = _get_chi(lat); out = []
    f = jnp.asarray(f)
    for i in range(0, len(X), chunk):
        xb = X[i:i + chunk]; mb = M[i:i + chunk]; k = len(xb)
        if k < chunk: xb = np.concatenate([xb, np.repeat(xb[:1], chunk - k, 0)]); mb = np.concatenate([mb, np.repeat(mb[:1], chunk - k)])
        out.append(np.asarray(v(f, jnp.asarray(xb, jnp.float64), jnp.asarray(mb), b1, b2, E1, E2))[:k])
    return np.concatenate(out)


def chi_rows_grad(lat, f, X, M, b1, b2, E1, E2, chunk=16):
    """generator: (start, val (k,), J (k, 2016 + 2) on device) with J = d chi exp(-M) / d (x = upper triangle of f, b1, b2)."""
    _, vg = _get_chi(lat); f = jnp.asarray(f)
    for i in range(0, len(X), chunk):
        xb = X[i:i + chunk]; mb = M[i:i + chunk]; k = len(xb)
        if k < chunk: xb = np.concatenate([xb, np.repeat(xb[:1], chunk - k, 0)]); mb = np.concatenate([mb, np.repeat(mb[:1], chunk - k)])
        val, J = vg(f, jnp.asarray(xb, jnp.float64), jnp.asarray(mb), b1, b2, E1, E2)
        yield i, val[:k], J[:k]

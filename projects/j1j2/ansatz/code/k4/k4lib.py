"""k4lib.py: ATTACHED-STEP GUIDE t(x) = psi(x) + alpha <x|(H - E) psi> for a (symmetry-projected) singlet pair product, from per-image TABLES.

psi(x) = sum_g par(z_g) det f[Up(z_g), Dn(z_g)],  z_g = FL_g sigma[IMG_g]  (pp2_lemma.Lat images: 'full' = 8 L^2 x flip = 1024 images at 8x8; 'none' = the unprojected product, 1 image).
Per image (cubic, once per walker x):  F = f[U, D] (n x n, slots), G = F^-1 [D, U],  T = f[D,D] G,  S = G f[U,U],  W = T f[U,U],  Z = f[D,U] - W   (all n x n, [D slot, U slot]).
Exchange of spins on the antiparallel pair (up site u, down site d), any pair of sites (bond or not):
    psi_g(x with u,d exchanged) / psi_g(x) = -(Z G + T S)[d, u]  =: C[d, u]                                   (a 2x2 determinant of four table entries; Z holds the corner f_du)
Two disjoint exchanges (u1,d1), (u2,d2):  psi_g(z_ab)/psi_g(x) = det [[Z2, -T2], [S2, G2]],  X2[alpha, beta] = X[d_alpha, u_beta]   (4 x 4, the Jacobi / Schur lemma; pp2_lemma._img_ratio is the
    same algebra in complex f64 with parity bookkeeping.  Every exchange carries one fermion sign -1 relative to the slot-replaced determinant (derived in the docstring of k4_known_cases.py), so
    two exchanges carry +1 and a net single exchange (bonds sharing a site) carries C.)
Bond-exchanged ratios of ALL antiparallel bonds a come from the one table set; so do all (a, b) two-exchange amplitudes psi(y_a with b exchanged), i.e. the Hpsi at every neighbour y_a:
    H psi(z) = diag(z) psi(z) + sum_{b antiparallel in z} (J_b/2) psi(z^b),   diag = (1/4) sum_b J_b s_i s_j     (S_i.S_j = P_ij/2 - 1/4 and the FN convention K = +J/2)
t(z) = psi(z) (1 - alpha E) + alpha Hpsi(z),    t(y_a)/t(x) is the walker's guide ratio (finish(): FN split).
No re-inversion per neighbour: the neighbour tables of y_a are never formed; the rank-2 update of (G, T, S) composed with the 2x2 ratio is the 4x4 determinant of x's tables above.
Real f64 throughout (f is real, symmetric, zero diagonal for the stored pair products).  `broken='corner'` flips the sign of the corner f_du in Z (must fail every known case).
"""
import os, sys, functools, time
import numpy as np
SNAP = os.environ.get('WS_SNAP', '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/code_snap')
sys.path.insert(0, os.path.join(SNAP, 'ansatz')); sys.path.insert(1, os.environ.get('GFMC_M1_CODE', os.path.join(SNAP, 'm1')))
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
import pp2_lemma as PL
from gfmc_fn_lib import GuideBase


def _tables(f, z, n, broken):
    """one image: z (N,) +-1 (image frame).  Returns sgn*par (scalar), ld = ln|det F|, pos (N,) slot of each site, and the [D,U] tables G, T, S, Z, C."""
    N = z.shape[0]
    order = jnp.argsort(-z, stable=True); Uo = order[:n]; Do = order[n:]
    ar = jnp.arange(n, dtype=jnp.int32)
    pos = jnp.zeros(N, jnp.int32).at[Uo].set(ar).at[Do].set(ar)
    F = f[Uo[:, None], Do[None, :]]
    lu, piv, _ = jax.lax.linalg.lu(F)
    d = jnp.diagonal(lu)
    ld = jnp.sum(jnp.log(jnp.abs(d)))
    sgn = jnp.prod(jnp.sign(d)) * (1.0 - 2.0 * (jnp.sum(piv != ar) % 2).astype(f.dtype))
    par = 1.0 - 2.0 * (jnp.sum(Uo - ar) % 2).astype(f.dtype)
    G = jax.scipy.linalg.lu_solve((lu, piv), jnp.eye(n, dtype=f.dtype))              # F^-1, [D slot, U slot]
    fDU = f[Do[:, None], Uo[None, :]]
    T = f[Do[:, None], Do[None, :]] @ G
    S = G @ f[Uo[:, None], Uo[None, :]]
    W = T @ f[Uo[:, None], Uo[None, :]]
    Z = (-fDU if broken == 'corner' else fDU) - W
    C = -(Z * G + T * S)
    return sgn * par, ld, pos, G, T, S, Z, C


def _det4(Zt, Tt, St, Gt, d1, d2, u1, u2, n):
    fl = lambda X, di, ui: X.reshape(-1)[di * n + ui]
    z00, z01, z10, z11 = fl(Zt, d1, u1), fl(Zt, d1, u2), fl(Zt, d2, u1), fl(Zt, d2, u2)
    t00, t01, t10, t11 = fl(Tt, d1, u1), fl(Tt, d1, u2), fl(Tt, d2, u1), fl(Tt, d2, u2)
    s00, s01, s10, s11 = fl(St, d1, u1), fl(St, d1, u2), fl(St, d2, u1), fl(St, d2, u2)
    g00, g01, g10, g11 = fl(Gt, d1, u1), fl(Gt, d1, u2), fl(Gt, d2, u1), fl(Gt, d2, u2)
    K = [[z00, z01, -t00, -t01], [z10, z11, -t10, -t11], [s00, s01, g00, g01], [s10, s11, g10, g11]]
    m2 = lambda r0, r1, c0, c1: K[r0][c0] * K[r1][c1] - K[r0][c1] * K[r1][c0]
    return (m2(0, 1, 0, 1) * m2(2, 3, 2, 3) - m2(0, 1, 0, 2) * m2(2, 3, 1, 3) + m2(0, 1, 0, 3) * m2(2, 3, 1, 2)
            + m2(0, 1, 1, 2) * m2(2, 3, 0, 3) - m2(0, 1, 1, 3) * m2(2, 3, 0, 2) + m2(0, 1, 2, 3) * m2(2, 3, 0, 1))


def _make_core(lat, n, dmax, gc, mode, broken):
    """jitted core(f, X (B,N) +-1 float) -> (m (B,), psi_x (B,), psi_y (B,dA), hsum (B,dA), A (B,dA), Am (B,dA), upa, dna).  Everything scaled by exp(-m) (the largest image log |det|)."""
    nI = lat.nI; assert nI % gc == 0
    IMG = jnp.asarray(lat.IMG, jnp.int32).reshape(nI // gc, gc, -1); INV = jnp.asarray(lat.INV, jnp.int32).reshape(nI // gc, gc, -1)
    FLv = jnp.asarray(lat.FL, jnp.float64).reshape(nI // gc, gc)
    JB = jnp.asarray(lat.JB, jnp.float64)

    def core(f, X):
        B = X.shape[0]
        if mode == 't':
            A, Am, Bb, bm, ru, rd, kk, upa, dna = PL._two_moves(lat, X, dmax)
            ur = jnp.stack([ru[..., 0], rd[..., 0], ru[..., 1], rd[..., 1]], -1)                  # (B, dA, dB, 4): U1 D1 U2 D2 (sigma frame)
            wt = jnp.where(bm, 0.5 * JB[jnp.maximum(Bb, 0)], 0.0)
        else:
            BI = jnp.asarray(lat.BI); BJ = jnp.asarray(lat.BJ)
            valid = X[:, BI] != X[:, BJ]
            A = jnp.argsort(~valid, axis=1, stable=True)[:, :dmax].astype(jnp.int32); Am = jnp.take_along_axis(valid, A, 1)
            s = BI[A]; t = BJ[A]; xs = jnp.take_along_axis(X, s, 1)
            upa = jnp.where(xs > 0, s, t); dna = jnp.where(xs > 0, t, s)
            ur = wt = kk = None

        def per_wg(sig, im, fl, iv, ur1, kk1, wt1, upa1, dna1):
            z = fl * sig[im]
            sgn, ld, pos, G, T, S, Z, C = _tables(f, z, n, broken)
            def slots(Us, Ds):
                iu = jnp.where(fl > 0, iv[Us], iv[Ds]); idn = jnp.where(fl > 0, iv[Ds], iv[Us])
                return pos[idn], pos[iu]
            da, ua = slots(upa1, dna1)
            r1 = C[da, ua]
            if mode != 't': return sgn, ld, r1, r1
            d1, u1 = slots(ur1[..., 0], ur1[..., 1]); d2, u2 = slots(ur1[..., 2], ur1[..., 3])
            c1 = C.reshape(-1)[d1 * n + u1]
            d4 = _det4(Z, T, S, G, d1, d2, u1, u2, n)
            val = jnp.where(kk1 == 2, d4, jnp.where(kk1 == 1, c1, 1.0))
            return sgn, ld, r1, jnp.sum(wt1 * val, 1)

        def per_w(sig, ur1, kk1, wt1, upa1, dna1, im, fl, iv):
            return jax.vmap(lambda a, b, c: per_wg(sig, a, b, c, ur1, kk1, wt1, upa1, dna1))(im, fl, iv)

        dA = A.shape[1]
        zero = jnp.zeros
        def body(carry, xs):
            m, px, py, hs = carry
            im, fl, iv = xs
            if mode == 't':
                sg, ld, r1, h2 = jax.vmap(lambda s_, u_, k_, w_, a_, d_: per_w(s_, u_, k_, w_, a_, d_, im, fl, iv))(X, ur, kk, wt, upa, dna)
            else:
                sg, ld, r1, h2 = jax.vmap(lambda s_, a_, d_: per_w(s_, None, None, None, a_, d_, im, fl, iv))(X, upa, dna)
            mc = jnp.max(ld, 1); mn = jnp.maximum(m, mc)
            w = sg * jnp.exp(ld - mn[:, None]); sc = jnp.exp(m - mn)
            px = px * sc + jnp.sum(w, 1)
            py = py * sc[:, None] + jnp.einsum('bg,bga->ba', w, r1)
            hs = hs * sc[:, None] + jnp.einsum('bg,bga->ba', w, h2)
            return (mn, px, py, hs), None
        init = (jnp.full((B,), -jnp.inf), zero((B,), jnp.float64), zero((B, dA), jnp.float64), zero((B, dA), jnp.float64))
        (m, px, py, hs), _ = jax.lax.scan(body, init, (IMG, FLv, INV))
        return m, px, py, hs, A, Am
    return jax.jit(core)


class K4Guide(GuideBase):
    """FN-GFMC guide provider (gfmc_fn_lib interface): rows(X) -> rate, dFN.  mode 'p0': psi only (sgn|psi| ratios from the same tables: the table-based P0), mode 't': the attached step.
    alpha, E: the step's constants (t = psi + alpha (H - E) psi).  Real symmetric f (N, N); lat from pp2_lemma ('full' = 1024 images at 8x8, 'none' = unprojected)."""
    def __init__(self, f, L, proj='full', alpha=0.0, E=0.0, mode='t', wchunk=64, gc=8, broken=None, dmax_min=16):
        self.lat = PL.lattice(L, proj); lat = self.lat; self.N = lat.N; self.n = lat.n; self.NB = lat.NB
        self.BI = np.asarray(lat.BI); self.BJ = np.asarray(lat.BJ); self.JB = np.asarray(lat.JB, np.float64)
        self.f = jnp.asarray(np.asarray(f, np.float64)); self.alpha = float(alpha); self.E = float(E); self.mode = mode
        self.wchunk = int(wchunk); self.gc = int(gc); self.broken = broken; self.dmax_min = int(dmax_min); self._cores = {}
        self.n_rows = 0; self.n_calls = 0; self.n_pairs = 0; self.sec_core = 0.0; self.max_dmax = 0; self.n_core_calls = 0

    def _core(self, dmax):
        if dmax not in self._cores: self._cores[dmax] = _make_core(self.lat, self.n, dmax, self.gc, self.mode, self.broken)
        return self._cores[dmax]

    def raw(self, X):
        """per walker (any B): dict with m, psi_x, psi_ya (dense over bonds, 0 for parallel), hsum_ya (sum_b K_b psi(y_a b)/psi-scale), all scaled by exp(-m).  Chunked and padded to wchunk."""
        X = np.asarray(X); B = X.shape[0]; lat = self.lat
        nant = np.sum(X[:, self.BI] != X[:, self.BJ], 1); dmax = int(min(self.NB, self.dmax_min * int(np.ceil(max(int(nant.max()), 1) / self.dmax_min)))); self.max_dmax = max(self.max_dmax, dmax)
        core = self._core(dmax); out = dict(m=np.empty(B), px=np.empty(B), py=np.zeros((B, self.NB)), hs=np.zeros((B, self.NB)))
        for i in range(0, B, self.wchunk):
            blk = X[i:i + self.wchunk]; mm = len(blk)
            if mm < self.wchunk: blk = np.concatenate([blk, np.repeat(blk[:1], self.wchunk - mm, 0)])
            t0 = time.perf_counter()
            m, px, py, hs, A, Am = core(self.f, jnp.asarray(blk, jnp.float64)); jax.block_until_ready(hs); self.sec_core += time.perf_counter() - t0; self.n_core_calls += 1
            m, px, py, hs, A, Am = [np.asarray(a)[:mm] for a in (m, px, py, hs, A, Am)]
            out['m'][i:i + mm] = m; out['px'][i:i + mm] = px
            wi, ai = np.nonzero(Am); out['py'][i + wi, A[wi, ai]] = py[wi, ai]; out['hs'][i + wi, A[wi, ai]] = hs[wi, ai]
        return out

    def rows(self, X):
        self.n_calls += 1; B = X.shape[0]; self.n_rows += B
        anti = X[:, self.BI] != X[:, self.BJ]; wi, bi = np.nonzero(anti); self.n_pairs += len(wi)
        r = self.raw(X); px = r['px']; py = r['py'][wi, bi]
        self.last_lb = 2.0 * (r['m'] + np.log(np.abs(px)))
        if self.mode == 'p0':
            rr = py / px[wi]
        else:
            s = X.astype(np.float64); Y = s[wi].copy(); q = np.arange(len(wi)); Y[q, self.BI[bi]] = s[wi, self.BJ[bi]]; Y[q, self.BJ[bi]] = s[wi, self.BI[bi]]
            dx = self.diag0(X); dy = 0.25 * np.sum(self.JB[None] * Y[:, self.BI] * Y[:, self.BJ], 1)
            K = 0.5 * self.JB
            Hx = dx * px + np.sum(K[None, :] * r['py'], 1)                                    # H psi(x) = diag psi + sum_a K_a psi(y_a)
            Hy = dy * py + r['hs'][wi, bi]
            tx = px * (1.0 - self.alpha * self.E) + self.alpha * Hx; ty = py * (1.0 - self.alpha * self.E) + self.alpha * Hy
            rr = ty / tx[wi]
        if not (np.all(np.isfinite(rr)) and np.all(rr != 0)): raise FloatingPointError('K4Guide: non-finite or zero ratio')
        return self.finish(X, anti, wi, bi, rr)

    def values(self, X):
        """for tests: psi_x, H psi(x), t(x) and dense (B, NB) psi(y_a), H psi(y_a), t(y_a) in one common scale exp(-m) per walker (0 for parallel bonds)."""
        X = np.asarray(X); r = self.raw(X); s = X.astype(np.float64); B = len(X); K = 0.5 * self.JB
        dx = self.diag0(X); px = r['px']; Hx = dx * px + np.sum(K[None, :] * r['py'], 1)
        anti = X[:, self.BI] != X[:, self.BJ]; wi, bi = np.nonzero(anti)
        Y = s[wi].copy(); q = np.arange(len(wi)); Y[q, self.BI[bi]] = s[wi, self.BJ[bi]]; Y[q, self.BJ[bi]] = s[wi, self.BI[bi]]
        dy = np.zeros((B, self.NB)); dy[wi, bi] = 0.25 * np.sum(self.JB[None] * Y[:, self.BI] * Y[:, self.BJ], 1)
        Hy = dy * r['py'] + r['hs']
        a, E = self.alpha, self.E
        return dict(m=r['m'], psi=px, H=Hx, t=px * (1 - a * E) + a * Hx, psi_y=r['py'], H_y=Hy, t_y=r['py'] * (1 - a * E) + a * Hy, anti=anti)

    def stats(self):
        return dict(n_rows=self.n_rows, n_calls=self.n_calls, n_pairs=self.n_pairs, mode=self.mode, sec_core=self.sec_core, max_dmax=self.max_dmax, wchunk=self.wchunk, gc=self.gc,
                    n_eval=self.n_rows, n_x=self.n_rows, n_rechk=0, n_flip_caught=0)

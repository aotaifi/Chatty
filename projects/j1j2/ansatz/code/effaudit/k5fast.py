"""k5fast.py: efficiency-audit variants of the K5 guide kernel (k5lib._make_core5 / K5Guide), same maths.

Findings of the 2026-12-23 audit (ANALYSIS.md in runs/j1j2/efficiency_audit):
  W1 (double work): the two-exchange amplitude psi(x^{ab})/psi(x) of two DISJOINT antiparallel bonds a, b is symmetric in (a, b) (the exchanges commute),
     but k5lib evaluates the 4x4 determinant for every ordered pair of the (dA, dA + 15) candidate block, i.e. each unordered pair twice, plus a det4 on the
     15 incident candidates per a, where it is never used (those are k = 1 or 'same': a C-table entry or 1).  sym=True evaluates det4 once per unordered
     pair (i < j of the dA x dA block) and mirrors it; the incident block uses only C.  det4 count per image: dA (dA - 1) / 2 instead of dA (dA + 15).
  W2 (padding): K5Guide.raw pads every call to wchunk rows; the continuous-time walker refreshes only the walkers that hopped, so the tail iterations of a
     block call rows() with a few walkers padded to 64.  bucket=True pads the last partial chunk to the next of (8, 16, 32, wchunk) instead.
Both are drop-in: K5Fast(f, L, ..., sym=, bucket=) is a K5Guide.  Per-call log (rows, padded rows, dmax, seconds) in self.calls when log=True.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'k5')); sys.path.insert(0, os.path.join(HERE, '..', 'k4'))
import k5lib as K5
from k4lib import jax, jnp, PL, _tables, _det4


def _make_core5_sym(lat, n, dmax, gc, broken_mirror=False):
    """as k5lib._make_core5(mode='t') with det4 only on the unordered disjoint pairs.  broken_mirror=True: mirror into the wrong slot (V[j, i] := det4 of (i, j+1)), for the check."""
    nI = lat.nI; assert nI % gc == 0
    IMG = jnp.asarray(lat.IMG, jnp.int32).reshape(nI // gc, gc, -1); INV = jnp.asarray(lat.INV, jnp.int32).reshape(nI // gc, gc, -1)
    FLv = jnp.asarray(lat.FL, jnp.float64).reshape(nI // gc, gc)
    JB = jnp.asarray(lat.JB, jnp.float64); NNm = jnp.asarray(lat.JB == 1.0, jnp.float64)
    iu_np, ju_np = np.triu_indices(dmax, 1); iu = jnp.asarray(iu_np, jnp.int32); ju = jnp.asarray(ju_np, jnp.int32)
    ju_m = jnp.asarray(np.where(ju_np + 1 < dmax, ju_np + 1, ju_np), jnp.int32) if broken_mirror else ju

    def core(f, X):
        B = X.shape[0]
        A, Am, Bb, bm, ru, rd, kk, upa, dna = PL._two_moves(lat, X, dmax)
        dA = A.shape[1]
        ur2 = jnp.stack([ru[:, :, dA:, 0], rd[:, :, dA:, 0]], -1)          # incident block (B, dA, 15, 2): k = 1 net single exchange (U, D)
        Bc = jnp.maximum(Bb, 0); wt = jnp.where(bm, 0.5 * JB[Bc], 0.0); wt1 = wt * NNm[Bc]; wt2 = wt * (1.0 - NNm[Bc])
        kk1b = kk[:, :, :dA]; kk2b = kk[:, :, dA:]

        def per_wg(sig, im, fl, iv, ur1, k1, k2, w1, w2, upa1, dna1):
            z = fl * sig[im]
            sgn, ld, pos, G, T, S, Z, C = _tables(f, z, n, None)
            def slots(Us, Ds):
                iu_ = jnp.where(fl > 0, iv[Us], iv[Ds]); idn = jnp.where(fl > 0, iv[Ds], iv[Us])
                return pos[idn], pos[iu_]
            da, ua = slots(upa1, dna1)
            r1 = C[da, ua]
            d4p = _det4(Z, T, S, G, da[iu], da[ju], ua[iu], ua[ju], n)                     # (P,) = original val(a_i, a_j), i < j
            V = jnp.zeros((dA, dA), d4p.dtype).at[iu, ju].set(d4p).at[ju_m, iu].set(d4p)
            v1 = jnp.where(k1 == 2, V, 1.0)                                               # part 1: k in {0 (masked), 2}
            d1, u1 = slots(ur1[..., 0], ur1[..., 1])
            c1 = C.reshape(-1)[d1 * n + u1]
            v2 = jnp.where(k2 == 1, c1, 1.0)                                              # part 2: k in {0 ('same' / masked), 1}
            val = jnp.concatenate([v1, v2], 1)
            return sgn, ld, r1, jnp.sum(w1 * val, 1), jnp.sum(w2 * val, 1)

        def per_w(sig, ur1, k1, k2, w1, w2, upa1, dna1, im, fl, iv):
            return jax.vmap(lambda a, b, c: per_wg(sig, a, b, c, ur1, k1, k2, w1, w2, upa1, dna1))(im, fl, iv)

        def body(carry, xs):
            m, px, py, h1, h2 = carry
            im, fl, iv = xs
            sg, ld, r1, a1, a2 = jax.vmap(lambda s_, u_, k1_, k2_, w1_, w2_, a_, d_: per_w(s_, u_, k1_, k2_, w1_, w2_, a_, d_, im, fl, iv))(X, ur2, kk1b, kk2b, wt1, wt2, upa, dna)
            mc = jnp.max(ld, 1); mn = jnp.maximum(m, mc)
            w = sg * jnp.exp(ld - mn[:, None]); sc = jnp.exp(m - mn)
            px = px * sc + jnp.sum(w, 1)
            py = py * sc[:, None] + jnp.einsum('bg,bga->ba', w, r1)
            h1 = h1 * sc[:, None] + jnp.einsum('bg,bga->ba', w, a1)
            h2 = h2 * sc[:, None] + jnp.einsum('bg,bga->ba', w, a2)
            return (mn, px, py, h1, h2), None
        z0 = jnp.zeros
        init = (jnp.full((B,), -jnp.inf), z0((B,), jnp.float64), z0((B, dA), jnp.float64), z0((B, dA), jnp.float64), z0((B, dA), jnp.float64))
        (m, px, py, h1, h2), _ = jax.lax.scan(body, init, (IMG, FLv, INV))
        return m, px, py, h1, h2, A, Am
    return jax.jit(core)


class K5Fast(K5.K5Guide):
    def __init__(self, *a, sym=False, bucket=False, log=False, broken_mirror=False, **k):
        super().__init__(*a, **k); self.sym = bool(sym); self.bucket = bool(bucket); self.log = bool(log); self.broken_mirror = bool(broken_mirror)
        self.calls = []; self.n_rows_padded = 0
        assert not (self.sym and self.mode != 't')

    def _core(self, dmax):
        if dmax not in self._cores:
            self._cores[dmax] = _make_core5_sym(self.lat, self.n, dmax, self.gc, self.broken_mirror) if self.sym else K5._make_core5(self.lat, self.n, dmax, self.gc, self.mode)
        return self._cores[dmax]

    def _pad_to(self, mm):
        if not self.bucket or mm >= self.wchunk: return self.wchunk
        for c in (8, 16, 32):
            if mm <= c and c < self.wchunk: return c
        return self.wchunk

    def raw(self, X):
        X = np.asarray(X); B = X.shape[0]
        nant = np.sum(X[:, self.BI] != X[:, self.BJ], 1); dmax = int(min(self.NB, self.dmax_min * int(np.ceil(max(int(nant.max()), 1) / self.dmax_min)))); self.max_dmax = max(self.max_dmax, dmax)
        core = self._core(dmax); out = dict(m=np.empty(B), px=np.empty(B), py=np.zeros((B, self.NB)), hs1=np.zeros((B, self.NB)), hs2=np.zeros((B, self.NB)))
        for i in range(0, B, self.wchunk):
            blk = X[i:i + self.wchunk]; mm = len(blk); cw = self._pad_to(mm)
            if mm < cw: blk = np.concatenate([blk, np.repeat(blk[:1], cw - mm, 0)])
            t0 = time.perf_counter()
            res = core(self.f, jnp.asarray(blk, jnp.float64)); jax.block_until_ready(res[4]); dt = time.perf_counter() - t0; self.sec_core += dt; self.n_core_calls += 1; self.n_rows_padded += cw
            if self.log: self.calls.append((mm, cw, dmax, dt))
            m, px, py, h1, h2, A, Am = [np.asarray(a)[:mm] for a in res]
            out['m'][i:i + mm] = m; out['px'][i:i + mm] = px
            wi, ai = np.nonzero(Am); out['py'][i + wi, A[wi, ai]] = py[wi, ai]; out['hs1'][i + wi, A[wi, ai]] = h1[wi, ai]; out['hs2'][i + wi, A[wi, ai]] = h2[wi, ai]
        return out

    def stats(self):
        s = super().stats(); s.update(sym=self.sym, bucket=self.bucket, n_core_calls=self.n_core_calls, n_rows_padded=self.n_rows_padded); return s

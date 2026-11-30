#!/usr/bin/env python3
"""loc_core.py: ONE generic routine for the locality of the step difference D(x,p) = E_L[g](y) - E_L[g](x), y = x^p, split by lattice distance d(b,p)
(STORAGE_PROBLEM.md 'LOCALITY OF THE STEP DIFFERENCE (B), REGISTERED' and 'LOCALITY UNDER THE FROZEN sgn(M1) AT 8x8, REGISTERED').

The core is lattice-size independent.  A BACKEND supplies the four things that differ between the 6x6 table-backed and the 8x8 lemma-backed versions:
  be.anti(C)          configs C (any representation the backend likes, leading axis = configurations) -> (n, NB) bool, bond b anti-aligned (active) in c
  be.swap(C, p)       configs C (n,), bond indices p (n,) -> C with the two spins of bond p[i] exchanged
  be.ev(C, act)       -> (sgp, lr), both (n, NB) float64, meaningful where act (the active bonds) and 0 elsewhere:
                           sgp[c, b] = s(c^b) s(c)             the sign function s(z) of the guide, as a product
                           lr[c, b]  = ln |A(c^b) / A(c)|      the log|amplitude|-ratio function
  be.EL_direct(C)     (optional) E_L[g](c) computed independently of ev (known case), (n,) float64
and the geometry (JW, HW, DIST (NB, NB) int, bond-to-bond distance min over the 4 site pairs of the torus Manhattan distance).
Terms (lattice frame, bond by bond):
    E_L[g](c) = sum_b [ J_b (1/4 - 1/2 anti_b(c)) + [b active in c] H_b sgp_b(c) exp(lr_b(c)) ],   H_b = J_b / 2
    T_b = [diag_y(b) - diag_x(b)] + t_y(b) - t_x(b),   D = sum_b T_b,   d(b,p) = DIST[p, b]
    R_d0 = sum_{d(b,p) > d0} T_b,   S(d0) = 1 - E[R_d0^2] / E[D^2],   E[.] = mean over x of the mean over the active p of x.
    flip fraction by d: among b active in both x and y, the fraction with sgp_y(b) != sgp_x(b) (b = p included, never flipped)."""
import numpy as np


class Geom:
    def __init__(self, JW, DIST):
        self.JW = np.asarray(JW, float); self.HW = self.JW / 2; self.DIST = np.asarray(DIST).astype(np.int8); self.NB = len(self.JW)
        assert (self.DIST == self.DIST.T).all() and (np.diag(self.DIST) == 0).all(); self.NDB = int(self.DIST.max()) + 1
        self.dmask = [(self.DIST == d) for d in range(self.NDB)]


def torus_dist(L, BI, BJ):
    """DIST[p, b] = min over the 4 site pairs of the torus Manhattan (L1) distance, sites i = x + L y."""
    BI = np.asarray(BI, np.int64); BJ = np.asarray(BJ, np.int64); sx, sy = np.arange(L * L) % L, np.arange(L * L) // L
    def ld(i, j):
        dx = np.abs(sx[i] - sx[j]); dy = np.abs(sy[i] - sy[j]); return np.minimum(dx, L - dx) + np.minimum(dy, L - dy)
    bs = np.stack([BI, BJ], 1)
    return np.min(np.stack([ld(bs[:, None, a], bs[None, :, c]) for a in (0, 1) for c in (0, 1)]), 0).astype(np.int8)


def chunk_terms(xs, be, geo, known=True):
    """per-x sums of one chunk of configurations xs (X,) -> dict.  Every active bond p of every x is one pair."""
    G = geo; X = len(xs); ax = be.anti(xs); xi, p = np.nonzero(ax); P = len(xi)
    y = be.swap(xs[xi], p); ay = be.anti(y)
    sgx, lrx = be.ev(xs, ax); sgy, lry = be.ev(y, ay)
    axp = ax[xi]; sgxp = sgx[xi]
    tx = np.where(axp, G.HW[None, :] * sgxp * np.exp(lrx[xi]), 0.0)
    ty = np.where(ay, G.HW[None, :] * sgy * np.exp(lry), 0.0)
    diag = G.JW[None, :] * (0.25 - 0.5 * ay) - G.JW[None, :] * (0.25 - 0.5 * axp)
    Tb = diag + ty - tx; Dl = Tb.sum(1); dd = G.DIST[p]                                   # (P, NB) distance of each bond b to p
    Td = np.stack([np.where(dd == d, Tb, 0.0).sum(1) for d in range(G.NDB)], 1)         # (P, NDB) terms by distance
    R = np.cumsum(Td[:, ::-1], 1)[:, ::-1]                                              # R[:, d] = sum_{d' >= d}
    both = axp & ay; flip = both & (sgxp != sgy)
    res = dict(npairs=np.bincount(xi, minlength=X).astype(np.int64), sumD=np.bincount(xi, weights=Dl, minlength=X), sumD2=np.bincount(xi, weights=Dl ** 2, minlength=X),
               sumR2=np.stack([np.bincount(xi, weights=(R[:, d0 + 1] if d0 + 1 < G.NDB else np.zeros(P)) ** 2, minlength=X) for d0 in range(G.NDB - 1)]),
               sumT2=np.stack([np.bincount(xi, weights=Td[:, d] ** 2, minlength=X) for d in range(G.NDB)]),
               count_both=np.array([int((both & (dd == d)).sum()) for d in range(G.NDB)]), count_flip=np.array([int((flip & (dd == d)).sum()) for d in range(G.NDB)]),
               known_err=np.nan, known_scale=np.nan)
    if known:
        Dt = be.EL_direct(y) - be.EL_direct(xs)[xi]; res['known_err'] = float(np.abs(Dl - Dt).max()); res['known_scale'] = float(np.abs(Dt).max())
    return res


def aggregate(outs, geo, alpha, brng, nboot=200):
    """list of chunk_terms dicts (in x order) -> table.  alpha: the |alpha| of |alpha| rms(far)."""
    G = geo; cat = lambda k: np.concatenate([o[k] for o in outs], axis=-1) if outs[0][k].ndim >= 1 and k in ('npairs', 'sumD', 'sumD2', 'sumR2', 'sumT2') else None
    npairs = cat('npairs'); NX = len(npairs); assert (npairs > 0).all()
    D2x = cat('sumD2') / npairs; ED2 = float(D2x.mean()); R2x = cat('sumR2') / npairs; T2x = cat('sumT2') / npairs
    cb = sum(o['count_both'] for o in outs); cf = sum(o['count_flip'] for o in outs)
    ks = [o['known_err'] for o in outs if not np.isnan(o['known_err'])]
    out = dict(NX=NX, pairs_total=int(npairs.sum()), pairs_per_x_mean=float(npairs.mean()), alpha=alpha, rms_D=float(np.sqrt(ED2)), mean_D=float((cat('sumD') / npairs).mean()),
               known_max_err=float(max(ks)) if ks else None, known_max_abs_D=float(max(o['known_scale'] for o in outs if not np.isnan(o['known_scale']))) if ks else None,
               share_T2_by_distance=[float(T2x[d].mean() / ED2) for d in range(G.NDB)], flip_fraction_by_d=[float(cf[d] / max(1, cb[d])) for d in range(G.NDB)],
               count_both_by_d=[int(v) for v in cb], count_flip_by_d=[int(v) for v in cf], d0={})
    for d0 in range(G.NDB - 1):
        ER2 = float(R2x[d0].mean()); bs = []
        for _ in range(nboot):
            ii = brng.integers(0, NX, NX); bs.append(1 - R2x[d0][ii].mean() / D2x[ii].mean())
        out['d0'][d0] = dict(S=1 - ER2 / ED2, S_boot_std=float(np.std(bs)), rms_far=float(np.sqrt(ER2)), alpha_rms_far=abs(alpha) * float(np.sqrt(ER2)))
    return out

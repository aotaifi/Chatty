#!/usr/bin/env python3
"""rs_k1b_prep.py OUTDIR NPAIR NC NAB: known case K1 state 2 (item 109).  chi(f, b1, b2) = [1 + b1 (H1 - E1) + b2 (H2 - E2)] psi(f) at exact 6x6, b = et6d's B1, B2, parameters f[u,d] (1296) + b1 + b2 (1298).
Uses the stored exact tables of exacttables/et6d.py unchanged (T_blk = tangent columns of psi, Y_blk = (b1 H1 + b2 H2) T), the same vectors (psi, H_i psi, k_i, chi, H chi) and the same tangent of chi:
dchi/df_a = (1 - c) T_a + Y_a - e_a psi, e_a = sum_i b_i dE_i/df_a, dE_i/df_a = 2 (<T_a|H_i psi> - E_i <T_a|psi>)/<psi|psi>;  dchi/db_i = k_i = (H_i - E_i) psi.
Draws NPAIR*(NC+2 NAB) iid orbit representatives with probability W chi^2 (Born of chi) and writes OUTDIR/pool.npz: O = dchi/chi (NPOOL, 1298) float32, El = (H chi)/chi, idx; the sets are disjoint slices of this iid pool.
Also writes the exact g, S, sigma2 of chi from D_gram.npy (same convention as the sampled rows) to OUTDIR/exact_k1b.npz."""
import os, sys, json, time
import numpy as np
C = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/'
sys.path.insert(0, C + 'exacttables'); sys.path.insert(0, C + 'symK6')
import symk6lib as S
from numba import njit, prange
OUT = sys.argv[1]; NPAIR, NC_, NAB_ = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); NPOOL = NPAIR * (NC_ + 2 * NAB_); T0 = time.time(); os.makedirs(OUT, exist_ok=True); NBLK = 82; NC = 1296
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS k1b_prep', *a, flush=True)
SYM = '/scratch/a/A.Otaifi/symK_6x6_data'; FS = '/scratch/a/A.Otaifi/fnslope_pp_data'; AD = '/scratch/a/A.Otaifi/exact_tables_6x6'
B1, B2 = -0.1912809966050037, -0.19457077472113452; SIGN = 1.0
meta = json.load(open(f'{SYM}/meta.json')); geo = S.Geo(meta['L'], 0.5); E0 = meta['E0']
n = np.load(f'{SYM}/n.npy'); R = np.load(f'{SYM}/R.npy', mmap_mode='r'); idx = np.load(f'{SYM}/idx.npy', mmap_mode='r'); indptr = np.load(f'{SYM}/indptr.npy')
sec = S.Sector(geo, R, n, indptr, idx, np.load(f'{SYM}/d0.npy'), E0); nn = sec.n; D = sec.D
@njit(parallel=True)
def diag_split(R, BI, BJ, JB, nb1, out1, out2):
    for u in prange(R.shape[0]):
        c = R[u]; a1 = 0.0; a2 = 0.0
        for b in range(BI.shape[0]):
            same = ((c >> np.uint64(BI[b])) & np.uint64(1)) == ((c >> np.uint64(BJ[b])) & np.uint64(1))
            v = 0.25 * JB[b] * (1.0 if same else -1.0)
            if b < nb1: a1 += v
            else: a2 += v
        out1[u] = a1; out2[u] = a2
d01 = np.empty(D); d02 = np.empty(D); diag_split(np.asarray(R), geo.BI, geo.BJ, geo.JB, geo.NB // 2, d01, d02)
J1h, J2h = sec.J1h, sec.J2h
def H(which, v):
    sec.J1h = J1h if which == 1 else 0.0; sec.J2h = J2h if which == 2 else 0.0
    off = sec.Hv(v) - sec.d0 * v; sec.J1h, sec.J2h = J1h, J2h
    return (d01 if which == 1 else d02) * v + SIGN * off
z = np.load(f'{AD}/ids.npz'); ids, osz = z['ids'], z['osz']; NR = len(ids); W = nn[ids] * osz
gm = json.load(open(f'{AD}/GB_meta.json')); kappa0 = gm['kappa0']
psi = np.load(f'{FS}/base.npz')['psi']; dot = lambda a, b: float(np.sum(nn * a * b)); NRM = float(np.sqrt(dot(psi, psi))); psi = psi / NRM; KEFF = kappa0 / NRM
H1p = H(1, psi); H2p = H(2, psi); E1 = dot(psi, H1p); E2 = dot(psi, H2p); k1 = H1p - E1 * psi; k2 = H2p - E2 * psi; chi = psi + B1 * k1 + B2 * k2
Hchi = H(1, chi) + H(2, chi); Ech = dot(chi, Hchi) / dot(chi, chi); cc = B1 * E1 + B2 * E2; log('E1', E1, 'E2', E2, 'E_chi', Ech)
pr = lambda v: v[ids]; Pp, P1, P2, Pk1, Pk2, Pchi, PHchi = map(pr, (psi, H1p, H2p, k1, k2, chi, Hchi)); del psi, H1p, H2p, k1, k2, chi, Hchi
npsi = float(np.sum(nn * 0) + 1.0); npsi = 1.0   # psi normalised: <psi|psi> = 1 over the full sector (dot uses nn = full-sector multiplicities)
Tpsi = np.zeros(NC); TH1 = np.zeros(NC); TH2 = np.zeros(NC); CH = 1 << 17
def Trows(lo, hi): return np.concatenate([np.load(f'{AD}/T_blk_{ib:03d}.npy', mmap_mode='r')[lo:hi] for ib in range(NBLK)], 1)[:, 1:1 + NC].astype(np.float64) * KEFF
for lo in range(0, NR, CH):
    hi = min(NR, lo + CH); T = Trows(lo, hi); w = W[lo:hi]; Tpsi += (w * Pp[lo:hi]) @ T; TH1 += (w * P1[lo:hi]) @ T; TH2 += (w * P2[lo:hi]) @ T
dE1 = 2 * (TH1 - E1 * Tpsi) / 1.0; dE2 = 2 * (TH2 - E2 * Tpsi) / 1.0; e_a = B1 * dE1 + B2 * dE2; log('dE pass done')
p = W * Pchi ** 2; p /= p.sum(); cdf = np.cumsum(p); cdf[-1] = 1.0; rng = np.random.default_rng(20261222)
pick = np.searchsorted(cdf, rng.random(NPOOL)); order = np.argsort(pick, kind='stable'); ps = pick[order]; u_, inv = np.unique(ps, return_inverse=True)
Tsel = np.concatenate([np.load(f'{AD}/T_blk_{ib:03d}.npy', mmap_mode='r')[u_] for ib in range(NBLK)], 1)[:, 1:1 + NC].astype(np.float64) * KEFF
Ysel = np.concatenate([np.load(f'{AD}/Y_blk_{ib:03d}.npy', mmap_mode='r')[u_] for ib in range(NBLK)], 1)[:, 1:1 + NC].astype(np.float64); log('rows extracted', len(u_))
X = (1 - cc) * Tsel[inv] + Ysel[inv] - Pp[ps, None] * e_a[None]; Ob = np.concatenate([X, Pk1[ps, None], Pk2[ps, None]], 1) / Pchi[ps, None]; El = PHchi[ps] / Pchi[ps]
back = np.empty(NPOOL, np.int64); back[order] = np.arange(NPOOL); Ob = Ob[back]; El = El[back]   # undo the sort: rows are iid in draw order
np.savez(f'{OUT}/pool.npz', O=Ob.astype(np.float32), El=El, idx=pick, layout=np.array([NPAIR, NC_, NAB_]), E_chi=Ech, B=np.array([B1, B2]), E=np.array([E1, E2]))
# exact g, S, sigma2 of chi from D_gram: columns [tangent (1296 f + 2 b?)...]: layout of et6d: NX = NC + 2 + 1 + 4 + 1 ; tangent cols = X(1296) + k1 + k2, then r2, null(4), chi
G = np.load(f'{AD}/D_gram.npy'); tg = np.arange(NC + 2); ci = NC + 7; rr = NC + 2
gchi = G[ci, ci]; mO = G[tg, ci] / gchi; Hc = float(np.sum(W * Pchi * PHchi)) / gchi
log('exact |chi|^2', gchi, 'E_chi from vectors', Hc, 'Ech', Ech)
np.savez(f'{OUT}/exact_k1b_gram.npz', G=G, E_chi=Ech, chi2=gchi)
log('DONE')

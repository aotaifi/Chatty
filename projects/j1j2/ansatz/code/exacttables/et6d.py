"""et6d.py DAT RUN MODE  (MODE = bench | hpass | gram): item D, first-order stored share of the SECOND Lanczos step inside chi(f, b1, b2) = [1 + b1 (H1 - E1) + b2 (H2 - E2)] psi(f) at exact 6x6.
Conventions as ansatz/code/lkfactor/lkf_e6b.py (H1 = J1 part, H2 = J2 part, diagonal split by bond class; E_i = <psi|H_i|psi>/<psi|psi>).  chi's tangent: dchi/df_a = K T_a - (sum_i b_i dE_i/df_a) psi, K = (1 - c) + Hb,
Hb = b1 H1 + b2 H2, c = b1 E1 + b2 E2, dE_i/df_a = 2 (<T_a|H_i psi> - E_i <T_a|psi>)/<psi|psi>;  dchi/db_i = (H_i - E_i) psi.  Lost vector of the second step r2 = (H - E_chi) chi, share = |Pi_chi r2|^2/|r2|^2.
hpass: Y_blk = Hb T_blk for the 82 stored column blocks of T (A1-symmetric functions, expanded from orbit reps to the T x flip basis by rank table rk, block spMM over the stored H, float32 files Y_blk_XXX.npy).
gram: stream (T, Y, psi, k1, k2, r2, null) over orbit reps (weights n * orbit size), Gram of the tangent of chi, projection, null.  Brokens: Hb with the exchange sign flipped (known-case control)."""
import os, sys, json, time
import numpy as np
from numba import njit, prange
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'symK6'))
import symk6lib as S
DAT, RUN, MODE = sys.argv[1:4]; T0 = time.time(); NBLK = 82
def log(*a): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS et6d', *a, flush=True)
SYM = '/scratch/a/A.Otaifi/symK_6x6_data'; FS = '/scratch/a/A.Otaifi/fnslope_pp_data'; AD = '/scratch/a/A.Otaifi/exact_tables_6x6'
B1, B2 = -0.1912809966050037, -0.19457077472113452   # first-round optimum, runs/j1j2/exact_tables_kept/e6b/e6b_two_strength.json
SIGN = float(os.environ.get('ET6D_SIGN', '1'))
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
@njit(parallel=True)
def hb_block(indptr, idx, c1, c2, dB, V, out):
    nc = V.shape[1]; m30 = (1 << 30) - 1
    for i in prange(V.shape[0]):
        acc = np.empty(nc)
        for c in range(nc): acc[c] = dB[i] * V[i, c]
        for p in range(indptr[i], indptr[i + 1]):
            k = idx[p]; j = k & m30; cf = c2 if (k & (1 << 30)) else c1
            for c in range(nc): acc[c] += cf * V[j, c]
        for c in range(nc): out[i, c] = acc[c]
@njit(parallel=True)
def expand(Tb, rk, scale, V):
    for x in prange(V.shape[0]):
        r = rk[x]
        for c in range(V.shape[1]): V[x, c] = scale * Tb[r, c]
@njit(parallel=True)
def reduce_rows(Y, ids, out):
    for u in prange(ids.shape[0]):
        for c in range(Y.shape[1]): out[u, c] = Y[ids[u], c]
z = np.load(f'{AD}/ids.npz'); ids, osz = z['ids'], z['osz']; NR = len(ids); W = nn[ids] * osz
gm = json.load(open(f'{AD}/GB_meta.json')) if os.path.exists(f'{AD}/GB_meta.json') else None
kappa0 = gm['kappa0'] if gm else float(os.environ.get('ET6D_KAPPA', '68.44382824846107'))
psi = np.load(f'{FS}/base.npz')['psi']; dot = lambda a, b: float(np.sum(nn * a * b)); NRM = float(np.sqrt(dot(psi, psi))); psi = psi / NRM; KEFF = kappa0 / NRM   # T in the units of the normalised psi: psi = kappa0 val / NRM
log('loaded; D', D, 'NR', NR, 'kappa0', kappa0)
dB = B1 * d01 + B2 * d02; c1 = B1 * J1h * SIGN; c2 = B2 * J2h * SIGN
if MODE == 'bench':
    import numba as nb
    from numba import get_num_threads
    t = time.time(); rk_path = f'{AD}/rk.npy'
    if not os.path.exists(rk_path):
        pidx = np.load(f'{SYM}/pidx.npy', mmap_mode='r'); mn = np.asarray(pidx[0]).copy()
        for p in range(1, 8): np.minimum(mn, np.asarray(pidx[p]), out=mn)
        rk = np.searchsorted(ids, mn).astype(np.int32); assert (ids[rk] == mn).all(); np.save(rk_path, rk); del pidx, mn
    rk = np.load(rk_path); log('rk ready', time.time() - t)
    Tb = np.random.default_rng(1).standard_normal((NR, 16)).astype(np.float32); V = np.empty((D, 16)); Y = np.empty((D, 16))
    expand(Tb, rk, 1.0, V); hb_block(indptr, idx, c1, c2, dB, V[:1000], Y[:1000]) if False else None
    t = time.time(); hb_block(indptr, idx, c1, c2, dB, V, Y); t1 = time.time() - t; t = time.time(); hb_block(indptr, idx, c1, c2, dB, V, Y); t2 = time.time() - t
    chk = float(np.abs(Y[:, 0] - (B1 * H(1, V[:, 0]) + B2 * H(2, V[:, 0]))).max() / np.abs(Y[:, 0]).max()); log('hb_block vs sector Hv on column 0, rel', chk)
    out = dict(hb_vs_Hv_rel=chk, first_pass_s=t1, second_pass_s=t2, threads=get_num_threads(), projected_hpass_core_h=t2 * get_num_threads() * NBLK / 3600, host=os.uname().nodename); json.dump(out, open(f'{RUN}/bench_d.json', 'w'), indent=1); log('BENCH', json.dumps(out)); sys.exit(0)
if MODE == 'hpass':
    rk = np.load(f'{AD}/rk.npy'); V = np.empty((D, 16)); Y = np.empty((D, 16)); Yr = np.empty((NR, 16))
    for ib in range(NBLK):
        fo = f'{AD}/Y_blk_{ib:03d}.npy'
        if os.path.exists(fo): continue
        Tb = np.load(f'{AD}/T_blk_{ib:03d}.npy'); expand(Tb, rk, KEFF, V); hb_block(indptr, idx, c1, c2, dB, V, Y); reduce_rows(Y, ids, Yr)
        np.save(fo + '.tmp.npy', Yr.astype(np.float32)); os.replace(fo + '.tmp.npy', fo); log('block', ib, 'done')
    log('HPASS DONE'); sys.exit(0)
# ------------------------------------------------------------------ gram
H1p = H(1, psi); H2p = H(2, psi); E1 = dot(psi, H1p); E2 = dot(psi, H2p); k1 = H1p - E1 * psi; k2 = H2p - E2 * psi; chi = psi + B1 * k1 + B2 * k2
Hchi = H(1, chi) + H(2, chi); Ech = dot(chi, Hchi) / dot(chi, chi); r2 = Hchi - Ech * chi; cc = B1 * E1 + B2 * E2
log('E1', E1, 'E2', E2, 'E_chi', Ech, 'E_chi-E0 per site', (Ech - E0) / 36, '|r2|^2', dot(r2, r2), 'Ea', E1 + E2)
pr = lambda v: v[ids]; Pp, P1, P2, Pk1, Pk2, Pr2, PH1p, PH2p = map(pr, (psi, H1p, H2p, k1, k2, r2, H1p, H2p))
# <T_a|psi>, <T_a|H_i psi> (psi units: T' = kappa0 T): needed for dE_i/df_a
f_flat = np.load(f'{FS}/f_base.npy').ravel(); npsi = dot(psi, psi); NC = 1296; Tpsi = np.zeros(NC); TH1 = np.zeros(NC); TH2 = np.zeros(NC)
CH = 1 << 17; rng = np.random.default_rng(77); NULL = rng.standard_normal((NR, 4))
def rows(lo, hi):
    T = np.concatenate([np.load(f'{AD}/T_blk_{ib:03d}.npy', mmap_mode='r')[lo:hi] for ib in range(NBLK)], 1)[:, 1:1 + NC].astype(np.float64) * KEFF
    return T
for lo in range(0, NR, CH):
    hi = min(NR, lo + CH); T = rows(lo, hi); w = W[lo:hi]
    Tpsi += (w * Pp[lo:hi]) @ T; TH1 += (w * P1[lo:hi]) @ T; TH2 += (w * P2[lo:hi]) @ T
dE1 = 2 * (TH1 - E1 * Tpsi) / npsi; dE2 = 2 * (TH2 - E2 * Tpsi) / npsi; e_a = B1 * dE1 + B2 * dE2
log('first streaming pass done'); NX = NC + 2 + 1 + 4 + 1; Pchi = pr(chi); G = np.zeros((NX, NX))
for lo in range(0, NR, CH):
    hi = min(NR, lo + CH); T = rows(lo, hi); Y = np.concatenate([np.load(f'{AD}/Y_blk_{ib:03d}.npy', mmap_mode='r')[lo:hi] for ib in range(NBLK)], 1)[:, 1:1 + NC].astype(np.float64)
    X = np.concatenate([(1 - cc) * T + Y - Pp[lo:hi, None] * e_a[None], Pk1[lo:hi, None], Pk2[lo:hi, None], Pr2[lo:hi, None], NULL[lo:hi], Pchi[lo:hi, None]], 1) * np.sqrt(W[lo:hi])[:, None]
    G += X.T @ X
np.save(f'{AD}/D_gram.npy', G); tg = np.arange(NC + 2); rr_i = NC + 2; nul = np.arange(NC + 3, NC + 7); ci = NC + 7
Gtt = G[np.ix_(tg, tg)]; sc = np.diag(Gtt).copy(); live = sc > 1e-24 * sc.max(); d = np.where(live, 1 / np.sqrt(np.where(live, sc, 1.0)), 0.0)
ev, V_ = np.linalg.eigh(Gtt * d[:, None] * d[None]); keep = ev > 1e-10 * ev.max(); Pinv = (V_[:, keep] / ev[keep]) @ V_[:, keep].T * d[:, None] * d[None]
def share(q): g = G[tg, q]; return float(g @ Pinv @ g / G[q, q])
fv = np.r_[f_flat, 0.0, 0.0]; hres = float(fv @ G[np.ix_(tg, tg)] @ fv - 2 * 18 * fv @ G[tg, ci] + 324 * G[ci, ci]); res = dict(homogeneity_residual_rel=hres / (324 * G[ci, ci]), b=[B1, B2], E1=E1, E2=E2, E_chi=Ech, sign=SIGN, r2_norm2=float(G[rr_i, rr_i]), r2_norm2_fullspace=dot(r2, r2), tangent_rank=int(keep.sum()), tangent_dim=len(tg), dead=int((~live).sum()),
           tangent_share_second_step=share(rr_i), null_tangent_share=[share(q) for q in nul], sector_dim_orbit_reps=NR, host=os.uname().nodename)
json.dump(res, open(f'{RUN}/et6d_results.json', 'w'), indent=1); log('RESULT', json.dumps(res))

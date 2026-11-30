#!/usr/bin/env python3
"""exact_loc6.py OUTDIR [NX] : STORAGE_PROBLEM.md 'EXACT-GS SIGN LOCALITY, REGISTERED'. 6x6, CPU. Sign AND amplitude from the exact psi0 (psi0_6x6_table.npz, 'amp' by orbit rep).
Variants: exact = sign(psi0)|psi0| (consistent pair, E_L const so D = 0 by construction); marsh = Marshall sign x |psi0| (inconsistent control).
Draws: NX x with probability n psi0^2 (seed 20261130 = c6_loc), all active p, y = x^p.  Geometry/backend as loc6_generic.py (imports loc_core.Geom/torus_dist, shared, unmodified).
Flip fraction by d (b active in x and y, d = DIST[p,b]): (u) pooled over all (x,p,b); (x) mean over x of the per-x fraction (each draw one vote); (b1) weighted |H_b| |psi(x^b)/psi(x)|
 (x already ~ psi^2, so this is |H_b psi(x^b) psi(x)| in the psi^2 measure); (b2) literal |H_b psi(x^b) psi(x)| on top of the psi^2 draw (double weight, heavy tail).
Per-bond term change dt_b = t_b(y) - t_b(x) (t_b = H_b s s' psi(.^b)/psi(.)): rms over (x,p,b at distance d) of dt_b, all bonds b counted (inactive terms are 0); d = 0 also gets the diagonal change separately.
Far part R_d0 = sum_{d(b,p) > d0} T_b, T_b = dt_b + diagonal change; rms R_d0 = sqrt(E_x mean_p R^2), |alpha| rms with alpha = -0.121589."""
import os, sys, json, time, hashlib
import numpy as np
from multiprocessing import Pool
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'experiments', 'stall_6x6'))
import bond_split as BS
import st6_sector as SS
import loc_core as LC
OUT = sys.argv[1]; NX = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
SEED = 20261130; NPROC = int(os.environ.get('LOC_NPROC', '4')); XCH = 100
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'; POUT = f'{SC}/cycle6f_store/map0/p_out.npy'
REPS = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
ALPHA = -0.121589
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
perms = SS.space_group(); NG = perms.shape[0]; assert NG == 288
TT = np.ascontiguousarray(SS.byte_tables(perms).transpose(1, 2, 0))
FULL = np.uint64((1 << 36) - 1); MK = SS.MASKS; BI = SS.BI.astype(np.int64); BJ = SS.BJ.astype(np.int64); NB = len(MK); assert NB == 144
JW = BS.JW; assert np.array_equal(JW, SS.JB)
GEO = LC.Geom(JW, LC.torus_dist(6, BI, BJ)); NDB = GEO.NDB
def images(x):
    img = TT[0][(x & np.uint64(255)).astype(np.intp)]
    for b in range(1, 5): img |= TT[b][((x >> np.uint64(8 * b)) & np.uint64(255)).astype(np.intp)]
    return img
def canon_min(x):
    out = np.empty(x.shape[0], np.uint64)
    for i in range(0, x.shape[0], 8192):
        img = images(x[i:i + 8192]); out[i:i + 8192] = np.minimum(img.min(1), FULL ^ img.max(1))
    return out
REPSA = None; LA = None; SG = None; T1 = T2 = None
def rep_index(x):
    f = x.ravel(); u, inv = np.unique(f, return_inverse=True); m = canon_min(u); idx = np.minimum(np.searchsorted(REPSA, m), len(REPSA) - 1)
    assert (REPSA[idx] == m).all(), 'rep not in table'; return idx[inv].reshape(x.shape).astype(np.int64)
def expand(reps, g, flip):
    img = TT[0][(reps & np.uint64(255)).astype(np.intp), g]
    for b in range(1, 5): img |= TT[b][((reps >> np.uint64(8 * b)) & np.uint64(255)).astype(np.intp), g]
    return np.where(flip, img ^ FULL, img)
class Backend6:
    broken = False
    def anti(self, C): return (((C[:, None] >> BI.astype(np.uint64)[None, :]) ^ (C[:, None] >> BJ.astype(np.uint64)[None, :])) & np.uint64(1)).astype(bool)
    def swap(self, C, p): return C ^ MK[p]
    def ev(self, C, act):
        rc = rep_index(C); n = len(C); rb = np.zeros((n, NB), np.int64); rb[act] = rep_index((C[:, None] ^ MK[None, :])[act])
        sgp = np.where(act, (1.0 if self.broken else SG[rb] * SG[rc][:, None]), 0.0); lr = np.where(act, LA[rb] - LA[rc][:, None], 0.0); return sgp, lr, LA[rc]
    def EL_direct(self, C):
        idx = rep_index(C); u, inv = np.unique(idx, return_inverse=True); res = np.empty(len(u))
        for i in range(0, len(u), 50000):
            ii = u[i:i + 50000]; t = np.concatenate([T1[ii], T2[ii]], 1); va = t >= 0; tt = np.where(va, t, 0)
            d0 = 27.0 - 0.5 * (va * JW[None, :]).sum(1); r = np.exp(LA[tt] - LA[ii][:, None]); sg = SG[ii][:, None] * SG[tt]
            res[i:i + 50000] = d0 + np.where(va, GEO.HW[None, :] * sg * r, 0.0).sum(1)
        return res[inv]
def chunk_terms(xs, be):
    G = GEO; X = len(xs); ax = be.anti(xs); xi, p = np.nonzero(ax); P = len(xi)
    y = be.swap(xs[xi], p); ay = be.anti(y); sgx, lrx, lAx = be.ev(xs, ax); sgy, lry, _ = be.ev(y, ay)
    axp = ax[xi]; sgxp = sgx[xi]; ex = np.exp(lrx[xi])
    tx = np.where(axp, G.HW[None, :] * sgxp * ex, 0.0); ty = np.where(ay, G.HW[None, :] * sgy * np.exp(lry), 0.0)
    dg = G.JW[None, :] * (0.25 - 0.5 * ay) - G.JW[None, :] * (0.25 - 0.5 * axp); dt = ty - tx; Tb = dg + dt; Dl = Tb.sum(1); dd = G.DIST[p]
    both = axp & ay; flip = both & (sgxp != sgy)
    W1 = np.where(both, G.HW[None, :] * ex, 0.0); W2 = W1 * np.exp(lAx[xi])[:, None] ** 2 * 1.0   # |H| |psi(x^b)||psi(x)| = |H| ratio psi(x)^2
    Td = np.stack([np.where(dd == d, Tb, 0.0).sum(1) for d in range(NDB)], 1); R = np.cumsum(Td[:, ::-1], 1)[:, ::-1]
    bc = lambda m, w=None: np.stack([np.bincount(xi, weights=(np.where(m & (dd == d), 1.0 if w is None else w, 0.0).sum(1)), minlength=X) for d in range(NDB)])   # (NDB, X)
    out = dict(npairs=np.bincount(xi, minlength=X).astype(np.int64), sumD=np.bincount(xi, weights=Dl, minlength=X), sumD2=np.bincount(xi, weights=Dl ** 2, minlength=X),
               sumR2=np.stack([np.bincount(xi, weights=(R[:, d0 + 1] if d0 + 1 < NDB else np.zeros(P)) ** 2, minlength=X) for d0 in range(NDB - 1)]),
               sumTd2=np.stack([np.bincount(xi, weights=Td[:, d] ** 2, minlength=X) for d in range(NDB)]),
               sumdt2=np.stack([np.bincount(xi, weights=np.where(dd == d, dt, 0.0).__pow__(2).sum(1), minlength=X) for d in range(NDB)]), nbond=bc(np.ones_like(both)),
               sumdiag2=np.bincount(xi, weights=(dg ** 2).sum(1), minlength=X),
               nboth=bc(both), nflip=bc(flip), w1both=bc(both, W1), w1flip=bc(flip, W1), w2both=bc(both, W2), w2flip=bc(flip, W2), maxabsD=float(np.abs(Dl).max()))
    Dt = be.EL_direct(y) - be.EL_direct(xs)[xi]; out['known_err'] = float(np.abs(Dl - Dt).max()); out['known_scale'] = float(np.abs(Dt).max())
    return out
def init(la, s):
    global REPSA, T1, T2, LA, SG
    REPSA = np.load(REPS)['reps']; T1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); T2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); LA = la; SG = s
def chunk(xs): return chunk_terms(xs, Backend6())
def agg(outs, brng):
    cat = lambda k: np.concatenate([o[k] for o in outs], axis=-1); np_ = cat('npairs'); NX_ = len(np_); assert (np_ > 0).all()
    D2x = cat('sumD2') / np_; ED2 = float(D2x.mean()); R2 = cat('sumR2') / np_; Td2 = cat('sumTd2') / np_
    nb = cat('nbond').sum(1); sdt = cat('sumdt2').sum(1); both = cat('nboth'); fl = cat('nflip')
    with np.errstate(invalid='ignore', divide='ignore'):
        fx = np.where(both > 0, fl / np.maximum(both, 1), np.nan)
        res = dict(NX=NX_, pairs_total=int(np_.sum()), rms_D=float(np.sqrt(ED2)), max_abs_D=max(o['maxabsD'] for o in outs), known_max_err=max(o['known_err'] for o in outs),
                   known_max_abs_D_direct=max(o['known_scale'] for o in outs),
                   flip_unweighted=[float(fl[d].sum() / max(1, both[d].sum())) for d in range(NDB)], flip_xdraw=[float(np.nanmean(fx[d])) for d in range(NDB)],
                   flip_bondw1=[float(cat('w1flip')[d].sum() / max(1e-300, cat('w1both')[d].sum())) for d in range(NDB)], flip_bondw2=[float(cat('w2flip')[d].sum() / max(1e-300, cat('w2both')[d].sum())) for d in range(NDB)],
                   count_both_by_d=[int(both[d].sum()) for d in range(NDB)], count_flip_by_d=[int(fl[d].sum()) for d in range(NDB)],
                   rms_dt_per_bond_by_d=[float(np.sqrt(sdt[d] / nb[d])) for d in range(NDB)], rms_dg_per_bond_d0=float(np.sqrt(cat('sumdiag2').sum() / nb[0])),
                   rms_shell_sum_T_by_d=[float(np.sqrt(Td2[d].mean())) for d in range(NDB)], far={})
    for d0 in range(NDB - 1):
        ER2 = float(R2[d0].mean()); bs = []
        for _ in range(100):
            ii = brng.integers(0, NX_, NX_); bs.append(1 - R2[d0][ii].mean() / D2x[ii].mean())
        res['far'][d0] = dict(rms_far=float(np.sqrt(ER2)), alpha_rms_far=abs(ALPHA) * float(np.sqrt(ER2)), S=(1 - ER2 / ED2) if ED2 > 0 else None)
    return res
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); z = np.load(REPS); REPSA = z['reps']; amp = z['amp'].astype(np.float64); D = len(REPSA); E0z = float(z['E0']); assert D == 15804956 and (amp != 0).all()
    n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); p = np.load(POUT).astype(np.float64); w0 = n * amp ** 2; w0 /= w0.sum()
    # ---- E check: E = sum n psi (H psi) / sum n psi^2 from the nb tables (no division by psi), same ordering as c6 tables
    T1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); T2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); num = 0.0; res2 = 0.0; Hpsi_sq = 0.0
    for i in range(0, D if not os.environ.get('LOC_SKIPE') else 0, 200000):
        ii = np.arange(i, min(D, i + 200000)); t = np.concatenate([T1[ii], T2[ii]], 1); va = t >= 0; tt = np.where(va, t, 0)
        d0 = 27.0 - 0.5 * (va * JW[None, :]).sum(1); Hp = d0 * amp[ii] + np.where(va, GEO.HW[None, :] * amp[tt], 0.0).sum(1)
        num += float((n[ii] * amp[ii] * Hp).sum()); res2 += float((n[ii] * (Hp - BS.E0 * amp[ii]) ** 2).sum()); Hpsi_sq += float((n[ii] * Hp ** 2).sum())
    nrm = float((n * amp ** 2).sum()); Echeck = num / nrm if not os.environ.get('LOC_SKIPE') else BS.E0
    res = dict(NX=NX, seed=SEED, E_table=Echeck, E0_BS=BS.E0, E0_npz=E0z, E_minus_BS_E0=Echeck - BS.E0, residual_norm=float(np.sqrt(res2 / nrm)), norm_psi_n=nrm, n_neg=int((amp < 0).sum()), amp_min_abs=float(np.abs(amp).min()), amp_max_abs=float(np.abs(amp).max()),
               p_out_corr=float(np.corrcoef(np.abs(amp), p)[0, 1]) if False else None)
    log(f'E = {Echeck:.12f} BS.E0 {BS.E0:.12f} diff {Echeck - BS.E0:.3e} residual {res["residual_norm"]:.3e}')
    assert abs(Echeck - BS.E0) < 1e-10 or os.environ.get('LOC_NOASSERT'), 'E0 CHECK FAILED'
    MA = np.uint64(sum(1 << (x_ + 6 * y_) for y_ in range(6) for x_ in range(6) if (x_ + y_) % 2 == 0)); SM = np.where(np.bitwise_count(REPSA & MA) % 2 == 0, 1.0, -1.0)
    SGn = np.sign(amp); la = np.log(np.abs(amp)); res['sign_agreement_psi0_vs_Marshall_weighted'] = float((w0 * (SGn == SM)).sum()); res['sign_agreement_psi0_vs_Marshall_orbits'] = float((SGn == SM).mean())
    drng = np.random.default_rng(SEED); ridx = drng.choice(D, size=NX, p=w0); g = drng.integers(0, NG, NX); fl = drng.random(NX) < 0.5
    xs = expand(REPSA[ridx], g, fl); assert (rep_index(xs) == ridx).all(); res['n_distinct_reps_drawn'] = int(len(np.unique(ridx))); log(f'drew {NX} x ~ n psi0^2 (seed {SEED}), {res["n_distinct_reps_drawn"]} distinct')
    res['variants'] = {}; brng = np.random.default_rng(3)
    for nm, s in (('exact', SGn), ('marsh', SM)):
        jobs = [xs[i:i + XCH] for i in range(0, NX, XCH)]; outs = []
        with Pool(NPROC, initializer=init, initargs=(la, s)) as pool:
            for k, o in enumerate(pool.imap(chunk, jobs)):
                outs.append(o)
                if k % 10 == 0: log(f'{nm} chunks {k + 1}/{len(jobs)}')
        res['variants'][nm] = agg(outs, brng); a = res['variants'][nm]; log(f'{nm}: rms D {a["rms_D"]:.4g} max|D| {a["max_abs_D"]:.3e} known err {a["known_max_err"]:.2e} flip_bondw1 ' + ' '.join(f'{v:.4f}' for v in a['flip_bondw1']))
    init(la, SGn); be = Backend6(); be.broken = True; ob = chunk_terms(xs[:200], be); res['broken_known_err'] = ob['known_err']; res['broken_max_abs_D'] = ob['maxabsD']; log(f'broken (sign products := 1) known-case error {ob["known_err"]:.3e}')
    res['sec'] = time.time() - T0; res['status'] = 'DONE'; json.dump(res, open(f'{OUT}/result.json', 'w'), indent=1, default=float)
    a = res['variants']['exact']; log(f'VERDICT_EXACTLOC DONE dE0 {Echeck - BS.E0:.3e} maxD {a["max_abs_D"]:.3e} known_err {a["known_max_err"]:.3e} broken {ob["known_err"]:.3e}')

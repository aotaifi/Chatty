#!/usr/bin/env python3
"""loc6_generic.py OUTDIR [NX] : 6x6 KNOWN CASE of the generic locality routine (loc_core.py) on the c6_loc tables under S_R1, amplitudes chi_0 and start (0.92 chi_0).
Same draws as loc_step.py (seed 20261130).  Backend: sign s = S_R1[rep], ln A = table[rep], configs = uint64 words (bit i = site x + 6y), amplitudes by canonical orbit rep.
Compares with c6_loc/result.json and c6_loc/diag/result.json (S, flip fractions, rms D, share_T2_by_distance) and with loc_step.py rerun if given (--ref)."""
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
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
SR1 = f'{SC}/cycle5_r1/S_R1.npy'; CHI0 = f'{SC}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'; POUT = f'{SC}/cycle6f_store/map0/p_out.npy'
START = f'{SC}/c6_tol2/sr1/lam0.92/start.npy'; RMJ = f'{SC}/c6_tol2/sr1/lam0.92/map/round_map.json'
REPS = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
ALPHA_CHI0 = -0.121589
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
perms = SS.space_group(); NG = perms.shape[0]; assert NG == 288
TT = np.ascontiguousarray(SS.byte_tables(perms).transpose(1, 2, 0))
FULL = np.uint64((1 << 36) - 1); MK = SS.MASKS; BI = SS.BI.astype(np.int64); BJ = SS.BJ.astype(np.int64); NB = len(MK); assert NB == 144
JW = BS.JW; assert np.array_equal(JW, SS.JB)
GEO = LC.Geom(JW, LC.torus_dist(6, BI, BJ))
def images(x):
    img = TT[0][(x & np.uint64(255)).astype(np.intp)]
    for b in range(1, 5): img |= TT[b][((x >> np.uint64(8 * b)) & np.uint64(255)).astype(np.intp)]
    return img
def canon_min(x):
    out = np.empty(x.shape[0], np.uint64)
    for i in range(0, x.shape[0], 8192):
        img = images(x[i:i + 8192]); out[i:i + 8192] = np.minimum(img.min(1), FULL ^ img.max(1))
    return out
REPSA = None; LA = None; SG = None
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
        sgp = np.where(act, (1.0 if self.broken else SG[rb] * SG[rc][:, None]), 0.0); lr = np.where(act, LA[rb] - LA[rc][:, None], 0.0); return sgp, lr
    def EL_direct(self, C):                                           # E_L from the nb tables rows of the reps (independent of ev)
        idx = rep_index(C); out = np.empty(len(idx)); u, inv = np.unique(idx, return_inverse=True); res = np.empty(len(u))
        for i in range(0, len(u), 50000):
            ii = u[i:i + 50000]; t = np.concatenate([T1[ii], T2[ii]], 1); va = t >= 0; tt = np.where(va, t, 0)
            d0 = 27.0 - 0.5 * (va * JW[None, :]).sum(1); r = np.exp(LA[tt] - LA[ii][:, None]); sg = SG[ii][:, None] * SG[tt]
            res[i:i + 50000] = d0 + np.where(va, GEO.HW[None, :] * sg * r, 0.0).sum(1)
        return res[inv]
T1 = T2 = None
def init(la, s):
    global REPSA, T1, T2, LA, SG
    REPSA = np.load(REPS)['reps']; T1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); T2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); LA = la; SG = s
def chunk(a):
    xs, la_id = a; return LC.chunk_terms(xs, Backend6(), GEO, known=True)
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    SGn = np.load(SR1).astype(np.float64); REPSA = np.load(REPS)['reps']; D = len(REPSA)
    assert md5(SR1) == 'ecb4b8b5c2f6f08a56ac0c602685387a' and md5(CHI0) == '4db4075d9b02720ca464b4fc3628c15e' and md5(POUT) == 'be781e279ee733ee85171b1adb53e71d' and D == 15804956
    n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); p = np.load(POUT).astype(np.float64); w = n * p * p
    chi0 = np.load(CHI0).astype(np.float64); start = np.load(START).astype(np.float64); al_start = round(float(json.load(open(RMJ))['alpha_start']), 6)
    drng = np.random.default_rng(SEED); ridx = drng.choice(D, size=NX, p=w / w.sum()); g = drng.integers(0, NG, NX); fl = drng.random(NX) < 0.5
    xs = expand(REPSA[ridx], g, fl); log(f'drew {NX} x')
    res = dict(NX=NX, seed=SEED, backend='loc_core generic + 6x6 table backend (loc6_generic.py)', amplitudes={})
    brng = np.random.default_rng(3)
    for nm, la, alpha in (('chi0', chi0, ALPHA_CHI0), ('start', start, al_start)):
        jobs = [(xs[i:i + XCH], nm) for i in range(0, NX, XCH)]; outs = []
        with Pool(NPROC, initializer=init, initargs=(la, SGn)) as pool:
            for k, o in enumerate(pool.imap(chunk, jobs)):
                outs.append(o)
                if k % 10 == 0: log(f'{nm} chunks {k + 1}/{len(jobs)}')
        res['amplitudes'][nm] = LC.aggregate(outs, GEO, alpha, brng); a = res['amplitudes'][nm]
        log(f'{nm}: rms D {a["rms_D"]:.5g} known err {a["known_max_err"]:.2e} ' + ' '.join(f'S({d})={a["d0"][d]["S"]:.4f}' for d in range(4)))
    init(chi0, SGn); be = Backend6(); be.broken = True; ob = LC.chunk_terms(xs[:200], be, GEO, known=True); res['broken_known_err'] = ob['known_err']; log(f'broken (sign products := 1) known-case error {ob["known_err"]:.3e}')
    res['sec'] = time.time() - T0; res['status'] = 'DONE'
    json.dump(res, open(f'{OUT}/result.json', 'w'), indent=1, default=float)
    log('VERDICT_LOC6 DONE')

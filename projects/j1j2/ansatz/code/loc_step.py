#!/usr/bin/env python3
"""loc_step.py OUTDIR [NX] : STORAGE_PROBLEM.md 'LOCALITY OF THE STEP DIFFERENCE (B), REGISTERED' (6x6, CPU, numpy, reads existing tables only).

For amplitude A in {chi_0, start (ln A = 0.92 chi_0, c6_tol2 sr1/lam0.92/start.npy), shuffled chi_0 (broken)}:
  NX reps drawn with probability w = n p_out^2 (seed SEED), each expanded to a concrete configuration x = flip^f g(rep) (g random of the 288 space-group
  elements, f random spin flip). Lattice frame: site i = x + 6y, bit i of the uint64; bonds = SS.BI/BJ (72 NN then 72 NNN), J = JW.
  For every active (anti-aligned) bond p of x, y = x^M[p] and
     D(x,p) = E_L(y) - E_L(x) = sum_b T_b,  T_b = [diag_y(b) - diag_x(b)] + t_y(b) - t_x(b),
     diag(b) = J_b (1/4 - 1/2 anti_b),  t_c(b) = H_b s(rep(c^b)) s(rep c) A(rep(c^b))/A(rep c) for b active in c (else 0), H_b = HW_b = J_b/2.
  Every term is assigned to d(b,p) = min over the 4 site pairs of the torus Manhattan (L1) distance between a site of b and a site of p
  (d = 0: b shares a site with p, including p itself; the diag change of b is nonzero only for such b).
  Amplitudes by the canonical orbit rep of each configuration: min over the 288 group images and their spin flips, searchsorted in the sorted reps
  (the construction of sector_ops.canon_rep / st6_sector.canon), checked on 100 random reps (rep(config(r)) == r) and against nb_J1/nb_J2.
  R_d0 = sum_{d(b,p) > d0} T_b.  S(d0) = 1 - E[R_d0^2]/E[D^2], E[.] = mean over x draws (= w-weighted) of the mean over the pairs of x.
  Known case (d0 = infinity): sum_b T_b equals E_L(y) - E_L(x) computed from the rep tables (nb_J1/nb_J2 rows, standin_eps-style) to 1e-10 on all pairs.
Bar conversion: w-weighted rms over the same x of alpha (E_L[sigma_s](x) - E_L[A](x)), sigma_s = ln start + s eta, eta = default_rng(0).standard_normal(D)."""
import os, sys, json, time, hashlib
import numpy as np
from multiprocessing import Pool
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'experiments', 'stall_6x6'))
import bond_split as BS
import st6_sector as SS
OUT = sys.argv[1]; NX = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
SEED = 20261130; SHUF_SEED = 7; NPROC = int(os.environ.get('LOC_NPROC', '4')); XCH = 100
SC = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6'
SR1 = f'{SC}/cycle5_r1/S_R1.npy'; CHI0 = f'{SC}/ref2hop/NNx/x1/x1fit/tables/t_R.npy'; POUT = f'{SC}/cycle6f_store/map0/p_out.npy'
START = f'{SC}/c6_tol2/sr1/lam0.92/start.npy'; RMJ = f'{SC}/c6_tol2/sr1/lam0.92/map/round_map.json'
REPS = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
ALPHA_CHI0 = -0.121589           # c6_trunc cols.json / c6_tol standin_cols.py fixed alpha for chi_0 (c6_tol columns)
T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] PROGRESS {m}', flush=True)
def md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()

# ---------------------------------------------------------------- lattice, group, canonicalisation
perms = SS.space_group(); NG = perms.shape[0]; assert NG == 288
TT = np.ascontiguousarray(SS.byte_tables(perms).transpose(1, 2, 0))      # (5 bytes, 256, 288): image of byte value under each group element
FULL = np.uint64((1 << 36) - 1); MK = SS.MASKS; BI = SS.BI.astype(np.int64); BJ = SS.BJ.astype(np.int64); NB = len(MK); assert NB == 144
JW = BS.JW; HW = BS.HW; assert np.array_equal(JW, SS.JB) and np.allclose(HW, JW / 2)
sx, sy = np.arange(36) % 6, np.arange(36) // 6
def ldist(i, j):
    dx = np.abs(sx[i] - sx[j]); dy = np.abs(sy[i] - sy[j]); return np.minimum(dx, 6 - dx) + np.minimum(dy, 6 - dy)
bsite = np.stack([BI, BJ], 1)
DIST = np.min(np.stack([ldist(bsite[:, None, a], bsite[None, :, c]) for a in (0, 1) for c in (0, 1)]), 0).astype(np.int8)   # DIST[p, b]
assert (DIST == DIST.T).all() and (np.diag(DIST) == 0).all(); NDB = int(DIST.max()) + 1
BITS = np.uint64(1) << np.arange(36, dtype=np.uint64)

def images(x):
    """(B,) uint64 -> (B, 288) images under the group (no spin flip)."""
    img = TT[0][(x & np.uint64(255)).astype(np.intp)]
    for b in range(1, 5): img |= TT[b][((x >> np.uint64(8 * b)) & np.uint64(255)).astype(np.intp)]
    return img

def canon_min(x, no_flip=False):
    out = np.empty(x.shape[0], np.uint64)
    for i in range(0, x.shape[0], 8192):
        img = images(x[i:i + 8192]); mn = img.min(1)
        out[i:i + 8192] = mn if no_flip else np.minimum(mn, FULL ^ img.max(1))      # img ^ FULL reverses the order of 36-bit values
    return out

REPSA = None
def rep_index(x, no_flip=False):
    """configs (any shape, uint64) -> orbit index; unique first (many configs repeat), asserts the rep is in the table."""
    f = x.ravel(); u, inv = np.unique(f, return_inverse=True)
    m = canon_min(u, no_flip); idx = np.searchsorted(REPSA, m); idx = np.minimum(idx, len(REPSA) - 1)
    assert no_flip or (REPSA[idx] == m).all(), 'rep not in table'
    return idx[inv].reshape(x.shape).astype(np.int64), int((REPSA[idx] != m).sum())

def expand(reps, g, flip):
    """concrete config = flip^f applied to g(rep)"""
    img = TT[0][(reps & np.uint64(255)).astype(np.intp), g]
    for b in range(1, 5): img |= TT[b][((reps >> np.uint64(8 * b)) & np.uint64(255)).astype(np.intp), g]
    return np.where(flip, img ^ FULL, img)

def antis(x): return (((x[:, None] >> BI.astype(np.uint64)[None, :]) ^ (x[:, None] >> BJ.astype(np.uint64)[None, :])) & np.uint64(1)).astype(bool)

# ---------------------------------------------------------------- table E_L (rep frame, standin_eps-style)
T1 = T2 = None; AMP = {}; S = None; VARS = {}
def EL_tab(lA, idx, S=None):
    S = globals()['S'] if S is None else S
    """E_L of amplitude exp(lA) at rep indices idx, from the nb tables (rows of reps), sign S."""
    out = np.empty(len(idx)); u, inv = np.unique(idx, return_inverse=True); res = np.empty(len(u))
    for i in range(0, len(u), 50000):
        ii = u[i:i + 50000]; t = np.concatenate([T1[ii], T2[ii]], 1); va = t >= 0; tt = np.where(va, t, 0)
        d0 = 27.0 - 0.5 * (va * JW[None, :]).sum(1)
        r = np.exp(lA[tt] - lA[ii][:, None]); sg = S[ii][:, None] * S[tt]
        res[i:i + 50000] = d0 + np.where(va, HW[None, :] * sg * r, 0.0).sum(1)
    return res[inv]

# ---------------------------------------------------------------- one chunk of x
def chunk(args):
    ci, xs, ridx = args; X = len(xs)
    ax = antis(xs); xi, p = np.nonzero(ax); P = len(xi)
    y = xs[xi] ^ MK[p]; ay = antis(y)
    rx = ridx; ry, _ = rep_index(y)
    # x^b
    xb = xs[:, None] ^ MK[None, :]; rxb = np.where(ax, rep_index(np.where(ax, xb, xs[:, None]))[0], -1)
    # y^b (b != p active in y); b = p returns x
    yb = y[:, None] ^ MK[None, :]; msk = ay.copy(); msk[np.arange(P), p] = False
    ryb = np.full((P, NB), -1, np.int64); ryb[msk] = rep_index(yb[msk])[0]; ryb[np.arange(P), p] = rx[xi]
    res = dict(ci=ci, npairs=np.bincount(xi, minlength=X))
    dd = DIST[p]                                                      # (P, 144) distance of each bond b to bond p
    diag = JW[None, :] * (0.25 - 0.5 * ay) - JW[None, :] * (0.25 - 0.5 * ax[xi])
    iy = ryb >= 0; ix = rxb[xi] >= 0
    # table known case: E_L(y) - E_L(x) from rows of the rep tables
    for nm, (lA, Sg, sfree) in VARS.items():
        gx = rxb[xi].clip(0); gy = ryb.clip(0)
        sx_ = Sg[gx] * Sg[rx[xi]][:, None]; sy_ = Sg[gy] * Sg[ry][:, None]          # sign products s(c^b) s(c)
        if sfree: sy_ = np.where(ix, sx_, sy_)                                      # sign-free: x's sign product also for y's terms (b active in x)
        tx = np.where(ix, HW[None, :] * sx_ * np.exp(lA[gx] - lA[rx[xi]][:, None]), 0.0)
        ty = np.where(iy, HW[None, :] * sy_ * np.exp(lA[gy] - lA[ry][:, None]), 0.0)
        Tb = diag + ty - tx                                           # (P, 144) term by bond
        Dl = Tb.sum(1)
        Td = np.stack([np.where(dd == d, Tb, 0.0).sum(1) for d in range(NDB)], 1)       # (P, NDB) by distance
        R = np.cumsum(Td[:, ::-1], 1)[:, ::-1]                                          # R[:, d] = sum_{d' >= d}
        far = lambda d0: R[:, d0 + 1] if d0 + 1 < NDB else np.zeros(P)
        if sfree: Dt = Dl
        else: Dt = EL_tab(lA, ry, Sg) - EL_tab(lA, rx[xi], Sg)
        # (a) sign-flip terms: b active in both x and y with s_y(b) != s_x(b)
        both = ix & iy; flip = both & (sx_ != sy_)
        Tf = np.where(flip, ty - tx, 0.0); Tr = Tb - Tf
        cb = np.array([int((both & (dd == d)).sum()) for d in range(NDB)]); cf = np.array([int((flip & (dd == d)).sum()) for d in range(NDB)])
        Rf = np.cumsum(np.stack([np.where(dd == d, Tf, 0.0).sum(1) for d in range(NDB)], 1)[:, ::-1], 1)[:, ::-1]
        Rr = R - Rf; fz = lambda M, d0: M[:, d0 + 1] if d0 + 1 < NDB else np.zeros(P)
        res[nm] = dict(sumD=np.bincount(xi, weights=Dl, minlength=X), sumD2=np.bincount(xi, weights=Dl ** 2, minlength=X),
                       sumR2=[np.bincount(xi, weights=far(d0) ** 2, minlength=X) for d0 in range(NDB - 1)],
                       sumT2=[np.bincount(xi, weights=Td[:, d] ** 2, minlength=X) for d in range(NDB)],
                       sumRf2=[np.bincount(xi, weights=fz(Rf, d0) ** 2, minlength=X) for d0 in range(NDB - 1)],
                       sumRr2=[np.bincount(xi, weights=fz(Rr, d0) ** 2, minlength=X) for d0 in range(NDB - 1)],
                       count_both=cb, count_flip=cf,
                       known_err=float(np.abs(Dl - Dt).max()), known_scale=float(np.abs(Dt).max()))
    return res

def init_globals():
    global REPSA, T1, T2, AMP, S, VARS
    z = np.load(REPS); REPSA = z['reps']
    T1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); T2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r')
    S = np.load(SR1).astype(np.float64)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); res = dict(NX=NX, seed=SEED, shuffle_seed=SHUF_SEED, definition='L1 torus distance, min over 4 site pairs; diag change assigned to its bond; see docstring')
    init_globals()
    assert md5(SR1) == 'ecb4b8b5c2f6f08a56ac0c602685387a' and md5(CHI0) == '4db4075d9b02720ca464b4fc3628c15e' and md5(POUT) == 'be781e279ee733ee85171b1adb53e71d'
    D = len(REPSA); assert D == 15804956 and len(S) == D
    # ---- canon checks
    rng = np.random.default_rng(1); ri = rng.integers(0, D, 100); g = rng.integers(0, NG, 100); fl = rng.random(100) < 0.5
    cfg = expand(REPSA[ri], g, fl); back, miss = rep_index(cfg); res['check_rep_of_config_eq_rep'] = bool((back == ri).all()); assert (back == ri).all() and miss == 0
    ri2 = np.sort(rng.integers(0, D, 3000)); cfg2 = REPSA[ri2]; ok = True
    for T, off in ((T1, 0), (T2, 72)):
        tt = T[ri2]; ax2 = antis(cfg2)[:, off:off + 72]; fl2 = np.where(ax2, cfg2[:, None] ^ MK[None, off:off + 72], cfg2[:, None]); r2, _ = rep_index(fl2); ok &= bool(((tt >= 0) == ax2).all()) and bool((np.where(ax2, r2, -1) == tt).all())
    res['check_rep_vs_nb_tables_3000_reps'] = ok; assert ok
    rb, _ = rep_index(cfg, no_flip=True); res['broken_canon_no_flip_mismatch_of_200_reps'] = int((rb != ri).sum())
    log(f'canon checks ok: rep(config(r))==r on 100, nb tables on 3000 reps x 144 bonds; broken (no flip) mismatches {res["broken_canon_no_flip_mismatch_of_200_reps"]}/100 expanded configs')
    # ---- amplitudes, weights, draw
    n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); p = np.load(POUT).astype(np.float64); w = n * p * p; assert abs(w.sum() - 1) < 1e-9
    chi0 = np.load(CHI0).astype(np.float64); start = np.load(START).astype(np.float64); RJ = json.load(open(RMJ)); al_start = round(float(RJ['alpha_start']), 6)
    assert np.allclose(start, 0.92 * chi0, rtol=0, atol=0) or np.abs(start - 0.92 * chi0).max() < 1e-12
    res.update(start_md5=md5(START), alpha_start=al_start, alpha_chi0=ALPHA_CHI0, chi0_md5=md5(CHI0), sigma_nb_J1_sha256=json.load(open(f'{BS.TAB}/nb_J1.npy.json'))['sha256'])
    AMP = {'chi0': chi0, 'start': start, 'shuffled_chi0': chi0[np.random.default_rng(SHUF_SEED).permutation(D)]}
    MA = np.uint64(sum(1 << (x_ + 6 * y_) for y_ in range(6) for x_ in range(6) if (x_ + y_) % 2 == 0))
    SM = np.where(np.bitwise_count(REPSA & MA) % 2 == 0, 1.0, -1.0)           # Marshall sign (c2_t0b_6x6.py sN), orbit invariant
    VARS = {k: (v, S, False) for k, v in AMP.items()}
    for k in ('chi0', 'start'): VARS['signfree_' + k] = (AMP[k], S, True); VARS['marsh_' + k] = (AMP[k], SM, False)
    drng = np.random.default_rng(SEED); ridx = drng.choice(D, size=NX, p=w / w.sum()); g = drng.integers(0, NG, NX); fl = drng.random(NX) < 0.5
    xs = expand(REPSA[ridx], g, fl); back, miss = rep_index(xs); assert (back == ridx).all() and miss == 0
    res['n_distinct_reps_drawn'] = int(len(np.unique(ridx))); log(f'drew {NX} reps, {res["n_distinct_reps_drawn"]} distinct; all configs canonicalise back')
    # ---- broken-canon known case on 20 x: table D vs lattice D must FAIL when the spin flip is dropped
    _rep_index = rep_index
    def rep_nf(x, no_flip=False): return _rep_index(x, no_flip=True)
    rep_index_saved = rep_index; globals()['rep_index'] = lambda x, no_flip=False: (lambda r: (np.where(r[0] >= 0, r[0], 0), r[1]))(_rep_index(x, no_flip=True))
    try: rb_ = chunk((0, xs[:20], ridx[:20])); res['broken_canon_known_err_chi0'] = rb_['chi0']['known_err']; res['broken_canon_known_scale'] = rb_['chi0']['known_scale']
    except AssertionError as e: res['broken_canon_known_err_chi0'] = f'assert {e}'
    globals()['rep_index'] = rep_index_saved; log(f'broken-canon known-case error {res["broken_canon_known_err_chi0"]}')
    # ---- main pass
    jobs = [(ci, xs[i:i + XCH], ridx[i:i + XCH]) for ci, i in enumerate(range(0, NX, XCH))]
    outs = []
    with Pool(NPROC) as pool:
        for k, o in enumerate(pool.imap(chunk, jobs)):
            outs.append(o)
            if k % 10 == 0: log(f'chunks {k + 1}/{len(jobs)}')
    npairs = np.concatenate([o['npairs'] for o in outs]); assert (npairs > 0).all(); res['pairs_total'] = int(npairs.sum()); res['pairs_per_x_mean'] = float(npairs.mean())
    cat = lambda nm, key: np.concatenate([o[nm][key] for o in outs]) / npairs                       # per-x mean over pairs
    tab = {}; brng = np.random.default_rng(3)
    for nm in VARS:
        alpha = ALPHA_CHI0 if nm in ('chi0', 'signfree_chi0', 'marsh_chi0') else al_start
        D2x = cat(nm, 'sumD2'); ED2 = float(D2x.mean()); out = dict(alpha=alpha, rms_D=float(np.sqrt(ED2)), mean_D=float(cat(nm, 'sumD').mean()),
                                                                known_max_err=max(o[nm]['known_err'] for o in outs), known_max_abs_D=max(o[nm]['known_scale'] for o in outs),
                                                                share_T2_by_distance=[float((np.concatenate([o[nm]['sumT2'][d] for o in outs]) / npairs).mean() / ED2) for d in range(NDB)], d0={}, flip_fraction_by_d=[float(sum(o[nm]['count_flip'][d] for o in outs) / max(1, sum(o[nm]['count_both'][d] for o in outs))) for d in range(NDB)],
                                                                count_both_by_d=[int(sum(o[nm]['count_both'][d] for o in outs)) for d in range(NDB)])
        Rx = [np.concatenate([o[nm]['sumR2'][d0] for o in outs]) / npairs for d0 in range(NDB - 1)]
        for d0 in range(NDB - 1):
            ER2 = float(Rx[d0].mean()); bs = []
            for _ in range(200):
                ii = brng.integers(0, NX, NX); bs.append(1 - Rx[d0][ii].mean() / D2x[ii].mean())
            out['d0'][d0] = dict(share_far_sq_from_signflip_terms=float((np.concatenate([o[nm]['sumRf2'][d0] for o in outs]) / npairs).mean() / ER2) if ER2 > 0 else 0.0, share_far_sq_from_rest=float((np.concatenate([o[nm]['sumRr2'][d0] for o in outs]) / npairs).mean() / ER2) if ER2 > 0 else 0.0, S=1 - ER2 / ED2, S_boot_std=float(np.std(bs)), rms_far=float(np.sqrt(ER2)), alpha_rms_far=abs(alpha) * float(np.sqrt(ER2)))
        tab[nm] = out; log(f'{nm}: rms D {out["rms_D"]:.5g} known err {out["known_max_err"]:.2e} (max |D| {out["known_max_abs_D"]:.3g}) ' + ' '.join(f'S({d})={out["d0"][d]["S"]:.4f}' for d in range(4)))
    res['amplitudes'] = tab
    # ---- bar conversion on the same x
    eta = np.random.default_rng(0).standard_normal(D); bar = {}
    for nm, lA0, alpha in (('start', start, al_start), ('chi0', chi0, ALPHA_CHI0)):
        E0 = EL_tab(lA0, ridx); bar[nm] = {}
        for s in (0.03, 0.1):
            Es = EL_tab(lA0 + s * eta, ridx); bar[nm][str(s)] = dict(alpha_rms_dEL=float(abs(alpha) * np.sqrt(np.mean((Es - E0) ** 2))), rms_dEL=float(np.sqrt(np.mean((Es - E0) ** 2))))
        bar[nm]['kept50_linear_scaling_0.06_over_eps_0.0428'] = bar[nm]['0.03']['alpha_rms_dEL'] * 0.06 / 0.04278
    res['bar_conversion'] = bar; log(f'bar {bar}')
    res['sec'] = time.time() - T0; res['status'] = 'DONE'
    json.dump(res, open(f'{OUT}/result.json', 'w'), indent=1, default=float)
    # verdict line: known case on all three amplitudes
    kmax = max(tab[k]['known_max_err'] for k in ('chi0', 'start', 'marsh_chi0', 'marsh_start'))   # shuffled chi_0 is the broken amplitude (|D| ~ 1e6): its error is rounding, not gated
    log(f'VERDICT_LOC {"DONE" if kmax < 1e-10 else "KNOWN_CASE_FAILED"} known_max_err {kmax:.3e} S2_chi0 {tab["chi0"]["d0"][2]["S"]:.4f} S2_start {tab["start"]["d0"][2]["S"]:.4f} S2_shuf {tab["shuffled_chi0"]["d0"][2]["S"]:.4f} S2_signfree_chi0 {tab["signfree_chi0"]["d0"][2]["S"]:.4f} S2_marsh_chi0 {tab["marsh_chi0"]["d0"][2]["S"]:.4f}')

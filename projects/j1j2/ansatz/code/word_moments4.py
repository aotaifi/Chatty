"""word_moments4.py: pooled operator moments to length 4 on the exact 6x6 tables (STORAGE_PROBLEM.md 'FULL CONTRACTION INPUTS (WORDS TO LENGTH 4)' as corrected
to 'POOLED MOMENTS TO LENGTH 4, REGISTERED'). CPU. Derived from word_moments.py (de2d487) and capacity_fit.py (703361e); gather(), lanc(), the D-norm cubic fit, the
5 contiguous folds, the p_2 weights, the clip and the FN grade are the 11-19 code; what is new: words of length 3 (8) and 4 (16) over {K, B}, the Gram assembled per fold
task, the broken (decade-shuffled) arm and the known-case checks.
usage: python3 word_moments4.py STAGE RUNDIR DATDIR [args]
 mom   : moments of all words over {K,B} of length 1..4 by nested pooled sparse matvecs (gather), identity checks, known cases (ii), (iii), r1*, standardised features Z -> DATDIR/Z.npy
 gram  : ARM(main|broken) FOLD [--bench N]: partial D-norm Gram of fold FOLD (pairs with x in the fold), DATDIR/gram_ARM_fFOLD.npy
 fit   : merge the Grams, cubic fits (arms L2 L3 L4 L4p shuffled_L4p, broken_L4), CV, clipped tables DATDIR/tables/t_<arm>.npy, RUNDIR/fit.json
 grade : TAG [TAG ...]: FN grade of DATDIR/tables/t_TAG.npy -> RUNDIR/grade_TAG.json
Words: name = letters outermost first; mu_w(x) = (H_c1 H_c2 .. H_cL A_0)(x)/A_0(x), K = kept-bond sum, B = blocked-bond sum (positive sums, H_K = -K, H_B = +B)."""
import os, sys, json, time, itertools
import numpy as np
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bond_split as BS
STAGE, OUT, DAT = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(OUT, exist_ok=True); os.makedirs(DAT, exist_ok=True); T0 = time.time()
NT = int(os.environ.get('NT', len(os.sched_getaffinity(0))))
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)
RL = '/scratch/a/A.Otaifi/ansatz_runs/rangelimit_6x6'; R23 = RL + '/rounds23'; OLD = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/round2/moments'
A0 = '/scratch/a/A.Otaifi/ansatz_runs/pfaffian_c/runs/c1_cplx_s1/round_1/la_table.npy'
T2P = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/round2/teacher/lA_next.npy'
CJ = 1.307; ALPHA0 = -0.1; N_ST = 4.444332e-6; N_T2 = 2.566723e-6; N_A0 = 8.683e-6
n = np.load(f'{BS.CSRD}/norb.npy').astype(np.float64); s = np.load(BS.S2).astype(np.float64); D = len(n); assert n.sum() == 9075135300
lB = np.load(A0).astype(np.float64); assert lB.shape == (D,) and np.isfinite(lB).all()
t1 = np.load(f'{BS.TAB}/nb_J1.npy', mmap_mode='r'); t2 = np.load(f'{BS.TAB}/nb_J2.npy', mmap_mode='r'); HW = BS.HW; JW = BS.JW; RS = 32768
L3W = [''.join(p) for p in itertools.product('KB', repeat=3)]; L4W = [''.join(p) for p in itertools.product('KB', repeat=4)]
NAMES = ['mu_H', 'mu_K', 'mu_B', 'lnB', 'mu_KH', 'mu_BH', 'mu_KK', 'mu_BB'] + ['w_' + w for w in L3W] + ['w_' + w for w in L4W] + ['r1star']
NFE_ALL = len(NAMES); assert NFE_ALL == 33
SETS = {'L2': list(range(8)), 'L3': list(range(16)), 'L4': list(range(32)), 'L4p': list(range(33))}
NF = 5; fold_of = np.minimum((np.arange(D) * NF) // D, NF - 1)

def mono(nfe): return [()] + [c for d in (1, 2, 3) for c in itertools.combinations_with_replacement(range(nfe), d)]
def poly_idx(MONO):
    I = np.array([c[0] + 1 if len(c) > 0 else 0 for c in MONO]); J = np.array([c[1] + 1 if len(c) > 1 else 0 for c in MONO]); K_ = np.array([c[2] + 1 if len(c) > 2 else 0 for c in MONO]); return I, J, K_
def poly_fn(MONO):
    I, J, K_ = poly_idx(MONO); nfe = max(max(c) for c in MONO if c) + 1
    def poly(Zi):
        E = np.empty((Zi.shape[0], nfe + 1)); E[:, 0] = 1.0; E[:, 1:] = Zi; P = E[:, I]; P *= E[:, J]; P *= E[:, K_]; return P
    return poly

def gather(vals, nt=None, rows=None):
    """for each x: sum over kept / blocked bonds of HW * B(y)/B(x) * vals[y] (vals None -> 1); returns (kept, blocked, Hxx). Chunks run in a thread pool (disjoint output slices)."""
    K_ = np.empty(D); B_ = np.empty(D); H_ = np.empty(D)
    def work(i0):
        i1 = min(D, i0 + RS); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
        ss = s[i0:i1, None] * s[tt]; blk = va & (ss > 0); kpt = va & (ss < 0); H_[i0:i1] = 27.0 - 0.5 * (va * JW[None, :]).sum(1)
        ratio = np.exp(np.clip(lB[tt] - lB[i0:i1, None], -700, 700)) * HW
        if vals is not None: ratio = ratio * vals[tt]
        K_[i0:i1] = (kpt * ratio).sum(1); B_[i0:i1] = (blk * ratio).sum(1)
    starts = list(range(0, D, RS)) if rows is None else list(range(0, rows * RS, RS))
    with ThreadPoolExecutor(nt or NT) as ex: list(ex.map(work, starts))
    return K_, B_, H_

if STAGE == 'mom':
    import delta0 as D0M
    K, Vm, D0 = BS.build(n, s); log('built'); sn = np.sqrt(n)
    def Hmag(b): return D0 * b + Vm @ b - (K @ (sn * b)) / sn
    a = np.exp(lB - lB.max()); HA = Hmag(a); EL = HA / a; w = n * a * a; E = float((w * EL).sum() / w.sum()); assert np.isfinite(EL).all()
    muH = EL; log(f'E_L[B]: E (abs) {E:.9f}  (E-E0)/site {(E - BS.E0) / BS.NS:.6e}; muH range {muH.min():.4g} {muH.max():.4g}; threads {NT}')
    cost = []
    def timed(label, nin, vals):
        t = time.time(); r = gather(vals); dt = time.time() - t; cost.append(dict(op=label, input=nin, matvecs=1, words_out=2, sec_wall=dt, threads=NT, thread_sec=dt * NT)); log(f'gather {label}: {dt:.0f}s wall ({NT} threads)'); return r
    W = {}
    W['K'], W['B'], Hxx = timed('length-1 (K,B)', 'ones', None)
    ident = np.abs(muH - (Hxx + W['B'] - W['K'])); rel = ident / np.maximum(1.0, np.abs(muH))
    log(f'IDENTITY mu_H vs Hxx + mu_B - mu_K: max|diff| {ident.max():.3e} (row {ident.argmax()}), max rel {rel.max():.3e}, median {np.median(ident):.3e}; D0 vs Hxx max {np.abs(D0 - Hxx).max():.1e}')
    muKH, muBH, _ = timed('H -> (K H, B H)', 'mu_H', muH)
    for L, bases in ((2, ['K', 'B']), (3, ['KK', 'KB', 'BK', 'BB']), (4, [''.join(p) for p in itertools.product('KB', repeat=3)])):
        for base in bases:
            kk, bb, _ = timed(f'length-{L}: K,B applied to {base}', base, W[base]); W['K' + base] = kk; W['B' + base] = bb
    assert len(W) == 2 + 4 + 8 + 16 and all(np.isfinite(v).all() for v in W.values())
    # word cost on one chunk row-block, single thread
    t = time.time(); gather(W['KKK'], nt=1, rows=6); sec1 = (time.time() - t) / 6 * (D / RS)
    log(f'single-thread gather (6 chunks of {RS} rows, extrapolated to {D} rows): {sec1:.0f} s per matvec (2 words)')
    # ---- (iii) mu_HH from the four signed length-2 words, against the full sparse H applied twice
    HHA = Hmag(HA); muHH_ref = HHA / a; gD_K, gD_B, _ = timed('D -> (K D, B D) [check iii]', 'Hxx', Hxx)
    muHH_w = Hxx * Hxx + Hxx * (W['B'] - W['K']) + (gD_B - gD_K) + (W['BB'] - W['BK'] - W['KB'] + W['KK'])
    muHH_b = Hxx * Hxx + Hxx * (W['B'] - W['K']) + (gD_B - gD_K) + (W['BB'] - W['KB'] + W['KK'])     # broken: BK term dropped
    d3 = np.abs(muHH_w - muHH_ref); r3 = d3 / np.maximum(1.0, np.abs(muHH_ref)); d3b = np.abs(muHH_b - muHH_ref) / np.maximum(1.0, np.abs(muHH_ref))
    log(f'CHECK (iii) mu_HH = D^2 + D(B-K) + (B-K)(D) + [BB - BK - KB + KK] vs H applied twice (full sparse H): max|diff| {d3.max():.3e} (row {d3.argmax()}), max rel {r3.max():.3e}, median {np.median(d3):.3e}; muHH range {muHH_ref.min():.4g} {muHH_ref.max():.4g}')
    log(f'CHECK (iii) BROKEN (BK term dropped): max rel miss {d3b.max():.3e}, median {np.median(d3b):.3e}')
    del HHA, muHH_w, muHH_b, HA; import gc; gc.collect()
    # ---- (ii) length-4 words against four explicit nested applications of the sparse H_K / H_B on 100 random rows
    rows = np.sort(np.random.default_rng(4242).choice(D, 100, replace=False)); abs_a = a
    def cls_nb(rr, c):
        t = np.concatenate([t1[rr], t2[rr]], 1); va = t >= 0; tt = np.where(va, t, 0); ss = s[rr, None] * s[tt]; return tt, va & ((ss < 0) if c == 'K' else (ss > 0))
    def chunks(v, m=100000):
        for i in range(0, len(v), m): yield i, v[i:i + m]
    def ref_word(rr, word):
        L = len(word); S = [np.unique(rr)]
        for k in range(L - 1):
            nxt = []
            for _, ch in chunks(S[-1]):
                tt_, m_ = cls_nb(ch, word[k]); nxt.append(np.unique(tt_[m_]))
            S.append(np.unique(np.concatenate(nxt)))
        f = None
        for k in range(L - 1, -1, -1):
            out = np.empty(len(S[k]))
            for i, ch in chunks(S[k]):
                tt, m = cls_nb(ch, word[k])
                if k == L - 1: vv = abs_a[tt]
                else: pos = np.minimum(np.searchsorted(S[k + 1], tt), len(S[k + 1]) - 1); vv = f[pos]
                out[i:i + len(ch)] = (m * HW[None, :] * vv).sum(1)
            f = out
        return f[np.searchsorted(S[0], rr)] / abs_a[rr]
    err = {}; t = time.time()
    for wd in L4W:
        ref = ref_word(rows, wd); got = W[wd][rows]; err[wd] = float((np.abs(got - ref) / np.maximum(1.0, np.abs(ref))).max()); log(f'CHECK (ii) word {wd}: max rel err over 100 rows {err[wd]:.3e} ({time.time() - t:.0f}s)')
    err3 = {}
    for wd in L3W: ref = ref_word(rows, wd); err3[wd] = float((np.abs(W[wd][rows] - ref) / np.maximum(1.0, np.abs(ref))).max())
    brk = {}
    for wd, bad in (('KKBB', 'BBKK'), ('BKBB', 'BBKB'), ('KBKK', 'KBKB')):
        ref = ref_word(rows, bad); brk[wd + '_vs_' + bad] = float((np.abs(W[wd][rows] - ref) / np.maximum(1.0, np.abs(ref))).max())
    log(f'CHECK (ii) max over the 16 length-4 words: {max(err.values()):.3e}; over the 8 length-3 words {max(err3.values()):.3e}; BROKEN (wrong word order / letter): min miss {min(brk.values()):.3e} {brk}')
    # ---- 11-19 moments reproduced, closed form of round 1 (r1*)
    OM = np.load(f'{OLD}/moments.npz'); dold = {}
    for k_old, arr in (('mu_H', muH), ('mu_K', W['K']), ('mu_B', W['B']), ('mu_KH', muKH), ('mu_BH', muBH), ('mu_KK', W['KK']), ('mu_BB', W['BB'])):
        o = OM[k_old]; dold[k_old] = float((np.abs(arr - o) / np.maximum(1.0, np.abs(o))).max())
    log(f'11-19 moments.npz reproduced (max rel diff): {dold}'); del OM
    EPG0 = json.load(open(f'{RL}/rangelimit_A.json'))['step1']['E_FN']; lA1 = np.load(f'{R23}/lA_1.npy').astype(np.float64)
    u = 1.0 + ALPHA0 * (muH - E); au = np.maximum(np.abs(u), np.exp(-60.0)); lG = lB + np.log(au)
    tk, tb, _ = timed('|u| -> (K |u|, B |u|) [r1*]', '|u|', au)
    with np.errstate(divide='ignore', invalid='ignore'): fj = np.log(tk / au) - np.log(Hxx + tb / au - EPG0)
    lA1c = lG + CJ * fj; difr = np.abs(lA1c - lA1); r1 = lA1c - lB; oldr = np.load(f'{OLD}/lA1_closed_abs.npy').astype(np.float64) - lB
    log(f'KNOWN CASE r1*: closed form with |u(y)| per bond vs rounds23/lA_1: max|diff| {np.nanmax(difr):.3e}, rows >1e-9: {int((difr > 1e-9).sum())}; vs 11-19 lA1_closed_abs.npy: max {np.abs(r1 - oldr).max():.3e}; nonfinite {int((~np.isfinite(r1)).sum())}')
    # ---- features, standardisation with p_2 weights, save
    p2 = np.load(f'{R23}/p_2.npy').astype(np.float64); assert abs((n * p2 * p2).sum() - 1) < 1e-9; wv = n * p2 * p2
    F = np.empty((D, NFE_ALL)); base8 = [muH, W['K'], W['B'], lB, muKH, muBH, W['KK'], W['BB']]
    for j, v in enumerate(base8 + [W[w_] for w_ in L3W] + [W[w_] for w_ in L4W] + [r1]): F[:, j] = v
    assert np.isfinite(F).all(), np.isfinite(F).all(0)
    mu = (wv[:, None] * F).sum(0); sd = np.sqrt((wv[:, None] * (F - mu) ** 2).sum(0)); rng_ = [[float(F[:, j].min()), float(F[:, j].max())] for j in range(NFE_ALL)]
    F -= mu; F /= sd; zmax = np.abs(F).max(0)
    for j, nm in enumerate(NAMES): log(f'feature {nm}: raw range {rng_[j]} weighted mean {mu[j]:.4g} sd {sd[j]:.4g} max|Z| {zmax[j]:.3g}')
    np.save(f'{DAT}/Z.npy', F)
    json.dump(dict(host=os.uname().nodename, threads=NT, E=E, names=NAMES, mu=mu.tolist(), sd=sd.tolist(), raw_range=rng_, zmax=zmax.tolist(), identity_max=float(ident.max()), identity_maxrel=float(rel.max()),
                   check_iii_max=float(d3.max()), check_iii_maxrel=float(r3.max()), check_iii_broken_maxrel=float(d3b.max()), check_ii_len4_maxrel=max(err.values()), check_ii_len4=err, check_ii_len3_maxrel=max(err3.values()),
                   check_ii_broken_min_miss=min(brk.values()), check_ii_broken=brk, old_moments_maxrel=dold, r1_known_max=float(np.nanmax(difr)), r1_known_rows_gt1e9=int((difr > 1e-9).sum()), r1_vs_old=float(np.abs(r1 - oldr).max()),
                   cost=cost, single_thread_sec_per_matvec=sec1, sec=time.time() - T0), open(f'{OUT}/mom.json', 'w'), indent=1, default=float)
    log('DONE mom'); sys.exit(0)

def load_arm(arm):
    """standardised features of the arm; broken: columns 8..31 (words of length 3 and 4) permuted jointly across rows within decades of A_0^2, r1* dropped."""
    Z = np.load(f'{DAT}/Z.npy', mmap_mode='r')
    if arm == 'main': return np.ascontiguousarray(Z)
    dec = np.floor(2.0 * lB / np.log(10.0)).astype(np.int64); perm = np.arange(D); rg = np.random.default_rng(2026)
    order = np.argsort(dec, kind='stable'); ds = dec[order]; cuts = np.flatnonzero(np.diff(ds)) + 1
    for g in np.split(order, cuts): perm[g] = rg.permutation(g)
    Zb = np.empty((D, 32)); Zb[:, :8] = Z[:, :8]
    for j0 in range(8, 32, 8): Zb[:, j0:j0 + 8] = Z[:, j0:j0 + 8][perm]
    log(f'broken arm: {len(cuts) + 1} decades of |A_0|^2, rows moved {int((perm != np.arange(D)).sum())}'); return Zb

if STAGE == 'gram':
    ARM, FOLD = sys.argv[4], int(sys.argv[5]); BENCH = int(sys.argv[sys.argv.index('--bench') + 1]) if '--bench' in sys.argv else 0
    from scipy.linalg import blas
    Z = load_arm(ARM); NFE = Z.shape[1]; MONO = mono(NFE); NM = len(MONO); poly = poly_fn(MONO); NC = NM + 2; log(f'arm {ARM}: {NFE} features, {NM} monomials, Gram {NC}x{NC}, fold {FOLD}, threads {NT}')
    p2 = np.load(f'{R23}/p_2.npy').astype(np.float64); lp2 = np.log(p2); lT = np.load(T2P).astype(np.float64); U2 = lT - lB; perm7 = np.random.default_rng(777).permutation(D); TG = np.stack([U2, U2[perm7]], 1); del lT
    lo_f = int(np.searchsorted(fold_of, FOLD, 'left')); hi_f = int(np.searchsorted(fold_of, FOLD, 'right')); RC = int(os.environ.get('RC', 96))
    G = np.zeros((NC, NC), order='F'); npair = 0; r_next = lo_f; CK = f'{DAT}/ck_{ARM}_f{FOLD}.npz'
    if os.path.exists(CK) and not BENCH:
        c = np.load(CK); G = np.asfortranarray(c['G']); npair = int(c['npair']); r_next = int(c['r_next']); log(f'RESUME from {CK}: row {r_next}, npair {npair}')
    def block(i0, i1):
        t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
        blk = va & (s[i0:i1, None] * s[tt] > 0); rr, kk = np.nonzero(blk); x = rr + i0; y = tt[rr, kk]
        w = n[x] * 0.5 * HW[kk] * np.exp(lp2[x] + lp2[y]); m = len(x); A = np.empty((m, NC)); Cx = poly(Z[i0:i1]); A[:, :NM] = Cx[rr]; A[:, :NM] -= poly(Z[y]); A[:, NM:] = TG[x] - TG[y]
        A *= np.sqrt(w)[:, None]; return A, m
    starts = list(range(r_next, hi_f, RC)); tl = time.time(); done_blocks = 0; last_ck = time.time()
    if BENCH: starts = starts[:BENCH]
    pending = []; ex = ThreadPoolExecutor(max(1, NT - 1)); it = iter(starts); nsub = 0
    def submit():
        global nsub
        i0 = next(it, None)
        if i0 is None: return False
        pending.append((i0, ex.submit(block, i0, min(hi_f, i0 + RC)))); nsub += 1; return True
    for _ in range(NT + 2): submit()
    tcons = 0.0
    while pending:
        i0, fu = pending.pop(0); A, m = fu.result(); submit(); t = time.time(); G = blas.dsyrk(1.0, A.T, 1.0, G, trans=0, lower=0, overwrite_c=1); tcons += time.time() - t; npair += m; done_blocks += 1; del A
        if done_blocks % 200 == 0 or BENCH and done_blocks % 5 == 0:
            el = time.time() - tl; log(f'{ARM} f{FOLD} block {done_blocks}/{len(starts)} rows to {min(hi_f, i0 + RC)} pairs {npair} {el / done_blocks:.2f} s/block (dsyrk share {tcons / el:.2f}), ETA {el / done_blocks * (len(starts) - done_blocks) / 3600:.2f} h')
        if not BENCH and time.time() - last_ck > 3600 and not pending[:0]:
            last_ck = time.time(); r_n = min(hi_f, i0 + RC)   # rows up to r_n are done only when every earlier block is: blocks complete in order
            np.savez(CK + '.tmp.npz', G=G, npair=npair, r_next=r_n); os.replace(CK + '.tmp.npz', CK); log(f'checkpoint row {r_n}')
    el = time.time() - tl
    if BENCH:
        nb = done_blocks; log(f'BENCH {ARM}: {nb} blocks of {RC} rows in {el:.1f}s = {el / nb:.2f} s/block; fold has {len(range(lo_f, hi_f, RC))} blocks -> {el / nb * len(range(lo_f, hi_f, RC)) / 3600:.2f} h for the fold; pairs/block {npair / nb:.0f}; dsyrk share {tcons / el:.2f}'); sys.exit(0)
    Gs = np.triu(G); Gs = Gs + Gs.T - np.diag(np.diag(G)); np.save(f'{DAT}/gram_{ARM}_f{FOLD}.npy', Gs); json.dump(dict(arm=ARM, fold=FOLD, npair=npair, rows=[lo_f, hi_f], NC=NC, sec=time.time() - T0, host=os.uname().nodename, threads=NT), open(f'{OUT}/gram_{ARM}_f{FOLD}.json', 'w'))
    if os.path.exists(CK): os.remove(CK)
    log(f'DONE gram {ARM} fold {FOLD}: npair {npair}'); sys.exit(0)

if STAGE == 'fit':
    lT = np.load(T2P).astype(np.float64); U2 = lT - lB; lo, hi = float(U2.min()), float(U2.max()); p2 = np.load(f'{R23}/p_2.npy').astype(np.float64); lp2 = np.log(p2)
    perm7 = np.random.default_rng(777).permutation(D); Ush = U2[perm7]
    res = dict(host=os.uname().nodename, T2=T2P, B=A0, p2=f'{R23}/p_2.npy', names=NAMES, threads=NT, fits={}, U2_range=[lo, hi])
    def dump(): res['sec'] = time.time() - T0; json.dump(res, open(f'{OUT}/fit.json', 'w'), indent=1, default=float)
    def fitf(Gm, idx, ti):
        Gs = Gm[np.ix_(idx, idx)]; bb = Gm[idx, ti]; sc = np.sqrt(np.diag(Gs)); sc[sc == 0] = 1
        return np.linalg.lstsq(Gs / np.outer(sc, sc), bb / sc, rcond=1e-12)[0] / sc
    def eps2f(Gm, idx, ti, c): return float((c @ Gm[np.ix_(idx, idx)] @ c - 2 * c @ Gm[idx, ti] + Gm[ti, ti]) / Gm[ti, ti])
    coefs = {}
    for ARM, runs in (('main', [('L2', 'L2', 0), ('L3', 'L3', 0), ('L4', 'L4', 0), ('L4p', 'L4p', 0), ('shuffled_L4p', 'L4p', 1)]), ('broken', [('broken_L4', 'L4', 0)])):
        want = [r for r in runs if (len(sys.argv) <= 4 or r[0] in sys.argv[4:])]
        if not want: continue
        NFE = 33 if ARM == 'main' else 32; MONO = mono(NFE); NM = len(MONO); IU, ISH = NM, NM + 1; NC = NM + 2
        Gk = np.zeros((NF, NC, NC)); npair = 0
        for f in range(NF): Gk[f] = np.load(f'{DAT}/gram_{ARM}_f{f}.npy'); npair += json.load(open(f'{OUT}/gram_{ARM}_f{f}.json'))['npair']
        G = Gk.sum(0); res[f'npair_{ARM}'] = npair; res[f'D_UU_{ARM}'] = G[IU, IU]; log(f'{ARM}: Gram loaded, npair {npair}, D_UU {G[IU, IU]:.6e}'); dump()
        for nm, st, tsel in want:
            idx = [j for j, c in enumerate(MONO) if all(i in SETS[st] for i in c)]; ti = IU if tsel == 0 else ISH
            c = fitf(G, idx, ti); ein = eps2f(G, idx, ti, c); num = den = 0.0
            for k in range(NF):
                ck = fitf(G - Gk[k], idx, ti); num += eps2f(Gk[k], idx, ti, ck) * Gk[k][ti, ti]; den += Gk[k][ti, ti]
            coefs[nm] = (ARM, c, idx); res['fits'][nm] = dict(n_par=len(idx), eps2_in=ein, eps2_cv=float(num / den)); dump(); log(f"{nm}: n_par {len(idx)} eps2 in {ein:.5f} cv {num / den:.5f}")
        del Gk, G
    os.makedirs(f'{DAT}/tables', exist_ok=True); nm_list = list(coefs); R = {k: np.empty(D) for k in nm_list}; nclip = {k: 0 for k in nm_list}; mx = {k: [np.inf, -np.inf] for k in nm_list}
    for ARM in ('main', 'broken'):
        ks = [k for k in nm_list if coefs[k][0] == ARM]
        if not ks: continue
        Z = load_arm(ARM); MONO = mono(Z.shape[1]); poly = poly_fn(MONO); NM = len(MONO); cf = {}
        for k in ks: _, c, idx = coefs[k]; cv = np.zeros(NM); cv[idx] = c; cf[k] = cv
        CHK = 8192; lock = []
        def evalchunk(i0):
            i1 = min(D, i0 + CHK); P = poly(Z[i0:i1]); out = {}
            for k in ks: r = P @ cf[k]; out[k] = (r, float(r.min()), float(r.max()), int(((r < lo) | (r > hi)).sum()))
            return i0, out
        with ThreadPoolExecutor(max(1, NT // 2)) as ex:
            for i0, out in ex.map(evalchunk, range(0, D, CHK)):
                for k, (r, a_, b_, nc_) in out.items(): R[k][i0:i0 + len(r)] = np.clip(r, lo, hi); mx[k] = [min(mx[k][0], a_), max(mx[k][1], b_)]; nclip[k] += nc_
        del Z; log(f'tables evaluated for {ks}')
    for k in nm_list: res['fits'][k].update(clipped_rows=nclip[k], raw_fit_range=mx[k]); np.save(f'{DAT}/tables/t_{k}.npy', lB + R[k])
    Dee = np.zeros(len(nm_list)); Duu = 0.0; RSF = 8192 * 4
    for i0 in range(0, D, RSF):
        i1 = min(D, i0 + RSF); t = np.concatenate([t1[i0:i1], t2[i0:i1]], 1); va = t >= 0; tt = np.where(va, t, 0)
        blk = va & (s[i0:i1, None] * s[tt] > 0); rr, kk = np.nonzero(blk); x = rr + i0; y = tt[rr, kk]; w = n[x] * 0.5 * HW[kk] * np.exp(lp2[x] + lp2[y]); Duu += (w * (U2[x] - U2[y]) ** 2).sum()
        for j, k in enumerate(nm_list): tg = Ush if k.startswith('shuffled') else U2; Dee[j] += (w * ((R[k][x] - tg[x]) - (R[k][y] - tg[y])) ** 2).sum()
    for j, k in enumerate(nm_list):
        tgD = Duu if not k.startswith('shuffled') else Duu   # sum w dUsh^2 equals sum w dU2^2 only on average; the shuffled denominator is G[ISH,ISH] of the main Gram
        res['fits'][k]['eps2_direct_clipped_over_Duu'] = float(Dee[j] / Duu); log(f"{k}: clipped rows {nclip[k]} ({nclip[k] / D:.2e}), raw fit range {mx[k]}, direct (clipped) D-error / D_UU {Dee[j] / Duu:.5f}")
    res['status'] = 'DONE'; dump(); log('DONE fit'); sys.exit(0)

if STAGE == 'grade':
    import delta0 as D0M
    K, Vm, D0 = BS.build(n, s); log('built'); sn = np.sqrt(n)
    def Hmag(b): return D0 * b + Vm @ b - (K @ (sn * b)) / sn
    def lanc(la, d, al): return la + np.log(np.maximum(np.abs(1.0 + al * d), np.exp(-60.0))) if al != 0 else la.copy()
    def moments(la):
        a = np.exp(la - la.max()); EL = Hmag(a) / a; w = n * a * a; E = float((w * EL).sum() / w.sum()); assert np.isfinite(EL).all(); return E, EL - E
    for tag in sys.argv[4:]:
        GJ = f'{OUT}/grade_{tag}.json'; path = f'{DAT}/tables/t_{tag}.npy'; la = np.load(path).astype(np.float64); assert la.shape == (D,) and np.isfinite(la).all(); rec = dict(table=path)
        def dump(): rec['sec'] = time.time() - T0; json.dump(rec, open(GJ, 'w'), indent=1, default=float)
        E, d = moments(la); rec['E_var_site'] = (E - BS.E0) / BS.NS; cache = {}
        def f(al):
            al = round(float(al), 6)
            if al not in cache:
                t = time.time(); r, v = D0M.efn_vec(K, Vm, D0, n, lanc(la, d, al)); del v; r['sec'] = time.time() - t; cache[al] = r; log(f'{tag} alpha={al}: dE/site {r["dE_site"]:.6e} iters {r["iters"]} res {r["res"]:.1e} {r["sec"]:.0f}s')
            return cache[al]['dE_site']
        for al in (0.0, -0.1, -0.2, -0.3, -0.45, -0.6): f(al)
        if min(cache, key=lambda a_: cache[a_]['dE_site']) == -0.6:
            for al in (-0.8, -1.0, -1.2): f(al)
        vtx = None
        for it in range(8):
            cs = sorted(cache); bst = min(cs, key=lambda a_: cache[a_]['dE_site']); near = sorted(sorted(cs, key=lambda c: abs(c - bst))[:3])
            pp = np.polyfit(near, [cache[c]['dE_site'] for c in near], 2)
            if pp[0] <= 0: rec['line_search'] = 'NOT CONVEX'; break
            vtx = float(np.clip(-pp[1] / (2 * pp[0]), min(cs), 0.0))
            if min(abs(vtx - c) for c in cache) < 0.01: break
            f(vtx)
        ak = min(cache, key=lambda a_: cache[a_]['dE_site']); Nn = cache[ak]['dE_site']
        rec.update(alpha=ak, alpha_vertex=vtx, N=Nn, N_alpha0=cache[0.0]['dE_site'], grid={str(a_): cache[a_]['dE_site'] for a_ in sorted(cache)},
                   q2=(N_ST - Nn) / (N_ST - N_T2), cum=(N_A0 - Nn) / (N_A0 - N_T2), done=True); dump()
        log(f'GRADE {tag} N={Nn:.6e} (alpha {ak}) q2={rec["q2"]:.4f} cumulative={rec["cum"]:.4f} E_FN(alpha0)={rec["N_alpha0"]:.6e} E_var={rec["E_var_site"]:.6e}')
    log('DONE grade')

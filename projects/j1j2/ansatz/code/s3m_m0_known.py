#!/usr/bin/env python3
"""s3m_m0_known.py OUTDIR [--n 1000] [--nb 20000]: known cases of guide modes M0 / MK (gfmc_b2.P1Guide; docs/designs/2026-12-08_bad_sign_start_8x8.md step 0), CPU.
(a) on n pool rows (beta = 1 Born rows of r8x8_poor/pool/rows.npz, evenly spaced):
    a1  M0 with m -> sgn Re[w e^{i Im lnB_0}] (msign 'B') == mode P0: amplitudes (sign, ln|psi|) and every one-hop ratio psi(y_b)/psi(x) to 1e-12;
        MK (msign 'B', alpha = 0, two-swap path) ratios == P0 ratios, and its E_L[M0] at x == mode E1's E_L[g] at x (g = P0 state), to 1e-12.
        broken a1: the real Marshall M0 against P0 must FAIL.
    a2  Marshall M0 (msign 'marshall'): amplitude sign == (-1)^{N_up on (x + y) even} computed here in numpy from the words (independent of the class);
        every one-hop ratio has sign -1 on J1 bonds and +1 on J2 bonds and |ratio| == |r_b| of P0;  MK at alpha = 0 (two-swap) ratios == M0 ratios and
        walker E_L == E_L[M0] stash; explicit m(y) of every endpoint (numpy) == the class's m(y).  broken a2: msign 'wrong' (column stripes) must FAIL.
(b) Born weight of rows with sgn(M0) != sgn(K) on the 449,920 beta = 1 rows (K = rb8_prod params_final, w_K from consts/M1known; lnB cache sign_BK/lnB_BK.npz),
    global sign by weight majority, bootstrap over the 640 chains (200 resamples), as s3p_sign_BK.py; also sgn(M0) vs sgn(B_0).  sgn(M0) on the full pool from the numpy
    Marshall rule, checked == the class's M0 sign on --nb rows.  broken (b): wrong sublattice.
(c) 4x4 J1-J2 PBC S^z = 0 exact ground state (sparse ED built here on pp2_lemma.Lat(4) bonds): Marshall sign (gfmc_b2.marshall_sublattice) vs sgn psi_0 on rows with |psi_0| > 1e-10 max|psi_0|,
    J2 = 0 (must agree on every row, up to one global sign) and J2 = 0.5 (Born weight of disagreement reported); broken (c): wrong sublattice at J2 = 0 must FAIL.
Writes OUTDIR/known.json; last line 'S3M_M0_KNOWN PASS|FAIL ...'."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--n', type=int, default=1000); ap.add_argument('--nb', type=int, default=20000); ap.add_argument('--nboot', type=int, default=200)
ap.add_argument('--skip', default='', help='comma list of a,b,c to skip')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time(); skip = set(x for x in a.skip.split(',') if x)
R = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor'; PB = '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz'; CB = f'{R}/inputs/consts.json'; CK = f'{R}/consts/M1known/out/consts.json'
log = lambda m: print(f'{time.strftime("%H:%M:%S")} {m}', flush=True)
TOL = 1e-12; TOL2 = 1e-11; res = dict(tol=TOL, tol_twoswap=TOL2); ok_all = True   # TOL2: two-swap vs one-swap lines (r2/r1 rebuild rounding; s3_targets guard 1e-11). Amp lead 12-08: run 18546550_0 gave 1.67e-12, identical to 16 digits for m = sgn(B_0) and Marshall
import jax; jax.config.update('jax_enable_x64', True)
import s3_lib as L3, gfmc_b2 as G2, s1_8x8_lib as S1L, pp2_lemma as PL
rows = np.load(f'{R}/pool/rows.npz'); ib = np.nonzero(rows['beta'] == 1.0)[0]; words_all = rows['words'][ib]; chain = rows['chain'][ib]
base = L3.Base(PB, CB)
A_ok, SIG = G2.marshall_sublattice(base.lat); A_wr, SIG_wr = G2.marshall_sublattice(base.lat, wrong=True)
isJ1 = base.JB == 1.0


def capture(g):
    """wrap g.finish to keep the last ratio vector rr (psi(y_b)/psi(x) over the anti-aligned pairs wi, bi)."""
    f0 = g.finish
    def f(X, anti, wi, bi, rr): g._cap = (wi.copy(), bi.copy(), rr.copy()); return f0(X, anti, wi, bi, rr)
    g.finish = f; return g


def rel(x, y): return float(np.max(np.abs(x - y) / np.maximum(1.0, np.abs(y)))) if len(y) else 0.0


if 'a' not in skip:
    sel = ib[np.linspace(0, len(ib) - 1, a.n).astype(int)]; X = S1L.unpack_words(rows['words'][sel]).astype(np.int8); Xf = X.astype(np.float64)
    mk = lambda kind, **k: capture(L3.make_guide(kind, base, rec=False, **k)[0])
    gP = mk('P0'); gE1 = mk('E1', ratios='twoswap', audit=2, audit_tol=1e-11)
    gMB = mk('M0', msign='B'); gMKB = mk('MK', msign='B', mk_alpha=0.0, ratios='twoswap', audit=2, audit_tol=1e-11)
    gM = mk('M0'); gMK = mk('MK', mk_alpha=0.0, ratios='twoswap', audit=2, audit_tol=1e-11); gMW = mk('M0', msign='wrong')
    vP = gP.values(Xf); gP.rows(X); rP = gP._cap
    out = {}
    def a1(g, name, tol=TOL):
        v = g.values(Xf); g.rows(X); r = g._cap
        same_pairs = np.array_equal(r[0], rP[0]) and np.array_equal(r[1], rP[1])
        d = dict(sign_mismatch=int(np.sum(v['sign'] != vP['sign'])), logabs_maxdiff=float(np.max(np.abs(v['logabs'] - vP['logabs']))), pairs_same=bool(same_pairs),
                 ratio_maxrel=rel(r[2], rP[2]) if same_pairs else float('inf'), n_pairs=int(len(r[2])))
        d['pass'] = bool(d['sign_mismatch'] == 0 and d['logabs_maxdiff'] <= TOL and same_pairs and d['ratio_maxrel'] <= tol); d['tol'] = tol; out[name] = d; log(f'(a1) {name}: {d}'); return d
    a1(gMB, 'a1 M0[m=sgnB] vs P0')
    d = a1(gMKB, 'a1 MK[m=sgnB, alpha=0, twoswap] vs P0', tol=TOL2)
    gMKB.rows(X); ExB = gMKB._mk[0][:len(X)]; _, ELg = gE1.amp(Xf)
    out['a1 E_L[M0 m=sgnB] vs E1 E_L[g]'] = dict(maxrel=rel(ExB, ELg)); out['a1 E_L[M0 m=sgnB] vs E1 E_L[g]']['pass'] = out['a1 E_L[M0 m=sgnB] vs E1 E_L[g]']['maxrel'] <= TOL
    log(f"(a1) E_L[M0 m=sgnB] vs E1 E_L[g]: {out['a1 E_L[M0 m=sgnB] vs E1 E_L[g]']}")
    br = a1(gM, 'a1 BROKEN: Marshall M0 vs P0 (must fail)'); out['a1 BROKEN: Marshall M0 vs P0 (must fail)']['fails_as_required'] = not br['pass']
    # a2: the Marshall sign
    mnp = G2.marshall_sign(X, np.array([(x + y) % 2 == 0 for y in range(8) for x in range(8)]))

    def a2(g, name):
        v = g.values(Xf); g.rows(X); wi, bi, rr = g._cap
        absr = np.abs(rP[2]); same_pairs = np.array_equal(wi, rP[0]) and np.array_equal(bi, rP[1])
        Y = Xf[wi].copy(); q = np.arange(len(wi)); Y[q, base.BI[bi]] = Xf[wi, base.BJ[bi]]; Y[q, base.BJ[bi]] = Xf[wi, base.BI[bi]]
        my = G2.marshall_sign(Y, np.array([(x + y) % 2 == 0 for y in range(8) for x in range(8)]))
        d = dict(sign_vs_numpy_marshall_mismatch=int(np.sum(v['sign'] != mnp)), logabs_vs_P0=float(np.max(np.abs(v['logabs'] - vP['logabs']))),
                 J1_ratio_pos=int(np.sum(rr[isJ1[bi]] > 0)), J2_ratio_neg=int(np.sum(rr[~isJ1[bi]] < 0)), ratio_sign_vs_numpy_m_y_m_x=int(np.sum(np.sign(rr) != my * mnp[wi])),
                 absratio_vs_P0=rel(np.abs(rr), absr) if same_pairs else float('inf'), n_J1=int(isJ1[bi].sum()), n_J2=int((~isJ1[bi]).sum()))
        d['pass'] = bool(d['sign_vs_numpy_marshall_mismatch'] == 0 and d['logabs_vs_P0'] <= TOL and d['J1_ratio_pos'] == 0 and d['J2_ratio_neg'] == 0 and d['ratio_sign_vs_numpy_m_y_m_x'] == 0 and d['absratio_vs_P0'] <= TOL)
        out[name] = d; log(f'(a2) {name}: {d}'); return d, rr
    d2, rrM = a2(gM, 'a2 Marshall M0')
    gMK.rows(X); wi, bi, rrK = gMK._cap; ELw = L3.el_of_guide(gMK, X); Ex = gMK._mk[0][:len(X)]
    v_mk = gMK.values(Xf)
    dk = dict(ratio_MK_alpha0_vs_M0=rel(rrK, rrM), walkerEL_vs_stash=rel(ELw, Ex), EL_values_vs_stash=rel(v_mk['EL'], Ex), sign_vs_M0=int(np.sum(v_mk['sign'] != mnp)))
    gMK.rows(X); Ex2, Ey2, wi2, bi2, q2 = gMK._mk; ELdir = L3.diag_of(X, base.BI, base.BJ, base.JB) + np.bincount(wi2, weights=base.HW[bi2] * q2, minlength=len(X))
    dk['EL_from_q_vs_stash'] = rel(ELdir, Ex); dk['pass'] = bool(max(dk['ratio_MK_alpha0_vs_M0'], dk['walkerEL_vs_stash'], dk['EL_values_vs_stash'], dk['EL_from_q_vs_stash']) <= TOL2 and dk['sign_vs_M0'] == 0)
    dk['audit'] = dict(max_audit_err=float(gMK.max_audit_err), n_fallback_walkers=int(gMK.n_fallback_walkers)); out['a2 MK alpha=0 (twoswap) vs M0 (oneswap)'] = dk; log(f'(a2) MK alpha=0 vs M0: {dk}')
    dw, _ = a2(gMW, 'a2 BROKEN: wrong sublattice (must fail)'); out['a2 BROKEN: wrong sublattice (must fail)']['fails_as_required'] = not dw['pass']
    pa = all(out[k]['pass'] for k in out if 'BROKEN' not in k) and all(out[k]['fails_as_required'] for k in out if 'BROKEN' in k)
    res['a'] = dict(n_rows=len(X), rows_pool_index=[int(sel[0]), int(sel[-1])], checks=out, pass_=bool(pa)); ok_all &= pa; log(f'(a) {"PASS" if pa else "FAIL"}')

if 'b' not in skip:
    z = np.load(f'{R}/sign_BK/lnB_BK.npz'); assert np.array_equal(z['words'], words_all), 'lnB_BK cache words != pool beta=1 words'
    wK = complex(*json.load(open(CK))['w']); wB = base.w
    sK = np.where(np.real(wK * np.exp(1j * z['lnB_K'].imag)) >= 0, 1, -1); sB = np.where(np.real(wB * np.exp(1j * z['lnB_B'].imag)) >= 0, 1, -1)
    Xall = ((words_all[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.int8)
    sM = G2.marshall_sign(Xall, A_ok).astype(int); sW = G2.marshall_sign(Xall, A_wr).astype(int)
    # the class's M0 sign == numpy Marshall on nb rows
    sel = np.linspace(0, len(ib) - 1, a.nb).astype(int); gM = L3.make_guide('M0', base, rec=False)[0]; vs = gM.values(S1L.unpack_words(words_all[sel]).astype(np.float64))
    cls_mis = int(np.sum(vs['sign'] != sM[sel])); log(f'(b) class M0 sign vs numpy Marshall on {a.nb} rows: mismatches {cls_mis}')
    n = len(ib); w = np.full(n, 1.0 / n); uc, inv = np.unique(chain, return_inverse=True); nc = len(uc); o_ = np.argsort(inv); st = np.searchsorted(inv[o_], np.arange(nc + 1)); groups = [o_[st[k]:st[k + 1]] for k in range(nc)]

    def D(s1, s2, idx=None):
        s1 = s1 if idx is None else s1[idx]; s2 = s2 if idx is None else s2[idx]; fl = np.sum(s1 * s2) < 0; s2 = -s2 if fl else s2; return float(np.mean(s1 != s2)), bool(fl)
    rng = np.random.default_rng(20261208); boots = [np.concatenate([groups[k] for k in rng.integers(0, nc, nc)]) for _ in range(a.nboot)]
    tb = {}
    for name, s1, s2 in (('M0 vs K', sK, sM), ('M0 vs B_0', sB, sM), ('B_0 vs K (sign_BK 8.51e-4)', sK, sB), ('BROKEN wrong-sublattice M0 vs K', sK, sW)):
        d, fl = D(s1, s2); e = float(np.std([D(s1, s2, ix)[0] for ix in boots], ddof=1)); tb[name] = dict(D=d, err=e, flipped=fl); log(f'(b) {name}: D {d:.5e} +- {e:.1e} flipped {fl}')
    target = 1.465e-2; tgt_err = 1.9e-4
    pb = cls_mis == 0 and abs(tb['M0 vs K']['D'] - 1.505e-2) < 3 * 1.9e-4
    res['b'] = dict(n_rows=n, n_chains=nc, class_vs_numpy_sign_mismatch_nb=cls_mis, nb=a.nb, tables=tb, design_target=target,
                    note='sign_BK RESULT.md: 1.465(19)e-2 is the B_0 vs Marshall row, 1.505(19)e-2 the K vs Marshall row; sgn(M0) = Marshall, so M0 vs K must reproduce 1.505e-2 and M0 vs B_0 1.465e-2',
                    M0_vs_B0_matches_1465=bool(abs(tb['M0 vs B_0']['D'] - target) < 3 * tgt_err), pass_=bool(pb and abs(tb['M0 vs B_0']['D'] - target) < 3 * tgt_err), broken_fails=bool(abs(tb['BROKEN wrong-sublattice M0 vs K']['D'] - 1.505e-2) > 0.01))
    ok_all &= res['b']['pass_'] and res['b']['broken_fails']; log(f"(b) {'PASS' if res['b']['pass_'] else 'FAIL'}; broken fails {res['b']['broken_fails']}")

if 'c' not in skip:
    import scipy.sparse as sp, scipy.sparse.linalg as sla
    out = {}
    for J2 in (0.0, 0.5):
        lat = PL.Lat(4, 'translations', J2=J2); N = lat.N; BI, BJ, JB = np.asarray(lat.BI), np.asarray(lat.BJ), np.asarray(lat.JB, float)
        if J2 == 0.0:      # the J2 = 0 bonds have JB = 0: keep them out of H; the sublattice check runs on the J2 = 0.5 lattice (same site map)
            A4, _ = G2.marshall_sublattice(PL.Lat(4, 'translations', J2=0.5)); A4w, _ = G2.marshall_sublattice(PL.Lat(4, 'translations', J2=0.5), wrong=True)
        st = np.array([s for s in range(1 << N) if bin(s).count('1') == N // 2], np.int64); idx = {int(s): k for k, s in enumerate(st)}; Dm = len(st)
        spin = ((st[:, None] >> np.arange(N)) & 1) * 2 - 1; diag = 0.25 * np.sum(JB[None, :] * spin[:, BI] * spin[:, BJ], 1)
        Rr, Cc, V = [], [], []
        for k, s in enumerate(st):
            for b in range(len(BI)):
                if JB[b] != 0 and ((s >> BI[b]) & 1) != ((s >> BJ[b]) & 1): Rr.append(k); Cc.append(idx[int(s ^ (1 << int(BI[b])) ^ (1 << int(BJ[b])))]); V.append(0.5 * JB[b])
        H = sp.csr_matrix((V, (Rr, Cc)), shape=(Dm, Dm)); H.sum_duplicates(); H = (H + sp.diags(diag)).tocsr()
        wl, U = sla.eigsh(H, k=2, which='SA', tol=1e-13); o = np.argsort(wl); psi = U[:, o[0]]; gap = float(wl[o[1]] - wl[o[0]])
        nz = np.abs(psi) > 1e-10 * np.abs(psi).max(); p = psi ** 2 / np.sum(psi ** 2)
        for nm, AA in (('marshall', A4), ('BROKEN stripe', A4w)):
            m = G2.marshall_sign(spin, AA); g = np.sign(np.sum(p * m * np.sign(psi))) or 1.0; dis = nz & (m != g * np.sign(psi))
            out[f'J2={J2} {nm}'] = dict(E0_site=float(wl[o[0]] / N), gap=gap, n_nonzero=int(nz.sum()), n_disagree=int(dis.sum()), born_w_disagree=float(p[dis].sum()), dim=Dm)
            log(f'(c) J2={J2} {nm}: {out[f"J2={J2} {nm}"]}')
    pc = out['J2=0.0 marshall']['n_disagree'] == 0 and out['J2=0.0 BROKEN stripe']['n_disagree'] > 0 and out['J2=0.5 marshall']['n_disagree'] > 0
    res['c'] = dict(checks=out, pass_=bool(pc)); ok_all &= pc; log(f'(c) {"PASS" if pc else "FAIL"}')

res['wall_s'] = time.time() - T0; res['pass'] = bool(ok_all); json.dump(res, open(f'{a.out}/known.json', 'w'), indent=1, default=float)
print(f'S3M_M0_KNOWN {"PASS" if ok_all else "FAIL"} wall {res["wall_s"]:.0f}s -> {a.out}/known.json', flush=True)

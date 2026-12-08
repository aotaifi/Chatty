#!/usr/bin/env python3
"""s3p_sign_BK.py OUTDIR [--limit N] [--nboot 200]: Born weight on rows where sgn(B_0) != sgn(K), 8x8 J1-J2, on the r8x8_poor beta = 1 Born pool.
B_0 = rb8_prod params_00100 (consts r8x8_poor/inputs/consts.json), K = M1 = rb8_prod params_final (consts r8x8_poor/consts/M1known/out/consts.json, w = -1 + 0i).
Amplitudes: pp2_lemma.logB (the production amplitude, f64) on the pool words; sign rule = the production one (s1_8x8_lib.M1SignLocal.sx): s = sgn Re[w e^{i Im lnB}] (>= 0 -> +1),
sign margin used here = |Re[w B]| / median (amplitude-scaled; the production phase margin |Re[w e^{i Im lnB}]| (guard 1e-8) is constant for these real networks).  Re part after removing the global phase w: Re[w B] = |B| Re[w e^{i Im lnB}] sign-wise; max |Im/Re| = max |tan(arg(w B))| reported.
Weights: the pool's beta = 1 rows are Born draws (|B_0|^2 MCMC, thinned), so each row carries Born weight 1/n (rows.npz W is the FN-fit weight of |B_0|^2|u|, NOT used).  Subsample (inputs/sub450k.npz): Horvitz-Thompson weight W_i/p_i with the stage-1 style W (rows.npz W; train+ho renormalised) is NOT Born either;
the subsample number is therefore the Born-weight D over the Born (beta = 1) rows contained in sub450k idx, uniform weight.  Bootstrap over the 640 independent chains (chain id = task*4 + row%4), 200 resamples.
Known case: K vs K -> D = 0 exactly.  Broken: K vs Marshall (-1)^{N_up on x+y even}, B_0 vs Marshall."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--nboot', type=int, default=200); ap.add_argument('--chunk', type=int, default=512)
ap.add_argument('--rows', default='', help='rows npz with words, beta, chain, lnB (default: r8x8_poor/pool/rows.npz, B_0 Born pool); e.g. K Born pool rows_K_born.npz')
ap.add_argument('--sub', default='-', help="sub450k npz ('-' = default r8x8_poor one, '' = none)")
ap.add_argument('--reuse', default='', help='npz with cached lnB_B, lnB_K (skip evaluation)')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time()
R = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_poor'
PB = '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz'; PK = '/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_final.npz'
CB = f'{R}/inputs/consts.json'; CK = f'{R}/consts/M1known/out/consts.json'
ROWS = a.rows or f'{R}/pool/rows.npz'; SUB = f'{R}/inputs/sub450k.npz' if a.sub == '-' else a.sub
rows = np.load(ROWS); sub = np.load(SUB) if SUB else dict(idx=np.zeros(0, np.int64), p=np.zeros(0))
m = rows['beta'] == 1.0; ix = np.nonzero(m)[0]
if a.limit: ix = ix[:a.limit]
words = rows['words'][ix]; chain = rows['chain'][ix]; n = len(ix)
insub = np.zeros(len(rows['beta']), bool); insub[sub['idx']] = True; pin = np.zeros(len(rows['beta'])); pin[sub['idx']] = sub['p']; insub = insub[ix]; psub = pin[ix]      # inclusion probabilities of the Born rows in sub450k
wB = complex(*json.load(open(CB))['w']); wK = complex(*json.load(open(CK))['w'])
if a.reuse:
    z = np.load(a.reuse); lB, lK = z['lnB_B'][:n], z['lnB_K'][:n]
else:
    import s1_8x8_lib as S, pp2_lemma as PL
    pB = PL.PP2.from_rbmpp_npz(PB); pK = PL.PP2.from_rbmpp_npz(PK)
    X = S.unpack_words(words).astype(np.float64)
    lB = np.zeros(n, complex); lK = np.zeros(n, complex)
    for i in range(0, n, 20000):
        j = min(n, i + 20000); lB[i:j] = np.asarray(PL.logB(pB, X[i:j], 'f64', a.chunk)); lK[i:j] = np.asarray(PL.logB(pK, X[i:j], 'f64', a.chunk))
        print(f'[sign_BK] {j}/{n} elapsed {time.time() - T0:.0f}s', flush=True)
    np.savez(f'{a.out}/lnB_BK.npz', lnB_B=lB, lnB_K=lK, words=words)
print('pool lnB (Re) vs stored max diff: B_0', float(np.abs(lB.real - rows['lnB'][ix]).max()), ' K', float(np.abs(lK.real - rows['lnB'][ix]).max()), flush=True)
lnB_diff = dict(B0=float(np.abs(lB.real - rows['lnB'][ix]).max()), K=float(np.abs(lK.real - rows['lnB'][ix]).max()), B0_median=float(np.median(np.abs(lB.real - rows['lnB'][ix]))), K_median=float(np.median(np.abs(lK.real - rows['lnB'][ix]))))
def comps(l, w):
    """production sign s = sgn Re[w e^{i Im lnB}]; margin = |Re[w B(x)]| / median over rows (amplitude-scaled; the pure phase margin |Re[w e^{i Im lnB}]| is constant for these real networks, so it cannot rank rows);
    ratio = max |Im/Re| of B after removing the global phase (theta -> theta mod pi nearest multiple): max |tan(theta - round(theta/pi) pi)| and max |theta - round(theta/pi) pi|."""
    c = np.real(w * np.exp(1j * l.imag)); s = np.where(c >= 0, 1, -1); mg = np.exp(l.real - np.median(l.real)) * np.abs(c)
    d = l.imag - np.round(l.imag / np.pi) * np.pi
    return s, mg / np.median(mg), float(np.max(np.abs(np.tan(d)))), float(np.max(np.abs(d))), float(np.ptp(np.abs(c)))
sB, mB, ratB, dB, pcB = comps(lB, wB); sK, mK, ratK, dK, pcK = comps(lK, wK)
sB1 = np.where(np.cos(lB.imag) >= 0, 1, -1); sK1 = np.where(np.cos(lK.imag) >= 0, 1, -1)
X = ((words[:, None] >> np.arange(64, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.int8)       # bit 1 = up (s1_8x8_lib.unpack_words: +1)
MA = np.array([(x + y) % 2 == 0 for y in range(8) for x in range(8)]); sM = 1 - 2 * ((X.astype(bool) & MA[None, :]).sum(1) % 2)
w = np.full(n, 1.0 / n)
import pp2_lemma as PL                                  # G: mean over rows of 1[F] (H_xx - E_K)/|E_K|, H_xx = 0.25 sum_b J_b z_i z_j (lattice of K, as s3p_sign_BK_reweight.py)
lat = PL.PP2.from_rbmpp_npz(PK).lat; BI, BJ, JB = np.asarray(lat.BI), np.asarray(lat.BJ), np.asarray(lat.JB, float)
EK = json.load(open(CK))['E']; zz = X.astype(np.float64) * 2 - 1; Hxx = 0.25 * np.sum(JB[None, :] * zz[:, BI] * zz[:, BJ], 1); gK = (Hxx - EK) / abs(EK)
def D_of(s1, s2, mask=None, wt=w, idx=None):
    """global sign by weight majority applied to s2; returns D (weight on disagreement / total weight) and the flip flag"""
    mk = np.ones(len(s1), bool) if mask is None else mask
    flip = float(np.sum((wt * s1 * s2)[mk])) < 0; s2 = -s2 if flip else s2
    return float(np.sum(wt[mk & (s1 != s2)]) / np.sum(wt[mk])), flip
def table(name, s1, s2, m1, m2):
    # margin restriction for the comparison: median margin of B_0 and of K (pool-wide medians); the Marshall arms use the same two margins
    med1, med2 = np.median(mB), np.median(mK)
    D, fl = D_of(s1, s2); D1, _ = D_of(s1, s2, mB > med1); D2, _ = D_of(s1, s2, mK > med2)
    s2f = -s2 if fl else s2; frac = float(np.mean(s1 != s2f)); sub_D, _ = D_of(s1, s2, insub) if insub.any() else (float('nan'), False); sub_HT = float(np.sum(((s1 != s2f) / np.where(psub > 0, psub, 1) * insub).astype(float)) / np.sum((1.0 / np.where(psub > 0, psub, 1)) * insub))
    # bootstrap over chains (D, D above-median B_0 margin, D above-median K margin): resample chains with replacement; the global-sign flip is redone per resample
    uc, inv = np.unique(chain, return_inverse=True); rng = np.random.default_rng(20261208); nc = len(uc); bs = []
    ord_ = np.argsort(inv); starts = np.searchsorted(inv[ord_], np.arange(nc + 1)); groups = [ord_[starts[k]:starts[k + 1]] for k in range(nc)]
    for _ in range(a.nboot):
        pick = rng.integers(0, nc, nc); idx = np.concatenate([groups[k] for k in pick]); ww = w[idx]
        out = []; ggi = gK[idx]
        for mk in (np.ones(len(idx), bool), mB[idx] > med1, mK[idx] > med2):
            fl_ = float(np.sum((ww * s1[idx] * s2[idx])[mk])) < 0; t = -s2[idx] if fl_ else s2[idx]; out.append(float(np.sum(ww[mk & (s1[idx] != t)]) / np.sum(ww[mk])))
        out.append(float(np.sum(ww * (s1[idx] != (-s2[idx] if float(np.sum(ww * s1[idx] * s2[idx])) < 0 else s2[idx])) * ggi) / np.sum(ww)))
        bs.append(out)
    bs = np.array(bs); err = bs.std(0, ddof=1)
    Gv = float(np.sum(w * (s1 != s2f) * gK) / np.sum(w))
    return dict(name=name, G=Gv, G_boot_err=float(err[3]), D=D, D_aboveB=D1, D_aboveK=D2, rowfrac=frac, boot_err=float(err[0]), boot_err_aboveB=float(err[1]), boot_err_aboveK=float(err[2]), D_sub450k_uniform=sub_D if SUB else None, D_sub450k_HT=sub_HT, flipped=fl)
res = dict(n_rows=n, n_chains=int(len(np.unique(chain))), n_sub=int(insub.sum()), maxIm_over_Re_B=ratB, maxIm_over_Re_K=ratK, max_phase_dev_B=dB, max_phase_dev_K=dK, phase_margin_range_B=pcB, phase_margin_range_K=pcK, w1_rule_vs_w_rule_disagree_B=float(np.mean(sB != sB1)), w1_rule_vs_w_rule_disagree_K=float(np.mean(sK != sK1)), med_margin_B=float(np.median(mB)), med_margin_K=float(np.median(mK)),
           min_margin_B=float(mB.min()), min_margin_K=float(mK.min()), wB=[wB.real, wB.imag], wK=[wK.real, wK.imag],
           EK=EK, lnB_vs_stored_maxdiff=lnB_diff, files=dict(PB=PB, PK=PK, CB=CB, CK=CK, rows=ROWS, sub=SUB), tables=[])
for name, s1, s2 in (('B_0 vs K', sB, sK), ('K vs K (known case)', sK, sK), ('K vs Marshall (broken)', sK, sM), ('B_0 vs Marshall (broken)', sB, sM)):
    t = table(name, s1, s2, None, None); res['tables'].append(t)
    print(f"[sign_BK] {name}: D {t['D']:.6g} +- {t['boot_err']:.2g}  aboveB {t['D_aboveB']:.6g}  aboveK {t['D_aboveK']:.6g}  rowfrac {t['rowfrac']:.6g}  G {t['G']:.6g} +- {t['G_boot_err']:.2g}  sub uniform {t['D_sub450k_uniform']} HT {t['D_sub450k_HT']} flipped {t['flipped']}", flush=True)
res['wall_s'] = time.time() - T0; json.dump(res, open(f'{a.out}/sign_BK.json', 'w'), indent=1); print('S3P_SIGN_BK DONE wall', round(res['wall_s']), 's')

"""exp1_ess_reweight.py (experiment 1 round-1 gate, 12-03): can the S1 pool (sampled from M1 = B_0 = rb8_prod params_final) be REUSED for the snapshot S by reweighting?
Reweighting factor per pool row: rho_i = |S_i|^2/|B0_i|^2 = exp(2 (Re lnS(x_i) - Re lnB0(x_i))), Re lnB0 = pool lnB (targets/lnB.npy).
Born rows = rows that are exact beta=1 draws of |B0|^2 (src == 1 bulk, or tail rows of chain 0 = beta 1).  Within each pool decade d (floor((2 lnB0 - med)/ln10)):
  ESS fraction f_d = (sum rho)^2 / (n sum rho^2)  (Kish, Born rows of the decade),  and the same for the FN-mixed pool weights W (weights.npz Wtr): f_d^W = (sum W rho)^2 / (sum W^2 rho^2 / ... ) relative to the plain W-ESS.
Also the decade-mass shift m_d(S)/m_d(B0) = mean(rho over the Born rows of the decade) (the decade occupation moves).
usage: python3 exp1_ess_reweight.py OUT.json --S params_01000.npz [--per_decade 1500 --seed 5]   (CPU or small GPU; 10-20k rows, minutes)
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s1_8x8_lib as S1L
import pp2_lemma as PL
T = os.environ.get('EXP1_TARGETS', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/targets')
WT = os.environ.get('EXP1_WEIGHTS', '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1/fit_lin_s1/weights.npz')
MED = -67.03209121446969; LN10 = np.log(10.0)


def kish(w):
    w = np.asarray(w, float); return float(w.sum() ** 2 / np.sum(w * w) / len(w)) if len(w) else float('nan')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--S', required=True); ap.add_argument('--per_decade', type=int, default=1500); ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--broken_self', action='store_true', help='TEST: S := B0 itself (params_final), rho must be 1 and ESS 1')
    a = ap.parse_args()
    lnB = np.load(f'{T}/lnB.npy'); words = np.load(f'{T}/words.npy'); chain = np.load(f'{T}/chain.npy'); src = np.load(f'{T}/src.npy'); z = np.load(WT); W = z['Wtr'] + z['Who']
    dec = np.floor((2 * lnB - MED) / LN10).astype(int); born = (src == 1) | (chain == 0)
    rng = np.random.default_rng(a.seed); sel = []
    for d in np.unique(dec):
        ids = np.nonzero((dec == d) & born)[0]
        if len(ids): sel.append(rng.choice(ids, min(a.per_decade, len(ids)), replace=False))
    sel = np.sort(np.concatenate(sel)); X = S1L.unpack_words(words[sel]).astype(np.float64)
    pS = PL.PP2.from_rbmpp_npz(S1L.PROD8 if a.broken_self else a.S)
    t0 = time.time(); lS = np.asarray(PL.logB(pS, X)); dt = time.time() - t0
    chk = np.asarray(PL.logB(S1L.load_B0(), X[:256]))
    err_b0 = float(np.max(np.abs(chk.real - lnB[sel[:256]])))
    lrho = 2 * (lS.real - lnB[sel]); rho = np.exp(lrho - lrho.max()) * 1.0
    res = dict(S=a.S, n_rows=int(len(sel)), sec_logB=dt, ms_per_row=1e3 * dt / len(sel), lnB0_recompute_maxdiff=err_b0, by_decade={})
    mass = {}
    tot_w = 0.0
    for d in np.unique(dec[sel]):
        m = dec[sel] == d; r = np.exp(2 * (lS.real[m] - lnB[sel][m]))
        res['by_decade'][int(d)] = dict(n=int(m.sum()), ess_frac=kish(r), mean_rho=float(r.mean()), lnrho_sd=float(np.std(2 * (lS.real[m] - lnB[sel][m]))), W_share_M1=float(W[(dec == d)].sum()))
    # overall (all Born rows, decade-masses of the pool decade counts): ESS of the whole Born sample with the pool's natural decade frequencies
    cnt = {int(d): int(((dec == d) & born).sum()) for d in np.unique(dec[born])}
    wrow = np.array([cnt[int(d)] / max(1, int((dec[sel] == d).sum())) for d in dec[sel]]); rr = np.exp(2 * (lS.real - lnB[sel]))
    res['born_overall_ess_frac'] = float((np.sum(wrow * rr) ** 2 / np.sum(wrow * wrow * rr * rr)) / (np.sum(wrow) ** 2 / np.sum(wrow * wrow)))   # weights wrow undo the decade stratification
    res['lnrho_overall_sd'] = float(np.sqrt(np.cov(2 * (lS.real - lnB[sel]), aweights=wrow)))
    bulk = [d for d in res['by_decade'] if -2 <= d <= 3]
    wb = np.array([res['by_decade'][d]['W_share_M1'] for d in bulk]); fb = np.array([res['by_decade'][d]['ess_frac'] for d in bulk])
    res['bulk_decades'] = bulk; res['bulk_ess_frac_W_weighted_mean'] = float((wb * fb).sum() / wb.sum()); res['min_ess_frac_bulk'] = float(fb.min())
    json.dump(res, open(a.out, 'w'), indent=1)
    print(f'rows {len(sel)}  {res["ms_per_row"]:.2f} ms/row  lnB0 recompute maxdiff {err_b0:.1e}  Born-overall ESS frac {res["born_overall_ess_frac"]:.3f}  sd ln rho {res["lnrho_overall_sd"]:.3f}')
    for d in sorted(res['by_decade']): r = res['by_decade'][d]; print(f' decade {d:3d}  n {r["n"]:5d}  ESS {100 * r["ess_frac"]:6.2f}%  mean rho {r["mean_rho"]:.3g}  sd ln rho {r["lnrho_sd"]:.3f}  W share {r["W_share_M1"]:.3f}')
    print(f'bulk (decades -2..3) W-weighted mean ESS {100 * res["bulk_ess_frac_W_weighted_mean"]:.1f}%  min {100 * res["min_ess_frac_bulk"]:.1f}%')


if __name__ == '__main__':
    main()

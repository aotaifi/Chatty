#!/usr/bin/env python3
"""s3p_fit_bands.py RUN [--fit OUT] [--eta ETA.npz] [--selftest] [--json OUT.json]: held-out error of the round-1 copy fit (RUN/fit_r1/out) by |d| band, d = u_1 - 1 = alpha_1 (E_L[B_0] - E_1).
Rows = the 450,185 subsample rows of RUN/inputs/sub450k.npz (the fit's rows); held-out = their 'ho' flag.  Bands on the TRUE d (nested except the bulk): bulk |d| <= 0.1; |d| > 0.1; > 0.3; > 1; u_1 < 0 (d < -1).
Per band: relative held-out error ||d_fit - d|| / ||d|| = sqrt(sum_B W e^2 / sum_B W d^2) with
  (fit)  W = the fit's own held-out weights (s3_fit: pool Who / |u_1| (born_from_c1) / p, normalised over the held-out rows; lnpsi_rel = 0 in round 1, so W_1 = W_0), the weights of fit_result's rms_w_ho / eps_k;
  (born) Born-uniform on the beta = 1 held-out rows: W = 1/p (the Poisson-subsample Horvitz-Thompson weight of an equal-weight Born draw), rows with beta != 1 dropped.
Also per band: held-out rows (all / beta = 1), share of the fit's held-out weight, share of the total fit-weighted squared error; TRAINING rows in the band from the beta = 1 (Born) part and from the tempered part (beta != 1), as subsample rows and as sum 1/p
(= pool-equivalent rows); the same counts as shares of the training rows.
eta^2 (STORAGE amendment 3; docs/theory/2026-11-26_resting_energy.md 'WHAT SETS THE COPY'S LOSS' and its CORRECTION): eta^2 = Q[e]/G, Q[g] = K[g] + 2 <(g - <g>)^2 r>, K[g] = (1/2) sum_{b} <(-H_xy psi_y/psi_x)(g_x - g_y)^2>, e = d_fit - d, G = Q[d].
It needs d and d_fit at the connected rows y, which the pool does not hold: --eta takes s3p_r1_eta.py's per-row table (npz: pos = subsample positions, qe, qg = per-row contributions to Q[e], Q[d], wt = Born weights); without it eta^2 is reported as 'not computed'.
--selftest: d_fit = d must give error 0 and d_fit = 0 must give error 1 in every nonempty band (both weightings)."""
import os, sys, json, argparse
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--fit', default=''); ap.add_argument('--eta', default=''); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--json', default=''); a = ap.parse_args()
R = a.run; F = f'{R}/fit_r1'; OUT = a.fit or f'{F}/out'
Z = np.load(f'{R}/targets/out/rows.npz'); S = np.load(f'{R}/inputs/sub450k.npz'); Wz = np.load(f'{R}/pool/weights.npz'); C = json.load(open(f'{R}/inputs/consts.json'))
idx = S['idx']; p = S['p'][idx] if len(S['p']) == len(Z['EL']) else S['p']; ho = S['ho'].astype(bool); beta = Z['beta'][idx]; n = len(idx)
assert len(p) == n and np.array_equal(ho, Z['ho'][idx])
d = C['alpha'] * (Z['EL'][idx] - C['E']); c1 = np.log(np.abs(1.0 + C['alpha'] * (Z['EL'] - C['E']))); u1 = np.exp(c1[idx])
Wtr = Wz['Wtr'][idx] / u1 / p; Who = Wz['Who'][idx] / u1 / p; Wtr = Wtr / Wtr.sum(); Who = Who / Who.sum()          # s3_fit: born_from_c1, subsample p, per-split normalisation (lnpsi_rel = 0)
b1 = beta == 1.0; BANDS = [('bulk |d|<=0.1', np.abs(d) <= 0.1), ('|d|>0.1', np.abs(d) > 0.1), ('|d|>0.3', np.abs(d) > 0.3), ('|d|>1', np.abs(d) > 1.0), ('u_1<0 (d<-1)', d < -1.0), ('ALL', np.ones(n, bool))]
def rel(W, e, dd, m): den = float(np.sum(W[m] * dd[m] ** 2)); return float(np.sqrt(np.sum(W[m] * e[m] ** 2) / den)) if den > 0 and m.any() else float('nan')
def table(dfit):
    e = dfit - d; Wb = np.where(ho & b1, 1.0 / p, 0.0); Wb = Wb / Wb.sum(); tot_e2 = float(np.sum(Who[ho] * e[ho] ** 2)); rows = []
    for nm, m in BANDS:
        mh = ho & m; mt = (~ho) & m; mtb = mt & b1; mtt = mt & ~b1
        rows.append(dict(band=nm, n_ho=int(mh.sum()), n_ho_beta1=int((mh & b1).sum()), ho_weight_share=float(Who[mh].sum()), err_fit_weights=rel(Who, e, d, mh), err_born_uniform=rel(Wb, e, d, mh & b1),
                         share_sq_err=float(np.sum(Who[mh] * e[mh] ** 2) / tot_e2) if tot_e2 > 0 else float('nan'), n_train=int(mt.sum()), n_train_born=int(mtb.sum()), n_train_tempered=int(mtt.sum()),
                         pool_equiv_train_born=float(np.sum(1.0 / p[mtb])), pool_equiv_train_tempered=float(np.sum(1.0 / p[mtt])), train_share_born=float(mtb.sum() / max(1, (~ho & b1).sum())), train_share_tempered=float(mtt.sum() / max(1, (~ho & ~b1).sum()))))
    return rows, dict(rms_w_ho=float(np.sqrt(np.sum(Who[ho] * e[ho] ** 2))), rms_w_ho_target=float(np.sqrt(np.sum(Who[ho] * d[ho] ** 2))))
def show(rows, tag):
    print(f'--- {tag}'); print(f'{"band":16s} {"n_ho":>7s} {"n_ho_b1":>7s} {"hoW":>8s} {"err(fit W)":>11s} {"err(Born)":>10s} {"sq.err sh":>9s} | {"trn Born":>9s} {"trn temp":>9s} {"eqBorn":>9s} {"eqTemp":>9s}')
    for r in rows: print(f'{r["band"]:16s} {r["n_ho"]:7d} {r["n_ho_beta1"]:7d} {r["ho_weight_share"]:8.4f} {r["err_fit_weights"]:11.4f} {r["err_born_uniform"]:10.4f} {r["share_sq_err"]:9.4f} | {r["n_train_born"]:9d} {r["n_train_tempered"]:9d} {r["pool_equiv_train_born"]:9.0f} {r["pool_equiv_train_tempered"]:9.0f}')
if a.selftest:
    r0, _ = table(d.copy()); r1, _ = table(np.zeros(n)); ne = [r for r in r0 if r['n_ho'] > 0]
    ok0 = all(abs(r['err_fit_weights']) < 1e-12 and (np.isnan(r['err_born_uniform']) or abs(r['err_born_uniform']) < 1e-12) for r in ne)
    ok1 = all(abs(r['err_fit_weights'] - 1) < 1e-12 and (np.isnan(r['err_born_uniform']) or abs(r['err_born_uniform'] - 1) < 1e-12) for r in r1 if r['n_ho'] > 0)
    brk, _ = table(d * 1.1); okb = all(abs(r['err_fit_weights'] - 0.1) < 1e-9 for r in brk if r['n_ho'] > 0)       # 10% too large -> 0.1 in every band (a wrong code would not give it)
    show(r0, 'KNOWN d_fit = d (error 0)'); show(r1, 'KNOWN d_fit = 0 (error 1)'); print('BANDS_SELFTEST', 'PASS' if (ok0 and ok1 and okb) else 'FAIL', f'd_fit=d: {ok0}, d_fit=0: {ok1}, d_fit=1.1 d gives 0.1: {okb}'); sys.exit(0 if (ok0 and ok1 and okb) else 1)
dfit = np.load(f'{OUT}/d_all.npy').astype(np.float64); fr = json.load(open(f'{OUT}/fit_result.json')); rows, g = table(dfit); show(rows, f'fit {OUT} (best lambda {fr["best_lambda"]:g}, eps_k {fr["eps_k"]:.4f})')
print(f'overall held-out rms_w {g["rms_w_ho"]:.6f} against fit_result.json rms_w_ho {fr["rms_w_ho"]:.6f} (must agree; target rms {g["rms_w_ho_target"]:.6f} vs {fr["rms_w_ho_target"]:.6f})')
eta = None
if a.eta and os.path.exists(a.eta):
    E = np.load(a.eta); pos, grp, wt = E['pos'], E['grp'], E['wt']; qg = E['qg']; qe = E['qe_net'] if 'qe_net' in E.files else None; eta = []
    if qe is None: print('eta table has no qe_net (no fit when it was made)')
    else:
        m0 = grp == 0; G0 = float(np.sum(wt[m0] * qg[m0])); eta_all = float(np.sum(wt[m0] * qe[m0]) / G0); print(f'eta^2 overall (group 0 = {int(m0.sum())} held-out Born rows, equal weights) = {eta_all:.4f}  (G = Q[d] = {G0:.3e}; known cases in the table: truth {float(np.sum(wt[m0] * E["qe_truth"][m0]) / G0):.2e}, zero {float(np.sum(wt[m0] * E["qe_zero"][m0]) / G0):.4f})')
        for nm, m in BANDS:
            mm = m[pos]; sel = (mm & m0) if nm.startswith('bulk') else (mm & (grp == 1)); sB = mm & m0
            q = float(np.sum(wt[sel] * qg[sel])); qb = float(np.sum(wt[sB] * qg[sB]))
            eta.append(dict(band=nm, n=int(sel.sum()), source='group0 Born rows' if nm.startswith('bulk') else 'group1 (all held-out rows of the band, fit weights)', eta2=float(np.sum(wt[sel] * qe[sel]) / q) if q != 0 and sel.any() else float('nan'),
                            n_born_sample=int(sB.sum()), eta2_born_sample=float(np.sum(wt[sB] * qe[sB]) / qb) if qb != 0 and sB.any() else float('nan')))
        print(f'{"band":16s} {"n":>6s} {"eta2":>9s} {"(Born sample: n, eta2)":>26s}  source')
        for r in eta: print(f'{r["band"]:16s} {r["n"]:6d} {r["eta2"]:9.4f} {r["n_born_sample"]:8d} {r["eta2_born_sample"]:10.4f}   {r["source"]}')
        eta.append(dict(band='overall (Born sample)', eta2=eta_all, n=int(m0.sum())))
else: print('eta^2: not computed (no --eta table; make it with s3p_r1_eta.py)')
if a.json: json.dump(dict(bands=rows, overall=g, eta2=eta, fit=OUT, best_lambda=fr['best_lambda'], eps_k=fr['eps_k']), open(a.json, 'w'), indent=1, default=float)

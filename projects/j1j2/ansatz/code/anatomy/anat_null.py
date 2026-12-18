"""anat_null.py SIZE DIR (item 96 follow-up): (1) null references for A and C on the SAME rows/folds/ridges: full step e = E_L - E (amplitude level, train-mean centred), its tangent part Pi_T e, and the lost part r = (1 - Pi_T) e;
lowest-decile share of |.|^2 (full decile list) by decile of |psi|^2 (jackknife over 40 gid batches) and the strip correlations of the region sums (same strips as anat_analyze2.part_C_new, regions by the bond label, seed frame,
region sum = sum_{b in R} c_b z_b with z_b raw-centred (full), tangent part, or projected (lost)).  Projection fitted on train rows of each fold, values taken on the held fold.
(2) collective modes (SIZE 8 only used for the report): eigenmodes of K_bc of z_perp (projection on all rows), ordered by alignment lambda (u.c)^2; per bond class weights over the 64 sites, class share of sum w^2, uniformity, dominant 2D Fourier wavevector per class with its power share."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import anat_analyze2 as B
old = B.old; A = B.A; lat = B.lat; J = B.J; NB = B.NB; NJK = B.NJK; L = lat.L
SIZE = B.SIZE; DIR = B.DIR
P = old.load(f'{DIR}/{ {8: "pieces_psi3.npz", 6: "pieces_six.npz"}[SIZE] }'); P['gid'] = P['gid'].astype(np.int64); n = len(P['codes']); O = P['O'].astype(np.float64); Zs = P['Zs']
EL = -J.sum() / 4 - 0.5 * (Zs * J).sum(1); c = -0.5 * J; fold = (P['gid'] % 20) // 4; batch = P['gid'] % NJK; res = {}
xs = lat.BI % L; ys = lat.BI // L; xj = lat.BJ % L; yj = lat.BJ // L
def strip(ci, cj, lo, w): return ((ci - lo) % L < w) & ((cj - lo) % L < w)
regions = {}
regions['halves_adjacent'] = (L // 2, 0)
for g in range(0, (L - 4) // 2 + 1): regions[f'strips_width2_gap{g}_and_{L - 4 - g}'] = (2, g)
def pairs(width, sep):
    out = []
    for orient in (0, 1):
        ci, cj = (xs, xj) if orient == 0 else (ys, yj)
        for s0 in range(L): out.append((strip(ci, cj, s0, width), strip(ci, cj, (s0 + width + sep) % L, width)))
    return out
for lam in (1e-2, 1e-4):
    full = np.zeros(n); tan = np.zeros(n); lost = np.zeros(n); Rq = {k: {nm: [np.zeros((n, 1)) for _ in range(len(pairs(*v)) * 2)] for nm in ('full', 'tangent', 'lost')} for k, v in regions.items()}
    store = {k: {nm: np.zeros((n, 2 * len(pairs(*v)))) for nm in ('full', 'tangent', 'lost')} for k, v in regions.items()}
    T = np.concatenate([EL[:, None], Zs], 1)
    for f in range(B.NF):
        te = np.flatnonzero(fold == f); tr = np.flatnonzero(fold != f); resid, _ = B.eig_proj(O, T, tr); R = resid(lam); mt = T[tr].mean(0); Tc = T - mt
        e_full = Tc[:, 0]; e_perp = R[:, 0]; full[te] = e_full[te]; lost[te] = e_perp[te]; tan[te] = (e_full - e_perp)[te]
        Zc = Tc[:, 1:]; Zp = R[:, 1:]; Zt = Zc - Zp
        for k, v in regions.items():
            for i, (Ra, Rb) in enumerate(pairs(*v)):
                for nm, Z in (('full', Zc), ('tangent', Zt), ('lost', Zp)):
                    store[k][nm][te, 2 * i] = Z[te][:, Ra] @ c[Ra]; store[k][nm][te, 2 * i + 1] = Z[te][:, Rb] @ c[Rb]
    out = dict(ridge=lam)
    out['decile_shares'] = {}
    for nm, q in (('full_step', full), ('tangent_part', tan), ('lost_part', lost)):
        sh, er = old.decile_share(P['val'] ** 2, q ** 2, batch); out['decile_shares'][nm] = dict(share=sh.tolist(), err=er.tolist())
    out['norm2_shares'] = dict(tangent_over_full=float((tan ** 2).sum() / (full ** 2).sum()), lost_over_full=float((lost ** 2).sum() / (full ** 2).sum()))
    out['strip_corr'] = {}
    for k in regions:
        out['strip_corr'][k] = {}
        for nm in ('full', 'tangent', 'lost'):
            S = store[k][nm]; npairs = S.shape[1] // 2
            st = lambda idx: float(np.mean([np.corrcoef(S[idx, 2 * i], S[idx, 2 * i + 1])[0, 1] for i in range(npairs)]))
            out['strip_corr'][k][nm] = [st(np.arange(n)), float(old.jk([st(batch != b) for b in range(NJK)])[1])]
    res[f'ridge_{lam:g}'] = out; print('null ridge', lam, 'done', flush=True)
# ---- modes
modes = {}
for lam in (1e-2, 1e-4):
    resid, _ = B.eig_proj(O, Zs, np.arange(n)); Zp = resid(lam); K = Zp.T @ Zp / n; ev, U = np.linalg.eigh(K); wm = ev * (U.T @ c) ** 2; om = np.argsort(-wm); cum = np.cumsum(wm[om]) / wm.sum()
    rep = dict(alignment_weight_share_top5=(wm[om][:5] / wm.sum()).tolist(), cumulative_top5=cum[:5].tolist(), modes=[])
    for m in range(3):
        u = U[:, om[m]]; u = u * np.sign(u[np.argmax(np.abs(u))]); d = dict(rank=m + 1, eigenvalue=float(ev[om[m]]), alignment_share=float(wm[om[m]] / wm.sum()), classes={})
        tot = (u ** 2).sum()
        nn_ = lat.nn
        for nm, sl, q0 in (('J1x', slice(0, nn_, 2), 0), ('J1y', slice(1, nn_, 2), 0), ('J2d+', slice(nn_, NB, 2), 0), ('J2d-', slice(nn_ + 1, NB, 2), 0)):
            w = u[sl]; grid = w.reshape(L, L)             # site = x + L y -> grid[y, x]
            Fk = np.fft.fft2(grid); pw = np.abs(Fk) ** 2; pw[0, 0] = pw[0, 0]; ip = np.unravel_index(np.argmax(pw), pw.shape); frac = pw[ip] / pw.sum()
            # counting the (q, -q) partner: share of the pair
            ipn = ((-ip[0]) % L, (-ip[1]) % L); frac2 = (pw[ip] + (pw[ipn] if ipn != ip else 0)) / pw.sum()
            d['classes'][nm] = dict(weight_share=float((w ** 2).sum() / tot), mean=float(w.mean()), rms=float(np.sqrt((w ** 2).mean())), uniformity_mean2_over_rms2=float(w.mean() ** 2 / (w ** 2).mean()), sign_fraction_positive=float((w > 0).mean()),
                                   dominant_q_units_2pi_over_L=[int(ip[1]), int(ip[0])], dominant_q_power_share=float(frac), dominant_q_and_minus_q_share=float(frac2), q0_share=float(pw[0, 0] / pw.sum()))
        rep['modes'].append(d)
    modes[f'ridge_{lam:g}'] = rep; print('modes', lam, 'done', flush=True)
res['modes'] = modes
json.dump(res, open(f'{DIR}/null_modes_{SIZE}x{SIZE}.json', 'w'), indent=1, default=float); print('NULL DONE')

#!/usr/bin/env python3
"""s3p_r1_eta.py RUN [--fit OUT] [--nB 4000] [--seed 1] [--limit N] [--out ETA.npz]: per-row pieces of eta^2 = Q[e]/G for the round-1 copy (STORAGE amendment 3; resting_energy.md 'WHAT SETS THE COPY'S LOSS' + CORRECTION):
  Q[g] = K[g] + 2 <(g - <g>)^2 r>,  K[g] = (1/2) < sum_b (-H_xy psi_y/psi_x) (g_x - g_y)^2 >,  r = E_L - E_0,  e = d_fit - d,  G = Q[d] (second-order form of the true step d = alpha_1 (E_L - E_1), psi = the real guide sgn(B_0)|B_0|, psi_y/psi_x = sg exp(lr), H_xy = HW_b).
Needs d and d_fit at x AND at every connected y_b: one one-swap lemma call per point (1 + n_anti calls per row, ~110), inputs (lr, sg) at every point from s3_lib.TGuide(need_inputs) .amp, d_fit = s3_lib.NetD(theta_best) on them, d = alpha (D0 + sum HW sg e^lr - E).
Samples (held-out rows of the subsample): group 0 = nB rows drawn from the held-out beta = 1 rows with probability ~ 1/p (equal Born weights; gives the overall eta^2, E_0, <e>, <d>); group 1 = every held-out row with |d| > 0.1 (weights = the fit's held-out weights; the band eta^2 of the tails).
Output npz: pos (subsample positions), grp, wt (group 0: 1/nB; group 1: fit held-out weight), and for dfit in {net, truth, zero}: qe_<v>, qg (per-row contributions to Q[e], Q[d] after E_0, <e>, <d> are fixed from group 0), scalars E0, dbar, ebar_<v>.
KNOWN CASES in the same run: 'truth' (d_fit = d: e = 0, eta^2 = 0) and 'zero' (d_fit = 0: e = d, eta^2 = 1 exactly)."""
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--fit', default=''); ap.add_argument('--nB', type=int, default=4000); ap.add_argument('--seed', type=int, default=1); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--chunk', type=int, default=64); ap.add_argument('--out', default=''); ap.add_argument('--params', default='/scratch/a/A.Otaifi/rbmpp8/rb8_prod/params_00100.npz'); a = ap.parse_args()
R = a.run; F = f'{R}/fit_r1'; OUT = a.fit or f'{F}/out'; fo = a.out or f'{F}/eta.npz'; log = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {m}', flush=True)
import s3_lib as L3, s1_8x8_lib as S
Z = np.load(f'{R}/targets/out/rows.npz'); Sb = np.load(f'{R}/inputs/sub450k.npz'); Wz = np.load(f'{R}/pool/weights.npz'); C = json.load(open(f'{R}/inputs/consts.json')); idx = Sb['idx']; p = Sb['p'][idx] if len(Sb['p']) == len(Z['EL']) else Sb['p']
ho = Sb['ho'].astype(bool); beta = Z['beta'][idx]; n = len(idx); alpha, E1 = C['alpha'], C['E']
d_row = alpha * (Z['EL'][idx] - E1); u1 = np.abs(1 + d_row); Who = Wz['Who'][idx] / u1 / p; Who = Who / Who.sum()
rng = np.random.default_rng(a.seed); cb = np.nonzero(ho & (beta == 1.0))[0]; pr = 1.0 / p[cb]; pr = pr / pr.sum(); nB = min(a.nB, len(cb)) if not a.limit else a.limit
gB = np.sort(rng.choice(cb, nB, replace=False, p=pr)); gA = np.nonzero(ho & (np.abs(d_row) > 0.1))[0]
if a.limit: gA = gA[:a.limit]
pos = np.concatenate([gB, gA]); grp = np.concatenate([np.zeros(len(gB), np.int8), np.ones(len(gA), np.int8)]); log(f'rows: group0 {len(gB)} (Born, held-out beta=1), group1 {len(gA)} (ho |d|>0.1); lemma calls ~ {len(pos) * 110}')
base = L3.Base(a.params, f'{R}/inputs/consts.json'); thp = f'{OUT}/theta_best.npy'; dfs = [L3.NetD(base, thp)] if os.path.exists(thp) and not a.limit else []
g, _ = L3.make_guide('T', base, dfuncs=dfs, ratios='oneswap', eval_path='dedup', need_inputs=True, rec=False); BI, BJ, HW = base.BI, base.BJ, base.HW
V = ['net', 'truth', 'zero'] if dfs else ['truth', 'zero']; keys = ['EL', 'dtrue'] + [f'dfit_{v}' for v in V] + [f'K_{v}' for v in V] + ['Kd']
P = {k: np.zeros(len(pos)) for k in keys}; t0 = time.time()
for i in range(0, len(pos), a.chunk):
    j = min(len(pos), i + a.chunk); X = S.unpack_words(Z['words'][idx[pos[i:j]]]).astype(np.float64); B = len(X)
    anti = X[:, BI] != X[:, BJ]; wi, bi = np.nonzero(anti); Y = X[wi].copy(); q = np.arange(len(wi)); Y[q, BI[bi]] = X[wi, BJ[bi]]; Y[q, BJ[bi]] = X[wi, BI[bi]]; Zall = np.concatenate([X, Y])
    g.amp(Zall); lr, sg = [np.asarray(v) for v in g.last_inputs]; assert lr.shape[0] == len(Zall)
    el = S.D0_of(Zall) + (HW[None, :] * sg.astype(np.float64) * np.exp(lr)).sum(1); dt = alpha * (el - E1)
    dfit = {'truth': dt, 'zero': np.zeros_like(dt)}
    if dfs: dfit['net'] = np.asarray(g._dvals[:, 0], np.float64)
    ratio = sg[:B][wi, bi] * np.exp(lr[:B][wi, bi]); coef = -HW[bi] * ratio          # -H_xy psi_y/psi_x on the connected pair (x, y_b)
    for v in V:
        e = dfit[v] - dt; P[f'K_{v}'][i:j] = 0.5 * np.bincount(wi, weights=coef * (e[:B][wi] - e[B:]) ** 2, minlength=B); P[f'dfit_{v}'][i:j] = dfit[v][:B]
    P['Kd'][i:j] = 0.5 * np.bincount(wi, weights=coef * (dt[:B][wi] - dt[B:]) ** 2, minlength=B); P['EL'][i:j] = el[:B]; P['dtrue'][i:j] = dt[:B]
    if (i // a.chunk) % 10 == 0: log(f'PROGRESS {j}/{len(pos)} rows {time.time() - t0:.0f}s')
m0 = grp == 0; E0 = P['EL'][m0].mean(); dbar = P['dtrue'][m0].mean(); r = P['EL'] - E0; out = dict(pos=pos, grp=grp, wt=np.where(grp == 0, 1.0 / m0.sum(), Who[pos]), E0=E0, dbar=dbar, qg=P['Kd'] + 2 * (P['dtrue'] - dbar) ** 2 * r)
for v in V:
    e = P[f'dfit_{v}'] - P['dtrue']; eb = e[m0].mean(); out[f'ebar_{v}'] = eb; out[f'qe_{v}'] = P[f'K_{v}'] + 2 * (e - eb) ** 2 * r
w0 = out['wt'][m0]; Gq = float(np.sum(w0 * out['qg'][m0]))
for v in V: log(f'ETA2 {v}: overall (group 0, Born) = {float(np.sum(w0 * out[f"qe_{v}"][m0])) / Gq:.5f}   (G = Q[d] = {Gq:.4e}; K part of Q[d] {float(np.sum(w0 * P["Kd"][m0])):.4e}, centred r part {float(np.sum(w0 * (out["qg"][m0] - P["Kd"][m0]))):.4e})')
np.savez(fo, **out); log(f'S3P_R1_ETA DONE rows {len(pos)} sec {time.time() - t0:.0f} -> {fo}')

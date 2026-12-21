#!/usr/bin/env python3
"""k5_known_T.py OUT.json: known case of the K5 target.  T(x) = (1 + a (H - ET)) K4(x), K4 = psi + alpha (H - E4) psi, from K5Guide t-mode parts (tables) vs an independent evaluation: every psi by full determinants
(k4_ref.H_explicit, no tables), K4(y_a) for every neighbour y_a from its own H_explicit, HK4(x) = diag K4(x) + sum_a K_a K4(y_a).  Cases: unprojected pair product (3 configs), 1024-image psi_3 (1 config).
Also the broken target (exchange sign flipped in T only) against its explicit form."""
import sys, json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import k5lib as K5, k4lib as K4, k4_ref as R
R0 = '/project/theorie/a/A.Otaifi/runs/j1j2/'; al, E4 = -0.184232170203215, -31.92169; a, ET = -0.15, -31.93
def load_f(p): f = np.array(np.load(p)['f'], float); return 0.5 * (f + f.T) * (1 - np.eye(len(f)))
rng = np.random.default_rng(11); out = {}
def explicit_T(f, x, lat):
    px, Hx, (ys, py, ks) = R.H_explicit(f, x, lat); k4x = px * (1 - al * E4) + al * Hx; k4y = []
    for y, pyv in zip(ys, py):
        _, Hy, _ = R.H_explicit(f, y, lat); k4y.append(pyv * (1 - al * E4) + al * Hy)
    dx = 0.25 * np.sum(lat.JB * x[lat.BI] * x[lat.BJ]); HK = dx * k4x + np.dot(ks, k4y)
    return k4x, (1 - a * ET) * k4x + a * HK, px, np.dot(ks, k4y), dx * k4x
for name, p, proj, nc in (('unprojected', R0 + 'pp8_pure/stageA/inputs/pp_params_final.npz', 'none', 3), ('psi3_1024', R0 + 'wsloop_8x8/k4/inputs/psi3_params.npz', 'full', 1)):
    f = load_f(p); lat = K4.PL.lattice(8, proj); X = np.array([rng.permutation(np.r_[np.ones(32), -np.ones(32)]) for _ in range(nc)])
    g = K5.K5Guide(f, 8, proj, al, al, 0.7 * E4, 0.3 * E4, mode='t', wchunk=nc, gc=1 if proj == 'none' else 8); P = g.parts(X); T = K5.k4_T(P, g, al, E4, a, ET); Tb = K5.k4_T(P, g, al, E4, a, ET, flip=True); worst = 0; wb = 0
    for i in range(nc):
        k4x, Tx, px, off, dg = explicit_T(f, X[i], lat); sc = np.exp(-P['m'][i])
        worst = max(worst, abs(T['T'][i] / sc / Tx - 1), abs(T['k4'][i] / sc / k4x - 1)); Tbx = (1 - a * ET) * k4x + a * (dg - off); wb = max(wb, abs(Tb['T'][i] / sc / Tbx - 1))
        out.setdefault(name + '_T_vs_Tb_reldiff', []).append(float(abs(Tx / Tbx - 1)))
    out[name] = dict(n=nc, max_rel_T_and_K4=float(worst), max_rel_Tbroken=float(wb)); print(name, out[name], flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)

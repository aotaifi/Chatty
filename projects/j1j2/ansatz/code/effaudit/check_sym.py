#!/usr/bin/env python3
"""check_sym.py OUT.json [--L 4,6] [--nc 6]: known case of audit finding W1 (det4 evaluated twice per unordered pair).
(a) operation count: det4 evaluations per image per walker in k5lib (dA x (dA + 15), read from the _two_moves shapes) vs the unordered disjoint pairs actually needed (counted by brute force).
(b) exactness: for random symmetric f on the full 8L^2 x 2 projection, H_1 psi(y_a), H_2 psi(y_a) (every antiparallel a) from
    k5lib (orig), k5fast sym=True (fixed) and k5fast broken_mirror=True, against full determinants (k4_ref.psi_explicit_fast at every z_ab).  The broken version must fail."""
import os, sys, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'k4'))
import k5fast as KF, k5lib as K5, k4_ref as R
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--L', default='4,6'); ap.add_argument('--nc', type=int, default=4); a = ap.parse_args()
out = {}; rng = np.random.default_rng(5)
for L in [int(s) for s in a.L.split(',')]:
    N = L * L; f = rng.normal(size=(N, N)); f = 0.5 * (f + f.T); np.fill_diagonal(f, 0.0)
    X = np.array([rng.permutation(np.r_[np.ones(N // 2), -np.ones(N // 2)]) for _ in range(a.nc)])
    gs = dict(orig=K5.K5Guide(f, L, 'full', 0.3, 0.2, 0.0, 0.0, mode='t', wchunk=a.nc, gc=8),
              sym=KF.K5Fast(f, L, 'full', 0.3, 0.2, 0.0, 0.0, mode='t', wchunk=a.nc, gc=8, sym=True),
              broken=KF.K5Fast(f, L, 'full', 0.3, 0.2, 0.0, 0.0, mode='t', wchunk=a.nc, gc=8, sym=True, broken_mirror=True))
    P = {k: g.parts(X) for k, g in gs.items()}; lat = gs['orig'].lat; BI, BJ, JB = lat.BI, lat.BJ, lat.JB; nn = JB == 1.0
    # (a) counts
    dmax = gs['orig'].max_dmax; nant = np.sum(X[:, BI] != X[:, BJ], 1)
    need = []
    for x in X:
        A = np.nonzero(x[BI] != x[BJ])[0]; c = 0
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                if len({BI[A[i]], BJ[A[i]], BI[A[j]], BJ[A[j]]}) == 4: c += 1
        need.append(c)
    res = dict(N=N, images=int(lat.nI), dmax=dmax, nant_mean=float(nant.mean()), det4_per_image_orig=dmax * (dmax + 15), det4_per_image_sym=dmax * (dmax - 1) // 2,
               det4_needed_mean=float(np.mean(need)), ordered_disjoint_pairs_mean=float(2 * np.mean(need)))
    # (b) explicit two-exchange sums
    err = {k: 0.0 for k in P}
    for w, x in enumerate(X):
        px = R.psi_explicit_fast(f, x[None], lat)[0]
        for a_ in np.nonzero(x[BI] != x[BJ])[0]:
            y = x.copy(); y[BI[a_]], y[BJ[a_]] = y[BJ[a_]], y[BI[a_]]
            bs = np.nonzero(y[BI] != y[BJ])[0]; Z = []
            for b in bs:
                z = y.copy(); z[BI[b]], z[BJ[b]] = z[BJ[b]], z[BI[b]]; Z.append(z)
            pz = R.psi_explicit_fast(f, np.array(Z), lat); K = 0.5 * JB[bs]
            o1 = np.sum((K * nn[bs]) * pz); o2 = np.sum((K * ~nn[bs]) * pz); scale = np.sum(np.abs(K * pz))
            for k in P:
                sc = np.exp(-P[k]['m'][w])
                h1 = (P[k]['H1_y'][w, a_] - (0.25 * np.sum((JB * y[BI] * y[BJ])[nn])) * P[k]['psi_y'][w, a_]) / sc
                h2 = (P[k]['H2_y'][w, a_] - (0.25 * np.sum((JB * y[BI] * y[BJ])[~nn])) * P[k]['psi_y'][w, a_]) / sc
                err[k] = max(err[k], abs(h1 - o1) / scale, abs(h2 - o2) / scale)
    res.update({f'max_rel_offdiag_{k}': float(v) for k, v in err.items()})
    res['max_rel_sym_vs_orig'] = float(max(np.max(np.abs(P['sym'][q] - P['orig'][q]) / (np.abs(P['orig'][q]).max() + 1e-300)) for q in ('H1_y', 'H2_y', 'psi_y')))
    res['bitwise_psi_y_sym_eq_orig'] = bool(np.array_equal(P['sym']['psi_y'], P['orig']['psi_y']))
    res['verdict'] = 'PASS' if (res['max_rel_offdiag_orig'] < 1e-10 and res['max_rel_offdiag_sym'] < 1e-10 and res['max_rel_offdiag_broken'] > 1e-6) else 'FAIL'
    out[f'L{L}'] = res; print(f'L{L}', json.dumps(res), flush=True)
json.dump(out, open(a.out, 'w'), indent=1)

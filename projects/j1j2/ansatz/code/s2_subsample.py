#!/usr/bin/env python3
"""s2_subsample.py OUT.npz [--n 450000] [--seed 20261204]: W-importance subsample of the stage-1 pool rows for the round-2 targets and fit (FN-lead decision 12-03).
Inclusion probability p_i = min(1, lam W_i) (Poisson sampling, one independent draw per row, seed recorded), separately for the training rows (stage-1 Wtr, sums to 1) and the held-out rows (Who), lam chosen so that the expected counts are
n_train = n * (train share of rows), n_ho = n * (ho share): the stage-1 held-out split membership is kept (a held-out row stays held out).  Stored: idx (sorted global stage-1 row indices), p (inclusion probabilities), ho.
The fit weight of a kept row is W_i / p_i (Horvitz-Thompson), renormalised per split: the weighted loss is an unbiased estimate of the stage-1 weighted loss.  Rows with p = 1 (heavy weight) keep W_i."""
import sys, numpy as np
S1 = '/project/theorie/a/A.Otaifi/runs/j1j2/r8x8_stage1/S1'
out = sys.argv[1]; n = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 450000; seed = int(sys.argv[sys.argv.index('--seed') + 1]) if '--seed' in sys.argv else 20261204
Z = np.load(f'{S1}/fit_lin_s1/weights.npz'); ho = Z['ho']; W = np.where(ho, Z['Who'], Z['Wtr']); N = len(W); rng = np.random.default_rng(seed); p = np.zeros(N)
for m, k in ((~ho, int(round(n * (~ho).sum() / N))), (ho, int(round(n * ho.sum() / N)))):
    w = W[m]; lo, hi = 0.0, 1e12
    for _ in range(200):
        lam = 0.5 * (lo + hi); e = np.minimum(1.0, lam * w).sum()
        lo, hi = (lam, hi) if e < k else (lo, lam)
    p[m] = np.minimum(1.0, lam * w)
keep = rng.random(N) < p; idx = np.nonzero(keep)[0]
for nm, m in (('train', ~ho), ('ho', ho)):
    q = keep & m; wh = W[q] / p[q]; print(f'{nm}: kept {int(q.sum())} of {int(m.sum())}; weight kept (HT) {wh.sum():.4f} (should be ~1); Kish ESS of HT weights {wh.sum() ** 2 / (wh ** 2).sum():.0f}; rows with p = 1: {int((p[q] >= 1).sum())}')
np.savez(out, idx=idx, p=p[idx], ho=ho[idx], seed=seed, n_target=n); print('subsample rows', len(idx), 'seed', seed)

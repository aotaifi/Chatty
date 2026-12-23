#!/usr/bin/env python3
"""check_bucket.py OUT.json [--L 4]: known case of audit finding W2 (tail calls padded to wchunk).
For call sizes B in (1, 5, 9, 17, 33, 70) at wchunk 64: padded-row count of k5lib (sum ceil(B/64) 64, the known count) vs bucket (last partial chunk to 8/16/32/64),
and every output of parts() bitwise equal between k5lib.K5Guide and k5fast.K5Fast(bucket=True).  Broken version: a bucket that pads to the size BELOW B (rows dropped) must fail."""
import os, sys, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import k5fast as KF, k5lib as K5


class Broken(KF.K5Fast):
    def raw(self, X):
        X = np.asarray(X); mm = len(X); cw = self._pad_to(mm)
        if mm < self.wchunk and cw >= 16: X = np.concatenate([X[:cw // 2], np.repeat(X[:1], mm - cw // 2, 0)])   # rows beyond cw/2 replaced (dropped)
        return super().raw(X)


ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--L', type=int, default=4); a = ap.parse_args()
L = a.L; N = L * L; rng = np.random.default_rng(3); f = rng.normal(size=(N, N)); f = 0.5 * (f + f.T); np.fill_diagonal(f, 0.0)
mk = lambda cls, **k: cls(f, L, 'full', 0.3, 0.2, 1.0, -0.5, mode='t', wchunk=64, gc=8, **k)
g0 = mk(K5.K5Guide); g1 = mk(KF.K5Fast, bucket=True); gb = mk(Broken, bucket=True)
out = dict(L=L, cases=[])
ok = True; bad_caught = True
for B in (1, 5, 9, 17, 33, 70):
    X = np.array([rng.permutation(np.r_[np.ones(N // 2), -np.ones(N // 2)]) for _ in range(B)])
    p0 = g0.parts(X); n1 = g1.n_rows_padded; p1 = g1.parts(X); pad1 = g1.n_rows_padded - n1; pb = gb.parts(X)
    known = 64 * int(np.ceil(B / 64)); exp_bucket = 64 * (B // 64) + (0 if B % 64 == 0 else next(c for c in (8, 16, 32, 64) if B % 64 <= c))
    eq = all(np.array_equal(p0[k], p1[k]) for k in ('m', 'psi', 'H1', 'H2', 'psi_y', 'H1_y', 'H2_y'))
    eqb = all(np.array_equal(p0[k], pb[k]) for k in ('m', 'psi', 'H1', 'H2', 'psi_y', 'H1_y', 'H2_y'))
    out['cases'].append(dict(B=B, padded_orig_known=known, padded_bucket=pad1, padded_bucket_expected=exp_bucket, bitwise_equal=eq, broken_bitwise_equal=eqb))
    ok &= eq and pad1 == exp_bucket
    if B >= 9 and B < 64: bad_caught &= not eqb
    print(out['cases'][-1], flush=True)
out['verdict'] = 'PASS' if (ok and bad_caught) else 'FAIL'; print('BUCKET_CHECK', out['verdict'])
json.dump(out, open(a.out, 'w'), indent=1)

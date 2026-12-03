#!/usr/bin/env python3
"""s2_consts_known.py CONSTS_DIR OUTJSON: KNOWN CASE of the psi_1-constants estimator (s2_consts.py): run with theta = 0 (psi_1 -> B_0, r == 0) it must reproduce M1's own consts.json estimator output (vmc_pooled.json: E -31.915136 +- 7.6e-4, mu2 0.09067 +- 3.9e-3, mu3 0.5154 +- 0.0226, alpha -0.175432 +- 1.9e-3; M1's 2 x 80 sweeps x 1024 chains).
BROKEN: the bond-sum term of g dropped (S3 -> 0, g = (diag - E_ref) a only): must miss mu3 / alpha.  Reads CONSTS_DIR/sums.npz (r1, EL, diag, S3, fid) and consts.json (errors by delete-one-file jackknife)."""
import sys, json, numpy as np
D, OUT = sys.argv[1], sys.argv[2]; z = np.load(f'{D}/sums.npz'); c = json.load(open(f'{D}/consts.json')); M1 = json.load(open('/scratch/a/A.Otaifi/gfmc_m13b/prod/rb8/V/vmc_pooled.json')) if len(sys.argv) < 4 else json.load(open(sys.argv[3]))
r1, EL, diag, S3, fid = z['r1'], z['EL'], z['diag'], z['S3'], z['fid']
def mom(idx, drop=False):
    w = np.exp(2 * (r1[idx] - r1.max())); w /= w.sum(); Er = float(np.sum(w * EL[idx])); a = EL[idx] - Er
    g = (diag[idx] - Er) * a + (0 if drop else (S3[idx] - Er * (EL[idx] - diag[idx])))
    m1 = np.sum(w * a); m2 = np.sum(w * a * a); m3 = np.sum(w * a * g); mu2 = m2 - m1 ** 2; mu3 = m3 - 3 * m1 * m2 + 2 * m1 ** 3
    return dict(E=Er + m1, mu2=float(mu2), mu3=float(mu3), alpha=float((mu3 - np.sqrt(mu3 ** 2 + 4 * mu2 ** 3)) / (2 * mu2 ** 2)))
def err(drop):
    fs = np.unique(fid); jk = [mom(np.nonzero(fid != f)[0], drop) for f in fs]; n = len(fs)
    return {k: float(np.sqrt((n - 1) / n * np.sum((np.array([x[k] for x in jk]) - np.mean([x[k] for x in jk])) ** 2))) for k in ('E', 'mu2', 'mu3', 'alpha')}
res = {}; ref = dict(E=(M1['E']['value'], M1['E']['err']), mu2=(M1['var']['value'], M1['var']['err']), mu3=(M1['mu3']['value'], M1['mu3']['err']), alpha=(M1['alpha']['value'], M1['alpha']['err']))
for nm, drop in (('true', False), ('broken_no_bond_sum', True)):
    m = mom(np.arange(len(EL)), drop); e = err(drop); res[nm] = {k: dict(value=m[k], err=e[k], M1=ref[k][0], sigma=float((m[k] - ref[k][0]) / np.hypot(e[k], ref[k][1]))) for k in m}
res['PASS'] = bool(all(abs(res['true'][k]['sigma']) < 3 for k in ('E', 'mu2', 'mu3', 'alpha')) and abs(res['broken_no_bond_sum']['mu3']['sigma']) > 5)
res['r1_max_abs'] = float(np.abs(r1).max()); json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res, indent=1)); print('S2_CONSTS_KNOWN ' + ('PASS' if res['PASS'] else 'FAIL'))

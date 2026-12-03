#!/usr/bin/env python3
"""s2_consts_known.py CONSTS_DIR OUTJSON: KNOWN CASE of the psi_1-constants estimator on its B_0 side: the same draws, the same builder rows, with r == 0 (E_L[B_0], weights 1) give B_0's own p=1 moments; they must reproduce M1's vmc_pooled.json
(E -31.915136 +- 7.6e-4, mu2 0.09067 +- 3.9e-3, mu3 0.5154 +- 0.0226, alpha -0.175432 +- 1.9e-3; 2 x 80 sweeps x 1024 chains, all bonds) within 3 sigma of the combined error.  At ns draws x 8 bonds mu3 and alpha are noise-dominated
(heavy tails): the line says which quantities are resolved.  The control-variate gate estimate is exact at psi_1 == B_0 by construction (difference 0) and is not a test."""
import sys, json, numpy as np
D, OUT = sys.argv[1], sys.argv[2]; c = json.load(open(f'{D}/consts.json')); M = c['m1_reference']; REF = json.load(open(sys.argv[3] if len(sys.argv) > 3 else '/scratch/a/A.Otaifi/gfmc_m13b/prod/rb8/V/vmc_pooled.json'))
ref = dict(E=(REF['E']['value'], REF['E']['err']), mu2=(REF['var']['value'], REF['var']['err']), mu3=(REF['mu3']['value'], REF['mu3']['err']), alpha=(REF['alpha']['value'], REF['alpha']['err'])); b = c['b0_on_same_draws']; e = c['b0_err']; res = {}
for k in ('E', 'mu2', 'mu3', 'alpha'):
    s = float((b[k] - ref[k][0]) / np.hypot(e[k], ref[k][1])); res[k] = dict(value=b[k], err=e[k], M1=ref[k][0], M1_err=ref[k][1], sigma=s, resolved=bool(e[k] < 0.3 * abs(ref[k][0])))
res['plain_psi1_err'] = c['plain_err']; res['cv_err'] = c['err']; res['PASS_resolved_quantities_within_3sigma'] = bool(all(abs(res[k]['sigma']) < 3 for k in ('E', 'mu2', 'mu3', 'alpha') if res[k]['resolved']) and res['E']['resolved'])
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res, indent=1)); print('S2_CONSTS_KNOWN ' + ('PASS' if res['PASS_resolved_quantities_within_3sigma'] else 'FAIL'))

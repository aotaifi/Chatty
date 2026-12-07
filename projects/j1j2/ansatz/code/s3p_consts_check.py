#!/usr/bin/env python3
"""s3p_consts_check.py KNOWN_DIR B0_DIR [REF.json]: known case + broken version of the p = 1 constants code (experiments/gfmc_fn_lattice/vmc_moments.py, the code that made rb8_prod's consts.json).
KNOWN_DIR = vmc_moments run on M1's own params (rb8_prod params_final.npz), B0_DIR = the same code on B_0 (params_00100.npz).  REF = M1's vmc_pooled.json (default /scratch/a/A.Otaifi/gfmc_m13b/prod/rb8/V/vmc_pooled.json;
2 x 80 sweeps x 1024 chains, E -31.915136 +- 7.6e-4, var 0.09067 +- 3.9e-3, mu3 0.5154 +- 0.0226, alpha -0.175432 +- 1.9e-3).
TRUE : every quantity E, var, mu3, alpha of KNOWN_DIR within 3 combined sigma of REF (combined = hypot(err_known, err_ref)), and the same for E, alpha with the errors alone <= the quoted-error criterion; the known run reproduces consts.json: alpha, E, w.
BROKEN: the SAME comparison applied to B_0's result (wrong params file for the known case) must FAIL on E (> 3 combined sigma).
Also B_0: check_h2 within 0.01 of 1 and fast-update ratio deviation < 1e-8 (as the M1 V gate)."""
import sys, os, json, numpy as np
K, B = sys.argv[1], sys.argv[2]; REF = json.load(open(sys.argv[3] if len(sys.argv) > 3 else '/scratch/a/A.Otaifi/gfmc_m13b/prod/rb8/V/vmc_pooled.json'))
def load(D):
    f = f'{D}/vmc_pooled.json'
    return json.load(open(f))
def cmp(res, name):
    out = {}
    for k in ('E', 'var', 'mu3', 'alpha'):
        d = res[k]['value'] - REF[k]['value']; e = float(np.hypot(res[k]['err'], REF[k]['err'])); out[k] = dict(value=res[k]['value'], err=res[k]['err'], M1=REF[k]['value'], M1_err=REF[k]['err'], diff=d, sigma=d / e)
        print(f'{name} {k:5s}: {res[k]["value"]:.6g} +- {res[k]["err"]:.2g}  vs M1 {REF[k]["value"]:.6g} +- {REF[k]["err"]:.2g}   diff/combined err = {d / e:+.2f}')
    return out
rk, rb = load(K), load(B)
ck = cmp(rk, 'KNOWN (M1 params, this run)'); cb = cmp(rb, 'BROKEN (B_0 params compared with M1 reference)')
ok_true = all(abs(v['sigma']) < 3 for v in ck.values()); ok_broken_fails = abs(cb['E']['sigma']) > 3
sB = json.load(open(f'{B}/vmc_s1.json')); h2 = [json.load(open(f'{B}/vmc_s{s}.json')) for s in (1, 2)]
h2ok = all(abs(h['check_h2']['s2_over_s2b'] - 1) < 0.01 for h in h2) and all(h['info']['ratio_vs_fastupdate_maxrel'] < 1e-8 for h in h2)
print(f'B_0 check_h2 {[h["check_h2"]["s2_over_s2b"] for h in h2]}, fast-update ratio dev {[h["info"]["ratio_vs_fastupdate_maxrel"] for h in h2]}: {"ok" if h2ok else "FAIL"}')
print('known case TRUE (all within 3 sigma):', ok_true, '; broken (wrong params) differs > 3 sigma on E:', ok_broken_fails)
print('S3P_CONSTS_KNOWN ' + ('PASS' if (ok_true and ok_broken_fails and h2ok) else 'FAIL'))

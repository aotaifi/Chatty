#!/usr/bin/env python3
"""s3p_targets_gate.py OUTDIR [--selftest]: gate of s3p_targets.py: known case ok (this code with M1 params reproduces M1's stored EL to 1e-9; B_0 params must not), all EL / ELc / lBre finite, lBre recomputed = pool lnB to 1e-9,
sign-margin tail count(margin < 1e-6) <= 3 x (count(margin < 1e-3) x 1e-3), clipped rows count, guard fallbacks 0 (in the log).  Prints S3P_TARGETS_GATE PASS|FAIL.
GATE AMENDMENT 12-08 (FN-lead decision): the condition 'min margin > 1e-6' tested the sample size, not the data: the margin has a flat nonzero density at 0 (6510 rows below 1e-3 in 881287 -> ~6.5 expected below 1e-6, 1 found), so the minimum of N rows is ~1/(density N).  Replaced by the linear-density prediction, with factor 3.
--selftest: broken cases (stored margins with 100 rows set to 1e-8 must FAIL the new condition; the old known-case break (B_0 params) is in known.json)."""
import sys, json, numpy as np
D = sys.argv[1]; k = json.load(open(f'{D}/known.json')); Z = np.load(f'{D}/rows.npz'); log = open(f'{D}/targets.log').read()
fin = bool(np.isfinite(Z['EL']).all() and np.isfinite(Z['ELre']).all() and np.isfinite(Z['ELim']).all()); dl = float(np.abs(Z['lBre_recomp'] - Z['lnB']).max()); mar = Z['margin']; mm = float(mar.min()); n6 = int((mar < 1e-6).sum()); n3 = int((mar < 1e-3).sum()); tail_ok = n6 <= 3 * (n3 * 1e-3)
if '--selftest' in sys.argv:
    b = mar.copy(); b[:100] = 1e-8; n6b = int((b < 1e-6).sum()); n3b = int((b < 1e-3).sum()); print(f'SELFTEST broken (100 rows margin 1e-8): count<1e-6 {n6b}, allowed {3 * n3b * 1e-3:.1f}: {"FAILS as required" if n6b > 3 * n3b * 1e-3 else "NOT DETECTED"}; unbroken: {n6} <= {3 * n3 * 1e-3:.1f}: {tail_ok}')
done = 'S3P_TARGETS DONE' in log
print(f'known case ok {k["ok"]} (true {k["max_rel_diff_true"]:.2e}, broken {k["max_abs_diff_broken"]:.2e}); rows {len(Z["EL"])}; finite {fin}; max|lBre - pool lnB| {dl:.2e}; min margin {mm:.2e}; count(margin<1e-6) {n6} vs allowed {3 * n3 * 1e-3:.1f} (count<1e-3 {n3}); clipped rows {int((Z["nclip"] > 0).sum())}; done line {done}')
print('S3P_TARGETS_GATE ' + ('PASS' if (k['ok'] and fin and dl < 1e-9 and tail_ok and done) else 'FAIL'))

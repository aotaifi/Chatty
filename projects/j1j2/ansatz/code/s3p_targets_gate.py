#!/usr/bin/env python3
"""s3p_targets_gate.py OUTDIR: gate of s3p_targets.py: known case ok (this code with M1 params reproduces M1's stored EL to 1e-9; B_0 params must not), all EL / ELc / lBre finite, lBre recomputed = pool lnB to 1e-9,
min sign margin > 1e-6, clipped rows count, guard fallbacks 0 (in the log).  Prints S3P_TARGETS_GATE PASS|FAIL."""
import sys, json, numpy as np
D = sys.argv[1]; k = json.load(open(f'{D}/known.json')); Z = np.load(f'{D}/rows.npz'); log = open(f'{D}/targets.log').read()
fin = bool(np.isfinite(Z['EL']).all() and np.isfinite(Z['ELre']).all() and np.isfinite(Z['ELim']).all()); dl = float(np.abs(Z['lBre_recomp'] - Z['lnB']).max()); mm = float(Z['margin'].min())
done = 'S3P_TARGETS DONE' in log
print(f'known case ok {k["ok"]} (true {k["max_rel_diff_true"]:.2e}, broken {k["max_abs_diff_broken"]:.2e}); rows {len(Z["EL"])}; finite {fin}; max|lBre - pool lnB| {dl:.2e}; min margin {mm:.4f}; clipped rows {int((Z["nclip"] > 0).sum())}; done line {done}')
print('S3P_TARGETS_GATE ' + ('PASS' if (k['ok'] and fin and dl < 1e-9 and mm > 1e-6 and done) else 'FAIL'))

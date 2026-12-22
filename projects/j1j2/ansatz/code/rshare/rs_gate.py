#!/usr/bin/env python3
"""rs_gate.py OUT : gate of one reachable-share measurement.  PASS = result.json exists; K2 permuted null within 3 sd at >= 80% of the (iso, rel) grid entries; BROKEN (A = B) null reads above 3 sd at the smallest rel shift
(the test is testing).  Prints the null sd at the training-like shift and the planted summary."""
import sys, json, numpy as np
r = json.load(open(sys.argv[1] + '/result.json')); bad = 0; tot = 0; sd_tr = {}
for fam in ('iso', 'rel'):
    t = r['K2_null_perm0'][fam]
    for m, s in zip(t['mean'], t['sd']): tot += 1; bad += abs(m) > 3 * s
    sd_tr[fam] = [(g, s) for g, s in zip(t['grid'], t['sd'])]
b = r['BROKEN_A_eq_B_null']['rel']; brk = b['mean'][-1] / b['sd'][-1]
ok = bad <= 0.2 * tot and brk > 3
print('RS GATE', 'PASS' if ok else 'FAIL', f'null outside 3sd {bad}/{tot}; broken-null z at smallest shift {brk:.1f}; P {r["P"]} npair {r["npair"]} n_A {r["n_A"][0]} n_C {r["n_C"][0]}; null sd rel grid', ' '.join(f'{g:g}:{s:.4f}' for g, s in sd_tr['rel']))
sys.exit(0 if ok else 1)

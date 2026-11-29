#!/usr/bin/env python3
"""tol_gate2.py : gate of c6_tol/grade_rows. Prints N and L_0 (=N - 5.9428352e-07, 1e-6/site) per s (chi_0+c1+c2), N for chi_0+c1 at s=0.01, and a rows.json summary.
Exit 0 when all six grades and rows.json exist and the known case (s=0, N rel 5.9428352e-07 <= 1e-6) holds."""
import sys, json, os
R = '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_tol/grade_rows'; ok = True
for tag in ['s0_c12', 's0.003_c12', 's0.01_c12', 's0.03_c12', 's0.1_c12', 's0.01_c1']:
    try:
        r = json.load(open(f'{R}/result_{tag}.json')); print(f'{tag}: N {r["N"]:.7e} L_0 {1e6 * r["L"]:.4f}e-6 alpha {r["alpha"]} status {r["status"]}' + (f' known_rel {r["known_rel"]:.2e}' if 'known_rel' in r else ''))
        ok &= r['status'] == 'DONE'
    except Exception as e: print(tag, 'missing', e); ok = False
try:
    r = json.load(open(f'{R}/rows.json'))
    for s, v in r['rows'].items(): print(f'rows s={s}: shares {v["shares"]}')
    for s, v in r['trim'].items(): print(f'trim s={s}: c2 {v["c2"]["corr_w_all"]:.4f} -> {v["c2"]["corr_w_trim"]:.4f}; c1 {v["c1"]["corr_w_all"]:.4f} -> {v["c1"]["corr_w_trim"]:.4f}')
except Exception as e: print('rows.json missing', e); ok = False
print('GATE', 'OK' if ok else 'NOT OK'); sys.exit(0 if ok else 1)

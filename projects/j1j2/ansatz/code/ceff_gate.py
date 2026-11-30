#!/usr/bin/env python3
"""ceff_gate.py BASE MODE : gate of c6_ceff (direct-round grades T = chi_0 + c1[sigma] + c2[sigma], sigma = chi_0 | c6_sh shadow | c6_si real | c6_si shuf).
BASE = c6_ceff run dir. Reads BASE/grade/result_<arm>_c12.json (grade_tol.py) and BASE/data/s<arm>/cols/eps.json (standin_eps.py), arm in 0 (sigma = chi_0, known), sh, real, shuf.
Prints per arm: eps_rms, N(T), L = N - 5.9428352e-07, c_eff = (N - 5.9428352e-07)/eps_rms^2.
MODE known: exit 0 iff arm 0 is DONE with |N/5.9428352e-07 - 1| <= 1e-8 and eps_rms <= 1e-9. MODE all: exit 0 iff all four arms are DONE and the known case holds."""
import sys, json
BASE = sys.argv[1]; MODE = sys.argv[2]; N0 = 5.9428352e-07; arms = ['0', 'sh', 'real', 'shuf'] if MODE == 'all' else ['0']; ok = True
for a in arms:
    try:
        r = json.load(open(f'{BASE}/grade/result_{a}_c12.json')); e = json.load(open(f'{BASE}/data/s{a}/cols/eps.json'))['eps_rms']
        N = r['N']; ok &= r['status'] == 'DONE'; c = (N - N0) / e ** 2 if e > 0 else float('nan')
        print(f'arm {a}: eps_rms {e:.5g} N(T) {N:.7e} L {1e6 * (N - N0):.4f}e-6 c_eff {c:.5g} status {r["status"]}')
        if a == '0':
            rel = abs(N / N0 - 1); k = rel <= 1e-8 and e <= 1e-9; ok &= k; print(f'known case: rel {rel:.2e} (<= 1e-8) eps_rms {e:.2e} (<= 1e-9): {"PASS" if k else "FAIL"}')
    except Exception as ex: print(a, 'missing/bad', repr(ex)); ok = False
print('GATE', 'OK' if ok else 'NOT OK'); sys.exit(0 if ok else 1)

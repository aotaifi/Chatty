#!/usr/bin/env python3
"""tol_gate.py : gate of c6_tol. Prints the table s, eps_rms, corr_w(c2,c2_0), corr_w(c1,c1_0), rho (pooled) from the five eps.json files and the known case (s = 0).
Exit 0 when all five exist and the known case holds (s = 0: corr_w = 1 to 1e-9, eps_rms = 0 to 1e-9)."""
import sys, json
DAT = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_tol'; TAGS = ['s0', 's0.003', 's0.01', 's0.03', 's0.1']
ok = True; print('s | eps_rms | corr_w(c2,c2_0) | corr_w(c1,c1_0) | rho_pooled | nbad')
for t in TAGS:
    try:
        e = json.load(open(f'{DAT}/{t}/cols/eps.json')); c = json.load(open(f'{DAT}/{t}/cols/cols.json'))
        cw = {k.split(' | ')[0].rsplit('/', 1)[1]: v['corr_w'] for k, v in e['corr_w'].items()}
        c2, c1 = cw['c2_si.npy'], cw['c1_si.npy']
        print(f'{t[1:]} | {e["eps_rms"]:.6g} | {c2:.6f} | {c1:.6f} | {e["rho_pooled"]:.5g} | {c["nbad"]}')
        if t == 's0': ok &= abs(c2 - 1) < 1e-9 and abs(c1 - 1) < 1e-9 and abs(e['eps_rms']) < 1e-9
    except Exception as ex: print(t, 'missing/unreadable', ex); ok = False
print('KNOWN CASE s=0', 'OK' if ok else 'NOT OK or incomplete'); sys.exit(0 if ok else 1)

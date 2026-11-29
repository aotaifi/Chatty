#!/usr/bin/env python3
"""tol2_gate1.py : gate of c6_tol2 stage 1. Prints N_start (best alpha), alpha_start, N_out = N(T_0) per candidate from round_map.json. Optional args: candidate names (default the four of stage 1). Exit 0 when all are DONE."""
import json, sys
D = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/c6_tol2'; ok = True
for c in (sys.argv[1:] or ['pfaff', 'lam0.9', 'lam0.8', 'lam0.7']):
    try:
        r = json.load(open(f'{D}/{c}/map/round_map.json')); print(f'{c}: N_start {r["N_start"]:.6e} alpha_start {r["alpha_start"]} N_out(T_0) {r["N_out"]:.6e} alpha_out {r["alpha_out"]} status {r["status"]}'); ok &= r['status'] == 'DONE'
    except Exception as e: print(c, 'missing', e); ok = False
print('GATE', 'OK' if ok else 'NOT OK'); sys.exit(0 if ok else 1)

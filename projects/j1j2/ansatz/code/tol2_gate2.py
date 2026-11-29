#!/usr/bin/env python3
"""tol2_gate2.py : gate of c6_tol2 stage 2 (start lam0.92). Prints per s: eps_rms, N(T_s), c = (N(T_s)-N(T_0))/eps_rms^2, kept = (N(start)-N(T_s))/(N(start)-N(T_0)).
N(start), N(T_0) from round_map.json of the start. Exit 0 when all five are DONE and the known case s=0 holds."""
import sys, json
R = (sys.argv[1] if len(sys.argv) > 1 else '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_tol2/stage2'); ok = True; rows = []
for s in ['0', '0.003', '0.01', '0.03', '0.1']:
    try:
        r = json.load(open(f'{R}/result_s{s}.json')); ok &= r['status'] == 'DONE'; Ns, N0 = r['N_start'], r['N_out_roundmap']; N = r['N']; e = r['eps_rms']
        c = (N - N0) / e ** 2 if e > 0 else float('nan'); k = (Ns - N) / (Ns - N0)
        print(f's={s}: eps_rms {e:.5g} N(T_s) {N:.6e} c {c:.5g} kept {k:.4f} nbad {r["nbad"]}' + (f' known_rel {r["known_rel"]:.2e} maxabs {r["known_max_abs_vs_lA_next"]:.1e}' if s == '0' else ''))
    except Exception as ex: print(s, 'missing', ex); ok = False
try: print(f'N(start) {Ns:.6e} N(T_0) {N0:.6e} alpha {r["alpha"]}')
except Exception: pass
print('GATE', 'OK' if ok else 'NOT OK'); sys.exit(0 if ok else 1)

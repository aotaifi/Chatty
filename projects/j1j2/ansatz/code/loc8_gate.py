#!/usr/bin/env python3
"""loc8_gate.py RUNDIR : GATE_OK iff status DONE, NX 2000, known case (term sum vs P1Guide E1 E_L[g](y)-E_L[g](x)) <= 1e-10 on all pairs, broken sign-product version fails it (> 1e-3), and the 6x6 known case gate (c6_known/loc6_gate.py) passed."""
import json, sys, subprocess
R = sys.argv[1]; r = json.load(open(R + '/result.json')); a = r['tab']
g6 = subprocess.run([sys.executable, '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/loc6_gate.py', R + '/c6_known'], capture_output=True, text=True)
ok = r['status'] == 'DONE' and r['NX'] == 2000 and a['known_max_err'] <= 1e-10 and r['broken_known_err'] > 1e-3 and g6.returncode == 0
print('GATE_OK' if ok else 'GATE_FAIL', 'known_err8', a['known_max_err'], 'max|D|', a['known_max_abs_D'], 'broken', r['broken_known_err'], '| 6x6:', g6.stdout.splitlines()[0] if g6.stdout else g6.stderr[-300:])
print('rms_D', a['rms_D'], 'pairs', a['pairs_total'])
print('flip_by_d', [round(v, 4) for v in a['flip_fraction_by_d']]); print('T2share', [round(v, 2) for v in a['share_T2_by_distance']])
for d, v in a['d0'].items(): print('d0', d, round(v['S'], 4), '+-', round(v['S_boot_std'], 4), 'alpha_rms_far', round(v['alpha_rms_far'], 4))
sys.exit(0 if ok else 1)

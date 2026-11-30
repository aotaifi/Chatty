#!/usr/bin/env python3
"""exact_loc_gate.py RUNDIR : GATE_OK iff status DONE, NX = 20000, |E_table - BS.E0| <= 1e-10, exact-variant max|D| <= 1e-9 |E0| (E_L const on the eigenstate: the known case),
Marshall control's code-vs-table known error <= 1e-10 (D itself is large there), and the deliberately broken version (sign products := 1) has max|D| > 1e-3."""
import json, sys
r = json.load(open(sys.argv[1] + '/result.json')); ex = r['variants']['exact']; ma = r['variants']['marsh']; sc = 1e-9 * abs(r['E0_BS'])
ok = (r.get('status') == 'DONE' and r['NX'] == 20000 and abs(r['E_minus_BS_E0']) <= 1e-10 and ex['max_abs_D'] <= sc and ma['known_max_err'] <= 1e-10 and r['broken_max_abs_D'] > 1e-3)
print('GATE_OK' if ok else 'GATE_FAIL', 'E-E0', r['E_minus_BS_E0'], 'residual', r['residual_norm'], 'exact max|D|', ex['max_abs_D'], 'bar', sc, 'rms D', ex['rms_D'], 'marsh known_err', ma['known_max_err'], 'marsh rms D', ma['rms_D'], 'broken max|D|', r['broken_max_abs_D'])
for k, v in r['variants'].items():
    print(k, 'flip_unw', [round(x, 4) for x in v['flip_unweighted']], 'flip_xdraw', [round(x, 4) for x in v['flip_xdraw']], 'flip_bondw1', [round(x, 4) for x in v['flip_bondw1']], 'flip_bondw2', [round(x, 4) for x in v['flip_bondw2']])
sys.exit(0 if ok else 1)

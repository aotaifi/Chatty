#!/usr/bin/env python3
"""loc6_gate.py RUNDIR : GATE_OK iff generic 6x6 (NX 20000) reproduces c6_loc/result.json (S, S_boot not gated, rms_far, rms_D, share_T2) and c6_loc/diag/result.json (flip_fraction_by_d) to <= 1e-9 (relative to max(1,|v|)) for chi0 and start,
known case d0=inf <= 1e-10, and a deliberately broken sign (sign product of x used for y) fails the comparison (>1e-3)."""
import json, sys
R = sys.argv[1]; C6 = '/project/theorie/a/A.Otaifi/runs/j1j2/consol_6x6/c6_loc'
n = json.load(open(R + '/result.json')); o = json.load(open(C6 + '/result.json')); dg = json.load(open(C6 + '/diag/result.json'))
worst = 0.0; rows = []
def cmp(tag, a, b):
    global worst
    e = abs(a - b) / max(1.0, abs(b)); worst = max(worst, e); rows.append((tag, e))
for k in ('chi0', 'start'):
    a = n['amplitudes'][k]; ob = o['amplitudes'][k]; d2 = dg['amplitudes'][k]
    cmp(k + ' rms_D', a['rms_D'], ob['rms_D'])
    for d0 in ob['d0']:
        for q in ('S', 'rms_far', 'alpha_rms_far'): cmp(f'{k} {q}({d0})', a['d0'][d0][q], ob['d0'][d0][q])
    for d, (u, v) in enumerate(zip(a['flip_fraction_by_d'], d2['flip_fraction_by_d'])): cmp(f'{k} flip{d}', u, v)
    for d, (u, v) in enumerate(zip(a['share_T2_by_distance'], ob['share_T2_by_distance'])): cmp(f'{k} T2share{d}', u, v)
kmax = max(n['amplitudes'][k]['known_max_err'] for k in ('chi0', 'start'))
bro = n.get('broken_known_err'); ok = n['NX'] == 20000 and n['status'] == 'DONE' and worst <= 1e-9 and kmax <= 1e-10 and bro is not None and bro > 1e-3
print('GATE_OK' if ok else 'GATE_FAIL', 'max_rel_diff_vs_old', worst, 'known_max_err', kmax, 'broken_diff', bro)
print('S_boot_std new vs old (chi0, d0 0..3):', [round(n['amplitudes']['chi0']['d0'][str(d)]['S_boot_std'], 3) for d in range(4)], [round(o['amplitudes']['chi0']['d0'][str(d)]['S_boot_std'], 3) for d in range(4)])
print('worst', sorted(rows, key=lambda r: -r[1])[:3]); sys.exit(0 if ok else 1)

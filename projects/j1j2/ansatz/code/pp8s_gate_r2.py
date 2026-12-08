#!/usr/bin/env python3
"""pp8s_gate_r2.py OUTDIR : gate of the round-2 sign table (pp8s_sign_r2.py; OUTDIR/K/pp8s_sign_r2.json and OUTDIR/PP/pp8s_sign_r2.json).
Prints the table (D2, cure, spoil, flip per a2) and PASS/FAIL per check; exit 0 iff all pass.
Checks: (b) lemma E_L1 vs direct determinants on the check rows rel <= 1e-10, both broken versions (nosign, nonet) fail it; (c) lnB, E_L of the two-swap call
vs round-1 eval npz rel <= 1e-10; (a) a2 = 0: D2 = D1, cure = spoil = flip = 0, and K-pool D1 within 3 sigma of the full-set round-1 value 4.0215e-4;
identity D2 = D1 - cure + spoil for every a2; K pool >= 1e5 rows on 160 chains."""
import sys, json, os
d = sys.argv[1]; ok = True
def chk(name, cond, msg):
    global ok
    ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'} {name}: {msg}")
for pn in ('K', 'PP'):
    f = f'{d}/{pn}/pp8s_sign_r2.json'
    if not os.path.exists(f): chk(f'{pn} json', False, f'missing {f}'); continue
    r = json.load(open(f)); p = r['pools'][pn]
    if 'check_b' in p:
        b = p['check_b']; chk(f'{pn} (b) lemma vs direct', b['verdict'] == 'PASS', f"ok {b['ok']} | nosign {b['nosign']} | nonet {b['nonet']} | rows {b['n_rows']} configs {b['n_two_exchange_configs']}")
    c = p['check_c']; chk(f'{pn} (c) round-1 inputs', c['pass'], str(c))
    for wn in ('born0', 'born1'):
        if wn not in p: continue
        v, e = p[wn]['value'], p[wn]['boot_err']
        print(f"TABLE {pn} {wn} rows {p['n_rows']} chains {p['n_chains']} ess {p[wn]['ess']:.0f} D0 {v['D0']:.4e}({e['D0']:.1e}) D1 {v['D1']:.4e}({e['D1']:.1e})")
        for k in r['a2'] + ['minusH']:
            if k not in v: continue
            print(f"TABLE {pn} {wn} a2 {k:>6} " + ' '.join(f"{q} {v[k][q]:.3e}({e[k][q]:.1e})" for q in ('D2', 'cure', 'spoil', 'flip')))
            chk(f'{pn}/{wn}/{k} identity', abs(v[k]['D2'] - (v['D1'] - v[k]['cure'] + v[k]['spoil'])) < 1e-12, 'D2 = D1 - cure + spoil')
        z = v['0.0']; chk(f'{pn}/{wn} (a) a2=0', z['D2'] == v['D1'] and z['flip'] == 0 and z['cure'] == 0 and z['spoil'] == 0, f"D2 {z['D2']:.4e} D1 {v['D1']:.4e}")
        if pn == 'K' and wn == 'born0':
            chk('K (a) D1 vs full-set round 1', abs(v['D1'] - 4.021507287593317e-4) < 3 * e['D1'], f"D1 {v['D1']:.4e}({e['D1']:.1e}) vs 4.0215e-4")
    if pn == 'K': chk('K rows', p['n_rows'] >= 100000 and p['n_chains'] == 160, f"{p['n_rows']} rows {p['n_chains']} chains")
print('GATE_R2 ' + ('PASS' if ok else 'FAIL')); sys.exit(0 if ok else 2)

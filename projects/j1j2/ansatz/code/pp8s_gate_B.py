#!/usr/bin/env python3
"""pp8s_gate_B.py SIGN_JSON : gate of stage A part B (pp8s_sign.json).  Prints the sign table and PASS/FAIL per check; exit 0 iff all pass.
Checks: (1) K vs K = 0 exactly on every pool; (2) broken counter: PP vs PP-with-1%-random-flips within 4 sigma of the realised flipped fraction (~1e-2) on every pool
and born0 weight; (3) identity D1 = D0 - cure + spoil (asserted in the script, rechecked); (4) PP pool: mean E_L[PP] per site within 5e-4 of the consts' E/64
(the pool is a Born pool of the PP, so <E_L> = E); (5) PP and K real up to their phases (max phase deviation < 1e-8); (6) rows >= 1e5 on the PP pool."""
import sys, json
r = json.load(open(sys.argv[1])); ok = True
def chk(name, cond, msg):
    global ok
    ok &= bool(cond); print(f"{'PASS' if cond else 'FAIL'} {name}: {msg}")
for pn, p in r['pools'].items():
    for wn in ('born0', 'born1'):
        if wn not in p: continue
        v, e = p[wn]['value'], p[wn]['boot_err']
        print(f"TABLE pool {pn} weight {wn} rows {p['n_rows']} chains {p['n_chains']} ess {p[wn]['ess']:.0f} | " + ' '.join(f"{k} {v[k]:.4e}({e[k]:.1e})" for k in ('D0', 'D1', 'cure', 'spoil', 'flip', 'PP_vs_Marshall', 'X1_vs_Marshall', 'K_vs_Marshall', 'PP_vs_PPbroken1pct')))
        chk(f'{pn}/{wn} K_vs_K', v['K_vs_K'] == 0.0, f"{v['K_vs_K']}")
        chk(f'{pn}/{wn} identity', abs(v['D1'] - (v['D0'] - v['cure'] + v['spoil'])) < 1e-12, f"D1 {v['D1']:.6e} vs D0-cure+spoil {v['D0'] - v['cure'] + v['spoil']:.6e}")
        if wn == 'born0':
            b = v['PP_vs_PPbroken1pct']; t = p['broken_rows_flipped']; s = max(e['PP_vs_PPbroken1pct'], 1e-12)
            chk(f'{pn}/{wn} broken counter sees 1%', abs(b - t) < 4 * s and b > 0.005, f"measured {b:.4e} +- {s:.1e}, rows flipped {t:.4e}")
    chk(f'{pn} reality', p['max_phase_dev_PP'] < 1e-8 and p['max_phase_dev_K'] < 1e-8, f"PP {p['max_phase_dev_PP']:.1e} K {p['max_phase_dev_K']:.1e}")
if 'PP' in r['pools']:
    p = r['pools']['PP']; E = r['E1'] / 64
    chk('PP pool <E_L>', abs(p['mean_EL_PP_per_site'] - E) < 5e-4, f"mean E_L/site {p['mean_EL_PP_per_site']:.6f} vs consts E/site {E:.6f}")
    chk('PP pool rows >= 1e5', p['n_rows'] >= 100000, f"{p['n_rows']} rows, {p['n_chains']} chains")
print('GATE_B ' + ('PASS' if ok else 'FAIL')); sys.exit(0 if ok else 2)

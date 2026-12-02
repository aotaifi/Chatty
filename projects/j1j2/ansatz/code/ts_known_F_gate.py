#!/usr/bin/env python3
"""ts_known_F_gate.py KNOWN_JSON (output of ts_known_F.py): known cases of mode F and its broken versions; exit 0 = all pass.
Bars: equal-to-known <= 1e-11 relative to the max entry (rows rate, d_FN) and in values (log|psi|, E_L, sign count 0); broken versions must DIFFER (max_rate rel > 1e-3, or sign differences > 0);
the stress set must contain u < 0 rows (else the sgn(u) check is vacuous)."""
import sys, json
r = json.load(open(sys.argv[1])); ok = True; out = []
def same(k, bar=1e-11, keys=('max_rate_rel', 'max_dFN_rel', 'max_dlogabs', 'max_dEL')):
    global ok
    d = r[k]; v = max(d[x] for x in keys if x in d); p = v <= bar and d.get('n_rate_sign_diff', 0) == 0 and d.get('n_sign_diff', 0) == 0; ok &= p; out.append(f'{k} {v:.1e} {"PASS" if p else "FAIL"}')
def differ(k):
    global ok
    d = r[k]; p = d.get('max_rate_rel', 0) > 1e-3 or d.get('n_sign_diff', 0) > 0 or d.get('n_rate_sign_diff', 0) > 0; ok &= p; out.append(f'{k} (broken, must differ) rate_rel {d.get("max_rate_rel", float("nan")):.1e} sign_diff {d.get("n_sign_diff", d.get("n_rate_sign_diff"))} {"PASS" if p else "FAIL"}')
for k in ('a_values_F0_vs_E1', 'a_rows_oneswap_F0_vs_E1', 'a_rows_twoswap_F0_vs_E1', 'b_rows_oneswap_F1e6_vs_P0', 'c_values_Fsgn0_vs_K', 'c_rows_oneswap_Fsgn0_vs_K', 'c_rows_twoswap_Fsgn0_vs_K'):
    if k == 'b_values_F1e6_vs_P0': continue
    same(k, keys=('max_rate_rel', 'max_dFN_rel', 'max_dlogabs', 'max_dEL'))
d = r['b_values_F1e6_vs_P0']; p = d['max_dlogabs'] <= 1e-11 and d['n_sign_diff'] == 0; ok &= p; out.append(f'b_values_F1e6_vs_P0 (logabs - ln delta, sign; P0 forms no E_L) {d["max_dlogabs"]:.1e} {"PASS" if p else "FAIL"}')
for k in ('c_values_Fsgn0_vs_F0_MUST_DIFFER', 'c_values_Fsgn0.1_vs_F0.1_MUST_DIFFER', 'c_rows_oneswap_Fsgn0_vs_F0_MUST_DIFFER', 'c_rows_oneswap_Fsgn0.1_vs_F0.1_MUST_DIFFER', 'c_rows_twoswap_Fsgn0_vs_F0_MUST_DIFFER'): differ(k)
p = r['n_u_negative_stress'] > 0; ok &= p; out.append(f'stress rows with u<0: {r["n_u_negative_stress"]} {"PASS" if p else "FAIL"}')
print(f'KNOWN CASE F ({r["n_conf"]} configurations): ' + '; '.join(out)); print('KNOWN CASE F ' + ('PASS' if ok else 'FAIL')); sys.exit(0 if ok else 1)

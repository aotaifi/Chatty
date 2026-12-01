#!/usr/bin/env python3
"""ts_known_gate.py ARM KNOWN_JSON: the arm's known-case line on the two-swap code (ts_known_cases.py / ej_check*.py / s1_check_s1.py output); exit 0 = pass.  Bars: <= 1e-10 relative to the max entry (the registered two-swap bar), broken versions must exceed 1e-3."""
import sys, json
arm, f = sys.argv[1], sys.argv[2]; r = json.load(open(f)); ok = True; out = []
def chk(name, d, keys=('max_rate_rel', 'max_dFN_rel'), bar=1e-10):
    global ok
    v = max(d[k] for k in keys); p = v <= bar and d.get('n_rate_sign_diff', 0) == 0; ok &= p; out.append(f'{name}: max rel {v:.2e} sign diff {d.get("n_rate_sign_diff")} {"PASS" if p else "FAIL"}')
def broke(name, d):
    global ok
    v = d['max_rate']; p = v > 1e-3; ok &= p; out.append(f'{name} (broken, must differ): {v:.2e} {"PASS" if p else "FAIL"}')
if arm in ('EJ4', 'EJ13'): chk('EJ0 two-swap vs P0', r['a_EJ0_twoswap_vs_P0']); chk('c_' + arm, r['c_' + arm]); broke('bc_swap EJ4 guard off', r['d_broken_bc_swap_EJ4_guard_off'])
elif arm == 'E1': chk('EB0 two-swap vs E1 (one-swap)', r['b_EB0_twoswap_vs_E1']); chk('E1 two-swap vs one-swap', r['f_E1_twoswap_vs_oneswap']); broke('bc_swap EJ4 guard off', r['d_broken_bc_swap_EJ4_guard_off'])
elif arm in ('Eb4', 'Eb13'): chk('EB0 two-swap vs E1 (one-swap)', r['b_EB0_twoswap_vs_E1']); chk('c_' + arm.replace('b', 'B'), r['c_' + arm.replace('b', 'B')]); broke('bc_swap EJ4 guard off', r['d_broken_bc_swap_EJ4_guard_off'])
elif arm == 'B1': chk('B1 grade_pp vs grade_bare', r['e_B1_grade_pp_vs_grade_bare']); chk('B1 pad 32 vs unpadded', r['e_B1_pad32_vs_unpadded'])
print('KNOWN CASE ' + arm + ': ' + '; '.join(out)); sys.exit(0 if ok else 1)

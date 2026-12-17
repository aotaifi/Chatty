#!/usr/bin/env python3
"""ws8r5_gate.py RESULTS_JSON [STEPTEST_JSON]: gate of ROUND 5 PRE-SCORE 8x8.  PASS only if every known case holds:
 identity E_L = -(sum J/4) - 1/2 sum J_b sum_j c_j z_bj  (rel resid < 1e-6, R2 > 0.9999) and the sign-flipped version fails (R2 < 0.5);
 closure by least squares on [tangent + all candidates] gives R2 train and held > 0.999 and the permuted target does not (held < 0.5);
 E_L reproduced from the neighbour sums (rel 1e-9); candidate pipeline: a planted combination of 3 candidates is picked first and fitted (R2 > 0.99), a permuted target is not (R2 < 0.2);
 plain-step estimator equals the exact two-hop table of ws8joint (steptest.json pass)."""
import sys, json
r = json.load(open(sys.argv[1])); k = r['known']; bad = []; cp = k.get('candidate_pipeline', {})
if not k.get('identity_pass'): bad.append('identity/broken-sign')
cl = k['closure_regression']
if not (cl['R2_train'] > 0.999 and cl['R2_held'] > 0.999): bad.append(f"closure R2 train {cl['R2_train']:.4f} held {cl['R2_held']:.4f}")
if not k['closure_regression_permuted_target_R2_held'] < 0.5: bad.append('closure permuted')
if not r['step_checks']['E_L_identity_pass']: bad.append('E_L from neighbours')
r3 = (cp.get('R2_at_3') or {}).get('fixed', {}); pm = (cp.get('permuted_target_R2_k4') or {}).get('fixed', {})
if sorted(cp.get('picked', [])) != sorted(cp.get('planted', [-1])) or not (r3.get('R2_held', 0) > 0.99): bad.append('candidate pipeline planted')
if not pm.get('R2_held', 1) < 0.2: bad.append('candidate pipeline permuted')
if len(sys.argv) > 2:
    st = json.load(open(sys.argv[2]))
    if not st.get('pass'): bad.append('step estimator vs exact table')
print(('WS8R5 GATE FAIL: ' + '; '.join(bad)) if bad else f"WS8R5 GATE PASS: identity resid {k['identity_max_rel_resid']:.1e}, broken-sign R2 held {k['broken_sign_R2_held']:.3g}, closure R2 train {cl['R2_train']:.5f} held {cl['R2_held']:.5f}")
sys.exit(1 if bad else 0)

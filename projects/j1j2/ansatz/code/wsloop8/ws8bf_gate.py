"""gate for the backflow_score run: known cases must pass (and their broken versions fail) and the score json must be complete."""
import json, sys, os
R = sys.argv[1]; ok = True; msg = []
try:
    k = json.load(open(f'{R}/known.json'))
    c = [('eq4', k['eq4']['max_rel_resid'] < 1e-8 and k['eq4']['max_rel_resid_broken_sign'] > 1e-2),
         ('eq19_rowwise', k['eq19_rowwise']['X_minus_Dp_1_J_maxabs'] < 1e-8 * max(1, k['eq19_rowwise']['scale_X']) and k['eq19_rowwise']['X_minus_Dp_1_J_maxabs_broken_sign'] > 1e-2 and k['eq19_rowwise']['dprime_vs_tangent_maxabs'] < 1e-8 * max(1, k['eq19_rowwise']['scale_X'])),
         ('eq19_projected', k['eq19_projected']['rel_diff_max'] < 1e-6 and k['eq19_projected']['rel_diff_broken_sign_min'] > 1e-2)]
    for nm, v in c: ok &= v; msg.append(f'{nm}={"PASS" if v else "FAIL"}')
    p = json.load(open(f'{R}/pb_known.json'))
    c2 = [('pb_tau0', p['tau0_amp_over_psi_minus_1_max'] < 1e-9), ('pb_fd', p['fd_max_rel_err'] < 1e-4), ('pb_broken_changes', p['broken_weight_c2_rel_change_median'] > 1e-2),
          ('pb_d1_in_span', max(p['first_derivative_in_span']['rel_residual_plain_u05_1_2_4']) < 1e-4 and min(p['first_derivative_in_span']['rel_residual_broken_weight_u1']) > 1e-2)]
    for nm, v in c2: ok &= v; msg.append(f'{nm}={"PASS" if v else "FAIL"}')
    ps = json.load(open(f'{R}/pb_score.json')); d2 = all(f'split_{t}' in ps for t in 'ABC'); ok &= d2; msg.append(f'pb_score_complete={d2}')
    s = json.load(open(f'{R}/backflow_score.json')); done = all(f'split_{t}' in s for t in 'ABC'); ok &= done; msg.append(f'score_complete={done}')
except Exception as e:
    ok = False; msg.append(f'ERROR {e!r}')
print(('QUOTABLE ' if ok else 'NOT QUOTABLE ') + ' '.join(msg))

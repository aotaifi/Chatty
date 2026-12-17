"""gate for the backflow_score run: known cases must pass (and their broken versions fail) and the score json must be complete."""
import json, sys, os
R = sys.argv[1]; ok = True; msg = []
try:
    k = json.load(open(f'{R}/known.json'))
    c = [('eq4', k['eq4']['max_rel_resid'] < 1e-8 and k['eq4']['max_rel_resid_broken_sign'] > 1e-2),
         ('eq19_rowwise', k['eq19_rowwise']['X_minus_Dp_1_J_maxabs'] < 1e-8 * max(1, k['eq19_rowwise']['scale_X']) and k['eq19_rowwise']['X_minus_Dp_1_J_maxabs_broken_sign'] > 1e-2 and k['eq19_rowwise']['dprime_vs_tangent_maxabs'] < 1e-8 * max(1, k['eq19_rowwise']['scale_X'])),
         ('eq19_projected', k['eq19_projected']['rel_diff_max'] < 1e-6 and k['eq19_projected']['rel_diff_broken_sign_min'] > 1e-2)]
    for nm, v in c: ok &= v; msg.append(f'{nm}={"PASS" if v else "FAIL"}')
    s = json.load(open(f'{R}/backflow_score.json')); done = all(f'split_{t}' in s for t in 'ABC'); ok &= done; msg.append(f'score_complete={done}')
except Exception as e:
    ok = False; msg.append(f'ERROR {e!r}')
print(('QUOTABLE ' if ok else 'NOT QUOTABLE ') + ' '.join(msg))

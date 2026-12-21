import json, sys
r = json.load(open('et6d_results.json')); dE = (r['E_chi'] - (-18.137147540071616)) / 36
ok = r['homogeneity_residual_rel'] < 1e-6 and abs(dE - 1.1870461753006447e-05) < 2e-7 and r['E1'] < -21.96 and r['E1'] > -21.98 and 0 <= r['tangent_share_second_step'] <= 1 and max(r['null_tangent_share']) < 0.01
print('ET6D GATE', 'PASS' if ok else 'FAIL', 'tangent_share_second_step', r['tangent_share_second_step'], 'null', r['null_tangent_share'], 'homog', r['homogeneity_residual_rel'], 'dE_site', dE); sys.exit(0 if ok else 1)

"""gate_anat.py DIR: known cases of LOST PART ANATOMY must pass (max_rel_resid < 1e-9, broken b*c sign > 1e-2) and the result files exist."""
import sys, json, os
d = sys.argv[1]; ok = True
for fn in ('known_psi3.json', 'known_psi4.json', 'known_six.json'):
    r = json.load(open(f'{d}/{fn}'))
    for k, v in r.items():
        if isinstance(v, dict) and 'max_rel_resid' in v:
            good = v['max_rel_resid'] < 1e-9 and v['broken_bc_max_rel_resid'] > 1e-2; ok &= good; print(fn, k, 'PASS' if good else 'FAIL', v['max_rel_resid'], v['broken_bc_max_rel_resid'])
for fn in ('anatomy_8x8.json', 'anatomy_6x6.json', 'six_exact_tangent.json'): e = os.path.exists(f'{d}/{fn}'); ok &= e; print(fn, 'exists' if e else 'MISSING')
print('GATE', 'PASS' if ok else 'FAIL')

import sys, json, os
d = sys.argv[1]; sd = '/scratch/a/A.Otaifi/wsloop_8x8_data/anatomy'; ok = True
for fn in ('known_psi3.json', 'known_psi4.json', 'known_six.json'):
    r = json.load(open(f'{d}/{fn}'))
    for k, v in r.items():
        if isinstance(v, dict) and 'max_rel_resid' in v:
            good = v['max_rel_resid'] < 1e-9 and v['broken_bc_max_rel_resid'] > 1e-2; ok &= good; print(fn, k, 'PASS' if good else 'FAIL', v['max_rel_resid'], v['broken_bc_max_rel_resid'])
for fn in ('pieces_psi3.npz', 'pieces_psi4.npz', 'pieces_six.npz', 'six_exact_tangent.json'): e = os.path.exists(f'{sd}/{fn}'); ok &= e; print(fn, 'exists' if e else 'MISSING')
print('GATE', 'PASS' if ok else 'FAIL')

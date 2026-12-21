import json, os, sys
r = json.load(open('et6_results.json')); s = r['stats']; ok = os.path.getsize('/scratch/a/A.Otaifi/exact_tables_6x6/G.npz') > 0
ok = ok and s['eq4_max'] < 1e-6 * s['eq4_scale'] and s['eq4_broken_max'] > 1e-3 * s['eq4_scale'] and s['nsing'] <= 100 and abs(r['closure_rel_resid']) < 1e-4
print('ET6 GATE', 'PASS' if ok else 'FAIL', 'k50', r['singles']['k50'], 'modes_for_half', r['seed_modes']['modes_for_half'], 'eq4', s['eq4_max'], s['eq4_scale']); sys.exit(0 if ok else 1)

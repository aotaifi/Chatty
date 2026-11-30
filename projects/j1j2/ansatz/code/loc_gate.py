#!/usr/bin/env python3
"""loc_gate.py RUNDIR : gate of c6_loc. GATE_OK iff status DONE, canon checks pass, known case (d0 = infinity vs rep tables) <= 1e-10 on chi_0 and start,
the deliberately broken canonicalisation (no spin flip) fails the known case (> 1e-3), and NX = 20000."""
import json, sys
r = json.load(open(sys.argv[1] + '/result.json')); a = r['amplitudes']
ok = (r.get('status') == 'DONE' and r['NX'] == 20000 and r['check_rep_of_config_eq_rep'] and r['check_rep_vs_nb_tables_3000_reps']
      and all(a[k]['known_max_err'] <= 1e-10 for k in ('chi0', 'start', 'marsh_chi0', 'marsh_start')) and isinstance(r['broken_canon_known_err_chi0'], float) and r['broken_canon_known_err_chi0'] > 1e-3
      and r['broken_canon_no_flip_mismatch_of_200_reps'] > 0)
print('GATE_OK' if ok else 'GATE_FAIL', 'known_err', {k: a[k]['known_max_err'] for k in a}, 'broken_known_err', r['broken_canon_known_err_chi0'])
for k in a: print(k, 'rms_D', a[k]['rms_D'], {d: (round(v['S'], 4), round(v['alpha_rms_far'], 5)) for d, v in a[k]['d0'].items() if int(d) <= 3})
print('bar', json.dumps(r['bar_conversion']))
for k in a:
    if k.startswith(('signfree', 'marsh')) or k in ('chi0', 'start'):
        print(k, 'flip_fraction_by_d', [round(x, 4) for x in a[k]['flip_fraction_by_d']], 'far_sq_share_signflip@d0=2', round(a[k]['d0']['2']['share_far_sq_from_signflip_terms'], 3))
sys.exit(0 if ok else 1)

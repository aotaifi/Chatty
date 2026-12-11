"""gate_star.py RUNDIR: job B of ampstep_6x6. PASS: star_A.json and star_PA.json exist, 61d bound holds for both, pp_arm3/amp_PP.json done."""
import sys, json, os
R = sys.argv[1]; fails = []; parts = []
for st in ('A', 'PA'):
    p = f'{R}/star_{st}.json'
    if not os.path.exists(p): fails.append(f'star_{st} missing'); continue
    d = json.load(open(p))
    if not d['bound_holds']: fails.append(f'{st}: 61d BOUND VIOLATED')
    parts.append(f'{st}: E*-E0 {d["E_star_site"]:.3e}/site = {100*d["E_star_share_of_E_FN_guide"]:.1f}% of E_FN; eps {d["eps"]:.3e}; bound {d["bound_site"]:.3e}')
p = f'{R}/pp_arm3/amp_PP.json'
if not (os.path.exists(p) and json.load(open(p)).get('done')): fails.append('pp_arm3 not done')
print(('AMPSTEP6B GATE FAIL: ' + '; '.join(fails) + ' || ' if fails else 'AMPSTEP6B GATE PASS: ') + ' || '.join(parts))

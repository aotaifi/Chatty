"""gate_amp.py RUNDIR: gate of runs/j1j2/ampstep_6x6.  PASS needs for each of A, PA, PP: json done, start E_FN reproduces the symK_6x6 record (2e-8 per site),
sign disagreement with the exact GS equal to the start's on every arm final (asserted in the run), every arm final E_FN <= start, arm1 monotone (violations 0).
Also needs test4.json (4x4 known case + broken arm, written by test4.py).  Prints one verdict line."""
import sys, json, os
R = sys.argv[1]; fails = []; lines = []
t4 = f'{R}/test4.json'
if not os.path.exists(t4): fails.append('test4.json missing')
missing = []
for st in ('A', 'PA', 'PP'):
    p = f'{R}/amp_{st}.json'
    if not os.path.exists(p): missing.append(st); continue
    d = json.load(open(p))
    if not d.get('done'): missing.append(st + '(not done)'); continue
    s = d['start']
    if abs(s['diff_to_record']) > 2e-8: fails.append(f'{st}: start E_FN off the record by {s["diff_to_record"]:.2e}')
    parts = [f'{st}: start {s["E_FN_site"]:.4e}']
    for k, a in d['arms'].items():
        if k.startswith('arm2'):
            for c, v in a.items(): parts.append(f'arm2 {c} {v["removed_share"]*100:.1f}%')
            continue
        if 'final_E_FN_site' not in a: fails.append(f'{st}/{k}: no final'); continue
        if abs(a['sign_disagree_final'] - a['sign_disagree_start']) > 1e-15: fails.append(f'{st}/{k}: signs')
        if a['final_E_FN_site'] > s['E_FN_site'] + 1e-12: fails.append(f'{st}/{k}: final above start')
        if k.startswith('arm1') and a.get('violations', 0): fails.append(f'{st}/{k}: non-monotone steps {a["violations"]}')
        parts.append(f'{k[:8]}{k[-3:] if "arm3" in k else ""} {a["removed_share"]*100:.1f}% ({a["stop"]})')
    lines.append('; '.join(parts))
v = 'FAIL' if fails else ('PARTIAL' if missing else 'PASS')
print(f'AMPSTEP6 GATE {v}: ' + (' | '.join(fails + ['missing ' + ','.join(missing)] * bool(missing) ) if (fails or missing) else '') + ' || ' + ' || '.join(lines))

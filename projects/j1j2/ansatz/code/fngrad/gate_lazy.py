import sys, json, os
R = sys.argv[1]; fails = []; parts = []
for st in ('A', 'PA'):
    p = f'{R}/lazy_{st}.json'
    if not os.path.exists(p): fails.append(st + ' missing'); continue
    d = json.load(open(p))
    if 'param_space' not in d: fails.append(st + ' no param space')
    if d['cos_born_at_largest_m'] < 0.99: fails.append(f'{st} known case cos at m={d["largest_m"]} only {d["cos_born_at_largest_m"]:.4f}')
    parts.append(f'{st}: m=1 cos {d["one_sweep_cos_born"]:.3f}, first m>=0.9: {d.get("m_first_ge_0.9")}, cos at m={d["largest_m"]} {d["cos_born_at_largest_m"]:.4f}')
print('FNGRAD LAZY GATE ' + ('FAIL: ' + '; '.join(fails) + ' || ' if fails else 'PASS: ') + ' | '.join(parts))

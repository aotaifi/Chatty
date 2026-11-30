#!/usr/bin/env python3
"""grade_gpu_gate.py RUNDIR : gate of the grade_gpu validation job. (a) a_s0_c12 faithful N within 1e-8 of 5.942835229354337e-07 (CPU, cpu/profile run) and of 5.9428352e-07 to 1e-6 (the old known-case line);
(b) every faithful known case within 1e-8 of its recorded N (>= 4 tables); (c) shuffled sign table: N >= 100x the recorded N. Prints one verdict line; exit 0 only if all pass."""
import sys, json, glob, os
RUN = sys.argv[1]; res = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f'{RUN}/results/*.json')}
fails = []; lines = []
for k, d in sorted(res.items()):
    if d.get('status') != 'DONE': fails.append(f'{k} status {d.get("status")}')
fa = {k: d for k, d in res.items() if k.endswith('_faithful')}
if len(fa) < 5: fails.append(f'only {len(fa)} faithful results')
for k, d in sorted(fa.items()):
    lines.append(f'{k} N {d["N"]:.10e} rel {d["known_rel"]:.2e}')
    if not d['known_pass']: fails.append(f'{k} rel {d["known_rel"]:.2e} > 1e-8')
a = fa.get('a_s0_c12_faithful')
if a and abs(a['N'] / 5.9428352e-07 - 1) > 1e-6: fails.append('a vs 5.9428352e-07 > 1e-6')
c = res.get('c_shuffled_sign')
if not c: fails.append('no shuffled-sign result')
elif c['N'] < 100 * c['known_N']: fails.append(f'shuffled sign N {c["N"]:.3e} not >= 100x')
else: lines.append(f'c_shuffled_sign N {c["N"]:.4e} = {c["N"] / c["known_N"]:.3g} x recorded')
print('GATE ' + ('FAIL ' + '; '.join(fails) if fails else 'PASS'), '|', ' | '.join(lines)); sys.exit(1 if fails else 0)

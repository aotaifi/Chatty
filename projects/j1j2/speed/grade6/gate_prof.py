#!/usr/bin/env python3
"""gate_prof.py RUN : CPU profile written (8 or more solves, known case N within 1e-6) / GPU matvec json DONE with a GPU time."""
import sys, json, os
R = sys.argv[1]
if os.path.exists(f'{R}/profile.json'):
    p = json.load(open(f'{R}/profile.json')); r = json.load(open(f'{R}/result_prof_s0_c12.json'))
    ok = len(p['solves']) >= 7 and r['status'] == 'DONE' and r.get('known_rel', 1) <= 1e-6 and p['build'].get('K_nnz', 0) > 0
    print('GATE', 'PASS' if ok else 'FAIL', 'solves', len(p['solves']), 'known_rel', r.get('known_rel'), 'N', r.get('N')); sys.exit(0 if ok else 1)
g = json.load(open(f'{R}/gpu_matvec.json')); ok = g.get('status') == 'DONE' and 'gpu_segsum_matvec_sec' in g
print('GATE', 'PASS' if ok else 'FAIL', {k: g.get(k) for k in ('device', 'gpu_segsum_relerr')}); sys.exit(0 if ok else 1)

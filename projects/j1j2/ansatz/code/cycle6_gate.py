#!/usr/bin/env python3
"""cycle6_gate.py ROOT: reads ROOT/{unlagged,lagged,brokenE}/result_arm.json, prints N per round and verdict lines (lagged-R1 test, registered PASS N_3<=0.45e-6, KILL >=0.70e-6)."""
import json, sys, os
R = sys.argv[1]; REC = [0.946, 0.594, 0.441, 0.359]; out = {}
for m in ('unlagged', 'lagged', 'brokenE'):
    p = f'{R}/{m}/result_arm.json'
    if not os.path.exists(p): print(f'{m}: no result yet'); continue
    j = json.load(open(p)); N = [x['N'] * 1e6 for x in sorted(j['rounds'], key=lambda x: x['round'])]; out[m] = (j.get('status'), N)
    print(f'{m}: status {j.get("status")} N(1e-6) per round {[round(x, 4) for x in N]} rounds {len(N)}')
    for s in j.get('signs_per_round', []): print(f'  k={s["k"]} flips vs s2 {s["n_flips"]} w {s["flip_w"]:.4e} overlap {s.get("overlap_with_unlagged")}')
if 'unlagged' in out and out['unlagged'][0] == 'DONE':
    ok = all(abs(a - b) < 0.0015 for a, b in zip(out['unlagged'][1], REC)); print('KNOWN CASE', 'PASSED' if ok else 'FAILED', 'unlagged vs recorded', REC)
if 'lagged' in out and out['lagged'][0] == 'DONE' and len(out['lagged'][1]) == 4:
    n3 = out['lagged'][1][3]; print(f'VERDICT lagged N_3 {n3:.4f}e-6:', 'PASS' if n3 <= 0.45 else ('KILL' if n3 >= 0.70 else 'BETWEEN'))
if 'brokenE' in out and 'lagged' in out and out['brokenE'][0] == 'DONE' and out['lagged'][0] == 'DONE':
    d = abs(out['brokenE'][1][3] - out['lagged'][1][3]); print(f'BROKEN differs: N_3 {out["brokenE"][1][3]:.4f} vs {out["lagged"][1][3]:.4f}', 'YES' if d > 0.005 else 'NO')

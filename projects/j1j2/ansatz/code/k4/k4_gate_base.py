"""k4_gate_base.py RUN: per-arm sec/block (median of blocks 3..) and rows per block from RUN/base/<ARM>/blocks.jsonl; prints one line per arm and a verdict line."""
import sys, json, numpy as np, os
R = sys.argv[1]; ok = True
for arm in ('P0', 'X1'):
    p = f'{R}/base/{arm}/blocks.jsonl'
    if not os.path.exists(p): print(f'{arm}: MISSING'); ok = False; continue
    r = [json.loads(l) for l in open(p)]
    s = np.array([x['sec'] for x in r]); rows = np.array([x['rows'] for x in r])
    print(f'{arm}: blocks {len(r)} sec/block median(3..) {np.median(s[2:]) if len(s) > 2 else float("nan"):.2f} all {np.round(s, 1).tolist()} rows/block {rows[2:].mean() if len(s) > 2 else float("nan"):.0f}')
print('GATE_OK' if ok else 'GATE_INCOMPLETE')

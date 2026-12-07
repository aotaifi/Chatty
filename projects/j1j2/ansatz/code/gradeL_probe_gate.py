"""gradeL_probe_gate.py RUN: gate of the 10x10 code probe (r10_codeprobe).  Reads RUN/out/known/known.json (gradeL_known.py on the GPU) and the timing
chains RUN/out/P0, RUN/out/F (gradeL.py blocks.jsonl).  Prints every known case's PASS/FAIL line and, per chain, s/block = median over the blocks after
the first two (compile), with min/max and the count.  Last line: GRADEL_PROBE PASS (all known cases pass and both chains have >= 5 timed blocks) | FAIL <why>."""
import json, os, sys
import numpy as np
R = sys.argv[1]; why = []
kj = os.path.join(R, 'out', 'known', 'known.json')
if os.path.exists(kj):
    k = json.load(open(kj)); print('known cases device', k.get('device'), 'sec', round(k.get('sec', 0)))
    for n, v in k.items():
        if isinstance(v, dict) and 'pass_' in v:
            print(('PASS ' if v['pass_'] else 'FAIL ') + n + ' ' + ' '.join(f'{a}={b}' for a, b in v.items() if a != 'pass_'))
    if not k.get('all_pass'): why.append('known case failed')
else: why.append('no known.json')
for c in ('P0', 'F'):
    f = os.path.join(R, 'out', c, 'blocks.jsonl')
    if not os.path.exists(f): why.append(f'no {c} blocks'); continue
    rec = [json.loads(l) for l in open(f)]; s = np.array([r['sec'] for r in rec]); t = s[2:]
    em = np.array([r['emix'] for r in rec]) / 100
    info = json.load(open(os.path.join(R, 'out', c, 'run_info.json')))
    print(f'{c}: blocks {len(rec)} s/block median {np.median(t) if len(t) else float("nan"):.2f} min {t.min() if len(t) else float("nan"):.2f} max {t.max() if len(t) else float("nan"):.2f} '
          f'(first two incl. compile: {s[:2].round(1).tolist()}) M {info["M"]} device {info["device"]} E_mix/N last {em[-1]:.6f} (placeholder constants; not a result)')
    if len(t) < 5: why.append(f'{c}: < 5 timed blocks')
print('GRADEL_PROBE ' + ('PASS' if not why else 'FAIL ' + '; '.join(why)))

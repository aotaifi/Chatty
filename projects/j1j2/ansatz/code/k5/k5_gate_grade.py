#!/usr/bin/env python3
"""k5_gate_grade.py RUN: K5 grade verdict.  Arms RUN/grade/t (K5), RUN/grade/brk (broken-target fit), RUN/grade/k4eq (known case, 150 blocks); references k4/grade/t (K4, ST_0..3).  Complete chains = >= 260 post-burn blocks (burn 30); E_mix/64 per block.
Prints chain means, quotable rc, E/|K| relative to K, and D = (E_A - E_B)/|K| (unpaired run_diff)."""
import sys, os, json, glob, argparse
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import numpy as np, quotable as Q
R = sys.argv[1]; K = -0.4989409; BURN = 30; MB = 260; K4 = '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/k4/grade/t'
def series(gs):
    ser, names = [], []
    for g in gs.split(','):
        for d in sorted(glob.glob(os.path.join(g, 'ST_*')), key=lambda s: int(s.rsplit('_', 1)[1])):
            p = os.path.join(d, 'blocks.jsonl')
            if not os.path.exists(p): continue
            v = [json.loads(l)['emix'] / 64 for l in open(p) if l.strip().endswith('}')]
            if len(v) - BURN >= MB: ser.append(np.array(v[BURN:BURN + MB])); names.append(d + '/E_mix')
    return ser, names
arms = {}
for tag, g in (('K5', R + '/grade/t'), ('K4', K4 + ',' + R + '/grade/k4x'), ('broken', R + '/grade/brk')):
    s, n = series(g)
    if not s: print(f'{tag}: no complete chains'); continue
    rc, _ = Q.check_series(tag, s, names=n) if len(s) >= 2 else (-1, None); m = np.array([x.mean() for x in s]); e = m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else float('nan'); arms[tag] = (s, n)
    print(f'{tag}: chains {len(s)} ({[x.rsplit("/", 2)[-2] for x in n]}) E/site {m.mean():.7f} +- {e:.2e} (chain means); (E-K)/|K| = {(m.mean() - K) / abs(K):.4e} +- {e / abs(K):.2e}; quotable rc {rc}; source {g}')
RES = {}
def line(a, b):
    if a in arms and b in arms and len(arms[a][0]) >= 2 and len(arms[b][0]) >= 2:
        ns = argparse.Namespace(a=arms[a][1], b=arms[b][1], paired=False, burn=0, plot=None, name=f'{a}-{b}', chain_p=None); val, err, fails, info = Q.run_diff(ns, arms[a][0], arms[b][0])
        print(f'{a} - {b}: D = (E_{a}-E_{b})/|K| {val / abs(K):.4e} +- {err / abs(K):.2e} ({val / err:+.1f} sigma) fails {len(fails)}'); RES[(a, b)] = (val / err, len(fails))
    else: print(f'{a} - {b}: not enough complete chains')
line('K5', 'K4'); line('broken', 'K4')
ok = 'K5' in arms and 'K4' in arms and ('K5', 'K4') in RES
brk = ('broken', 'K4') in RES and RES[('broken', 'K4')][0] >= 3.0 and RES[('broken', 'K4')][1] == 0 and len(arms.get('broken', ([],))[0]) >= 2
print(f'SIGN TEST broken > K4 at 3 sigma: {"PASS" if brk else "FAIL/MISSING"}')
print('GATE_OK' if ok and brk else ('GATE_FAIL broken arm missing or not above K4 at 3 sigma' if ok else 'GATE_INCOMPLETE'))

#!/usr/bin/env python3
"""k4_gate_grade.py RUN: K4 grade verdict.  Arms: RUN/grade/t (K4), RUN/grade/a0 (alpha 0), RUN/grade/brk (alpha +|alpha_4|); references r4/grade_seed/grade (psi_4, ST_0,1,4,5) and r4/psi3_arm (psi_3, ST_0..11).
Complete chains = >= 260 post-burn blocks (burn 30); E_mix/64 from blocks.jsonl.  Prints per-arm chain means, quotable rc (check_series), and differences D = (E_A - E_B)/|K_FN| with run_diff (unpaired) errors.
a0 known case also compares the first blocks of chain 0 with psi3_arm/ST_0 block by block (same X0, seed, so identical walkers: max |dE|/N)."""
import sys, os, json, glob, argparse
sys.path.insert(0, '/project/theorie/a/A.Otaifi/tools')
import numpy as np, quotable as Q
R = sys.argv[1]; K = -0.4989409; BURN = 30; MB = 260
P3 = '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r4/psi3_arm'; P4 = '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/r4/grade_seed/grade'
def series(g, mb=MB, burn=BURN):
    ser, names = [], []
    for d in sorted(glob.glob(os.path.join(g, 'ST_*')), key=lambda s: int(s.rsplit('_', 1)[1])):
        p = os.path.join(d, 'blocks.jsonl')
        if not os.path.exists(p): continue
        v = [json.loads(l)['emix'] / 64 for l in open(p) if l.strip().endswith('}')]
        if len(v) - burn >= mb: ser.append(np.array(v[burn:burn + mb])); names.append(d + '/E_mix')
    return ser, names
def mean_err(s): m = np.array([x.mean() for x in s]); return m.mean(), (m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else float('nan'))
def diff(A, na, B, nb, tag):
    ns = argparse.Namespace(a=na, b=nb, paired=False, burn=0, plot=None, name=tag, chain_p=None); val, err, fails, info = Q.run_diff(ns, A, B)
    return val / abs(K), err / abs(K), len(fails)
ok = True; arms = {}
for tag, g in (('K4', R + '/grade/t'), ('psi_4', P4), ('psi_3', P3), ('alpha0', R + '/grade/a0'), ('broken', R + '/grade/brk')):
    s, n = series(g)
    if not s: print(f'{tag}: no complete chains'); continue
    rc, _ = Q.check_series(tag, s, names=n) if len(s) >= 2 else (-1, None); m, e = mean_err(s); arms[tag] = (s, n, rc)
    print(f'{tag}: chains {len(s)} ({[x.rsplit("/", 2)[-2] for x in n]}) E/site {m:.7f} +- {e:.2e} (chain means) quotable rc {rc} source {g}')
def line(a, b, label):
    if a in arms and b in arms and len(arms[a][0]) >= 2 and len(arms[b][0]) >= 2:
        d, e, nf = diff(arms[a][0], arms[a][1], arms[b][0], arms[b][1], label); print(f'{label}: D=(E_{a}-E_{b})/|K| {d:.4e} +- {e:.2e} ({d / e:+.1f} sigma) fails {nf}'); return d, e
    print(f'{label}: not enough complete chains'); return None
line('K4', 'psi_4', 'K4 - psi_4'); line('K4', 'psi_3', 'K4 - psi_3'); line('broken', 'psi_3', 'broken - psi_3'); line('alpha0', 'psi_3', 'alpha0 - psi_3')
p = R + '/grade/a0/ST_0/blocks.jsonl'; q = P3 + '/ST_0/blocks.jsonl'
if os.path.exists(p):
    a = [json.loads(l)['emix'] / 64 for l in open(p) if l.strip().endswith('}')]; b = [json.loads(l)['emix'] / 64 for l in open(q) if l.strip().endswith('}')]; n = min(len(a), len(b))
    print(f'alpha0 chain0 vs psi3_arm ST_0 block by block: {n} blocks, max |dE|/site {np.max(np.abs(np.array(a[:n]) - np.array(b[:n]))):.3e}, per-site |E_L| scale {abs(K):.3f}')
print('GATE_OK' if 'K4' in arms and 'psi_4' in arms else 'GATE_INCOMPLETE')

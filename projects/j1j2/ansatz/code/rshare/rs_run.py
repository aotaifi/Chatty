#!/usr/bin/env python3
"""rs_run.py STATE ROLE J OUTDIR N [--nchain ..] [--space ..] [--burn ..]: one independent row set (own seed, own walkers) -> OUTDIR/sets/ROLE_J.npz (sufficient statistics, rs_core.SetStats).
ROLE C keeps the full S; A and B keep the planted-direction products if OUTDIR/dirs.npz exists.  STATE in p2 | p1k4 | p1k5 | k1a | k1b."""
import os, sys, time, json, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rs_core
ap = argparse.ArgumentParser(); ap.add_argument('state'); ap.add_argument('role'); ap.add_argument('j', type=int); ap.add_argument('out'); ap.add_argument('n', type=int)
ap.add_argument('--nchain', type=int, default=64); ap.add_argument('--space', type=int, default=4); ap.add_argument('--burn', type=int, default=200); ap.add_argument('--chunk', type=int, default=64); a = ap.parse_args()
seed = {'C': 1000, 'A': 2000, 'B': 3000}[a.role] + a.j; os.makedirs(a.out + '/sets', exist_ok=True)
dirs = None
if a.role != 'C' and os.path.exists(a.out + '/dirs.npz'): dirs = np.load(a.out + '/dirs.npz', allow_pickle=True)['W']
T0 = time.time()
def log(*x): print(time.strftime('%H:%M:%S'), f'{time.time() - T0:7.0f}s PROGRESS rs {a.state} {a.role}{a.j}', *x, flush=True)
if a.state == 'p2':
    from rs_p2 import P2Source
    src = P2Source(seed, nchain=a.nchain, burn=a.burn, space=a.space, chunk=a.chunk); P = src.P; gen = src.rows
elif a.state in ('p1k4', 'p1k5'):
    from rs_p1 import P1Source
    src = P1Source(a.state, seed, out=a.out, role=a.role, j=a.j, chunk=min(a.chunk, 32)); P = src.P; gen = src.rows
elif a.state in ('k1a', 'k1b'):
    from rs_k1 import K1Source
    src = K1Source(a.state, seed, role=a.role, j=a.j, n=a.n, out=a.out); P = src.P; gen = src.rows
else: raise SystemExit('state?')
P0 = getattr(src, 'P0', P)
st = rs_core.SetStats(P, nperm=2, dirs=dirs, keepS=(a.role == 'C'), seed=seed); done = 0; log('start P', P, 'rows', a.n)
while done < a.n:
    for r in gen():
        O, El = r[0], r[1]; w = r[2] if len(r) > 2 else None
        st.add(O, El, w); done += len(El)
    log('rows', done, f'acc {getattr(src, "acc", float("nan")):.3f}')
fin = st.finish(); fin['seed'] = seed; fin['P0'] = P0; fin['state'] = a.state; fin['wall'] = time.time() - T0
np.savez(f'{a.out}/sets/{a.role}_{a.j}.npz', **{k: v for k, v in fin.items() if v is not None})
log('DONE rows', done, 'var', fin['var'], 'ess', fin['ess'], 'wmax', fin['wmax_norm'])

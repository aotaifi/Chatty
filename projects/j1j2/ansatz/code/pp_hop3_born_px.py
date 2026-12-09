#!/usr/bin/env python3
"""pp_hop3_born_px.py OUT --pp PP.npz --pool POOL.npz [--start S --nrows N] : P_m(x) = (H^m psi)(x)/psi(x), m = 0..3, of the pure pair product psi on its own Born rows (GPU, pp_hop3.hop3).
Rows = words S .. S+N-1 of pool.npz (words uint64, bit i = 1 <-> spin +1; written by pp8s_bornpool.py: sample-major, chain = index mod chains).
Writes OUT/px.npz: P (N, 4) = [1, P1x, P2x, P3x] (real parts; psi real), chain (N,), misses, rerr diagnostics.  The moments <H^k>, k <= 6, are then
<H^2m> = mean P_m^2, <H^(2m+1)> = mean P_m P_(m+1) (pp_hop3.moments); analysis in pp_hop3_lanczos.py (CPU)."""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pp_hop3 as H3
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--pp', required=True); ap.add_argument('--pool', required=True); ap.add_argument('--nrows', type=int, default=65536)
ap.add_argument('--start', type=int, default=0); ap.add_argument('--chunk', type=int, default=2048); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import jax
P = lambda m: print(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} PROGRESS {m}', flush=True)
f, L = H3.load_pp(a.pp); z = np.load(a.pool); N = L * L
W = np.asarray(z['words'][a.start:a.start + a.nrows], np.uint64); chain = np.asarray(z['chain'][a.start:a.start + a.nrows])
X = (((W[:, None] >> np.arange(N, dtype=np.uint64)[None]) & np.uint64(1)).astype(np.int8) * 2 - 1)
assert np.all(X.sum(1) == 0)
P(f'start device {jax.devices()[0]} rows {len(X)} chains {len(np.unique(chain))} pp {a.pp}')
Pm = np.zeros((len(X), 4)); miss = 0; rerr = 0.0; t0 = time.time()
for i in range(0, len(X), a.chunk):
    h = H3.hop3(f, X[i:i + a.chunk].astype(np.float64), wchunk=(64, 16, 4))
    miss += int(np.asarray(h['misses']).sum()); rerr = max(rerr, float(np.asarray(h.get('rerr', np.zeros(1))).max()))
    Pm[i:i + a.chunk] = np.stack([np.ones(len(h['P1x'])), h['P1x'], h['P2x'], h['P3x']], 1)
    P(f'rows {min(i + a.chunk, len(X))}/{len(X)} misses {miss} {time.time() - t0:.0f}s')
np.savez(f'{a.out}/px.npz', P=Pm, chain=chain, misses=miss, rerr=rerr, nrows=len(X))
P(f'PX_DONE rows {len(X)} misses {miss} rerr {rerr:.2e} wall {time.time() - t0:.0f}s device {jax.devices()[0]}')

#!/usr/bin/env python3
"""rs_p1_sample.py STATE ROLE J OUTDIR N [--nchain 64 --burn 300 --space 40]: Born(|D_f|^2) configurations of the 1024-image symmetric pair product (numba walker of ppsum8lib, exactly as ws8lib/ws8sdrnd),
own seed per set, nchain independent walkers, burn sweeps (1 sweep = 256 bond picks), one row per walker every `space` sweeps.  -> OUTDIR/codes/ROLE_J.npz (codes uint64 (N,), walker id, E_L(D_f) for the autocorrelation).
STATE p1k4: f = k4/inputs/psi3_params.npz (f_3);  p1k5: f = k5/fit/fit_T.npz."""
import os, sys, time, argparse
import numpy as np
C = os.environ.get('RS_CODE', '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code') + '/'; sys.path.insert(0, C + 'wsloop8'); sys.path.insert(0, C + 'ppsum8')
import ws8lib as W, ppsum8lib as S
R0 = os.environ.get('RS_R0', '/project/theorie/a/A.Otaifi/runs/j1j2/wsloop_8x8/')
def getf(state):
    if state == 'p1k4': f = np.array(np.load(R0 + 'k4/inputs/psi3_params.npz')['f'], float)
    else: f = np.array(np.load(R0 + 'k5/fit/fit_T.npz')['f'], float)
    return 0.5 * (f + f.T) * (1 - np.eye(64))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('state'); ap.add_argument('role'); ap.add_argument('j', type=int); ap.add_argument('out'); ap.add_argument('n', type=int)
    ap.add_argument('--nchain', type=int, default=64); ap.add_argument('--burn', type=int, default=300); ap.add_argument('--space', type=int, default=40); a = ap.parse_args()
    seed = {'C': 1000, 'A': 2000, 'B': 3000}[a.role] + a.j + (0 if a.state == 'p1k4' else 50000); rng = np.random.default_rng(seed); f = getf(a.state); nw = a.nchain
    cur = np.array([sum(1 << int(i) for i in rng.permutation(64)[:32]) for _ in range(nw)], dtype=np.uint64)
    sd = lambda: rng.integers(1, 2 ** 62, nw).astype(np.uint64); walk = lambda c, ns: S.walk(np.array([f]), np.array([1.0]), c, ns * 256, sd())[0]
    cur = walk(cur, a.burn); codes = []; wid = []; el = []; t0 = time.time()
    for it in range(int(np.ceil(a.n / nw))):
        cur = walk(cur, a.space); codes.append(cur.copy()); wid.append(np.arange(nw))
        P, H = W.hpsi_im([f], [1.0], cur, W.IMF); el.append(H / P)
        if it % 10 == 0: print(time.strftime('%H:%M:%S'), f'{time.time() - t0:.0f}s PROGRESS sample {it * nw}/{a.n}', flush=True)
    os.makedirs(a.out + '/codes', exist_ok=True)
    np.savez(f'{a.out}/codes/{a.role}_{a.j}.npz', codes=np.concatenate(codes)[:a.n], wid=np.concatenate(wid)[:a.n], elD=np.concatenate(el)[:a.n], seed=seed, nchain=nw, space=a.space, burn=a.burn)
    print('DONE sample', a.n, time.time() - t0)

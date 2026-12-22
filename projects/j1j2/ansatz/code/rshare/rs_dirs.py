#!/usr/bin/env python3
"""rs_dirs.py OUTDIR : planted directions from the pooled C sets.  Eigenvectors of the diag-rescaled pooled S (the SR units: eigenvalue 1 ~ a typical parameter, training shift 0.01)
nearest to a ladder of target eigenvalues; w = D^-1/2 u.  Writes OUTDIR/dirs.npz (W (P,k), names, eig_rel)."""
import sys, glob, numpy as np
D = sys.argv[1]; Cs = [np.load(f) for f in sorted(glob.glob(D + '/sets/C_*.npz'))]
P0 = int(Cs[0]['P0']) if 'P0' in Cs[0] else len(Cs[0]['g']); Sp = (sum(c['S'] * c['n'] for c in Cs) / sum(c['n'] for c in Cs))[:P0, :P0]; d = np.maximum(np.diag(Sp), 1e-12); sq = np.sqrt(d); C = Sp / sq[:, None] / sq[None, :]; ev, U = np.linalg.eigh(C)
live = ev > 1e-10 * ev.max(); targets = [('stiff', ev.max())] + [(f'soft{t:g}', t) for t in (3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5)]
idx = []; names = []
for nm, t in targets:
    cand = np.where(live)[0]; i = cand[np.argmin(np.abs(np.log(ev[cand] / t)))]
    if i not in idx: idx.append(i); names.append(nm)
W = np.stack([U[:, i] / sq for i in idx], 1); np.savez(D + '/dirs.npz', W=W, names=np.array(names), eig_rel=ev[idx])
print('dirs', list(zip(names, ev[idx])), 'ev max', ev.max(), 'live', int(live.sum()), 'of', len(ev))

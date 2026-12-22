#!/usr/bin/env python3
"""rs_rebuild.py FILE.npz : T(lambda) = g_A^T (S_pool + lambda)^-1 g_B / sigma2 per pair, mean +- standard error over pairs; iso grid lambda = x tr(S)/P, rel grid = SR shift on D = diag S; null = permuted eps."""
import sys, numpy as np
z = np.load(sys.argv[1]); S = z['S'].astype(float); s2 = float(z['sigma2']); P = len(S); d = np.maximum(np.diag(S), 1e-12); q = np.sqrt(d)
ev, U = np.linalg.eigh(S / q[:, None] / q[None, :]); e2, U2 = np.linalg.eigh(S); st = lambda t: f'{t.mean():+.4f} +- {t.std(ddof=1) / np.sqrt(len(t)):.4f}'
for fam, grid in (('iso', [10, 3, 1, .3, .1, .03, .01, 3e-3, 1e-3, 1e-4, 1e-5]), ('rel', [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5])):
    for x in grid:
        f = (lambda a, b: ((a / q) @ U * ((b / q) @ U) / (ev + x)).sum(1) / s2) if fam == 'rel' else (lambda a, b: ((a @ U2) * (b @ U2) / (e2 + x * np.trace(S) / P)).sum(1) / s2)
        print(fam, f'{x:8.1e}', 'T', st(f(z['gA'], z['gB'])), ' null', st(f(z['nA'], z['nB'])))

#!/usr/bin/env python3
"""rs_export.py DIR OUT.npz : per-pair g_A, g_B (and permuted-eps nulls), sigma2, pooled S (float32) from a finished run dir -> npz for rs_rebuild.py"""
import sys, glob, numpy as np
D, out = sys.argv[1:3]; n = len(glob.glob(f'{D}/sets/A_*.npz')); L = lambda k, j: np.load(f'{D}/sets/{k}_{j}.npz'); C = [L('C', j) for j in range(n)]; P0 = int(C[0]['P0']) if 'P0' in C[0].files else len(C[0]['g']); w = np.array([c['n'] for c in C], float)
S = sum(c['S'][:P0, :P0] * x for c, x in zip(C, w / w.sum()))
np.savez_compressed(out, S=S.astype(np.float32), gA=np.array([L('A', j)['g'][:P0] for j in range(n)]), gB=np.array([L('B', j)['g'][:P0] for j in range(n)]), nA=np.array([L('A', j)['gp'][0][:P0] for j in range(n)]), nB=np.array([L('B', j)['gp'][0][:P0] for j in range(n)]), sigma2=np.mean([L(k, j)['var'] for k in 'ABC' for j in range(n)]), n_pool=w.sum())

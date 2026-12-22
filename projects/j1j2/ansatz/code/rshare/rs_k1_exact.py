#!/usr/bin/env python3
"""rs_k1_exact.py STATE OUTDIR : writes OUTDIR/exact.npz (g, S, var) of the exact known case.  k1a: stored Gram G.npz of et6_pass (item 107, R = 0.4702).  k1b: D_gram.npy of et6d (item 109, R = 0.5837)."""
import sys, json, numpy as np
sys.path.insert(0, '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code/rshare')
st, out = sys.argv[1:3]
if st == 'k1a':
    from rs_k1 import exact; g, S, var, mE = exact()
else:
    G = np.load('/scratch/a/A.Otaifi/exact_tables_6x6/D_gram.npy'); NC = 1296; tg = np.arange(NC + 2); ci = NC + 7; rr = NC + 2; gc = G[ci, ci]
    mO = G[tg, ci] / gc; mE = G[ci, rr] / gc; g = G[tg, rr] / gc - mO * mE; S = G[np.ix_(tg, tg)] / gc - np.outer(mO, mO); var = G[rr, rr] / gc - mE ** 2
ev, U = np.linalg.eigh(S); x = U.T @ g; k = ev > 1e-10 * ev.max(); print(st, 'exact pinv R', float(np.sum(x[k] ** 2 / ev[k]) / var), 'dead', int((~k).sum()), 'var', var, 'mean eps', mE)
np.savez(out + '/exact.npz', g=g, S=S, var=var)

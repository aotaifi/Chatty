"""ws8r5_excl.py DAT_IN OUT_IN DAT_OUT OUT_OUT WALKER: copy the cached ROUND 5 data with ONE walker removed from both pools (all its rows), walkers renumbered 0..1022, row index t*1023 + w'.
Used because one psi_4 row (walker 847, sample 28; |Phi| = 2.8e-9 vs median 4e-3, E_L = -10712) carries 0.9999 of the sample variance of E_L.  The same walker index is dropped from the psi_3 pool so that both stay 1023 x 32.
The two-hop subset rows of that walker are dropped too.  Run ws8r5.py analysis afterwards with NW4=1023."""
import sys, os, numpy as np
Di, Oi, Do, Oo, wx = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]); os.makedirs(Do, exist_ok=True); os.makedirs(Oo, exist_ok=True)
NW = 1024; keep = (np.arange(32 * NW) % NW) != wx
def fl(a): return a[keep]
z = np.load(f'{Di}/r5_el.npz'); np.savez(f'{Do}/r5_el.npz', **{k: fl(z[k]) for k in z.files})
v = np.load(f'{Di}/r5_jac.npz'); np.savez(f'{Do}/r5_jac.npz', v=fl(v['v']), S=fl(v['S']), nsing=v['nsing']); J = np.load(f'{Di}/r5_J.npy', mmap_mode='r'); np.save(f'{Do}/r5_J.npy', np.ascontiguousarray(J[keep]))
for j in range(17):
    q = np.load(f'{Di}/r5_zb{j}.npz'); d = dict(val=fl(q['val']), Z=fl(q['Z']), nsing=q['nsing'])
    if 'Zn' in q.files: d['Zn'] = fl(q['Zn'])
    np.savez(f'{Do}/r5_zb{j}.npz', **d)
idx = np.load(f'{Di}/r5_nbr_idx.npy'); nb = np.load(f'{Di}/r5_nbr.npz'); k2 = (idx % NW) != wx; w = idx % NW; w2 = w - (w > wx); idx2 = (idx // NW) * (NW - 1) + w2
np.save(f'{Do}/r5_nbr_idx.npy', idx2[k2]); np.savez(f'{Do}/r5_nbr.npz', **{k: nb[k][k2] for k in nb.files})
for nm in ('pool_psi4', 'pool_psi3'):
    p = np.load(f'{Oi}/{nm}.npz', allow_pickle=True); rows = p['rows'][keep]; gid = np.tile(np.arange(NW - 1), 32); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ws8r5lib as L
    tr, he = L.groups(gid); np.savez(f'{Oo}/{nm}.npz', rows=rows, gid=gid, train=tr, held=he, protocol=str(p['protocol']) + f' | walker {wx} removed, 1023 walkers renumbered')
print('filtered', keep.sum(), 'rows; subset rows kept', k2.sum())

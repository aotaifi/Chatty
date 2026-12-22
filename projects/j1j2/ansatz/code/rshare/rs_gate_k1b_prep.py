import numpy as np, sys
z = np.load('/scratch/a/A.Otaifi/reachable_share/k1b/pool.npz', mmap_mode='r'); El = np.asarray(z['El']); O = np.asarray(z['O'][:2000], dtype=np.float64)
E = float(z['E_chi']); m = El.mean(); se = El.std() / np.sqrt(len(El)); ok = abs(E - (-18.136720203448522)) < 1e-6 and abs(m - E) < 5 * se and np.all(np.isfinite(O)) and len(El) == int(np.prod(z['layout'][:1]) * (z['layout'][1] + 2 * z['layout'][2]))
print('K1B PREP GATE', 'PASS' if ok else 'FAIL', 'E_chi', E, 'pool mean E_L', m, '+-', se); sys.exit(0 if ok else 1)

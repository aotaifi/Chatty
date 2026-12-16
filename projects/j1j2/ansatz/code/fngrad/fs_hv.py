"""fs_hv.py DAT OUT RUNDIR: H psi_hat of the base state (E_L psi_hat) as the extra vector of the moment pass: sum n (H psi) dpsi_k = <O_k E_L> under psi^2.  Writes OUT/hv.npz (ms=[0], gm0 = H psi_hat, Ebar = <psi|H|psi>)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'symK6')); import symk6lib as S
DAT, OUT, RUNDIR = sys.argv[1:4]; T0 = time.time()
meta = json.load(open(f'{DAT}/meta.json')); geo = S.Geo(meta['L'], 0.5)
n = np.load(f'{DAT}/n.npy'); R = np.load(f'{DAT}/R.npy', mmap_mode='r'); idx = np.load(f'{DAT}/idx.npy', mmap_mode='r')
sec = S.Sector(geo, R, n, np.load(f'{DAT}/indptr.npy'), idx, np.load(f'{DAT}/d0.npy'), meta['E0'])
psi = np.load(f'{OUT}/base.npz')['psi']; Hp = sec.Hv(psi); Eb = float(np.sum(sec.n * psi * Hp)); b = json.load(open(f'{RUNDIR}/base.json'))
print(time.strftime('%H:%M:%S'), 'PROGRESS hv DONE Ebar', Eb, 'site above E0', (Eb - sec.E0) / geo.N, 'base.json E_var', b['E_var_site'], flush=True)
assert abs((Eb - sec.E0) / geo.N - b['E_var_site']) < 1e-12
np.savez(f'{OUT}/hv.npz', ms=np.array([0]), gm0=Hp, Ebar=Eb)

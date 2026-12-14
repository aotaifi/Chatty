"""coverage run of fg_tables.py on the 4x4 sector with the toy guide"""
import os, sys, json, subprocess, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'symK6'))
import symk6lib as S, run6
import scipy.sparse.linalg as sla
d = tempfile.mkdtemp(dir='/dev/shm'); DAT = d + '/dat'; run6.build(4, DAT); geo, sec, pidx, gs = run6.load(4, DAT)
geo4 = S.Geo(4, 0.4); indptr, idx, d0 = S.build_H(geo4, sec.R, lambda *a: None); s4 = S.Sector(geo4, sec.R, sec.n, indptr, idx, d0, 0.0)
w, V = sla.eigsh(sla.LinearOperator((sec.D, sec.D), matvec=lambda y: s4.Hy(y)), k=1, which='SA'); v = V[:, 0] / s4.sq
v = v + 1e-7 * np.sqrt(1 / 12870) * np.random.default_rng(2).choice([-1, 1], sec.D); np.save(d + '/guide.npy', v); os.makedirs(d + '/out')
env = dict(os.environ, TEST_GUIDE=d + '/guide.npy', NUMBA_NUM_THREADS='2')
r = subprocess.run([sys.executable, os.path.join(HERE, 'fg_tables.py'), 'A', DAT, d + '/out', d, '20000'], env=env, capture_output=True, text=True)
print(r.stdout[-3500:], r.stderr[-2000:])
j = json.load(open(d + '/tables_A.json')); print(json.dumps({k: j[k] for k in ('known_exact_rho_vs_G_maxabs_rel', 'known_const_rho_maxabs', 'solver_precision_G_rel_tol1e-7_vs_1e-9', 'pair_form_identity', 'lanczos', 'joint', 'sample', 'g_dot_psi')}, default=float))
print(open(d + '/tables_A.json').read()[:0]); print('dir', d)

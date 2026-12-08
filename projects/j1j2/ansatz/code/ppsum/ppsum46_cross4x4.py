"""ppsum46_cross4x4.py OUTDIR: the generic code (ppsum46_lib, PPSUM_GEOM=4x4, group C2v x translations x flip) against ppsum_lib.py (4x4,
full space): psi_f values, E0, sector E0, energy / FN / signed step of the 4x4 start, FN of a random sector vector, gradient vs FD."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ['PPSUM_GEOM'] = '4x4'
import numpy as np
import ppsum46_lib as Q, ppsum_lib as P
SC = sys.argv[1]
rng = np.random.default_rng(1)
f = rng.normal(size=(16, 16))
a = Q.psi_f_full(f); b = P.psi_f(f)
# map ordering: both enumerate masks? compare via masks
bq = np.zeros(Q.DIM); bq[Q.RANK[P.MASK]] = b
print('psi_f agree', np.abs(a - bq).max() / np.abs(b).max())
d, sec = Q.load_or_make_sector(SC)
print('E0 full', d['E0_full'], 'ppsum_lib', P.ground_state()[0], 'sector M', sec.M, 'incompat', sec.n_incompat_orbits, 'Hasym', sec.H_asym)
e, gs = sec.ground_state(); print('sector E0', e, 'diff', e - d['E0_full'])
z = np.load('/project/theorie/a/A.Otaifi/runs/j1j2/ppsum_4x4/start.npz'); f0 = z['f']
v = Q.psi_f_full(f0); v /= np.linalg.norm(v)
chi0 = Q.characters_full(v); print('start chars vs gs chars', np.abs(chi0 - np.array(d['chi'])).max())
c = sec.from_full(v); print('norm kept in sector', np.linalg.norm(c))
vP = P.psi_f(f0); vP /= np.linalg.norm(vP)
print('E', sec.energy(c), P.energy(vP))
print('FN', sec.fixed_node(c), P.fixed_node(vP))
t, aa, e1 = sec.opt_step(c); tP, aP, e1P = P.opt_step(vP)
print('a', aa, aP, 'FN target', sec.fixed_node(t), P.fixed_node(tP), 'sign err', sec.sign_error(t, gs), P.sign_error(tP, P.ground_state()[1]))
print('FN gs', sec.fixed_node(gs) - e, 'broken', sec.fixed_node(gs, broken=True) - e)
# random sector vector with nodes
r = rng.normal(size=sec.M); full = sec.to_full(r)
fullP = np.zeros(P.DIM); fullP[:] = full[Q.RANK[P.MASK]]
print('FN random sector vec', sec.fixed_node(r), P.fixed_node(fullP), 'E', sec.energy(r), P.energy(fullP))
# gradient check: L = sum_x W psi_f(x)
W = rng.normal(size=sec.conf.size)
g, nsvd = Q.grad_conf(f, W, sec)
worst = 0
for k in range(5):
    i, j = rng.integers(16, size=2); dd = np.zeros_like(f); dd[i, j] = 1e-6
    fd = (W @ Q.psi_f_conf(f + dd, sec) - W @ Q.psi_f_conf(f - dd, sec)) / 2e-6
    worst = max(worst, abs(fd - g[i, j]) / np.abs(g).max())
print('grad FD', worst, 'nsvd', nsvd)
g2, n2 = Q.grad_conf(f, W, sec, had_tol=1e30); print('svd path vs lu path', np.abs(g2 - g).max() / np.abs(g).max(), n2)
print("CROSS4x4 DONE")

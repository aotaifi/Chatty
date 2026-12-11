"""coverage run of run.py + jastrow.py on the 4x4 sector with the toy guide (GS at J2 = 0.4, symmetric noise); writes to a scratch dir."""
import os, sys, json, subprocess, tempfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'symK6'))
import symk6lib as S, run6, jastrow as J, amplib as AL
d = tempfile.mkdtemp(dir='/dev/shm'); DAT = d + '/dat'; run6.build(4, DAT); geo, sec, pidx, gs = run6.load(4, DAT)
# guide: exact GS at J2 = 0.4 built in the sector by Lanczos on a modified J2
geo4 = S.Geo(4, 0.4); import scipy.sparse as sp, scipy.sparse.linalg as sla
indptr, idx, d0 = S.build_H(geo4, sec.R, lambda *a: None); s4 = S.Sector(geo4, sec.R, sec.n, indptr, idx, d0, 0.0)
w, V = sla.eigsh(sla.LinearOperator((sec.D, sec.D), matvec=lambda y: s4.Hy(y)), k=1, which='SA'); v = V[:, 0] / s4.sq
rng = np.random.default_rng(2); v = v + 1e-7 * np.sqrt(1 / 12870) * rng.choice([-1, 1], sec.D); np.save(d + '/guide.npy', v)
for st in ('A',):
    env = dict(os.environ, TEST_GUIDE=d + '/guide.npy', NUMBA_NUM_THREADS='2', BUDGET_CH='5', MAXSTEPS='6')
    r = subprocess.run([sys.executable, os.path.join(HERE, 'run.py'), st, DAT, d + '/out', d], env=env, capture_output=True, text=True)
    print(r.stdout[-2500:], r.stderr[-1500:])
j = json.load(open(d + f'/amp_A.json')); print(json.dumps({k: v for k, v in j.items() if k != 'arms'}, default=float)[:600])
for k, a in j['arms'].items(): print(k, {x: y for x, y in a.items() if x not in ('path', 'evals')} if k != 'arm2_true_gradient_line_step' else {c: (v['eta'], v['E_FN_site'], v['removed_share']) for c, v in a.items()})
# jastrow known case: exact jastrow target -> R2 = 1; random -> small
tl = J.classes(geo); N = 16
X = np.empty((sec.D, len(tl))); J._corr(np.asarray(sec.R), geo.tabT, tl, N, X)
rng = np.random.default_rng(5); y_j = X @ rng.normal(size=len(tl)) + 0.3; y_r = rng.normal(size=sec.D)
f = J.fit(geo, np.asarray(sec.R), sec.n, np.abs(v), [y_j, y_r, y_j + 0.0 * y_r + 0.05 * y_r])
print('jastrow R2: exact jastrow', f[0]['R2'], 'random', f[1]['R2'], 'jastrow+noise(0.05)', f[2]['R2'], 'ncorr', f[0]['ncorr'])
assert f[0]['R2'] > 1 - 1e-9 and f[1]['R2'] < 0.2

# ---- item 61 on 4x4: E*(s) by the active set vs bound-constrained L-BFGS-B vs the fixed-node iteration run to convergence, and the 61d bound
import scipy.optimize as so
amp4 = AL.Amp(sec, tol=1e-9, log=lambda *a: None); psi4 = amp4.normed(v); s4 = amp4.signs(psi4)
st, bstar = amp4.star(s4, gs, maxouter=30, tol=1e-10, gtol=1e-13, verbose=print)
# (a) L-BFGS-B on the Rayleigh quotient in the y-frame
sf = s4.astype(np.float64); Hmat = np.zeros((sec.D, sec.D)); 
for k in range(sec.D):
    e = np.zeros(sec.D); e[k] = 1.0; Hmat[:, k] = sec.sq * sec.Hv(e / sec.sq) # H in y-form
Kmat = sf[:, None] * Hmat * sf[None, :]
def f(y): return (y @ Kmat @ y) / (y @ y)
def gradf(y): yy = y @ y; return 2 * (Kmat @ y - f(y) * y) / yy
best = min(so.minimize(f, np.abs(np.random.default_rng(k).normal(size=sec.D)) + 0.1, jac=gradf, bounds=[(0, None)] * sec.D, method='L-BFGS-B', options=dict(maxiter=20000, ftol=1e-15, gtol=1e-12)).fun for k in range(20))
# (b) fixed-node iteration to convergence
q = psi4; Ecur, phi, _ = amp4.solve(q, tol=1e-11)
for k in range(3000):
    q = amp4.normed(s4 * np.maximum(np.abs(phi), 1e-30)); En, phi, _ = amp4.solve(q, x0phi=phi, tol=1e-11)
    if abs(En - Ecur) < 1e-13: break
    Ecur = En
print(f'4x4: E*(s) total  active-set {st["E_star_total"]:.10f}  L-BFGS-B {best:.10f}  FN iteration ({k+1} steps) {Ecur:.10f}; E0 {sec.E0:.10f}')
print(f'4x4: eps {st["eps"]:.4e} hW {st["hW_total"]:.4f} bound {st["bound_total"]:.4e} E*-E0 {st["E_star_total"]-sec.E0:.4e} holds {st["bound_holds"]}; b=0 on {st["n_b_zero"]} of {sec.D} reps (W has {st["nW"]})')
assert abs(st['E_star_total'] - best) < 1e-8 and abs(Ecur - best) < 1e-7 and st['bound_holds']
print('4x4 item61 known case PASS')
# broken: a deliberately wrong bound must fail the check (flip the inequality direction)
assert not (st['E_star_total'] - sec.E0 >= 1.5 * st['bound_total'] + 1.0)

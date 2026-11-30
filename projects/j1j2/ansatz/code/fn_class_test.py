"""fn_class_test.py: synthetic-sector test of fn_class_lib (dense eigh as the solver truth). Checks (i) n-symmetry algebra of the operators used in the gradient,
(ii) Hellmann-Feynman gradient of E_FN[guide(w)] against central finite differences for alpha = 0 and alpha != 0 (fixed alpha), (iii) BROKEN: the alpha=0 gradient used at alpha != 0 must fail,
(iv) Lap: Q(d) equals the explicit bond sum, kept/viol. Run: python3 -I fn_class_test.py"""
import numpy as np, scipy.sparse as sp, sys
sys.path.insert(0, __file__.rsplit('/', 1)[0] if '/' in __file__ else '.')
import fn_class_lib as L
rng = np.random.default_rng(5); D = 300; n = rng.integers(1, 9, D).astype(float); sn = np.sqrt(n)
def symc(p):
    C = sp.triu(sp.random(D, D, density=p, random_state=int(rng.integers(1e6)), format='csr'), 1).tocsr(); C.data[:] = 0.5 * rng.integers(1, 3, C.nnz); return (C + C.T).tocsr()
Cv = symc(0.03); Ck = symc(0.03)
Vm = sp.diags(1.0 / n) @ Cv                       # n_x Vm_xy = C_xy symmetric
K = (sp.diags(sn) @ Ck @ sp.diags(1.0 / sn))      # not symmetric as written -> use symmetric K = Ck scaled symmetric:
K = (Ck.multiply(1.0 / (sn[:, None] * sn[None, :])) .tocsr()) * 1.0; K = sp.csr_matrix(K); K = (sp.diags(sn) @ K @ sp.diags(sn)).tocsr(); K = ((K + K.T) / 2).tocsr()
D0 = 6.0 + rng.random(D); E0 = 0.0
sec = L.Sector(n, sp.csr_matrix(K), sp.csr_matrix(Vm), D0, E0, NS=1)
# (i) symmetries
r = rng.standard_normal(D)
assert np.allclose(Vm.T @ r, n * (Vm @ (r / n))), 'n-symmetry of Vm'
Kt = sp.diags(1.0 / sn) @ K @ sp.diags(sn)
assert np.allclose(Kt.T @ r, sn * (K @ (r / sn))), 'Kt^T'
# dense solver replacing lobpcg
def efn_dense(self, la, tol=None, maxit=None, warm=None):
    a = self.guide(la); Dg = self.D0 + (self.Vm @ a) / a; H = np.diag(Dg) - K.toarray(); w, V = np.linalg.eigh(H); v = V[:, 0] * (1 if V[:, 0].sum() >= 0 else -1)
    return dict(E=float(w[0]), dE_site=float(w[0]), iters=0, res=0.0, sec=0.0, guide=a), v
L.Sector.efn = efn_dense
FT = rng.standard_normal((5, D)) * 0.7; lB = 0.3 * rng.standard_normal(D); w0 = 0.2 * rng.standard_normal(5)
def Eof(w, alpha):
    la = lB + w @ FT
    if alpha != 0:
        E_, d = sec.moments(la); lg = sec.lanc(la, d, alpha)
    else: lg = la
    return efn_dense(sec, lg)[0]['E']
def gradof(w, alpha):
    la = lB + w @ FT; r, t = sec.row_weights(la, alpha); return FT @ t
for alpha in (0.0, -0.1):
    g = gradof(w0, alpha); fd = np.zeros(5)
    for k in range(5):
        e = np.zeros(5); e[k] = 1e-5; fd[k] = (Eof(w0 + e, alpha) - Eof(w0 - e, alpha)) / 2e-5
    rel = np.abs(g - fd).max() / np.abs(fd).max(); print(f'alpha {alpha}: max rel diff HF vs FD {rel:.2e}; |g| {np.abs(g).max():.3e}'); assert rel < 1e-6
# wrong gradient: sign of the first violated-bond term flipped must fail FD
for alpha in (0.0, -0.1):
    la = lB + w0 @ FT; r, tt = sec.row_weights(la, alpha); gw = FT @ r['_asm'](-r['_term1'] - r['_term2'])
    fd = np.array([(Eof(w0 + e * 1e-5, alpha) - Eof(w0 - e * 1e-5, alpha)) / 2e-5 for e in np.eye(5)]); relw = np.abs(gw - fd).max() / np.abs(fd).max(); print(f'WRONG-SIGN gradient alpha {alpha}: rel diff {relw:.2e}'); assert relw > 1e-2
g0 = gradof(w0, 0.0); fd = np.array([(Eof(w0 + e * 1e-5, -0.1) - Eof(w0 - e * 1e-5, -0.1)) / 2e-5 for e in np.eye(5)])
relb = np.abs(g0 - fd).max() / np.abs(fd).max(); print(f'BROKEN (alpha-0 gradient on the alpha=-0.1 objective): rel diff {relb:.2e}'); assert relb > 1e-2
# (iv) Laplacian quadratic form vs explicit bond sum
phi = np.exp(0.3 * rng.standard_normal(D)); d = rng.standard_normal(D)
for kind, W in (('viol', (sp.diags(n * phi) @ Vm @ sp.diags(phi)).tocsr()), ('kept', (sp.diags(sn * phi) @ K @ sp.diags(sn * phi)).tocsr())):
    lp = L.Lap(sec, phi, kind); Wc = W.tocoo(); expl = 0.5 * float((Wc.data * (d[Wc.row] - d[Wc.col]) ** 2).sum())
    q = lp.quad(d); print(kind, 'Q', q, 'explicit', expl); assert abs(q - expl) < 1e-9 * abs(expl)
    assert np.abs(W - W.T).max() < 1e-12
# ParCSR bitwise
rv = rng.standard_normal(D); P = L.ParCSR(sp.csr_matrix(Vm), 4); assert np.array_equal(P @ rv, sp.csr_matrix(Vm) @ rv)
print('TEST PASS')

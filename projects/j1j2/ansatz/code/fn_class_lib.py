"""fn_class_lib.py: COPY-CLASS FLOOR (STORAGE_PROBLEM.md 'COPY-CLASS FLOOR, REGISTERED', 'FIT THE COPY IN THE NORM THE ENERGY USES?, PAPER CHECK').
Class: ln chi(w) = lB + FT^T w, FT = last hidden layer (64 tanh units) of arm C's fit0 + a bias row (65 x D), lB = pfaffian_c round_1 la_table (the base fit0's net
is ADDED to: nn_fit_jax.py t_R = lB + f; NOT chi_0). Everything is on the exact 6x6 sector (D = 15,804,956 orbit reps, multiplicity n), sign S_R1.

Conventions (as bond_split.py / round_map.py / delta0.py, which are the grader):
  per-config amplitude b on reps; rotated-basis vector v = sqrt(n) b.  Hmag b = D0 b + Vm b - K (sn b)/sn   (the magnitude Hamiltonian; used for E_L)
  H_FN[g] = diag(D0 + (Vm g)/g) - K  (rotated basis; K = kept bonds, Vm = violated bonds)  -> efn()
  grade of a table la: round_map.py search(): lG = lanc(la, d, alpha) = la + ln|1 + alpha d|, d = E_L - E; N = (E_FN[lG] - E0)/36 at the best alpha of its line search.
Symmetries used (checked numerically in fn_class_test.py): n_x Vm_xy = n_y Vm_yx; K symmetric.  Hence Vm^T r = n * (Vm (r/n)),  Kt^T r = sn * (K (r/sn)) for Kt = K sn_y/sn_x.
Exact gradient of E_FN of the (optionally Lanczos-stepped) guide by Hellmann-Feynman, see grad_E().
"""
import os, sys, time, json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, lobpcg
from concurrent.futures import ThreadPoolExecutor

T0 = time.time()
def log(m): print(f'[{time.time() - T0:7.0f}s] {m}', flush=True)


class ParCSR:
    """CSR matrix times vector with row blocks on threads (scipy's csr matvec releases the GIL); per-row summation order is unchanged, so results are bitwise those of M @ x."""
    def __init__(self, M, nthr=1):
        self.M = M; self.nthr = nthr; self.shape = M.shape; D = M.shape[0]
        if nthr <= 1: self.blocks = None; return
        nb = nthr * 4; ip = M.indptr; cuts = np.searchsorted(ip, np.linspace(0, ip[-1], nb + 1)); cuts[0] = 0; cuts[-1] = D
        cuts = np.unique(cuts); self.cuts = cuts; self.blocks = []
        for r0, r1 in zip(cuts[:-1], cuts[1:]):
            a, b = int(ip[r0]), int(ip[r1])
            self.blocks.append(sp.csr_matrix((M.data[a:b], M.indices[a:b], (ip[r0:r1 + 1] - a).astype(np.int32)), shape=(r1 - r0, M.shape[1]), copy=False))
        self.ex = ThreadPoolExecutor(nthr)
    def dot(self, x):
        x = np.ascontiguousarray(x)
        if self.blocks is None: return self.M @ x
        out = np.empty(self.shape[0], dtype=np.float64)
        def job(i):
            r0, r1 = self.cuts[i], self.cuts[i + 1]; out[r0:r1] = self.blocks[i] @ x
        list(self.ex.map(job, range(len(self.blocks)))); return out
    def __matmul__(self, x):
        x = np.asarray(x)
        if x.ndim == 1: return self.dot(x)
        return np.stack([self.dot(x[:, j]) for j in range(x.shape[1])], 1)


class Sector:
    """n, sign s, K, Vm, D0 and the derived operators. K, Vm: scipy CSR (or anything with @) in the rep basis, as BS.build."""
    def __init__(self, n, K, Vm, D0, E0, NS=36, nthr=1):
        self.n = n; self.sn = np.sqrt(n); self.D0 = D0; self.E0 = E0; self.NS = NS; self.D = len(n)
        self.K = ParCSR(K, nthr) if isinstance(K, sp.csr_matrix) else K; self.Vm = ParCSR(Vm, nthr) if isinstance(Vm, sp.csr_matrix) else Vm
        self.last_vec = None; self.nsolve = 0
    # ---- magnitude Hamiltonian and local energy (round_map.py Hmag / moments / lanc)
    def Hmag(self, b): return self.D0 * b + self.Vm @ b - (self.K @ (self.sn * b)) / self.sn
    def moments(self, la):
        a = np.exp(la - la.max()); EL = self.Hmag(a) / a; w = self.n * a * a; E = float((w * EL).sum() / w.sum()); assert np.isfinite(EL).all()
        return E, EL - E
    @staticmethod
    def lanc(la, d, al): return la + np.log(np.maximum(np.abs(1.0 + al * d), np.exp(-60.0))) if al != 0 else la.copy()
    def guide(self, la):
        la = la - la.max(); a = np.exp(la); a = a / np.sqrt((self.n * a * a).sum()); return np.maximum(a, 1e-15)
    # ---- FN ground state (delta0.efn_vec; optional warm start x0 = previous eigenvector, same preconditioner and tolerances)
    def efn(self, la, tol=1e-6, maxit=60, warm=True):
        n, sn = self.n, self.sn; a = self.guide(la); w = a * sn
        Dg = self.D0 + (self.Vm @ a) / a; N_ = len(a); K = self.K
        A = LinearOperator((N_, N_), matvec=lambda x: Dg * np.ravel(x) - K @ np.ravel(x), matmat=lambda X: Dg[:, None] * X - K @ X, dtype=np.float64)
        x0 = self.last_vec if (warm and self.last_vec is not None) else w
        x = (x0 / np.linalg.norm(x0))[:, None]
        th = float(x[:, 0] @ (Dg * x[:, 0] - K @ x[:, 0]))
        den = 1.0 / np.maximum(Dg - th, 1.0)
        M = LinearOperator((N_, N_), matvec=lambda r: den * np.ravel(r), matmat=lambda Rr: den[:, None] * Rr, dtype=np.float64)
        t = time.time()
        val, vec, hist = lobpcg(A, x, M=M, largest=False, tol=tol, maxiter=maxit, retResidualNormsHistory=True)
        v = vec[:, 0]; v = v * (1.0 if v.sum() >= 0 else -1.0); self.last_vec = v; self.nsolve += 1
        e = float(val[0])
        return dict(E=e, dE_site=(e - self.E0) / self.NS, iters=len(hist), res=float(np.ravel(hist[-1])[0]), sec=time.time() - t, guide=a), v
    # ---- grade of a table: round_map.search verbatim (grid, parabola iterations), solves warm-started from the previous solve
    def search(self, lA, name, warm=True, tol=1e-6):
        rec = dict(); E, d = self.moments(lA); rec['E_abs_moments'] = E; cache = {}
        def f(al):
            al = round(float(al), 6)
            if al not in cache:
                r, _ = self.efn(self.lanc(lA, d, al), tol=tol, warm=warm); r.pop('guide'); cache[al] = r
                log(f'  {name} alpha={al}: dE/site {r["dE_site"]:.6e} iters {r["iters"]} res {r["res"]:.1e} {r["sec"]:.0f}s')
            return cache[al]['dE_site']
        for al in (0.0, -0.1, -0.2, -0.3, -0.45, -0.6): f(al)
        if min(cache, key=lambda a_: cache[a_]['dE_site']) == -0.6:
            for al in (-0.8, -1.0, -1.2): f(al)
        vtx = None
        for it in range(8):
            cs = sorted(cache); bst = min(cs, key=lambda a_: cache[a_]['dE_site']); near = sorted(sorted(cs, key=lambda c: abs(c - bst))[:3])
            pp = np.polyfit(near, [cache[c]['dE_site'] for c in near], 2)
            if pp[0] <= 0: rec['line_search'] = 'NOT CONVEX'; break
            vtx = float(np.clip(-pp[1] / (2 * pp[0]), min(cs), 0.0))
            if min(abs(vtx - c) for c in cache) < 0.01: break
            f(vtx)
        ak = min(cache, key=lambda a_: cache[a_]['dE_site'])
        rec.update(alpha=ak, alpha_vertex=vtx, N=cache[ak]['dE_site'], N_alpha0=cache[0.0]['dE_site'], grid={str(a_): cache[a_]['dE_site'] for a_ in sorted(cache)})
        log(f'{name}: alpha {ak} N {rec["N"]:.7e} N(alpha=0) {rec["N_alpha0"]:.7e}')
        return rec
    # ---- Hellmann-Feynman gradient of E_FN[guide(w)] wrt w, per row weights t so that dE/dw = FT @ t
    def row_weights(self, la, alpha, tol=1e-6, warm=True):
        """returns (r, t) with r['_asm'](gvec) the linear map gvec -> t (used for the deliberately wrong gradients of the check). guide = la (alpha == 0) or lanc(la, d(la), alpha) with alpha held fixed (d depends on la; envelope theorem in alpha is NOT used here:
        the gradient is that of the function w -> E_FN[lanc(chi(w), alpha)] at fixed alpha)."""
        n, sn, D0, Vm, K = self.n, self.sn, self.D0, self.Vm, self.K
        if alpha != 0:
            a = np.exp(la - la.max()); Ha = self.Hmag(a); EL = Ha / a; Z = float((n * a * a).sum()); E_ = float((n * a * a * EL).sum() / Z); d = EL - E_
            lg = la + np.log(np.maximum(np.abs(1.0 + alpha * d), np.exp(-60.0)))
        else:
            lg = la
        r, v = self.efn(lg, tol=tol, warm=warm); g = r.pop('guide')
        q = v * v / g
        term1 = g * n * (Vm @ (q / n)); term2 = q * (Vm @ g)   # dE/d ln g_z = term1 - term2 (sums to 0: gauge); both are violated-bond terms
        def asm(gvec):
            if alpha == 0: return gvec
            c = gvec * alpha / (1.0 + alpha * d)                # dE/d d_z
            rr = c / a
            MTr = n * (Vm @ (rr / n)) - sn * (K @ (rr / sn))    # M^T r, M = Vm - K sn_y/sn_x
            u = a * MTr - c * (EL - D0)                         # sum_z c_z dEL_z/dw_k = F_yk u_y
            return gvec + u - 2.0 * c.sum() * (n * a * a / Z) * d
        r['_asm'] = asm; r['_term1'] = term1; r['_term2'] = term2
        return r, asm(term1 - term2)


# ---------------------------------------------------------------- features of fit0 (nn_fit_jax.py preamble verbatim for the inputs) and its LS machinery
def build_features(norb, p_out, lB, lT, params, log=log):
    """returns FT (65, D) float64 [a2 (64), 1], and fit0's own f = a2 w3 + b3 (for the reproduction check), U = lT - lB."""
    OO = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ref2hop'; LP = f'{OO}/ref_parts/l_part.npy'; CH1 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/ratnet/lin_s1/la_table.npy'
    MOM = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/round2/moments'; LPART = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle6f_store/mapP0/l_part.npy'
    EX2 = '/scratch/a/A.Otaifi/ansatz_runs/consol_6x6/cycle6f_store/map0/l_part.npy'
    n = norb; D = len(n)
    M = np.load(f'{MOM}/moments.npz'); NAMES = ['mu_H', 'mu_K', 'mu_B', 'lnB', 'mu_KH', 'mu_BH', 'mu_KK', 'mu_BB']
    F = np.stack([M[k] if k != 'lnB' else lB for k in NAMES], 1); assert np.isfinite(F).all(); del M
    h = np.load(CH1).astype(np.float64) - lB; F = np.concatenate([F, h[:, None]], 1)
    for pth in (LP, LPART):
        ex = np.load(pth).astype(np.float64); assert ex.shape == (D,) and np.isfinite(ex).all(); F = np.concatenate([F, ex[:, None]], 1)
    ex2 = np.load(EX2).astype(np.float64); F = np.concatenate([F, ex2[:, None]], 1); assert F.shape == (D, 12)
    wv = n * p_out * p_out; mu = (wv[:, None] * F).sum(0); sd = np.sqrt((wv[:, None] * (F - mu) ** 2).sum(0)); Z = (F - mu) / sd; del F
    FT = np.empty((65, D)); f = np.empty(D); CH = 1 << 20
    for i0 in range(0, D, CH):
        z = Z[i0:i0 + CH]; a1 = np.tanh(z @ params['W1'] + params['b1']); a2 = np.tanh(a1 @ params['W2'] + params['b2'])
        FT[:64, i0:i0 + CH] = a2.T; FT[64, i0:i0 + CH] = 1.0; f[i0:i0 + CH] = a2 @ params['w3'] + params['b3']
    return FT, f


def train_rows(D):
    """the holdout of nn_fit_jax.py: random 10% rows (rng 2) are validation; returns boolean mask of TRAIN rows."""
    perm_ = np.random.default_rng(2).permutation(D); isva = np.zeros(D, bool); isva[perm_[:D // 10]] = True; return ~isva


def wls(FT, wt, y, CH=1 << 20):
    """closed-form weighted LS head: min_w sum wt (y - FT^T w)^2. returns w, normal matrix"""
    D = FT.shape[1]; A = np.zeros((FT.shape[0],) * 2); b = np.zeros(FT.shape[0])
    for i0 in range(0, D, CH):
        f = FT[:, i0:i0 + CH]; ww = wt[i0:i0 + CH]; A += (f * ww) @ f.T; b += (f * ww) @ y[i0:i0 + CH]
    return A, b


def solve_psd(A, b, rel=1e-13):
    """minimum-norm solution of A w = b for symmetric PSD A by eigendecomposition; returns w, eigenvalues, number of dropped (|lam| <= rel*max) directions"""
    lam, V = np.linalg.eigh(A); keep = lam > rel * lam.max(); w = V[:, keep] @ ((V[:, keep].T @ b) / lam[keep]); return w, lam, int((~keep).sum())


class Lap:
    """graph Laplacian on VIOLATED bonds (kind 'viol') or on KEPT bonds (kind 'kept', the broken arm), weights |H_xy| phi_x phi_y with the orbit bookkeeping:
    Q(d) = d^T Lap d = sum_{r,y} W_ry (d_r - d_y)^2 /1 ... with W_ry = n_r Vm_ry phi_r phi_y (viol) or sn_r sn_y K_ry phi_r phi_y (kept); (both symmetric in r,y).  Q = sum_{r,y} W (d_r-d_y)^2 / 2 * 2 -> we use Lap = diag(W 1) - W, d^T Lap d = (1/2) sum W (d_r - d_y)^2."""
    def __init__(self, sec, phi, kind):
        self.sec = sec; self.phi = phi; self.kind = kind
        self.rs = self._W(np.ones(sec.D))
    def _W(self, v):
        s, p = self.sec, self.phi
        if self.kind == 'viol': return s.n * p * (s.Vm @ (p * v))
        return s.sn * p * (s.K @ (s.sn * p * v))
    def __call__(self, v): return self.rs * v - self._W(v)
    def quad(self, d): return float(d @ self(d))


def read_params(path): z = np.load(path); return {k: np.asarray(z[k]) for k in z.files}

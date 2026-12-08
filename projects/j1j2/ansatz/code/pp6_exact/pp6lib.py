"""pp6lib.py: one translation-invariant singlet pair product on the exact 6x6 sector (k=0, A1, spin-flip even), J2 = 0.5.
(FN-lead 12-08: loop arm vs conventional Lanczos arm from a pure symmetric pair product, run dir runs/j1j2/pp6_exact.)

Pairing f(i, j) = G(r_i - r_j) x boundary sign, real singlet, parametrised exactly as at 8x8 by pp8_pure/pp8_tinv.build(6, bc):
f = (A theta).reshape(36, 36), A has disjoint +-1 columns, so every entry f_ij = sg_ij theta_{cls_ij} (cls = -1: forced zero).
Full projection: psi(x) = sum_{576 images} par det f[Up, Dn]; for this f the 36 translations give identical terms (gauge sign
b^L = +1 at L = 6, pp8_tinv docstring), so psi = 36 x (8 point ops x spin flip), the image set of arch_sym6/vmc6 (V.IMG, V.FL) and the
same parity convention as arch_sym6/sym6np.pp_sum (reused for the forward value; checked against the 576-image direct sum in known.py).
Jacobian: d det M / d M_ab = det M (M^-1)_ba, accumulated per parameter class (Euler check: sum_c theta_c J_c = 18 psi).
H on the table: per-configuration amplitude u over orbit representatives, (H u)(x) = D0(x) u(x) + sum_b (J_b/2) u(nb_b(x)), the TableH
formula of arch_sym6/sym6lib.py (nb_J1/nb_J2 tables), here as a numba-parallel kernel (sym6lib imports jax, absent from ai-env).
Inner products carry the orbit multiplicities n_r (stall6/csr/norb.npy).
"""
import os, sys, time
import numpy as np
import multiprocessing as mp

ARCH = '/scratch/a/A.Otaifi/ansatz_runs/arch_sym6'
CODE = '/project/theorie/a/A.Otaifi/Chatty/organize/projects/j1j2/ansatz/code'
for p in (ARCH, CODE, CODE + '/pp8_pure'):
    if p not in sys.path: sys.path.insert(0, p)
import sym6np as P6          # noqa: E402  (pp_sum: forward value, 16 images)
import vmc6 as V              # noqa: E402  (IMG, FL: 8 point ops x spin flip)
import pp8_tinv as TI         # noqa: E402

L = 6; N = 36; n = 18
TAB = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/data/psi0_6x6_table.npz'
CSRD = '/project/theorie/a/A.Otaifi/Chatty/runs/stall6/csr'
NBD = '/scratch/a/A.Otaifi/ansatz_runs/c2_t0b_6x6/tables'
E0 = -18.137147540071616          # results/ed_6x6/ed6x6_summary.json
HW = np.concatenate([np.full(72, 0.5), np.full(72, 0.25)])
JW = np.concatenate([np.ones(72), np.full(72, 0.5)])
BCS = {'pp': (1, 1), 'pa': (1, -1), 'ap': (-1, 1), 'aa': (-1, -1)}


def basis(bc):
    A, disp = TI.build(L, bc)
    nz = np.abs(A) > 0
    assert (nz.sum(1) <= 1).all()
    cls = np.full(N * N, -1, np.int64); sg = np.zeros(N * N)
    r, c = np.nonzero(nz); cls[r] = c; sg[r] = A[r, c]
    f_sym = np.abs(cls.reshape(N, N) - cls.reshape(N, N).T).max() == 0
    assert f_sym
    return A, disp, cls.reshape(N, N), sg.reshape(N, N)


def f_of(theta, A):
    return (A @ np.asarray(theta, float)).reshape(N, N)


def sigma_of(c):
    return P6.sigma_of(c)


def _img(sig):
    Z = V.FL[None, :, None] * sig[:, V.IMG]
    order = np.argsort(-Z, axis=2, kind='stable'); Uo = order[..., :n]; Do = order[..., n:]
    up = (Z > 0).astype(np.int64); dn = 1 - up; cD = np.cumsum(dn, 2)
    par = 1.0 - 2.0 * (np.sum(up * (cD - dn), 2) % 2)
    return Uo, Do, par


def _adj_t(M):
    """det(M) * M^-T for a batch, robust to exactly singular members (adjugate by SVD for those)."""
    try:
        d = np.linalg.det(M); return d, d[..., None, None] * np.swapaxes(np.linalg.inv(M), -1, -2)
    except np.linalg.LinAlgError:
        sh = M.shape; Mf = M.reshape(-1, sh[-2], sh[-1]); out = np.empty_like(Mf); d = np.linalg.det(Mf)
        for k in range(len(Mf)):
            U_, s_, Vt = np.linalg.svd(Mf[k]); c = np.array([np.prod(np.delete(s_, i)) for i in range(len(s_))])
            adj = np.linalg.det(U_) * np.linalg.det(Vt) * (Vt.T * c) @ U_.T          # adj(M) = M^-1 det M
            out[k] = adj.T
        return d.reshape(sh[:-2]), out.reshape(sh)


def _img8(sig):
    """the 8 point-op images and the summed parity par_g + par_{g+8}: image g+8 is the spin flip of image g, whose matrix is
    f[Dn, Up] = (f[Up, Dn])^T for a singlet f (V.IMG = [PG, PG], V.FL = [+1]*8 + [-1]*8; checked against pp_sum)."""
    Uo, Do, par = _img(sig)
    return Uo[:, :8], Do[:, :8], par[:, :8] + par[:, 8:]


def psi_block(sig, f):
    Uo, Do, pw = _img8(sig)
    return 36.0 * (pw * np.linalg.det(f[Uo[..., :, None], Do[..., None, :]])).sum(1)


def psi_jac_block(sig, f, cls, sg, P, A):
    """psi (B,) and dpsi/dtheta (B, P) for a block of configurations, full projection (x 36).
    dpsi/df is placed densely per configuration (within one image the (Up, Dn) entries are distinct), then J = (dpsi/df) A; the flip
    image's derivative is the transposed placement, which A (f = f^T: A[ij] = A[ji]) maps to the same J, hence the summed parity."""
    Uo, Do, pw = _img8(sig)
    iu = Uo[..., :, None]; jd = Do[..., None, :]
    M = f[iu, jd]
    d, AT = _adj_t(M)
    psi = (pw * d).sum(1)
    W = pw[..., None, None] * AT                                    # (B, 8, n, n): d psi / d f[U_a, D_b] (+ flip image)
    B = len(sig); Gf = np.zeros((B, N, N)); rb = np.arange(B)[:, None, None]
    for g in range(W.shape[1]):
        Gf[rb, iu[:, g], jd[:, g]] += W[:, g]
    J = Gf.reshape(B, N * N) @ A
    return 36.0 * psi, 36.0 * J


# ------------------------------------------------------------------ table evaluation (multiprocessing, fork)
_G = {}


def _w_init(reps):
    os.environ['OMP_NUM_THREADS'] = '1'
    _G['reps'] = reps


def _w_psi(args):
    i0, i1, f = args
    c = _G['reps'][i0:i1]; out = np.empty(i1 - i0)
    for k in range(0, i1 - i0, 256):
        out[k:k + 256] = psi_block(sigma_of(c[k:k + 256]), f)
    return i0, out


def _w_jac(args):
    i0, i1, f, cls, sg, P, A = args
    c = _G['reps'][i0:i1]; ps = np.empty(i1 - i0); J = np.empty((i1 - i0, P))
    for k in range(0, i1 - i0, 128):
        ps[k:k + 128], J[k:k + 128] = psi_jac_block(sigma_of(c[k:k + 128]), f, cls, sg, P, A)
    return i0, ps, J


class Evaluator:
    def __init__(self, reps, nproc, chunk=16384):
        self.reps = reps; self.D = len(reps); self.chunk = chunk
        self.pool = mp.get_context('fork').Pool(nproc, initializer=_w_init, initargs=(reps,))

    def psi(self, f):
        out = np.empty(self.D)
        for i0, r in self.pool.imap_unordered(_w_psi, [(i, min(self.D, i + self.chunk), f) for i in range(0, self.D, self.chunk)]):
            out[i0:i0 + len(r)] = r
        return out

    def psi_jac(self, f, cls, sg, P, A):
        ps = np.empty(self.D); J = np.empty((self.D, P))
        for i0, a, b in self.pool.imap_unordered(_w_jac, [(i, min(self.D, i + self.chunk), f, cls, sg, P, A) for i in range(0, self.D, self.chunk)]):
            ps[i0:i0 + len(a)] = a; J[i0:i0 + len(a)] = b
        return ps, J

    def close(self):
        self.pool.close(); self.pool.join()


# ------------------------------------------------------------------ H on the table (numba, parallel over rows)
def _numba_kernels():
    import numba as nb

    @nb.njit(parallel=True, cache=False)
    def happly(t1, t2, D0, u, out):
        D = u.shape[0]
        for i in nb.prange(D):
            s = D0[i] * u[i]
            for k in range(72):
                j = t1[i, k]
                if j >= 0: s += 0.5 * u[j]
            for k in range(72):
                j = t2[i, k]
                if j >= 0: s += 0.25 * u[j]
            out[i] = s
        return out

    @nb.njit(parallel=True, cache=False)
    def diag(t1, t2):
        D = t1.shape[0]; out = np.empty(D)
        for i in nb.prange(D):
            s = 27.0
            for k in range(72):
                if t1[i, k] >= 0: s -= 0.5
            for k in range(72):
                if t2[i, k] >= 0: s -= 0.25
            out[i] = s
        return out
    return happly, diag


class TableH:
    """H u on the per-configuration amplitude (same formula as arch_sym6/sym6lib.TableH.apply); tables read into RAM once."""
    def __init__(self, log=print):
        t = time.time()
        self.t1 = np.load(f'{NBD}/nb_J1.npy'); self.t2 = np.load(f'{NBD}/nb_J2.npy'); self.D = self.t1.shape[0]
        self._h, dg = _numba_kernels(); self.D0 = dg(self.t1, self.t2)
        log(f'TableH: tables loaded {time.time() - t:.0f}s D={self.D}')

    def apply(self, u):
        return self._h(self.t1, self.t2, self.D0, np.ascontiguousarray(u, dtype=np.float64), np.empty(self.D))

    def apply_ref(self, u, rows):
        """sym6lib.TableH.apply formula (numpy, verbatim arithmetic) on a row subset, for the kernel check."""
        t = np.concatenate([self.t1[rows], self.t2[rows]], 1); valid = t >= 0; tt = np.where(valid, t, 0)
        D0 = 27.0 - 0.5 * (valid * JW[None, :]).sum(1)
        return D0 * u[rows] + (valid * HW[None, :] * u[tt]).sum(1)


def load_sector():
    z = np.load(TAB); reps = z['reps']; amp = z['amp'].astype(np.float64)
    nrb = np.load(f'{CSRD}/norb.npy').astype(np.float64)
    assert len(reps) == len(nrb) == len(amp) and nrb.sum() == 9075135300
    return reps, amp, nrb


def ip(a, b, nrb):
    return float(np.dot(nrb * a, b))


def energy(u, Hu, nrb):
    return ip(u, Hu, nrb) / ip(u, u, nrb)

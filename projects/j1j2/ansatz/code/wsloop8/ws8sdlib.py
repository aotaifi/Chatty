"""ws8sdlib.py: the SEEDED whole state of round 4 (theory doc item 78/80).  Psi(x; f, a) = [P D_f](x) + sum_j a_j [P D_{f'_j}](x), P = the stored 1024-image projection,
f'_j(f) = f[pi_j, pi_j] + R_j: bond seeds (pi_j = transposition of the bond sites, R_j = 0; f'_j = Q f Q^T, TIED to f) or null seeds (pi_j = id, R_j = u1 u2^T + u2 u1^T constant, f'_j = f + R_j, also moves with f).
f'_j[U, D] = F + P Qt with the rank-2 change  Delta = V W^T + W V^T  (bond: V = e_i - e_j, W = -f V - f_ij V, so Delta = Q f Q^T - f exactly; null: V = u1, W = u2) restricted to the (U, D) rows/columns of image g:
   rho_j = det F'_j / det F = det(I_2 + [[W_D.X1, W_D.X2], [V_D.X1, V_D.X2]]),  X1 = F^-1 V_U, X2 = F^-1 W_U  (F^-1 indexed [D, U]),
   det F'_j F'_j^-1 = rho F^-1 - [X1 ((1 + p4) Y1 - p2 Y2) + X2 (-p3 Y1 + (1 + p1) Y2)],  Y1 = W_D^T F^-1, Y2 = V_D^T F^-1 (Woodbury, no division by rho),
the derivative of the seed amplitude w.r.t. the free entries f_uv is  e det F'_j F'_j^-1[b, a]  at (u, v) = (pi U_a, pi D_b).
sd_eval returns: total value Phi (K,), seed values S_j (K, k) = [P D_{f'_j}] (so Phi = P D_f + sum a_j S_j), and, when jac, d Phi / d x_q (K, 2016) (x = upper triangle of f, d/df_ij + d/df_ji), a_j held fixed.
Images with a Gauss-Jordan pivot <= 1e-10 max|F| use the SVD adjugate for the base term only; their seed terms are skipped (counted in nsing)."""
import numpy as np, numba as nb
import ws8lib  # sets sys.path
import ppsum8lib as S
from ppsum8lib import _decode, _gj_inv, n, N


@nb.njit(parallel=True, cache=True)
def sd_eval(f, codes, img, fl, pm, V, W, a, iu, ju, jac):
    K = codes.size; k = pm.shape[0]; nx = iu.size
    val = np.zeros(K); Sv = np.zeros((K, k)); J = np.zeros((K, nx if jac else 1)); nsing = np.zeros(K, np.int64)
    for kk in nb.prange(K):
        U = np.empty(n, np.int64); D = np.empty(n, np.int64); F = np.empty((n, n)); F0 = np.empty((n, n)); Fi = np.empty((n, n)); Gd = np.zeros((N, N)); mp = np.empty(1)
        vU = np.empty(n); wU = np.empty(n); vD = np.empty(n); wD = np.empty(n); X1 = np.empty(n); X2 = np.empty(n); Y1 = np.empty(n); Y2 = np.empty(n)
        code = codes[kk]; s = 0.0
        for g in range(img.shape[0]):
            e = _decode(code, img[g], fl[g], U, D); fmx = 0.0
            for i in range(n):
                for j in range(n):
                    v = f[U[i], D[j]]; F[i, j] = v; F0[i, j] = v
                    if abs(v) > fmx: fmx = abs(v)
            det = _gj_inv(F, Fi, mp); s += e * det
            if mp[0] > 1e-10 * fmx:
                if jac:
                    for i in range(n):
                        for j in range(n): Gd[U[i], D[j]] += e * det * Fi[j, i]
                for q in range(k):
                    for i in range(n):
                        vU[i] = V[q, U[i]]; wU[i] = W[q, U[i]]; vD[i] = V[q, D[i]]; wD[i] = W[q, D[i]]
                    p1 = 0.0; p2 = 0.0; p3 = 0.0; p4 = 0.0
                    for b in range(n):
                        t1 = 0.0; t2 = 0.0
                        for i in range(n):
                            t1 += Fi[b, i] * vU[i]; t2 += Fi[b, i] * wU[i]
                        X1[b] = t1; X2[b] = t2; p1 += wD[b] * t1; p2 += wD[b] * t2; p3 += vD[b] * t1; p4 += vD[b] * t2
                    rho = (1.0 + p1) * (1.0 + p4) - p2 * p3
                    Sv[kk, q] += e * det * rho
                    if jac and a[q] != 0.0:
                        for i in range(n):
                            t1 = 0.0; t2 = 0.0
                            for b in range(n):
                                t1 += wD[b] * Fi[b, i]; t2 += vD[b] * Fi[b, i]
                            Y1[i] = t1; Y2[i] = t2
                        cj = a[q] * e * det
                        for i in range(n):
                            c1 = (1.0 + p4) * Y1[i] - p2 * Y2[i]; c2 = -p3 * Y1[i] + (1.0 + p1) * Y2[i]
                            for b in range(n):
                                Gd[pm[q, U[i]], pm[q, D[b]]] += cj * (rho * Fi[b, i] - (X1[b] * c1 + X2[b] * c2))
            else:
                nsing[kk] += 1
                if jac:
                    Us, sv, Vt = np.linalg.svd(F0); sg = np.linalg.det(Us) * np.linalg.det(Vt); co = np.empty(n)
                    for i in range(n):
                        pr = 1.0
                        for j in range(n):
                            if j != i: pr *= sv[j]
                        co[i] = pr
                    for i in range(n):
                        for j in range(n):
                            t = 0.0
                            for m in range(n): t += Us[i, m] * co[m] * Vt[m, j]
                            Gd[U[i], D[j]] += e * sg * t
        tot = s
        for q in range(k): tot += a[q] * Sv[kk, q]
        val[kk] = tot
        if jac:
            for q in range(nx): J[kk, q] = Gd[iu[q], ju[q]] + Gd[ju[q], iu[q]]
    return val, Sv, J, nsing.sum()


class Seeds:
    """seed specification.  kind 'bond': bonds = [(i, j), ...]; kind 'rand': u1, u2 (k, 64)."""
    def __init__(self, kind, bonds=None, u1=None, u2=None):
        self.kind = kind
        if kind == 'bond':
            self.bonds = [(int(i), int(j)) for i, j in bonds]; self.k = len(self.bonds)
            self.pm = np.tile(np.arange(N), (self.k, 1))
            for q, (i, j) in enumerate(self.bonds): self.pm[q, i], self.pm[q, j] = j, i
        else:
            self.u1 = np.array(u1, float); self.u2 = np.array(u2, float); self.k = len(self.u1); self.pm = np.tile(np.arange(N), (self.k, 1))

    def vw(self, f):
        if self.kind == 'bond':
            V = np.zeros((self.k, N)); W = np.zeros((self.k, N))
            for q, (i, j) in enumerate(self.bonds): V[q, i] = 1.0; V[q, j] = -1.0; W[q] = -(f[:, i] - f[:, j]) - f[i, j] * V[q]
            return V, W
        return self.u1.copy(), self.u2.copy()

    def fprimes(self, f):
        out = []
        for q in range(self.k):
            if self.kind == 'bond': out.append(np.ascontiguousarray(f[np.ix_(self.pm[q], self.pm[q])]))
            else: out.append(f + np.outer(self.u1[q], self.u2[q]) + np.outer(self.u2[q], self.u1[q]))
        return out

    def terms(self, f, a, c=1.0):
        """(fs (1 + k, 64, 64), cs (1 + k,)) of the linear combination c (P D_f + sum a_j P D_{f'_j})."""
        fs = np.stack([f] + self.fprimes(f)); cs = c * np.concatenate([[1.0], np.asarray(a, float)]); return fs, cs

    def rescale(self, s):
        """f -> s f together with R_j -> s R_j (null seeds), so that Phi(s f, a; s R) = s^32 Phi (the gauge of the LM fit); bond seeds are unchanged."""
        if self.kind == 'rand': self.u1 = self.u1 * s

    def to_npz(self, path):
        d = dict(kind=self.kind, pm=self.pm)
        if self.kind == 'bond': d['bonds'] = np.array(self.bonds)
        else: d['u1'] = self.u1; d['u2'] = self.u2
        np.savez(path, **d)

    @staticmethod
    def from_npz(path):
        z = np.load(path, allow_pickle=True); kind = str(z['kind'])
        return Seeds('bond', bonds=z['bonds']) if kind == 'bond' else Seeds('rand', u1=z['u1'], u2=z['u2'])


def evaluate(f, sd, a, codes, jac=False):
    codes = np.ascontiguousarray(codes, np.uint64); V, W = sd.vw(f)
    val, Sv, J, ns = sd_eval(np.ascontiguousarray(f, float), codes, S.IMG, S.FL, np.ascontiguousarray(sd.pm), np.ascontiguousarray(V), np.ascontiguousarray(W), np.ascontiguousarray(a, float), S.IU, S.JU, bool(jac))
    return val, Sv, (J if jac else None), int(ns)
